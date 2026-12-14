"""Scores of the cases and controls of a token, from a kept forward-pass cache.

A cache is the per-batch output of the forward pass of compute_aucs_unified.py (`--cache_dir`, kept with
`--keep_cache`): <cache_dir>/<hash>/batch_*.pt and key.json (checkpoint, data_root, block_size, ...). The cases,
controls and scoring positions are those of the AUCs (auc.aucs.case_control_lookup), so the AUC of the scores of
one sex x age bin is the AUC in the CSV.

    from auc.case_control_scores import CachedEvaluation
    ev = CachedEvaluation("<cache_dir>/<hash>")
    df = ev.scores(("diseases", 1155))   # one row per case or control: sex, age bin, role, subject_id, score
"""
import contextlib
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from auc.aucs import (DEFAULT_WASHOUT_DAYS, ScoringInputs, case_control_lookup, load_forward_cache,
                      score_positions, token_blocks)
from auc.compute_aucs_unified import (DELPHI_DIR, _block_size, build_model, get_run, localize_domain_paths,
                                      mlflow_client, run_id_from_path)


def load_model(ckpt_path, data_root, block_size=None, dcfg=(), domains=None, domain_config_yaml=None):
    """(model on CPU, domain_cfg, block_size), rebuilt as compute_aucs_unified.py does."""
    ckpt_path, data_root = Path(ckpt_path).resolve(), Path(data_root).resolve()
    args = Namespace(runid=run_id_from_path(ckpt_path), dcfg=list(dcfg or []), domains=domains,
                     domain_config_yaml=domain_config_yaml, block_size=block_size)
    # relative paths in yamls and specs (embeddings/hla/..., config/...) resolve from the delphi repo
    with contextlib.chdir(DELPHI_DIR):
        client = mlflow_client()
        _, params = get_run(client, args.runid, ckpt_path)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        block_size = _block_size(args, params, ckpt.get("model_spec"))
        model, domain_cfg = build_model(args, client, params, ckpt, data_root, block_size, ckpt_path)
    localize_domain_paths(domain_cfg, data_root)
    return model.to("cpu").eval(), domain_cfg, block_size


def read_cache_key(cache_dir):
    return json.loads((Path(cache_dir) / "key.json").read_text())


def print_progress(min_interval=5.0):
    """A progress callback for CachedEvaluation that prints each step, and the batches/bins of a step at most every
    `min_interval` seconds, with the elapsed time."""
    import time
    start, last = time.monotonic(), [None, 0.0]

    def report(step, n_steps, message, done=None, total=None):
        now = time.monotonic()
        new_step = (step, message) != last[0]
        final = done is not None and total and done >= total
        if not new_step and not final and now - last[1] < min_interval:
            return
        last[0], last[1] = (step, message), now
        count = f" {done:,}/{total:,}" if done is not None and total else ""
        elapsed = int(now - start)
        print(f"[{elapsed // 60}:{elapsed % 60:02d}] step {step}/{n_steps}: {message}{count}", flush=True)
    return report


class CachedEvaluation:
    """A kept forward pass and its model: the scores of the cases and controls of any predicted token."""

    STEPS = 5

    def __init__(self, cache_dir, washout_days=DEFAULT_WASHOUT_DAYS, ckpt_path=None, n_jobs=8, progress=None):
        """ckpt_path: default, the checkpoint recorded in key.json (give it if the run directory moved).
        progress: callable(step, n_steps, message, done=None, total=None) to report the loading; default: print
        each step with its elapsed time (`print_progress`). Pass False for no report."""
        if progress is None:
            progress = print_progress()
        report = progress or (lambda *a, **k: None)
        self.cache_dir = Path(cache_dir)
        key = read_cache_key(self.cache_dir)
        ckpt_path = ckpt_path or key["ckpt"][0]
        report(1, self.STEPS, "Loading the model (checkpoint and domain config)")
        self.model, self.domain_cfg, self.block_size = load_model(
            ckpt_path, key["data_root"], key["block_size"], key.get("dcfg") or (), key.get("domains"),
            key.get("domain_config_yaml"))
        embeddings, tokens_df, offsets = load_forward_cache(
            self.cache_dir, self.block_size, progress=lambda m, d=None, t=None: report(2, self.STEPS, m, d, t))
        self.subject_ids = tokens_df.groupby("subject_idx")["subject_id"].first()   # subject_idx -> subject_id
        self.predicted_tokens = [(d, t) for d in self.model.predicted_domains
                                 for t in range(self.model.embed._domain_vocab_sizes[d])]
        self.washout_days = washout_days
        lookup, case_offset = case_control_lookup(
            tokens_df, self.predicted_tokens, washout_days, n_jobs,
            progress=lambda m, d=None, t=None: report(3, self.STEPS, m, d, t))
        report(4, self.STEPS, "Positions to score")
        self.positions, self.compact = score_positions(lookup, self.block_size, case_offset)
        del tokens_df, lookup
        report(5, self.STEPS, f"Embeddings at the {len(self.positions):,} scored positions")
        self.scoring = ScoringInputs(self.model, embeddings, self.positions, self.block_size, offsets)
        del embeddings
        self._subject_of_position = self.subject_ids.reindex(self.positions // self.block_size).to_numpy()
        # The scores of a token come from the matmul of its whole block, as in evaluate_aucs: a matmul of one
        # token can sum in another order, and a 1-ulp change of an fp16 score can change ties and the AUC.
        self._block_of = {(d, t): (d, tuple(ids)) for d, ids in token_blocks(self.predicted_tokens) for t in ids}
        self._last_block = (None, None)
        report(self.STEPS, self.STEPS, "Done")

    def token_names(self, domain="diseases"):
        """{token_id: name} of a predicted domain, from its tokenizer.yaml."""
        import yaml
        names = yaml.safe_load((Path(self.domain_cfg[domain].path) / "tokenizer.yaml").read_text())
        return dict(enumerate(names))

    def scores(self, token):
        """One row per case or control of `token` (domain, token_id) and sex x age bin: sex, age_start, age_end,
        role ('case' / 'control'), subject_id, score (the logit used for the AUC)."""
        domain, token_id = token
        block = self._block_of[(domain, token_id)]
        if self._last_block[0] != block:
            self._last_block = (block, self.scoring.scores(block[0], block[1]))
        values = self._last_block[1][:, block[1].index(token_id)].astype(np.float64)
        rows = []
        for (sex, (a0, a1)), (case, ctrl) in self.compact.get(tuple(token), {}).items():
            for role, idx in (("case", case), ("control", ctrl)):
                rows.append(pd.DataFrame({"sex": sex, "age_start": a0, "age_end": a1, "role": role,
                                          "subject_id": self._subject_of_position[idx], "score": values[idx]}))
        columns = ["sex", "age_start", "age_end", "role", "subject_id", "score"]
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=columns)


__all__ = ["CachedEvaluation", "load_model", "print_progress", "read_cache_key"]
