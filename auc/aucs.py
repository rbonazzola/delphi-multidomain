"""
AUC evaluation for Delphi.

Computes per-disease, per-sex, per-age-range AUCs using the output
embeddings from the model and the tied embedding weights.

Usage (from training script):

    from evaluation.aucs import evaluate_aucs
    auc_df = evaluate_aucs(model, test_loader, block_size=96)

Or with MLflow logging:

    evaluate_aucs(model, test_loader, block_size=96, run_id=run_id, logger=logger)
"""

from __future__ import annotations

import gc
import os
import sys
import threading
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

if (DELPHI_DIR := Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(DELPHI_DIR))

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from tqdm import tqdm

from auc.risk_sets import RiskSetSpec

warnings.filterwarnings("ignore")

DAYS_PER_YEAR = 365.25

# Washout used to score cases in the AUCs (see add_washout_previous): each case is scored at
# the last token at least this many days before its diagnosis. Was 90 until 2026-11-14.
DEFAULT_WASHOUT_DAYS = 180.0
SEX_TOKENS = {"female": 0, "male": 1}
AGE_RANGES = [(a, a + 5) for a in range(0, 85, 5)]
EMPTY = (np.array([], dtype=int), np.array([], dtype=int))


# ═══════════════════════════════════════════════════════════════════════════════
#  Token DataFrame construction
# ═══════════════════════════════════════════════════════════════════════════════

def auc_filename(split: str, washout_days: float, kind: str = "aucs", suffix: str = "") -> str:
    """Artifact name of an AUC table: `{kind}[_val]{suffix}_washout{N}d.csv`, e.g.
    aucs_washout180d.csv (test), aucs_val_washout180d.csv, freqbin20_val_washout180d.csv,
    aucs_softmax_washout180d.csv. The washout is in the name so tables computed with different
    washouts never overwrite each other (aucs.csv / aucs_val.csv are the older, unsuffixed ones)."""
    if split not in ("test", "val"):
        raise ValueError(f"split must be 'test' or 'val', got {split!r}")
    return f"{kind}{'_val' if split == 'val' else ''}{suffix}_washout{washout_days:g}d.csv"


def batch_to_tokens_df(batch, int_to_domain: Dict[int, str], domain_offsets: Dict[int, int]):
    """
    Convert a DelphiBatch into a flat DataFrame of tokens.
    Uses global_token_ids and recovers local IDs via offsets.
    """
    B, T = batch.global_token_ids.shape

    subject_idx = torch.arange(B).unsqueeze(1).expand(B, T)
    seq_idx = torch.arange(T).unsqueeze(0).expand(B, T)
    subject_id = batch.subject_ids.unsqueeze(1).expand(B, T)

    domain_ids = batch.domain_ids.reshape(-1).cpu().numpy()
    global_ids = batch.global_token_ids.reshape(-1).cpu().numpy()

    # Recover local token IDs
    local_ids = global_ids.copy()
    for d_int, offset in domain_offsets.items():
        mask = domain_ids == d_int
        local_ids[mask] -= offset

    domains = [int_to_domain.get(d, f"unknown_{d}") for d in domain_ids]

    df = pd.DataFrame({
        "subject_idx": subject_idx.reshape(-1).cpu().numpy(),
        "seq_idx": seq_idx.reshape(-1).cpu().numpy(),
        "subject_id": subject_id.reshape(-1).cpu().numpy(),
        "age": batch.ages.reshape(-1).cpu().numpy(),
        "token_id": local_ids,
        "global_token_id": global_ids,
        "domain_id": domain_ids,
        "domain": domains,
    })

    if batch.cutoff_ages is not None:
        cutoff_age = batch.cutoff_ages.unsqueeze(1).expand(B, T)
        df["cutoff_age"] = cutoff_age.reshape(-1).cpu().numpy()

    return df.sort_values(["subject_idx", "seq_idx"]).reset_index(drop=True)


def get_subject_sex(df):
    return (
        df.query('domain == "sex"')
        .groupby("subject_idx")["token_id"]
        .first()
        .to_dict()
    )


def add_sex_column(df):
    return df.assign(sex=lambda df: df["subject_idx"].map(get_subject_sex(df)))


def add_age_bin(df):
    df = add_sex_column(df)
    df["previous_idx"] = df.global_idx.apply(lambda x: x - 1)
    df["age_previous"] = df.age.shift(1)
    age_bins = [DAYS_PER_YEAR * i - 1 for i in range(0, 90, 5)]
    df["age_bin"] = pd.cut(df["age_previous"], age_bins)
    df["age_bin"] = (df.age_bin.cat.codes + 1) * 5
    df = df[df.age_bin.notna()]
    return df


def add_washout_previous(df, washout_days):
    """Add `washout_prev_idx` / `age_washout_previous`: the global_idx and age of the last token
    of the same subject recorded at least `washout_days` before this token (age <= this age -
    washout_days), or -1 / NaN if there is none. Needs washout_days > 0.

    A case scored at the position right before its diagnosis token (`global_idx - 1`) can be
    looking at a token recorded on the diagnosis day itself -- e.g. L40 (psoriasis) coded with
    M07 (psoriatic arthropathy) at the same visit. `mask_ties` keeps same-day tokens out of
    attention, but the token at the scoring position still reaches the prediction through the
    residual stream, so the prediction already "knows" part of the diagnosis. Scoring at the
    last token before a washout window avoids that: washout_days=1 skips the diagnosis day
    (ages are whole days), longer windows also skip the work-up that leads to the diagnosis.

    Expects one row per global_idx, sorted (as built by `_forward_pass_embeddings_and_tokens`),
    with tokens in age order within a subject (the collate sorts them by age). Tokens with a
    negative age (padding) are never used.
    """
    if not washout_days > 0:
        raise ValueError(f"washout_days must be > 0, got {washout_days!r}")
    g = df["global_idx"].to_numpy()
    assert (g == np.arange(len(g))).all(), "tokens_df must have one row per global_idx, sorted"
    subj = df["subject_idx"].to_numpy().astype(np.int64)
    age = df["age"].to_numpy().astype(np.float64)

    valid = np.flatnonzero(age >= 0)
    v_subj, v_age = subj[valid], age[valid]
    assert (np.diff(v_subj) >= 0).all(), "tokens must be sorted by subject"

    # Last valid token with (subject, age) <= (this subject, this age - washout): one
    # searchsorted on a key that orders by subject, then age (span > any age + washout). The
    # running max makes the key sorted even where the collate's float32 sort key (age +
    # domain * 0.001) leaves a token a few thousandths of a day out of order.
    span = 2.0 ** np.ceil(np.log2(float(v_age.max(initial=0.0)) + washout_days + 2.0))
    key = np.maximum.accumulate(v_subj * span + v_age)
    k = np.searchsorted(key, subj * span + (age - washout_days), side="right") - 1
    prev = np.where(k >= 0, valid[np.clip(k, 0, None)], -1)
    prev = np.where((prev >= 0) & (subj[np.clip(prev, 0, None)] == subj), prev, -1)

    ok = (prev >= 0) & (prev < g)
    df["washout_prev_idx"] = np.where(ok, prev, -1)
    df["age_washout_previous"] = np.where(ok, age[np.clip(prev, 0, None)], np.nan)
    return df


def case_scoring_arrays(by_disease_dfs, washout_days):
    """Per sex and (domain, token_id): (case index, age used for the case's age bin), and the
    `case_offset` for `compute_auc_from_indices`. washout_days=0: the token right before the
    diagnosis (case index = diagnosis global_idx, offset 1). washout_days > 0: the last token at
    least washout_days earlier (`add_washout_previous` must have been applied; offset 0); cases
    with no such token are dropped."""
    if washout_days > 0:
        cols, offset = ("washout_prev_idx", "age_washout_previous"), 0
    else:
        cols, offset = ("global_idx", "age_previous"), 1
    arrays = {
        sex_id: {
            dd: (df.loc[df[cols[0]] >= 0, cols[0]].to_numpy(), df.loc[df[cols[0]] >= 0, cols[1]].to_numpy())
            for dd, df in dfs.items()
        }
        for sex_id, dfs in by_disease_dfs.items()
    }
    return arrays, offset


# ═══════════════════════════════════════════════════════════════════════════════
#  Case/Control extraction
# ═══════════════════════════════════════════════════════════════════════════════

def extract_case_ctrl_for_sex_age(
    sex, sex_id, a0, a1,
    all_sids, tok_subj, tok_sex, tok_gidx, age_masks_sa,
    ctrl_subjects_sex, disease_idx_sex,
):
    mask = age_masks_sa & (tok_sex == sex_id)
    subj = tok_subj[mask]
    gidx = tok_gidx[mask]

    df = pd.DataFrame({"subject_id": subj, "global_idx": gidx})
    subset = (
        df.groupby("subject_id", group_keys=False)
        .sample(n=1, random_state=42)
        .set_index("subject_id")
        .reindex(all_sids[sex_id])
        .sort_index()
    )

    local_case, local_ctrl = {}, {}

    for dd in ctrl_subjects_sex.keys():
        local_ctrl[(sex, (a0, a1), *dd)] = (
            subset.loc[ctrl_subjects_sex[dd]].dropna().global_idx
        )

        gidx_arr, age_arr = disease_idx_sex[dd]
        age_mask = (age_arr > a0 * DAYS_PER_YEAR) & (age_arr <= a1 * DAYS_PER_YEAR)
        local_case[(sex, (a0, a1), *dd)] = gidx_arr[age_mask]

    return local_ctrl, local_case


# ═══════════════════════════════════════════════════════════════════════════════
#  AUC computation
# ═══════════════════════════════════════════════════════════════════════════════

def compute_auc_from_indices(logits_for_token, cases, controls, block_size, case_offset=1):
    """`cases` are scored at global index `case - case_offset` (1: the token right before the
    diagnosis token, as indexed by its global_idx; 0: `cases` already hold scoring indices)."""

    from auc.scripts.auc_utils import compute_all_stats

    return compute_all_stats(
        logits_for_token[cases // block_size, cases % block_size - case_offset],
        logits_for_token[controls // block_size, controls % block_size],
    )


def process_disease(logits_for_token, token_id, lookup_disease, block_size, case_offset=1):
    rows = []
    for age_range in AGE_RANGES:
        for sex in ["female", "male"]:
            case, ctrl = lookup_disease.get((sex, age_range), EMPTY)

            stats = compute_auc_from_indices(logits_for_token, case, ctrl, block_size, case_offset)
            stats.update({
                "domain": token_id[0],
                "token_id": token_id[1],
                "age_start": age_range[0],
                "age_end": age_range[1],
                "sex": sex,
                "n_case": len(case),
                "n_ctrl": len(ctrl),
            })
            rows.append(stats)

    return rows


def _flat_positions(cases, controls, block_size, case_offset):
    """Flat indices (subject_idx * block_size + position) of the scores that compute_auc_from_indices
    reads: cases at [case // block_size, case % block_size - case_offset] (a negative position wraps to
    the end of the same row, as numpy indexing does), controls at their own index."""
    cases = np.asarray(cases, dtype=np.int64)
    rows, cols = cases // block_size, (cases % block_size - case_offset) % block_size
    return rows * block_size + cols, np.asarray(controls, dtype=np.int64)


def process_disease_scores(scores, token_id, lookup_disease):
    """Like process_disease, for the scores of one token at the positions of `lookup_disease`:
    {(sex, age_range): (case positions, control positions)}, indices into `scores`."""
    from auc.scripts.auc_utils import compute_all_stats

    rows = []
    for age_range in AGE_RANGES:
        for sex in ["female", "male"]:
            case, ctrl = lookup_disease.get((sex, age_range), EMPTY)
            stats = compute_all_stats(scores[case], scores[ctrl])
            stats.update({
                "domain": token_id[0],
                "token_id": token_id[1],
                "age_start": age_range[0],
                "age_end": age_range[1],
                "sex": sex,
                "n_case": len(case),
                "n_ctrl": len(ctrl),
            })
            rows.append(stats)
    return rows


def case_control_lookup(
    tokens_df,
    predicted_tokens,
    washout_days=DEFAULT_WASHOUT_DAYS,
    n_jobs=1,
    progress=None,
    risk_set_spec: Optional[RiskSetSpec] = None,
):
    """Cases and controls of each token, as in evaluate_aucs: ({(domain, token_id): {(sex, (a0, a1)):
    (case global indices, control global indices)}}, case_offset). A case is scored at its index - case_offset
    (see compute_auc_from_indices); a control at its index: one random position (seed 42) per subject and age
    bin, among the subjects of the same sex without the token. tokens_df: as returned by
    `_forward_pass_embeddings_and_tokens` or `load_forward_cache` (columns are added to it).
    progress: optional callable(message, done=None, total=None), called at each step and after each sex x age
    bin.
    risk_set_spec: optional RiskSetSpec; only never + none + all is supported here (see evaluate_aucs)."""
    report = progress if progress is not None else (lambda *a, **k: None)
    risk_set_spec = risk_set_spec or RiskSetSpec(
        control_definition="never",
        censoring_policy="none",
    )
    if risk_set_spec.control_definition != "never" or risk_set_spec.censoring_policy != "none":
        raise NotImplementedError(
            "The legacy token-index evaluator currently supports only "
            "control_definition='never' with censoring_policy='none'. "
            "Use build_risk_sets for the new per-case risk-set path."
        )
    if risk_set_spec.matching_method != "all":
        raise NotImplementedError(
            "The legacy token-index evaluator does not yet support sampled matching."
        )

    print("Building case/control indices...")
    report(f"Cases and controls: washout ({washout_days:g} days)")
    if washout_days > 0:
        tokens_df = add_washout_previous(tokens_df, washout_days)

    # Precompute age masks
    age_masks = {}
    for (a0, a1) in AGE_RANGES:
        age_masks[(a0, a1)] = tokens_df.age.between(
            a0 * DAYS_PER_YEAR, a1 * DAYS_PER_YEAR, inclusive="right"
        ).to_numpy()

    # Group tokens by sex and disease
    report("Cases and controls: grouping the tokens by sex and disease")
    by_disease_dfs = {}
    case_subjects = dict(female={}, male={})
    ctrl_subjects = dict(female={}, male={})

    for sex, sex_id in SEX_TOKENS.items():
        tokens_sex = tokens_df.query("sex == @sex_id")
        _by_disease = dict(list(tokens_sex.groupby(["domain", "token_id"])))
        by_disease_dfs[sex_id] = _by_disease

        unique_subjects = tokens_sex.subject_id.unique()

        for (domain_name, token_id) in predicted_tokens:
            if (domain_name, token_id) not in _by_disease:
                continue
            case_subjects[sex][domain_name, token_id] = _by_disease[(domain_name, token_id)].subject_id
            cases_ids = set(case_subjects[sex][(domain_name, token_id)])
            ctrl_subjects[sex][(domain_name, token_id)] = unique_subjects[
                ~pd.Series(unique_subjects).isin(cases_ids)
            ]

    # Precompute arrays for parallel extraction
    all_sids = {
        sex_id: tokens_df.loc[tokens_df.sex == sex_id, "subject_id"].unique()
        for sex_id in SEX_TOKENS.values()
    }

    tok_subj = tokens_df["subject_id"].to_numpy()
    tok_sex = tokens_df["sex"].to_numpy()
    tok_gidx = tokens_df["global_idx"].to_numpy()

    # (case index, age used for the age bin) per disease; the case is scored at index - case_offset
    disease_idx, case_offset = case_scoring_arrays(by_disease_dfs, washout_days)

    del by_disease_dfs, tokens_df

    # Parallel extraction
    print("Extracting case/control indices...")
    tasks = [
        (sex, sex_id, a0, a1)
        for sex, sex_id in SEX_TOKENS.items()
        for (a0, a1) in AGE_RANGES
    ]

    _cc_args = (
        (sex, sex_id, a0, a1,
         all_sids, tok_subj, tok_sex, tok_gidx,
         age_masks[(a0, a1)],
         ctrl_subjects[sex],
         disease_idx[sex_id])
        for sex, sex_id, a0, a1 in tqdm(tasks, desc="Case/ctrl indices")
    )
    done = [0]
    lock = threading.Lock()

    def extract(*a):
        out = extract_case_ctrl_for_sex_age(*a)
        with lock:
            done[0] += 1
            report("Cases and controls: sex x age bins", done[0], len(tasks))
        return out

    report("Cases and controls: sex x age bins", 0, len(tasks))
    if n_jobs == 1:
        results = [extract(*a) for a in _cc_args]
    else:
        results = Parallel(n_jobs=n_jobs, backend="threading")(
            delayed(extract)(*a) for a in _cc_args
        )
    report("Cases and controls: building the lookup")

    ctrl_indices, case_indices = {}, {}
    for local_ctrl, local_case in results:
        ctrl_indices.update(local_ctrl)
        case_indices.update(local_case)
    del results

    # Build lookup
    case_indices_df = pd.Series(case_indices).to_frame()
    case_indices_df = case_indices_df.loc[case_indices_df.apply(lambda x: len(x[0]) > 0, axis=1)]

    ctrl_indices_df = pd.Series(ctrl_indices).to_frame()

    case_ctrl_df = (
        case_indices_df
        .merge(ctrl_indices_df, left_index=True, right_index=True)
        .reset_index()
        .rename({"0_x": "cases", "0_y": "controls"}, axis=1)
    )

    case_ctrl_lookup = defaultdict(dict)
    for row in case_ctrl_df.itertuples(index=False):
        case_ctrl_lookup[(row.level_2, row.level_3)][
            (row.level_0, row.level_1)
        ] = (row.cases, row.controls.astype(int))

    del case_ctrl_df, case_indices, ctrl_indices
    gc.collect()

    return case_ctrl_lookup, case_offset


def score_positions(case_ctrl_lookup, block_size, case_offset):
    """The flat positions (subject_idx * block_size + position) that the cases and controls of
    `case_control_lookup` are scored at, sorted and unique; and the same lookup with indices into them."""
    flat = {
        tok: {cell: _flat_positions(case, ctrl, block_size, case_offset) for cell, (case, ctrl) in cells.items()}
        for tok, cells in case_ctrl_lookup.items()
    }
    positions = np.unique(np.concatenate(
        [np.empty(0, dtype=np.int64)] + [p for cells in flat.values() for pair in cells.values() for p in pair]))
    compact = {
        tok: {cell: tuple(np.searchsorted(positions, p) for p in pair) for cell, pair in cells.items()}
        for tok, cells in flat.items()
    }
    return positions, compact


class ScoringInputs:
    """The output embeddings at the scored positions only, to compute AUC scores of blocks of tokens.

    Computing h @ W[token] over every position, one token at a time, re-reads the whole of h (and, on CPU,
    converts it to fp32) per token. Here h is gathered at the needed positions once (on CPU, converted to fp32
    once), with the same arithmetic as _matmul_half, so the scores are bit-identical: fp16 matmul of a block of
    tokens on CUDA; on CPU, one fp32 matrix-vector product per token, rounded to fp16.
    """

    def __init__(self, model, embeddings, positions, block_size, logit_offsets=None, score_transform="logit"):
        n_embd = embeddings.shape[-1]
        pos_t = torch.from_numpy(np.asarray(positions, dtype=np.int64)).to(embeddings.device)
        h_sel = embeddings.reshape(-1, n_embd)[pos_t]                      # [P, n_embd], fp16
        self.h = h_sel if h_sel.device.type != "cpu" else h_sel.float()
        self.subject_idx = pos_t // block_size
        self.model, self.logit_offsets, self.score_transform = model, logit_offsets, score_transform
        self.logsumexp = {}
        if score_transform == "softmax":
            print("Precomputing per-domain softmax normalizers...")
            for dname in tqdm(model.predicted_domains, desc="Softmax normalizers"):
                lse = _domain_softmax_logsumexp(
                    embeddings, model.embed._get_domain_weight(dname),
                    logit_offset=None if logit_offsets is None else logit_offsets.get(dname),
                )
                self.logsumexp[dname] = lse.reshape(-1)[pos_t]
                del lse

    def scores(self, domain_name, token_ids):
        """[P, len(token_ids)] AUC scores of tokens of one domain at the positions, as numpy."""
        token_ids = list(token_ids)
        with torch.no_grad():
            w = self.model.embed._get_domain_weight(domain_name)[token_ids]  # [B, n_embd]
            if self.h.device.type == "cpu":
                # One matrix-vector product per token, as _matmul_half: the same fp32 sums, so the same fp16
                # scores (a matrix-matrix product sums in another order and changes ~1 score in 1000 by 1 ulp)
                logit = torch.stack([(self.h @ w[j].float()).half() for j in range(len(token_ids))], dim=1)
            else:
                logit = (self.h @ w.T.half()).half()
            if self.logit_offsets is not None and domain_name in self.logit_offsets:
                logit = logit + self.logit_offsets[domain_name][self.subject_idx][:, token_ids]
            if self.score_transform == "softmax":
                logit = torch.exp(logit.float() - self.logsumexp[domain_name].unsqueeze(1))
            return logit.detach().cpu().numpy()


def token_blocks(predicted_tokens, size=64):
    """[(domain, [token_id, ...])]: blocks of up to `size` tokens of one domain, in the order of predicted_tokens."""
    blocks = []
    for k in range(0, len(predicted_tokens), size):
        chunk = predicted_tokens[k:k + size]
        for dname in dict.fromkeys(d for d, _ in chunk):
            blocks.append((dname, [tid for d, tid in chunk if d == dname]))
    return blocks


# ═══════════════════════════════════════════════════════════════════════════════
#  Main evaluation function
# ═══════════════════════════════════════════════════════════════════════════════

def _matmul_half(h: torch.Tensor, w: torch.Tensor, chunk_size: int = 2048) -> torch.Tensor:
    """h @ w for the fp16 output embeddings h [N_subj, T, n_embd], as fp16. On CUDA a plain fp16
    matmul. On CPU fp16 matmul has no fast kernel (it was ~2.3 s per token for 20k subjects,
    most of the AUC time): compute in fp32, chunked over subjects to bound the fp32 copy of h,
    and round to fp16 like the CUDA result."""
    if h.device.type != "cpu":
        return h @ w.half()
    w = w.float()
    return torch.cat([(h[i:i + chunk_size].float() @ w).half() for i in range(0, h.shape[0], chunk_size)])


def _domain_softmax_logsumexp(
    h: torch.Tensor, domain_weight: torch.Tensor, chunk_size: int = 2000,
    logit_offset: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Per-(subject, position) log-normalizer (logsumexp over the full domain vocab), computed
    once per domain and reused for every token's softmax score in that domain.

    Materializing the full [N_subj, T, vocab_size] logits tensor for a domain like 'diseases'
    (~1250 tokens) at full test-set size would be tens of GB even in half precision -- chunk
    over the subject dimension so peak memory is bounded to one chunk's [chunk, T, vocab_size]
    tensor instead. `domain_weight` is [vocab_size, n_embd] (from
    model.embed._get_domain_weight); softmax(logit_t) = exp(logit_t - this normalizer) is then
    an O(1) extra step per token on top of the existing per-token dot product -- see
    `evaluate_aucs(score_transform="softmax")`, which is why the normalizer is shared across
    tokens rather than recomputed each time. `logit_offset` [N_subj, vocab_size], if given, is
    added at every position (see `_forward_pass_embeddings_and_tokens`).
    """
    n_subj = h.shape[0]
    out = torch.empty(h.shape[0], h.shape[1], dtype=torch.float32, device=h.device)
    w_t = domain_weight.T.half()
    for start in range(0, n_subj, chunk_size):
        end = min(start + chunk_size, n_subj)
        chunk_logits = _matmul_half(h[start:end], w_t).float()  # [chunk, T, vocab_size]
        if logit_offset is not None:
            chunk_logits += logit_offset[start:end].float().unsqueeze(1)
        out[start:end] = torch.logsumexp(chunk_logits, dim=-1)
        del chunk_logits
    return out


def _forward_pass_embeddings_and_tokens(model, test_loader, device, block_size, int_to_domain, domain_offsets,
                                        cache_dir=None):
    """Shared step 1 for both evaluate_aucs and evaluate_aucs_dynamic: one forward
    pass over test_loader, collecting per-token output embeddings and a flat
    tokens_df (with age_bin, sex, and cutoff_age columns already attached).

    If the model has a `subject_logit_offsets(batch)` method (late fusion: a per-subject
    contribution added to h @ W at every position), it is also collected, as
    {domain: [N_subj, vocab_size]}; otherwise the third return value is None.

    cache_dir: if given, each batch's outputs are saved there (batch_00000.pt, ...) and batches
    already saved are not recomputed, so a run that fails (in the forward pass or after it) resumes
    where it stopped. The loader is still iterated in full: the collate's no-event sampler draws
    from a seeded generator batch after batch, so the batches that do get computed are the same as
    in an uninterrupted run. The caller must make cache_dir specific to the model, subjects and
    loader settings (batch size, workers, block size): nothing here checks it.
    """
    print("Extracting output embeddings...")
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        n_cached = len(list(cache_dir.glob("batch_*.pt")))
        if n_cached:
            print(f"Resuming from {n_cached} cached batch(es) in {cache_dir}")
    all_tokens_dfs = []
    all_output_embeddings = []
    offsets_fn = getattr(model, "subject_logit_offsets", None)
    all_offsets = defaultdict(list)
    batch_offset = 0

    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(tqdm(test_loader, desc="Forward pass")):
            part = cache_dir / f"batch_{i:05d}.pt" if cache_dir is not None else None
            if part is not None and part.exists():
                cached = torch.load(part, map_location="cpu", weights_only=False)
                h, offsets, tokens_df = cached["h"].to(device), cached["offsets"], cached["tokens_df"]
                offsets = {d: o.to(device) for d, o in offsets.items()} if offsets is not None else None
            else:
                batch = batch.to(device)
                _, _, h = model(batch, return_embeddings=True)
                h = h.half()
                offsets = ({d: o.half() for d, o in offsets_fn(batch).items()}
                           if offsets_fn is not None else None)
                tokens_df = batch_to_tokens_df(batch, int_to_domain, domain_offsets)
                if part is not None:
                    tmp = part.with_suffix(".tmp")  # atomic: a crash mid-save leaves no half-written part
                    torch.save({"h": h.cpu(), "tokens_df": tokens_df,
                                "offsets": {d: o.cpu() for d, o in offsets.items()} if offsets is not None else None},
                               tmp)
                    tmp.rename(part)

            all_output_embeddings.append(h)
            if offsets is not None:
                for dname, off in offsets.items():
                    all_offsets[dname].append(off)

            n_in_batch = h.shape[0]
            tokens_df = tokens_df.copy()
            tokens_df["subject_idx"] += batch_offset
            batch_offset += n_in_batch

            all_tokens_dfs.append(tokens_df)

            del h
            gc.collect()

    return _assemble_forward_outputs(all_output_embeddings, all_tokens_dfs,
                                     all_offsets if offsets_fn is not None else None, block_size)


def _assemble_forward_outputs(embeddings, tokens_dfs, offsets, block_size):
    """(embeddings [N_subj, T, n_embd], tokens_df, logit_offsets) from the per-batch outputs of the forward
    pass. tokens_df has one row per position: global_idx = subject_idx * block_size + position, with the sex
    and age-bin columns. offsets: {domain: [per-batch tensors]} or None."""
    all_output_embeddings = torch.cat(embeddings, dim=0)  # [N_subj, T, n_embd]
    tokens_df = pd.concat(tokens_dfs, ignore_index=True)
    tokens_df = tokens_df.reset_index().rename(columns={"index": "global_idx"})
    tokens_df["subject_idx"] = tokens_df.global_idx // block_size
    tokens_df = add_sex_column(tokens_df)
    tokens_df = add_age_bin(tokens_df)

    logit_offsets = {d: torch.cat(v, dim=0) for d, v in offsets.items()} if offsets is not None else None
    return all_output_embeddings, tokens_df, logit_offsets


def load_forward_cache(cache_dir, block_size, progress=None):
    """The outputs of `_forward_pass_embeddings_and_tokens` from its cache (batch_*.pt of a complete forward
    pass, e.g. kept with compute_aucs_unified.py --keep_cache), on CPU, without the model or the data.
    progress: optional callable(message, done=None, total=None), called after each batch is read."""
    parts = sorted(Path(cache_dir).glob("batch_*.pt"))
    if not parts:
        raise FileNotFoundError(f"No batch_*.pt in {cache_dir}")
    embeddings, tokens_dfs, offsets, batch_offset = [], [], defaultdict(list), 0
    has_offsets = False
    for i, part in enumerate(parts):
        if progress is not None:
            progress("Reading the forward pass (batches)", i, len(parts))
        cached = torch.load(part, map_location="cpu", weights_only=False)
        embeddings.append(cached["h"])
        df = cached["tokens_df"].copy()
        df["subject_idx"] += batch_offset
        batch_offset += cached["h"].shape[0]
        tokens_dfs.append(df)
        if cached["offsets"] is not None:
            has_offsets = True
            for dname, off in cached["offsets"].items():
                offsets[dname].append(off)
    if progress is not None:
        progress("Joining the batches (embeddings, tokens, sex and age bins)")
    return _assemble_forward_outputs(embeddings, tokens_dfs, offsets if has_offsets else None, block_size)


def _token_logits(model, all_output_embeddings, logit_offsets, domain_name, token_id):
    """[N_subj, T] logits of one token: h @ W[token_id] (+ the per-subject offset, if any)."""
    logit = _matmul_half(all_output_embeddings, model.embed._get_domain_weight(domain_name)[token_id])
    if logit_offsets is not None and domain_name in logit_offsets:
        logit = logit + logit_offsets[domain_name][:, token_id].unsqueeze(1)
    return logit


def evaluate_aucs(
    model,
    test_loader,
    block_size: Optional[int] = None,
    n_jobs: int = -1,
    run_id: Optional[str] = None,
    logger=None,
    output_file: str = "aucs.csv",
    score_transform: str = "logit",
    tokens: Optional[List[Tuple[str, int]]] = None,
    cache_dir: Optional[str | Path] = None,
    washout_days: float = DEFAULT_WASHOUT_DAYS,
    risk_set_spec: Optional[RiskSetSpec] = None,
) -> pd.DataFrame:
    """
    Evaluate AUCs for all predicted diseases.

    Parameters
    ----------
    model : Delphi
        Trained model (already on device).
    test_loader : DataLoader
        Test dataloader with DelphiCollateFn.
    block_size : int, optional
        Override model block_size. If None, uses model.block_size.
    n_jobs : int
        Number of parallel jobs for AUC computation.
    run_id : str, optional
        MLflow run ID for logging artifacts.
    logger : MLFlowLogger, optional
        Logger for saving results.
    output_file : str
        Filename for the AUC results.
    score_transform : str
        "logit" (default, original behavior): use the raw per-token logit
        `h @ W[token_id]` as the AUC score.
        "softmax": use softmax(logits)[token_id] -- the logit normalized against every other
        token in that domain's full vocabulary (same normalization set the cross-entropy
        training loss uses) -- as the AUC score instead. This is NOT guaranteed to give the
        same AUC as "logit": softmax(logit_t) = exp(logit_t - logsumexp(all domain logits for
        that subject/position)), and the subtracted normalizer varies by subject/position, so
        ranking by softmax can differ from ranking by the raw logit whenever the normalizer
        correlates with case/control status for token_id (e.g. subjects with an generally
        "busier"/more-confident predicted distribution at that timestep).
    tokens : list of (domain_name, token_id), optional
        Restrict evaluation to these tokens. If None, every token of every predicted
        domain is evaluated.
    cache_dir : path, optional
        Per-batch cache of the forward pass, to resume after a failure; see
        `_forward_pass_embeddings_and_tokens`.
    washout_days : float
        Where a case is scored, which also sets its age bin: at the last token recorded at least
        `washout_days` days before the diagnosis token (see `add_washout_previous`); cases with
        no such token are dropped. Default: DEFAULT_WASHOUT_DAYS (180), so neither codes recorded
        together with the diagnosis (e.g. L40 with M07) nor the work-up that leads to it are seen.
        1: any earlier day. 0: the token right before the diagnosis token, whatever its date (the
        behavior before 2026-10-09; reproduces earlier aucs.csv files). Controls are scored as
        before, whatever this value.
    risk_set_spec : RiskSetSpec, optional
        Explicit control/risk-set configuration. The current legacy evaluator
        accepts ``never + none + all`` and preserves the historical behavior;
        per-case ``not_yet`` risk sets are implemented by ``auc.risk_sets``
        but are not silently substituted into this legacy index path yet.

    Returns
    -------
    auc_df : pd.DataFrame
    """
    if score_transform not in ("logit", "softmax"):
        raise ValueError(f"score_transform must be 'logit' or 'softmax', got {score_transform!r}")
    if not washout_days >= 0:
        raise ValueError(f"washout_days must be >= 0, got {washout_days!r}")
    import logging

    device = model.device
    block_size = block_size or model.block_size

    int_to_domain = model.int_to_domain
    domain_offsets = model.domain_offsets

    # ── 1. Forward pass: collect embeddings and token info ────────────
    all_output_embeddings, tokens_df, logit_offsets = _forward_pass_embeddings_and_tokens(
        model, test_loader, device, block_size, int_to_domain, domain_offsets, cache_dir=cache_dir
    )

    # ── 2. Build case/control indices ─────────────────────────────────
    # List all predicted (domain, token_id) pairs
    predicted_tokens = [
        (dname, tid)
        for dname in model.predicted_domains
        for tid in range(model.embed._domain_vocab_sizes[dname])
    ]
    if tokens is not None:
        requested = set(tokens)
        unknown = requested - set(predicted_tokens)
        if unknown:
            raise ValueError(f"tokens not among the model's predicted tokens: {sorted(unknown)}")
        predicted_tokens = [t for t in predicted_tokens if t in requested]

    case_ctrl_lookup, case_offset = case_control_lookup(
        tokens_df, predicted_tokens, washout_days, n_jobs, risk_set_spec=risk_set_spec
    )
    del tokens_df
    gc.collect()

    # ── 3. Compute AUCs ──────────────────────────────────────────────
    print("Computing AUCs...")

    positions, compact = score_positions(case_ctrl_lookup, block_size, case_offset)
    print(f"Scores needed at {len(positions):,} of {all_output_embeddings.shape[0] * block_size:,} positions")
    scoring = ScoringInputs(model, all_output_embeddings, positions, block_size, logit_offsets, score_transform)
    del all_output_embeddings
    gc.collect()
    blocks = token_blocks(predicted_tokens)

    # DeLong and Mann-Whitney per disease x sex x age bin are mostly Python + small numpy calls: threads
    # do not run them in parallel (GIL), processes do. One process pool for all the blocks.
    results = []
    with tqdm(total=len(predicted_tokens), desc="AUC computation") as bar, \
            Parallel(n_jobs=n_jobs, backend="loky" if n_jobs != 1 else "sequential") as pool:
        for domain_name, token_ids in blocks:
            scores = scoring.scores(domain_name, token_ids)
            results += pool(
                delayed(process_disease_scores)(scores[:, j], (domain_name, tid), compact.get((domain_name, tid), {}))
                for j, tid in enumerate(token_ids))
            bar.update(len(token_ids))

    # ── 4. Assemble results ──────────────────────────────────────────
    auc_data = [row for sublist in results for row in sublist]
    auc_df = pd.DataFrame(auc_data)

    if "auc_bootstrap_mean" in auc_df.columns:
        auc_df = auc_df.drop(["auc_bootstrap_mean", "auc_bootstrap_std"], axis=1)

    if run_id is not None:
        auc_df = auc_df.assign(runid=run_id, block_size=block_size)
    auc_df = auc_df.assign(washout_days=washout_days)

    columns_order = [
        c for c in [
            "runid", "domain", "token_id",
            "sex", "age_start", "age_end",
            "n_case", "n_ctrl",
            "auc_delong", "auc_delong_var", "mann_u", "mann_p",
            "block_size", "washout_days",
        ]
        if c in auc_df.columns
    ]
    auc_df = auc_df[columns_order]

    # ── 5. Log if logger provided ────────────────────────────────────
    if logger is not None:
        logger.log_df_as_artifact(
            auc_df,
            filename=output_file,
            artifact_path="aucs",
        )
        print(f"AUC results logged as artifact: aucs/{output_file}")

    print(f"AUC evaluation complete: {len(auc_df)} rows, "
          f"{auc_df['domain'].nunique()} domains, "
          f"{len(predicted_tokens)} tokens")

    return auc_df


# ═══════════════════════════════════════════════════════════════════════════════
#  Baseline: number of earlier diagnoses as the score
# ═══════════════════════════════════════════════════════════════════════════════

def tokens_only(test_loader, block_size, int_to_domain, domain_offsets):
    """tokens_df of `_forward_pass_embeddings_and_tokens` (global_idx, sex, age bin, ...) without the model:
    the loader only. With the same loader settings, the positions are the same as in a forward pass."""
    tokens_dfs, batch_offset = [], 0
    for batch in tqdm(test_loader, desc="Tokens"):
        df = batch_to_tokens_df(batch, int_to_domain, domain_offsets)
        df["subject_idx"] += batch_offset
        batch_offset += batch.global_token_ids.shape[0]
        tokens_dfs.append(df)
    tokens_df = pd.concat(tokens_dfs, ignore_index=True)
    tokens_df = tokens_df.reset_index().rename(columns={"index": "global_idx"})
    tokens_df["subject_idx"] = tokens_df.global_idx // block_size
    return add_age_bin(add_sex_column(tokens_df))


def count_scores(tokens_df, block_size, count_domains=("diseases",)):
    """Flat [N_subj * block_size] score: at each position, the number of tokens of `count_domains` of the
    same subject at that position or before it. At the position where a case is scored (the last token
    before the washout), this is the number of diagnoses the model has seen."""
    n_subj = int(tokens_df["subject_idx"].max()) + 1
    flags = np.zeros(n_subj * block_size, dtype=np.float32)
    flags[tokens_df["global_idx"].to_numpy()] = tokens_df["domain"].isin(count_domains).to_numpy()
    return flags.reshape(n_subj, block_size).cumsum(axis=1).ravel()


def evaluate_count_aucs(
    model,
    test_loader,
    block_size: Optional[int] = None,
    n_jobs: int = -1,
    run_id: Optional[str] = None,
    tokens: Optional[List[Tuple[str, int]]] = None,
    washout_days: float = DEFAULT_WASHOUT_DAYS,
    count_domains=("diseases",),
) -> pd.DataFrame:
    """Like `evaluate_aucs`, with the number of earlier diagnoses as the score instead of the model's
    logit: the same cases and controls, positions, sex x age bins and washout, so the two AUC tables can
    be compared row by row. The model is used only for its vocabulary layout and predicted tokens (no
    forward pass). Same output columns, plus score = "count"."""
    if not washout_days >= 0:
        raise ValueError(f"washout_days must be >= 0, got {washout_days!r}")
    block_size = block_size or model.block_size
    tokens_df = tokens_only(test_loader, block_size, model.int_to_domain, model.domain_offsets)
    scores_all = count_scores(tokens_df, block_size, count_domains)

    predicted_tokens = [
        (dname, tid)
        for dname in model.predicted_domains
        for tid in range(model.embed._domain_vocab_sizes[dname])
    ]
    if tokens is not None:
        requested = set(tokens)
        predicted_tokens = [t for t in predicted_tokens if t in requested]

    case_ctrl_lookup, case_offset = case_control_lookup(tokens_df, predicted_tokens, washout_days, n_jobs)
    del tokens_df
    gc.collect()
    positions, compact = score_positions(case_ctrl_lookup, block_size, case_offset)
    scores = scores_all[positions]
    del scores_all

    with Parallel(n_jobs=n_jobs, backend="loky" if n_jobs != 1 else "sequential") as pool:
        results = pool(delayed(process_disease_scores)(scores, tok, compact.get(tok, {}))
                       for tok in tqdm(predicted_tokens, desc="AUC computation (count)"))

    auc_df = pd.DataFrame([row for sub in results for row in sub])
    auc_df = auc_df.drop(columns=["auc_bootstrap_mean", "auc_bootstrap_std"], errors="ignore")
    if run_id is not None:
        auc_df = auc_df.assign(runid=run_id, block_size=block_size)
    auc_df = auc_df.assign(washout_days=washout_days, score="count")
    columns_order = [c for c in [
        "runid", "domain", "token_id", "sex", "age_start", "age_end", "n_case", "n_ctrl",
        "auc_delong", "auc_delong_var", "mann_u", "mann_p", "block_size", "washout_days", "score",
    ] if c in auc_df.columns]
    print(f"Count AUCs: {len(auc_df)} rows, {len(predicted_tokens)} tokens")
    return auc_df[columns_order]


# ═══════════════════════════════════════════════════════════════════════════════
#  Dynamic (time-dependent, incident/dynamic) AUC(t)
# ═══════════════════════════════════════════════════════════════════════════════

def _build_dynamic_disease_arrays(tokens_df, sex_id, all_sids_sex, predicted_tokens_set):
    """Per (domain, token_id), returns (diagnosis_age_arr, diagnosis_gidx_arr), both
    aligned to `all_sids_sex` (position i = all_sids_sex[i]), NaN / -1 for subjects
    who never have that disease.

    `diagnosis_age` is the *age_previous* of a subject's first occurrence of the
    token (age of the position right before the diagnosis) -- same convention
    `evaluate_aucs` already uses for bin membership, kept here so a case's
    scoring position is defined identically: one step before the event.
    """
    sid_to_pos = {int(sid): i for i, sid in enumerate(all_sids_sex)}
    N = len(all_sids_sex)

    tokens_sex = tokens_df[tokens_df.sex == sex_id]
    out = {}
    for (domain_name, token_id), df in tokens_sex.groupby(["domain", "token_id"]):
        if (domain_name, token_id) not in predicted_tokens_set:
            continue
        first = df.loc[df.groupby("subject_id")["age_previous"].idxmin()]
        diag_age = np.full(N, np.nan, dtype=np.float64)
        diag_gidx = np.full(N, -1, dtype=np.int64)
        pos = first["subject_id"].map(sid_to_pos)
        valid = pos.notna().to_numpy()
        pos = pos[valid].to_numpy().astype(int)
        diag_age[pos] = first["age_previous"].to_numpy()[valid]
        diag_gidx[pos] = first["global_idx"].to_numpy()[valid]
        out[(domain_name, token_id)] = (diag_age, diag_gidx)
    return out


def extract_dynamic_case_ctrl_for_sex_window(
    sex, sex_id, win0, win1,
    all_sids, tok_subj, tok_sex, tok_gidx, age_mask_window,
    censoring_age_arr_sex, disease_arrays_sex,
    case_mode="incident",
):
    """One sliding window (win0, win1] (days), one sex. For each disease:
      - case    = "incident" (default): diagnosed *within* the window
                  (age_previous in (win0, win1]) -- Heagerty-Zheng I/D.
                  "cumulative": diagnosed *at any time* up to win1
                  (age_previous <= win1), i.e. once a subject becomes a case
                  they remain one for every later window -- Heagerty-Zheng
                  C/D. Either way the case is scored at the position right
                  before their own diagnosis (never re-scored at a later,
                  post-diagnosis position -- that would make the AUC trivial,
                  since the model has already seen the diagnosis token).
      - control = NOT diagnosed by win1 (never, or diagnosis_age > win1) AND
                  still under observation through win1 (censoring_age >= win1),
                  scored at one of their own token positions inside the window.
                  Same definition for both case modes -- Heagerty-Zheng's I/D
                  and C/D estimators share the "dynamic" control side; only
                  the case side differs.
    A subject already diagnosed before win0 (incident mode only), or who left
    observation before win1, is excluded entirely for this window (neither
    case nor control) -- this is what makes it a *dynamic* risk set instead
    of a fixed cohort split.
    """
    mask = age_mask_window & (tok_sex == sex_id)
    subj = tok_subj[mask]
    gidx = tok_gidx[mask]

    df = pd.DataFrame({"subject_id": subj, "global_idx": gidx})
    subset = (
        df.groupby("subject_id", group_keys=False)
        .sample(n=1, random_state=42)
        .set_index("subject_id")
        .reindex(all_sids[sex_id])
        .sort_index()
    )
    ctrl_gidx_at_window = subset["global_idx"].to_numpy(dtype=float)  # NaN = no token in window
    has_token_in_window = ~np.isnan(ctrl_gidx_at_window)

    local_case, local_ctrl = {}, {}
    for dd, (diag_age, diag_gidx) in disease_arrays_sex.items():
        if case_mode == "incident":
            case_mask = (diag_age > win0) & (diag_age <= win1)
        elif case_mode == "cumulative":
            case_mask = diag_age <= win1
        else:
            raise ValueError(f"case_mode must be 'incident' or 'cumulative', got {case_mode!r}")
        local_case[(sex, (win0, win1), *dd)] = diag_gidx[case_mask]

        not_yet_a_case = np.isnan(diag_age) | (diag_age > win1)
        still_at_risk = censoring_age_arr_sex >= win1
        eligible = not_yet_a_case & still_at_risk & has_token_in_window
        local_ctrl[(sex, (win0, win1), *dd)] = ctrl_gidx_at_window[eligible].astype(int)

    return local_ctrl, local_case


def process_disease_dynamic(logits_for_token, token_id, lookup_disease, block_size, windows):
    rows = []
    for (win0, win1) in windows:
        for sex in ["female", "male"]:
            case, ctrl = lookup_disease.get((sex, (win0, win1)), EMPTY)
            stats = compute_auc_from_indices(logits_for_token, case, ctrl, block_size)
            stats.update({
                "domain": token_id[0],
                "token_id": token_id[1],
                "age_start": win0,
                "age_end": win1,
                "t": (win0 + win1) / 2,
                "sex": sex,
                "n_case": len(case),
                "n_ctrl": len(ctrl),
            })
            rows.append(stats)
    return rows


def evaluate_aucs_dynamic(
    model,
    test_loader,
    block_size: Optional[int] = None,
    window_width_years: float = 5.0,
    step_years: float = 1.0,
    t_min_years: float = 20.0,
    t_max_years: float = 80.0,
    n_jobs: int = -1,
    run_id: Optional[str] = None,
    logger=None,
    output_file: str = "aucs_dynamic.csv",
    case_mode: str = "incident",
) -> pd.DataFrame:
    """Time-dependent, dynamic AUC(t) (Heagerty & Zheng, 2005), evaluated on a
    continuous, overlapping sliding window instead of evaluate_aucs's fixed
    5-year bins. Supports both estimators from the paper, selected via
    `case_mode`:

      - "incident" (I/D, default): case = diagnosed *within* the window
        (win0, win1] -- "who's about to get disease X". A case contributes to
        exactly one window.
      - "cumulative" (C/D): case = diagnosed *at any time* up to win1 --
        "who will have disease X by age t". Once diagnosed, a subject
        contributes as a case to every later window too, always scored at the
        same position (right before their own diagnosis -- never re-scored at
        a later, post-diagnosis position, which would make the task trivial
        since the model has already seen the diagnosis token by then).

    Both modes share the same *dynamic* control definition (not yet diagnosed
    as of win1, and still under observation through win1) -- per
    Heagerty-Zheng, I/D and C/D differ only in the case side.

    Requires the dataset to have been built with `date_cutoff` + `birth_dates_file`
    (so `DelphiBatch.cutoff_ages` is populated) -- that, combined with each subject's
    death age (if any), gives the true administrative right-censoring age needed for
    a correct risk set. Without it this raises rather than silently falling back to
    the (informatively-censored) "last observed token" proxy.

    Case/control definition per window (win0, win1] centered at t:
      - case    = see `case_mode` above (scored one position before the
                  diagnosis token, same convention as evaluate_aucs)
      - control = *dynamic*: not yet diagnosed as of win1 (may still be
                  diagnosed later -- that's what makes this "dynamic" rather
                  than a fixed never-vs-ever-case split) AND still under
                  observation through win1 (censoring_age >= win1), scored at
                  one of their own token positions inside the window.
    A subject diagnosed before win0 (incident mode only), or censored/dead
    before win1, is excluded from that window entirely.

    Consecutive windows overlap when step_years < window_width_years, so
    resulting points are NOT independent (a case near a window boundary
    contributes to multiple neighboring windows) -- keep that in mind before
    treating adjacent points' AUCs as independent replicates.

    Output schema matches evaluate_aucs's aucs.csv (same age_start/age_end/n_case/
    n_ctrl/auc_delong columns) plus a window-midpoint `t` column, so most existing
    downstream aggregation code can be reused as-is -- just remember windows
    overlap here, unlike evaluate_aucs's disjoint bins.
    """
    if case_mode not in ("incident", "cumulative"):
        raise ValueError(f"case_mode must be 'incident' or 'cumulative', got {case_mode!r}")

    device = model.device
    block_size = block_size or model.block_size
    int_to_domain = model.int_to_domain
    domain_offsets = model.domain_offsets

    all_output_embeddings, tokens_df, logit_offsets = _forward_pass_embeddings_and_tokens(
        model, test_loader, device, block_size, int_to_domain, domain_offsets
    )

    if "cutoff_age" not in tokens_df.columns:
        raise ValueError(
            "evaluate_aucs_dynamic requires DelphiBatch.cutoff_ages to be populated "
            "(build the DelphiDataset with date_cutoff + birth_dates_file) -- without "
            "a real administrative censoring age there is no correct way to know who "
            "was still under observation at a given t, and falling back to 'last "
            "observed token' is informatively censored (tied to disease occurrence)."
        )

    predicted_tokens = [
        (dname, tid)
        for dname in model.predicted_domains
        for tid in range(model.embed._domain_vocab_sizes[dname])
    ]
    predicted_tokens_set = set(predicted_tokens)

    # ── Per-subject censoring age = min(administrative cutoff, death age) ──
    cutoff_age_by_subject = tokens_df.groupby("subject_id")["cutoff_age"].first()
    death_age_by_subject = (
        tokens_df[tokens_df.domain == "death"].groupby("subject_id")["age"].min()
    )
    censoring_age_by_subject = pd.concat(
        [cutoff_age_by_subject, death_age_by_subject.reindex(cutoff_age_by_subject.index)],
        axis=1,
    ).min(axis=1, skipna=True)

    n_missing_birth = int(np.isinf(cutoff_age_by_subject).sum())
    if n_missing_birth:
        print(f"WARNING: {n_missing_birth}/{len(cutoff_age_by_subject)} subjects have no "
              f"birth date -- their censoring age defaults to +inf (never administratively "
              f"censored), same convention as DelphiDataset._build_eval_mask.")

    all_sids = {
        sex_id: tokens_df.loc[tokens_df.sex == sex_id, "subject_id"].unique()
        for sex_id in SEX_TOKENS.values()
    }
    censoring_age_arr = {
        sex_id: censoring_age_by_subject.reindex(all_sids[sex_id]).to_numpy()
        for sex_id in SEX_TOKENS.values()
    }

    tok_subj = tokens_df["subject_id"].to_numpy()
    tok_sex = tokens_df["sex"].to_numpy()
    tok_gidx = tokens_df["global_idx"].to_numpy()
    tok_age = tokens_df["age"].to_numpy()

    disease_arrays = {
        sex_id: _build_dynamic_disease_arrays(tokens_df, sex_id, all_sids[sex_id], predicted_tokens_set)
        for sex_id in SEX_TOKENS.values()
    }
    del tokens_df
    gc.collect()

    # ── Build the sliding-window grid (days) and per-window "has a token
    #    here" masks (mirrors evaluate_aucs's age_masks, just on a finer,
    #    overlapping grid instead of disjoint AGE_RANGES) ─────────────────
    half_width = window_width_years * DAYS_PER_YEAR / 2
    t_grid_years = np.arange(t_min_years, t_max_years + 1e-9, step_years)
    windows = [
        (round(t * DAYS_PER_YEAR - half_width), round(t * DAYS_PER_YEAR + half_width))
        for t in t_grid_years
    ]
    age_masks = {
        (w0, w1): (tok_age > w0) & (tok_age <= w1)
        for (w0, w1) in windows
    }

    # ── Parallel case/control extraction, one task per (sex, window) ──────
    print("Extracting dynamic case/control indices...")
    tasks = [
        (sex, sex_id, w0, w1)
        for sex, sex_id in SEX_TOKENS.items()
        for (w0, w1) in windows
    ]
    _cc_args = (
        (sex, sex_id, w0, w1,
         all_sids, tok_subj, tok_sex, tok_gidx,
         age_masks[(w0, w1)],
         censoring_age_arr[sex_id],
         disease_arrays[sex_id],
         case_mode)
        for sex, sex_id, w0, w1 in tqdm(tasks, desc="Dynamic case/ctrl indices")
    )
    if n_jobs == 1:
        results = [extract_dynamic_case_ctrl_for_sex_window(*a) for a in _cc_args]
    else:
        results = Parallel(n_jobs=n_jobs, backend="threading")(
            delayed(extract_dynamic_case_ctrl_for_sex_window)(*a) for a in _cc_args
        )

    ctrl_indices, case_indices = {}, {}
    for local_ctrl, local_case in results:
        ctrl_indices.update(local_ctrl)
        case_indices.update(local_case)
    del results

    case_indices_df = pd.Series(case_indices).to_frame()
    case_indices_df = case_indices_df.loc[case_indices_df.apply(lambda x: len(x[0]) > 0, axis=1)]
    ctrl_indices_df = pd.Series(ctrl_indices).to_frame()

    case_ctrl_df = (
        case_indices_df
        .merge(ctrl_indices_df, left_index=True, right_index=True)
        .reset_index()
        .rename({"0_x": "cases", "0_y": "controls"}, axis=1)
    )

    case_ctrl_lookup = defaultdict(dict)
    for row in case_ctrl_df.itertuples(index=False):
        case_ctrl_lookup[(row.level_2, row.level_3)][
            (row.level_0, row.level_1)
        ] = (row.cases, row.controls.astype(int))

    del case_ctrl_df, case_indices, ctrl_indices
    gc.collect()

    # ── Compute AUCs per (disease, sex, window) ────────────────────────
    print("Computing dynamic AUCs...")

    def _score(domain_name, token_id):
        logit = _token_logits(model, all_output_embeddings, logit_offsets, domain_name, token_id)
        return logit.detach().cpu().numpy()

    _auc_args = (
        (
            _score(domain_name, token_id),
            (domain_name, token_id),
            case_ctrl_lookup.get((domain_name, token_id), {}),
        )
        for domain_name, token_id in tqdm(predicted_tokens, desc="Dynamic AUC computation")
    )
    if n_jobs == 1:
        results = [process_disease_dynamic(*a, block_size=block_size, windows=windows) for a in _auc_args]
    else:
        results = Parallel(n_jobs=n_jobs, backend="threading")(
            delayed(process_disease_dynamic)(*a, block_size=block_size, windows=windows) for a in _auc_args
        )

    auc_data = [row for sublist in results for row in sublist]
    auc_df = pd.DataFrame(auc_data)

    if "auc_bootstrap_mean" in auc_df.columns:
        auc_df = auc_df.drop(["auc_bootstrap_mean", "auc_bootstrap_std"], axis=1)
    auc_df = auc_df.assign(case_mode=case_mode)
    if run_id is not None:
        auc_df = auc_df.assign(runid=run_id, block_size=block_size)

    columns_order = [
        c for c in [
            "runid", "domain", "token_id",
            "sex", "age_start", "age_end", "t",
            "n_case", "n_ctrl",
            "auc_delong", "auc_delong_var", "mann_u", "mann_p",
            "case_mode", "block_size",
        ]
        if c in auc_df.columns
    ]
    auc_df = auc_df[columns_order]

    if logger is not None:
        logger.log_df_as_artifact(auc_df, filename=output_file, artifact_path="aucs")
        print(f"Dynamic AUC results logged as artifact: aucs/{output_file}")

    print(f"Dynamic AUC evaluation complete ({case_mode}): {len(auc_df)} rows, "
          f"{auc_df['domain'].nunique()} domains, {len(windows)} windows "
          f"(width={window_width_years}y, step={step_years}y)")

    return auc_df


def compute_time_dependent_cindex(auc_df: pd.DataFrame) -> pd.DataFrame:
    """Antolini et al. (2005) time-dependent concordance index, per (domain, token_id),
    computed from a discretized set of pairwise case/control comparisons.

    Antolini's C^td is a single global summary of discrimination across the whole
    trajectory, defined over ALL comparable pairs at once:

        C^td = P( R_j(T_i) < R_i(T_i) | T_i < T_j, event_i = 1 )

    i.e. for every subject i who gets the disease at time T_i, and every other
    subject j still at risk at T_i (not yet a case, not censored), check whether
    i's own predicted risk (scored right before their diagnosis) exceeds j's
    predicted risk *at time T_i specifically* (not at j's own event/censoring
    time) -- the risk score is time-varying, unlike Harrell's/Uno's C which use
    one fixed baseline score per subject.

    This is computed here as a *discretized* approximation: `auc_df` must be
    `evaluate_aucs_dynamic`'s output run with case_mode="incident" and
    NON-OVERLAPPING windows (window_width_years == step_years) -- each window's
    case/control comparison already IS a set of (i, j) pairs with i's window-of-
    diagnosis standing in for T_i and j scored at a token within that same
    (narrow) window standing in for "j's risk at T_i". Pooling the Mann-Whitney
    numerator (`mann_u` = count of concordant pairs, ties counted as 0.5) and
    denominator (`n_case * n_ctrl`) across ALL windows, rather than averaging
    each window's AUC, gives exactly the pooled U-statistic over the union of
    all windows' pairs -- this converges to the exact (continuous-time)
    Antolini estimator as the window width shrinks to 0; overlapping windows
    would double-count pairs and bias it, hence the hard requirement below.

    Returns one row per (domain, token_id, sex) plus a pooled "F+M" row per
    disease (summed counts across sexes, i.e. a single pooled U-statistic --
    NOT a mean of the two sexes' C-index values).
    """
    # Window boundaries are round()ed to whole days in evaluate_aucs_dynamic, so a
    # "nominal" width of e.g. 365.25 days alternates between 365 and 366 whole-day
    # widths depending on t -- a rounding artifact, not a real gap/overlap. Check
    # adjacency (age_end of one window == age_start of the next, within a couple of
    # days) on the shared window grid instead of demanding bit-exact widths.
    windows = auc_df[["age_start", "age_end"]].drop_duplicates().sort_values("age_start")
    tol_days = 2
    gaps = windows["age_start"].to_numpy()[1:] - windows["age_end"].to_numpy()[:-1]
    if len(gaps) > 0 and np.abs(gaps).max() > tol_days:
        raise ValueError(
            f"windows are not adjacent/non-overlapping within {tol_days} days "
            f"(gaps={gaps[np.abs(gaps) > tol_days]}) -- pass evaluate_aucs_dynamic output "
            "computed with window_width_years == step_years."
        )

    df = auc_df.dropna(subset=["mann_u"]).copy()
    df["n_pairs"] = df["n_case"] * df["n_ctrl"]

    rows = []
    for (domain, token_id), grp in df.groupby(["domain", "token_id"]):
        for sex, sub in grp.groupby("sex"):
            n_pairs = sub["n_pairs"].sum()
            rows.append({
                "domain": domain, "token_id": token_id, "sex": sex,
                "n_events": int(sub["n_case"].sum()),
                "n_pairs": int(n_pairs),
                "c_index_td": (sub["mann_u"].sum() / n_pairs) if n_pairs > 0 else np.nan,
            })
        n_pairs_pooled = grp["n_pairs"].sum()
        rows.append({
            "domain": domain, "token_id": token_id, "sex": "F+M (pooled U-statistic)",
            "n_events": int(grp["n_case"].sum()),
            "n_pairs": int(n_pairs_pooled),
            "c_index_td": (grp["mann_u"].sum() / n_pairs_pooled) if n_pairs_pooled > 0 else np.nan,
        })

    return pd.DataFrame(rows)


def _fast_mann_whitney_u(case_scores: np.ndarray, ctrl_scores: np.ndarray) -> float:
    """Mann-Whitney U (case stochastically > control), via ranks. Exactly matches
    `scipy.stats.mannwhitneyu(case, ctrl, alternative="greater").statistic` (validated
    against it, incl. with duplicated/repeated points -- see module tests) but ~10-50x
    faster with no per-call scipy overhead, needed since the bootstrap below calls this
    thousands of times.
    """
    from scipy.stats import rankdata
    n1 = len(case_scores)
    ranks = rankdata(np.concatenate([case_scores, ctrl_scores]), method="average")
    return ranks[:n1].sum() - n1 * (n1 + 1) / 2


def _prepare_dynamic_risk_set(
    model, test_loader, block_size, window_width_years, step_years, t_min_years, t_max_years,
):
    """Shared, disease-independent setup for the bootstrap CI functions below: one
    forward pass, censoring ages, and the window grid. Kept separate so
    `compute_dynamic_cindex_bootstrap_ci_batch` can amortize this (the expensive part,
    one GPU pass over the whole split) across many diseases instead of repeating it.
    """
    device = model.device
    block_size = block_size or model.block_size
    int_to_domain = model.int_to_domain
    domain_offsets = model.domain_offsets

    all_output_embeddings, tokens_df, logit_offsets = _forward_pass_embeddings_and_tokens(
        model, test_loader, device, block_size, int_to_domain, domain_offsets
    )
    if "cutoff_age" not in tokens_df.columns:
        raise ValueError(
            "compute_dynamic_cindex_bootstrap_ci requires DelphiBatch.cutoff_ages to be "
            "populated (build the DelphiDataset with date_cutoff + birth_dates_file)."
        )

    cutoff_age_by_subject = tokens_df.groupby("subject_id")["cutoff_age"].first()
    death_age_by_subject = (
        tokens_df[tokens_df.domain == "death"].groupby("subject_id")["age"].min()
    )
    censoring_age_by_subject = pd.concat(
        [cutoff_age_by_subject, death_age_by_subject.reindex(cutoff_age_by_subject.index)],
        axis=1,
    ).min(axis=1, skipna=True)

    all_sids = {
        sex_id: tokens_df.loc[tokens_df.sex == sex_id, "subject_id"].unique()
        for sex_id in SEX_TOKENS.values()
    }
    censoring_age_arr = {
        sex_id: censoring_age_by_subject.reindex(all_sids[sex_id]).to_numpy()
        for sex_id in SEX_TOKENS.values()
    }

    tok_subj = tokens_df["subject_id"].to_numpy()
    tok_sex = tokens_df["sex"].to_numpy()
    tok_gidx = tokens_df["global_idx"].to_numpy()
    tok_age = tokens_df["age"].to_numpy()

    half_width = window_width_years * DAYS_PER_YEAR / 2
    t_grid_years = np.arange(t_min_years, t_max_years + 1e-9, step_years)
    windows = [
        (round(t * DAYS_PER_YEAR - half_width), round(t * DAYS_PER_YEAR + half_width))
        for t in t_grid_years
    ]
    age_masks = {(w0, w1): (tok_age > w0) & (tok_age <= w1) for (w0, w1) in windows}
    N = all_output_embeddings.shape[0]

    return dict(
        all_output_embeddings=all_output_embeddings, logit_offsets=logit_offsets, tokens_df=tokens_df,
        all_sids=all_sids, censoring_age_arr=censoring_age_arr,
        tok_subj=tok_subj, tok_sex=tok_sex, tok_gidx=tok_gidx,
        windows=windows, age_masks=age_masks, N=N, block_size=block_size,
    )


def _prepare_disease_windows(model, domain_name, token_id, disease_arrays, setup):
    """Per-disease step: raw case/control global indices -> subject rows + scores per
    window, kept un-pooled (unlike evaluate_aucs_dynamic) so bootstrap weights can be
    applied. `disease_arrays` must already be restricted to (domain_name, token_id)
    (per sex) -- see `_build_dynamic_disease_arrays`.
    """
    block_size = setup["block_size"]
    logit = _token_logits(model, setup["all_output_embeddings"], setup["logit_offsets"],
                          domain_name, token_id).detach().cpu().numpy()  # [N, T]

    prepared = []
    for sex, sex_id in SEX_TOKENS.items():
        for (w0, w1) in setup["windows"]:
            local_ctrl, local_case = extract_dynamic_case_ctrl_for_sex_window(
                sex, sex_id, w0, w1,
                setup["all_sids"], setup["tok_subj"], setup["tok_sex"], setup["tok_gidx"],
                setup["age_masks"][(w0, w1)], setup["censoring_age_arr"][sex_id],
                disease_arrays[sex_id],
                case_mode="incident",
            )
            key = (sex, (w0, w1), domain_name, token_id)
            cases = local_case.get(key, EMPTY[0])
            ctrls = local_ctrl.get(key, EMPTY[1])
            if len(cases) == 0 or len(ctrls) == 0:
                continue
            prepared.append((
                logit[cases // block_size, cases % block_size - 1], cases // block_size,
                logit[ctrls // block_size, ctrls % block_size], ctrls // block_size,
            ))
    return prepared


def _pooled_cindex_from_prepared(prepared, weights: Optional[np.ndarray]) -> float:
    num, den = 0.0, 0.0
    for case_scores, case_rows, ctrl_scores, ctrl_rows in prepared:
        wc = np.ones(len(case_rows), dtype=int) if weights is None else weights[case_rows]
        wk = np.ones(len(ctrl_rows), dtype=int) if weights is None else weights[ctrl_rows]
        cs, ks = np.repeat(case_scores, wc), np.repeat(ctrl_scores, wk)
        if len(cs) == 0 or len(ks) == 0:
            continue
        num += _fast_mann_whitney_u(cs, ks)
        den += len(cs) * len(ks)
    return num / den if den > 0 else np.nan


def compute_dynamic_cindex_bootstrap_ci(
    model,
    test_loader,
    domain_name: str,
    token_id: int,
    block_size: Optional[int] = None,
    window_width_years: float = 1.0,
    step_years: float = 1.0,
    t_min_years: float = 20.0,
    t_max_years: float = 80.0,
    n_bootstrap: int = 500,
    ci: float = 0.95,
    seed: int = 0,
) -> dict:
    """Subject-level (cluster) bootstrap confidence interval for ONE disease's pooled
    time-dependent C-index (`compute_time_dependent_cindex`'s pooled U-statistic).

    Scoped to a single disease token, not the whole vocabulary: the pooled C-index
    already has within-subject correlation across windows (a never-diagnosed subject
    is a control in many windows before their own diagnosis/censoring), so a valid CI
    needs a bootstrap that resamples *subjects*, not pairs or windows independently.
    Recomputing this for ~700 disease tokens x n_bootstrap replicates would be far more
    compute than is warranted before we even know which diseases' effects are worth a
    CI for -- run this on demand for diseases of interest (e.g. after
    `compute_time_dependent_cindex` flags a large delta), or use
    `compute_dynamic_cindex_bootstrap_ci_batch` for a handful of diseases at once (one
    shared forward pass instead of one per disease).

    Mechanics: draw subject-row multiplicities via a standard nonparametric bootstrap
    (N draws with replacement from N subjects), then recompute the SAME pooled
    U-statistic (sum of Mann-Whitney U across non-overlapping windows / sum of
    n_case*n_ctrl) but weighting each case/control's contribution by its subject's
    bootstrap multiplicity -- implemented via literal repetition (`np.repeat`) into
    `_fast_mann_whitney_u`, which was validated to reproduce scipy's Mann-Whitney U
    exactly, including under repeated/duplicated points (so weighting-via-repetition is
    just as exact, not an approximation). A subject drawn twice contributes to EVERY
    window they'd normally appear in, doubled, together -- this is what correctly
    propagates their within-subject correlation into the resampled statistic, unlike a
    naive per-pair or per-window bootstrap.

    Returns {"c_index_td": point estimate, "ci_low", "ci_high", "boots": array of
    n_bootstrap replicates} using case_mode="incident" only (mirrors
    compute_time_dependent_cindex's requirement of non-overlapping windows).
    """
    setup = _prepare_dynamic_risk_set(
        model, test_loader, block_size, window_width_years, step_years, t_min_years, t_max_years
    )
    disease_arrays = {
        sex_id: _build_dynamic_disease_arrays(setup["tokens_df"], sex_id, setup["all_sids"][sex_id], {(domain_name, token_id)})
        for sex_id in SEX_TOKENS.values()
    }
    del setup["tokens_df"]
    gc.collect()

    prepared = _prepare_disease_windows(model, domain_name, token_id, disease_arrays, setup)
    N = setup["N"]

    point = _pooled_cindex_from_prepared(prepared, None)

    rng = np.random.default_rng(seed)
    boots = np.empty(n_bootstrap)
    for b in tqdm(range(n_bootstrap), desc=f"Bootstrap CI ({domain_name}, {token_id})"):
        weights = np.bincount(rng.integers(0, N, size=N), minlength=N)
        boots[b] = _pooled_cindex_from_prepared(prepared, weights)

    alpha = 1 - ci
    lo, hi = np.nanpercentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"c_index_td": point, "ci_low": lo, "ci_high": hi, "ci": ci, "boots": boots}


def compute_dynamic_cindex_bootstrap_ci_batch(
    model,
    test_loader,
    disease_tokens: List[Tuple[str, int]],
    block_size: Optional[int] = None,
    window_width_years: float = 1.0,
    step_years: float = 1.0,
    t_min_years: float = 20.0,
    t_max_years: float = 80.0,
    n_bootstrap: int = 500,
    ci: float = 0.95,
    seed: int = 0,
) -> pd.DataFrame:
    """Same as `compute_dynamic_cindex_bootstrap_ci`, but for several diseases at once,
    sharing ONE forward pass (the expensive part) across all of them instead of
    repeating it per disease. Use this instead of calling the single-disease version
    in a loop whenever checking more than one or two diseases.

    Returns one row per (domain, token_id) with columns: c_index_td, ci_low, ci_high,
    ci, n_bootstrap.
    """
    setup = _prepare_dynamic_risk_set(
        model, test_loader, block_size, window_width_years, step_years, t_min_years, t_max_years
    )
    tokens_set = set(disease_tokens)
    disease_arrays_all = {
        sex_id: _build_dynamic_disease_arrays(setup["tokens_df"], sex_id, setup["all_sids"][sex_id], tokens_set)
        for sex_id in SEX_TOKENS.values()
    }
    del setup["tokens_df"]
    gc.collect()

    N = setup["N"]
    rows = []
    for domain_name, token_id in tqdm(disease_tokens, desc="Bootstrap CI (batch)"):
        # A disease absent from one sex entirely (e.g. a sex-specific condition) simply
        # never appears as a key in _build_dynamic_disease_arrays's output for that sex
        # (its groupby only yields observed combos) -- default to "nobody in this sex
        # ever gets it" (all-NaN/-1) rather than KeyError.
        disease_arrays = {
            sex_id: {
                (domain_name, token_id): disease_arrays_all[sex_id].get(
                    (domain_name, token_id),
                    (np.full(len(setup["all_sids"][sex_id]), np.nan),
                     np.full(len(setup["all_sids"][sex_id]), -1, dtype=np.int64)),
                )
            }
            for sex_id in SEX_TOKENS.values()
        }
        prepared = _prepare_disease_windows(model, domain_name, token_id, disease_arrays, setup)
        point = _pooled_cindex_from_prepared(prepared, None)

        rng = np.random.default_rng(seed)
        boots = np.empty(n_bootstrap)
        for b in range(n_bootstrap):
            weights = np.bincount(rng.integers(0, N, size=N), minlength=N)
            boots[b] = _pooled_cindex_from_prepared(prepared, weights)

        alpha = 1 - ci
        lo, hi = np.nanpercentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        rows.append({
            "domain": domain_name, "token_id": token_id,
            "c_index_td": point, "ci_low": lo, "ci_high": hi,
            "ci": ci, "n_bootstrap": n_bootstrap,
        })

    return pd.DataFrame(rows)


def compute_disease_cox_snell_residuals(
    model, test_loader, domain_name: str, token_id: int, block_size: Optional[int] = None,
) -> pd.DataFrame:
    """Cause-specific Cox-Snell residuals for one disease token, testing whether
    exp(logit_k) is itself a calibrated instantaneous hazard for that specific
    disease -- NOT the same question as "is the competing-risks race well
    calibrated overall" (a plain single-step residual using the total rate
    logsumexp(logits) would test that instead; see this module's
    `time_to_event_loss`-matching residual, and the 2026-09-23 discussion of
    why a single-step per-disease residual is mis-specified: the winning time
    in a race of independent exponentials is Exponential(total rate), not
    Exponential(the winning type's own rate), regardless of which type wins).

    For each subject: walk their sequence in age order, accumulating
    exp(logit_k at position j) * (age[j+1] - age[j]) at every position up to
    (not including) the position where token_id is first observed. That
    accumulated value H is the cause-specific cumulative hazard "used up"
    before the event -- the standard competing-risks generalized (Cox-Snell)
    residual. If exp(logit_k) is a correctly calibrated hazard, H ~
    Exponential(1) for subjects who get the disease, and censored draws from
    that same Exponential(1) for subjects who don't (right-censored at the
    end of their observed record).

    Returns one row per subject: [subject_id, sex, H, event] (event=1 if the
    disease occurred in this record, 0 if censored).

    Caveat: "end of the observed record" is capped by whatever no_event
    tokens the dataset generated, which are only inserted up to a subject's
    own max(disease, death) age (DelphiDataset's age_domains) -- a subject who
    never has ANY disease can have an artificially short observed record,
    understating their true follow-up (the same informative-censoring gap
    flagged for evaluate_aucs_dynamic). This biases censored H values
    downward (too small -- makes calibration look better than it is for the
    censored group), not the event=1 residuals, which are exact regardless.
    """
    device = model.device
    block_size = block_size or model.block_size
    int_to_domain = model.int_to_domain
    domain_offsets = model.domain_offsets

    all_output_embeddings, tokens_df, logit_offsets = _forward_pass_embeddings_and_tokens(
        model, test_loader, device, block_size, int_to_domain, domain_offsets
    )

    N, T = all_output_embeddings.shape[0], all_output_embeddings.shape[1]
    logit_k = _token_logits(model, all_output_embeddings, logit_offsets,
                            domain_name, token_id).float().detach().cpu().numpy()  # [N, T]

    ages = tokens_df["age"].to_numpy().reshape(N, T)
    domain_ids = tokens_df["domain_id"].to_numpy().reshape(N, T)
    token_ids = tokens_df["token_id"].to_numpy().reshape(N, T)
    subject_ids = tokens_df["subject_id"].to_numpy().reshape(N, T)[:, 0]
    sex_arr = tokens_df["sex"].to_numpy().reshape(N, T)[:, 0] if "sex" in tokens_df.columns else None

    PADDING_AGE_THRESHOLD = -1000.0  # DelphiDataset.PADDING_AGE = -10000.0
    domain_to_int = {v: k for k, v in int_to_domain.items()}
    domain_int = domain_to_int[domain_name]

    valid = ages > PADDING_AGE_THRESHOLD  # [N, T]
    dt = np.diff(ages, axis=1)  # [N, T-1] -- gap held constant at position j's logit
    pair_valid = valid[:, :-1] & valid[:, 1:]
    contribution = np.where(pair_valid, np.exp(logit_k[:, :-1]) * np.clip(dt, 0, None), 0.0)
    cum = np.cumsum(contribution, axis=1)  # cum[:, j] = hazard accumulated up to age[:, j+1]

    is_event_token = valid & (domain_ids == domain_int) & (token_ids == token_id)
    has_event = is_event_token.any(axis=1)
    event_idx = np.where(has_event, is_event_token.argmax(axis=1), T - 1)

    stop_idx = np.clip(event_idx - 1, 0, T - 2)
    H = np.where(event_idx - 1 >= 0, cum[np.arange(N), stop_idx], 0.0)

    out = pd.DataFrame({"subject_id": subject_ids, "H": H, "event": has_event.astype(int)})
    if sex_arr is not None:
        out["sex"] = sex_arr
    return out


def kaplan_meier_survival(H: np.ndarray, event: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Product-limit (Kaplan-Meier) survival estimate of H, treating event==0
    rows as right-censored. Returns (times, survival), starting at (0, 1.0).
    Used to check Cox-Snell residuals against the theoretical Exponential(1)
    survival curve S(h) = exp(-h) without needing a survival-analysis library.
    """
    order = np.argsort(H)
    H_sorted = np.asarray(H)[order]
    event_sorted = np.asarray(event)[order]
    n = len(H_sorted)
    at_risk = n
    surv = 1.0
    times, survs = [0.0], [1.0]
    i = 0
    while i < n:
        t = H_sorted[i]
        j = i
        d = 0
        while j < n and H_sorted[j] == t:
            d += int(event_sorted[j] == 1)
            j += 1
        if d > 0:
            surv *= (1 - d / at_risk)
        at_risk -= (j - i)
        times.append(t)
        survs.append(surv)
        i = j
    return np.array(times), np.array(survs)


def compute_freqbin_consensus(
    auc_df: pd.DataFrame,
    domain: str = "diseases",
    n_bins: int = 20,
    min_n_case: int = 20,
) -> pd.DataFrame:
    """Consensus AUC by prevalence bin, for a single run's auc_df (one fold, one split).

    Same convention as auc/analysis/simple_mean_auc_panels.py's build_freqbin_panel,
    but for a single run: diseases are qcut into `n_bins` bins by their total n_case
    (rarest -> bin 1), and each bin's consensus AUC is a plain (unweighted) mean over
    the diseases in it — no fold-averaging step here since there's only one fold.

    Returns a DataFrame with columns: freq_bin, n_diseases, n_case_min, n_case_max,
    auc_simple_mean, auc_std_across_diseases.
    """
    d = (
        auc_df[auc_df["domain"] == domain]
        .dropna(subset=["auc_delong"])
        .query("n_case >= @min_n_case")
        .copy()
    )
    if d.empty:
        return pd.DataFrame(columns=[
            "freq_bin", "n_diseases", "n_case_min", "n_case_max",
            "auc_simple_mean", "auc_std_across_diseases",
        ])

    # Step 1: mean over age bins within (token_id, sex) — same as the "mean over
    # bins within a fold" step used elsewhere, just without a fold axis here.
    per_disease_sex = d.groupby(["token_id", "sex"])["auc_delong"].mean().reset_index()

    total_n_case = d.groupby("token_id")["n_case"].sum().reset_index().rename(
        columns={"n_case": "total_n_case"}
    )
    merged = per_disease_sex.merge(total_n_case, on="token_id", how="inner")
    merged["freq_bin"] = pd.qcut(
        merged["total_n_case"], q=n_bins, labels=False, duplicates="drop"
    ) + 1  # 1 = rarest, n_bins = most common

    return (
        merged.groupby("freq_bin")
        .agg(
            n_diseases=("token_id", "nunique"),
            n_case_min=("total_n_case", "min"),
            n_case_max=("total_n_case", "max"),
            auc_simple_mean=("auc_delong", "mean"),
            auc_std_across_diseases=("auc_delong", "std"),
        )
        .reset_index()
        .sort_values("freq_bin")
    )
