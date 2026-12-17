"""
AUROC with controls matched on sex, age and calendar year, for one, several or all disease tokens.
Runs on a checkpoint split (--runid) or on any subject list and data root (--ckpt --data_root
--subjects, e.g. an external cohort), on GPU or CPU.

The current pipeline (auc/aucs.py:evaluate_aucs) computes one AUROC per disease x sex x 5-year
age bin. This script adds a control for calendar period: the codes recorded before a diagnosis
can change with the calendar year in which they were recorded.

Cases (same definition as evaluate_aucs with washout_days=180): every occurrence of the token,
scored at the last token of the same subject at least `--washout_days` before the diagnosis
(`add_washout_previous`). Occurrences without such a token are excluded. The reference age and
calendar year of a case are those of its scoring token.

Controls: subjects of the same sex without the token anywhere in the evaluated sequences (as
in evaluate_aucs). A control token (any non-padding token, no-event tokens included, as in
evaluate_aucs) is eligible for a case if BOTH hold for that token:
    |age_ctrl - age_case| <= --age_tol_days (365.25)
    |year_ctrl - year_case| <= --year_tol (1), integer calendar years
Calendar date of a token = date of birth + token age. --birth_file, either format:
  - UKB year_and_month_of_birth.txt (eid, year, month): day 1 of the birth month, the convention
    data/ukb_to_bin.py used to turn event dates into ages, so this gives back the event date.
  - a CSV with subject_id (or eid) and dob: the date of birth that was subtracted from the event
    dates to build the token ages. If the ages were built from this same dob, dob + age gives back
    the event date even when the dob is an estimate. Tokens whose ages were built from another
    date of birth get a calendar year that is off by the difference.

Per case: up to --n_controls distinct control subjects, fixed seed. With more candidates,
subjects are sampled uniformly without replacement, then one eligible token is chosen at random
for each sampled subject. A subject can be a control of several cases. One index of all tokens
per sex, grouped by calendar year and sorted by age, serves every disease: a case is a few binary
searches, and the subjects with the disease are masked out.

Matched AUROC = mean over cases with >= 1 control of
    (n controls with lower logit + 0.5 * n controls with equal logit) / n controls
Also reported without the cases scored at age 0 (at-birth tokens: evaluate_aucs drops them too).

Reference figures (current method, n_case-weighted mean of the per-stratum AUROCs):
  - all its usual cases;
  - its cases restricted to the occurrences retained by the matching (controls unchanged).

Cache: the first run writes emb_cache.pt (--cache_file; default <output_dir>/emb_cache.pt): the
output embeddings at the non-padding positions (fp16), the output weights of the domain and the
token table, about 2 GB for 100k subjects. Later runs read it and skip the model and the forward
pass: any token of the domain is then one matrix-vector product, so new diseases need no new
forward pass. Logits are computed as on CPU in evaluate_aucs (fp32 product, rounded to fp16), on
any device. Delete the file to recompute.

Outputs, in <output_dir>/: summary_tokens.tsv (one row per disease; se, se_age_gt0 = SD of the
per-case contributions / sqrt(n cases), control sampling not included), summary_age_bands.tsv (matched
AUROC per disease and 10-year band of the age of the case, cases scored at age > 0), timing.json, and
per disease <domain><id>/: summary.json, cases.csv, pairs.parquet, current_strata_*.csv,
n_controls_distribution.csv. summary_tokens.tsv and summary_age_bands.tsv are aggregates (no subject
ids); cases.csv and pairs.parquet are individual-level.

Usage:
    python auc/matched_auc_pilot.py --runid c86329f410594d28827e637b0b401ef9 --disease_id 590
    python auc/matched_auc_pilot.py --runid <id> --disease_file shap/params/pcmatch_autoimmune_diseases.tsv
    python auc/matched_auc_pilot.py --runid <id> --diseases all
    # any subject list and data root, without MLflow:
    python auc/matched_auc_pilot.py --ckpt <run_dir>/artifacts/checkpoints/best_model.pt \\
        --data_root <dir with tokens/> --subjects <ids.txt> --birth_file <subject_id,dob csv> \\
        --diseases all --output_dir <dir>
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
DELPHI_DIR = HERE.parent
if str(DELPHI_DIR) not in sys.path:
    sys.path.insert(0, str(DELPHI_DIR))

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from auc.aucs import DAYS_PER_YEAR, SEX_TOKENS, _forward_pass_embeddings_and_tokens, add_washout_previous, \
    case_control_lookup, process_disease_scores
from auc.compute_aucs_unified import (DEVICE, SPLIT_KEYS, _block_size, _norm_token_name, build_model,
                                      drop_forward_cache, file_id, find_checkpoint, forward_cache_dir, get_run,
                                      localize_domain_paths, make_collate, make_dataset, mlflow_client,
                                      read_subject_ids, resolve_data_root, run_id_from_path)

TOKENS_DF_COLS = {"global_idx": np.int64, "subject_idx": np.int32, "subject_id": np.int64, "age": np.float32,
                  "token_id": np.int32, "sex": np.float32, "domain": "category"}
EPOCH = pd.Timestamp("1970-01-01")


# ── calendar dates ───────────────────────────────────────────────────────────

def load_dob_days(birth_file, subject_ids):
    """(days since 1970-01-01 of the date of birth per subject, NaN if unknown; description of the source)."""
    head = pd.read_csv(birth_file, sep=None, engine="python", nrows=2)
    cols = set(head.columns)
    if {"eid", "year", "month"} <= cols:
        b = pd.read_csv(birth_file, sep="\t", usecols=["eid", "year", "month"]).drop_duplicates("eid").set_index("eid")
        b = b.reindex(np.asarray(subject_ids))
        ok = (b["year"].notna() & b["month"].notna()).to_numpy()
        dob = pd.to_datetime(dict(year=b.loc[ok, "year"].astype(int), month=b.loc[ok, "month"].astype(int), day=1))
        source = f"{birth_file}: day 1 of the birth month (eid, year, month)"
    elif "dob" in cols:
        sid = next((c for c in ("subject_id", "eid", "participant_id") if c in cols), None)
        if sid is None:
            raise SystemExit(f"{birth_file}: a dob column, but no subject_id / eid / participant_id column")
        b = pd.read_csv(birth_file, sep=None, engine="python", usecols=[sid, "dob"]).drop_duplicates(sid)
        b = b.set_index(sid).reindex(np.asarray(subject_ids))
        d = pd.to_datetime(b["dob"], errors="coerce")
        ok = d.notna().to_numpy()
        dob = d[ok]
        source = f"{birth_file}: dob column"
    else:
        raise SystemExit(f"{birth_file}: expected columns (eid, year, month) or (subject_id, dob); got {sorted(cols)}")
    out = np.full(len(b), np.nan)
    out[ok] = (pd.DatetimeIndex(dob) - EPOCH).days.to_numpy()
    return out, source


def calendar_year(dob_days, age_days):
    """Integer calendar year of dob + age (both in days); -1 where dob is unknown."""
    ok = np.isfinite(dob_days) & np.isfinite(age_days)
    year = np.full(len(dob_days), -1, dtype=np.int64)
    dates = EPOCH + pd.to_timedelta(np.floor(dob_days[ok] + age_days[ok]), unit="D")
    year[ok] = dates.year.to_numpy()
    return year


# ── current method (evaluate_aucs) ───────────────────────────────────────────

def current_method(scores_at, lookup, token, keep_case_positions=None):
    """Per-stratum rows of the current method, from `lookup` ({(sex, age_range): (case flat positions,
    control flat positions)}). keep_case_positions: keep only these case positions."""
    restricted = {}
    for cell, (case, ctrl) in lookup.items():
        case, ctrl = np.asarray(case, dtype=np.int64), np.asarray(ctrl, dtype=np.int64)
        if keep_case_positions is not None:
            case = case[np.isin(case, keep_case_positions)]
        restricted[cell] = (case, ctrl)
    all_pos = np.unique(np.concatenate([np.concatenate(p) for p in restricted.values()] + [np.empty(0, np.int64)]))
    s = scores_at(all_pos)
    compact = {cell: (np.searchsorted(all_pos, c), np.searchsorted(all_pos, k)) for cell, (c, k) in restricted.items()}
    return pd.DataFrame(process_disease_scores(s, token, compact))


def weighted_summary(df):
    d = df.dropna(subset=["auc_delong"]) if len(df) else df
    d = d[d.n_case > 0] if len(d) else d
    return {"auc_ncase_weighted": float(np.average(d.auc_delong, weights=d.n_case)) if len(d) else None,
            "n_cases": int(d.n_case.sum()) if len(d) else 0, "n_strata": int(len(d))}


# ── matching ─────────────────────────────────────────────────────────────────

class ControlIndex:
    """Candidate control tokens of one sex (all non-padding tokens with a calendar year), grouped by
    calendar year and sorted by age. Built once; the subjects of each disease are masked per case."""

    def __init__(self, subj, subj_idx, age, year, pos):
        order = np.lexsort((age, year))  # stable: ties keep the token order
        self.subj, self.subj_idx = subj[order], subj_idx[order]
        self.age, self.year, self.pos = age[order], year[order], pos[order]
        years, start = np.unique(self.year, return_index=True)
        end = np.r_[start[1:], len(self.year)]
        self.blocks = {int(y): (int(s), int(e)) for y, s, e in zip(years, start, end)}

    def candidates(self, age, year, age_tol, year_tol, excluded):
        """Indices of tokens with |age diff| <= age_tol and |year diff| <= year_tol, of subjects not
        `excluded` (bool per subject_idx)."""
        out = []
        for y in range(year - year_tol, year + year_tol + 1):
            if y not in self.blocks:
                continue
            s, e = self.blocks[y]
            lo = s + np.searchsorted(self.age[s:e], age - age_tol, side="left")
            hi = s + np.searchsorted(self.age[s:e], age + age_tol, side="right")
            if hi > lo:
                out.append(np.arange(lo, hi))
        if not out:
            return np.empty(0, dtype=np.int64)
        cand = np.concatenate(out)
        return cand[~excluded[self.subj_idx[cand]]]


def select_controls(idx, cand, n_controls, rng):
    """Up to n_controls distinct subjects, uniformly; then one random eligible token per subject.
    Returns indices into idx arrays."""
    subj = idx.subj[cand]
    uniq = np.unique(subj)
    chosen = uniq if len(uniq) <= n_controls else np.sort(rng.choice(uniq, size=n_controls, replace=False))
    keep = cand[np.isin(subj, chosen)]
    # random token per chosen subject: shuffle, then first occurrence of each subject
    keep = keep[rng.permutation(len(keep))]
    _, first = np.unique(idx.subj[keep], return_index=True)
    return keep[first]


# ── embedding cache ──────────────────────────────────────────────────────────

def compute_emb_cache(args, out, domain):
    """Forward pass (model and data as compute_aucs_unified.py). Returns the cache dict: h at the
    non-padding positions (fp16 [P, n_embd]), their flat positions, the domain's output weights
    (fp32 [V, n_embd]), the slim tokens_df and meta."""
    client = mlflow_client()
    ckpt_arg = Path(args.ckpt).resolve() if args.ckpt else None
    run_id = args.runid or run_id_from_path(ckpt_arg)
    run, params = get_run(client, run_id, ckpt_arg)
    ckpt_path = ckpt_arg or find_checkpoint(run)
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    metadata = ckpt.get("metadata", {})
    data_config = {**params, **(metadata.get("data_config") or {})}
    subjects = Path(args.subjects).resolve() if args.subjects else None
    data_root = resolve_data_root(Path(args.data_root).resolve() if args.data_root else None, subjects, data_config)
    margs = SimpleNamespace(block_size=None, domain_config_yaml=None, domains=None, dcfg=[], runid=run_id,
                            no_cache=False, cache_dir=args.cache_dir or str((out / "forward_cache").resolve()),
                            eval_batch_size=args.eval_batch_size, num_workers=args.num_workers,
                            keep_cache=args.keep_forward_cache)
    block_size = _block_size(margs, params, ckpt.get("model_spec"))
    model, domain_cfg = build_model(margs, client, params, ckpt, data_root, block_size, ckpt_path)
    model = model.to(DEVICE).eval()
    if getattr(model, "subject_logit_offsets", None) is not None:
        raise SystemExit("Late fusion models (subject_logit_offsets) are not supported")
    localize_domain_paths(domain_cfg, data_root)
    vocab = yaml.safe_load((Path(domain_cfg[domain].path) / "tokenizer.yaml").read_text())

    ids = read_subject_ids(subjects) if subjects else list(metadata[SPLIT_KEYS[args.split]])
    ids = ids[:args.max_subjects]
    cache = forward_cache_dir(margs, out, ids, ckpt=file_id(ckpt_path), block_size=block_size,
                              data_root=data_root, dcfg=[], domains=None, domain_config_yaml=None)
    dataset = make_dataset(ids, model, domain_cfg, data_config, data_root, block_size)
    loader = DataLoader(dataset, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers,
                        pin_memory=(DEVICE == "cuda"),
                        collate_fn=make_collate(model, domain_cfg, data_config, block_size))
    t0 = time.time()
    emb, tokens_df, offsets = _forward_pass_embeddings_and_tokens(
        model, loader, DEVICE, block_size, model.int_to_domain, model.domain_offsets, cache_dir=cache)
    t_forward = time.time() - t0
    assert offsets is None
    valid_pos = np.flatnonzero(tokens_df["age"].to_numpy() >= 0).astype(np.int64)
    h = emb.reshape(-1, emb.shape[-1])[torch.from_numpy(valid_pos).to(emb.device)].cpu()  # fp16
    with torch.no_grad():
        w = model.embed._get_domain_weight(domain).detach().float().cpu()
    drop_forward_cache(margs, cache)
    tokens_df = tokens_df[list(TOKENS_DF_COLS)].astype(TOKENS_DF_COLS)
    meta = {"run_id": run_id, "checkpoint": str(ckpt_path), "subjects": str(subjects) if subjects else None,
            "split": None if subjects else args.split, "block_size": block_size, "data_root": str(data_root),
            "domain": domain, "vocab": vocab, "n_subjects": int(emb.shape[0]), "device": DEVICE,
            "eval_batch_size": args.eval_batch_size, "num_workers": args.num_workers,
            "max_subjects": args.max_subjects, "forward_seconds": t_forward}
    return {"h": h, "valid_pos": valid_pos, "w": w, "tokens_df": tokens_df, "meta": meta}


class Scorer:
    """Logits of any token of the domain at any non-padding position, from the cache."""

    def __init__(self, cache):
        self.h = cache["h"].float()  # [P, n_embd]
        self.w = cache["w"]
        self.valid_pos = cache["valid_pos"]

    def for_token(self, token_id):
        # as _matmul_half on CPU: fp32 matrix-vector product, rounded to fp16
        z = (self.h @ self.w[token_id]).half().numpy()

        def scores_at(pos):
            pos = np.asarray(pos, dtype=np.int64)
            k = np.searchsorted(self.valid_pos, pos)
            assert (k < len(self.valid_pos)).all() and (self.valid_pos[np.minimum(k, len(self.valid_pos) - 1)]
                                                        == pos).all(), "score requested at a padding position"
            return z[k]
        return scores_at


class PriorCountScorer:
    """Score without the model: the number of tokens of `domain` (e.g. diagnoses) of the same subject up to and
    including the position (one row per global_idx, as tokens_df). The same score for every disease."""

    def __init__(self, df, domain):
        valid = df["age"].to_numpy() >= 0
        is_dom = (df["domain"].astype(str).to_numpy() == domain) & valid
        self.count = pd.Series(is_dom.astype(np.int32)).groupby(df["subject_idx"].to_numpy()).cumsum().to_numpy()
        self.valid = valid

    def for_token(self, token_id):
        def scores_at(pos):
            pos = np.asarray(pos, dtype=np.int64)
            assert self.valid[pos].all(), "score requested at a padding position"
            return self.count[pos].astype(np.float32)
        return scores_at


# ── tokens to evaluate ───────────────────────────────────────────────────────

def resolve_tokens(args, vocab):
    """Token ids of the domain: --disease_ids, --disease_file (disease_id column) and --diseases (a file of
    names or ICD-10 codes, one per line or a yaml list; or 'all': every token of the domain)."""
    ids = list(args.disease_ids or [])
    if args.disease_file:
        sep = "\t" if args.disease_file.endswith((".tsv", ".txt")) else ","
        ids += pd.read_csv(args.disease_file, sep=sep)["disease_id"].astype(int).tolist()
    if args.diseases == "all":
        ids += list(range(len(vocab)))
    elif args.diseases:
        text = Path(args.diseases).read_text()
        try:
            names = yaml.safe_load(text)
        except yaml.YAMLError:
            names = None
        if not isinstance(names, list):
            names = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        by_name = {_norm_token_name(n): i for i, n in enumerate(vocab)}
        by_code = {str(n).split()[0].upper(): i for i, n in enumerate(vocab)}
        missing = []
        for n in names:
            n = str(n)
            i = by_name.get(_norm_token_name(n), by_code.get(n.split()[0].upper()))
            (missing.append(n) if i is None else ids.append(i))
        if missing:
            raise SystemExit(f"{len(missing)} names in {args.diseases} are not in the tokenizer: {missing[:10]}")
    ids = list(dict.fromkeys(int(i) for i in ids))
    if not ids:
        raise SystemExit("Pass --disease_id(s), --disease_file and/or --diseases")
    return ids


# ── one token ────────────────────────────────────────────────────────────────

def match_token(df, token, name, scores_at, lookup, indexes, args, out, meta, extra):
    """Cases, matched controls, matched AUROC and the current-method references for one token."""
    domain, disease_id = token
    is_occ = (df["domain"].to_numpy() == domain) & (df["token_id"].to_numpy() == disease_id) & extra["valid"]
    if not is_occ.any():
        return None
    out.mkdir(parents=True, exist_ok=True)
    case_subj_idx = np.unique(df["subject_idx"].to_numpy()[is_occ])
    excluded = np.zeros(extra["n_subjects"], dtype=bool)
    excluded[case_subj_idx] = True
    case_subjects = set(df["subject_id"].to_numpy()[is_occ].tolist())

    cur_all = current_method(scores_at, lookup, token)
    cur_all.to_csv(out / "current_strata_all_cases.csv", index=False)

    # ── cases ──
    occ = df.loc[is_occ, ["subject_id", "subject_idx", "global_idx", "age", "sex", "washout_prev_idx"]].copy()
    n_occ = len(occ)
    occ = occ[occ.sex.isin(list(SEX_TOKENS.values()))]
    n_no_sex = n_occ - len(occ)
    has_wash = occ.washout_prev_idx >= 0
    n_no_washout = int((~has_wash).sum())
    occ = occ[has_wash].copy()
    occ["score_pos"] = occ.washout_prev_idx.astype(np.int64)
    occ["score_age"] = extra["age"][occ.score_pos]
    occ["score_year"] = extra["year"][occ.score_pos]
    no_date = occ.score_year < 0
    n_no_date = int(no_date.sum())
    occ = occ[~no_date].sort_values("global_idx").reset_index(drop=True)

    rng = np.random.default_rng(args.seed)
    pairs = []
    n_ctrl = np.zeros(len(occ), dtype=np.int64)
    n_cand_subj = np.zeros(len(occ), dtype=np.int64)
    for i, r in enumerate(occ.itertuples(index=False)):
        idx = indexes.get(r.sex)
        if idx is None:
            continue
        cand = idx.candidates(float(r.score_age), int(r.score_year), args.age_tol_days, args.year_tol, excluded)
        if len(cand) == 0:
            continue
        n_cand_subj[i] = len(np.unique(idx.subj[cand]))
        sel = select_controls(idx, cand, args.n_controls, rng)
        n_ctrl[i] = len(sel)
        pairs.append(pd.DataFrame({"case_i": i, "case_subject_id": r.subject_id, "case_pos": r.score_pos,
                                   "case_age": r.score_age, "case_year": r.score_year, "sex": r.sex,
                                   "ctrl_subject_id": idx.subj[sel], "ctrl_pos": idx.pos[sel],
                                   "ctrl_age": idx.age[sel], "ctrl_year": idx.year[sel]}))
    occ["n_controls"] = n_ctrl
    occ["n_candidate_subjects"] = n_cand_subj
    n_no_ctrl = int((n_ctrl == 0).sum())
    cases_summary = {"occurrences": n_occ, "excluded_no_sex": n_no_sex, "excluded_no_washout_token": n_no_washout,
                     "excluded_no_calendar_date": n_no_date, "eligible_for_matching": int(len(occ)),
                     "excluded_no_controls": n_no_ctrl, "matched": int((n_ctrl > 0).sum()),
                     "scored_at_age_0": int((occ.score_age == 0).sum())}
    if not pairs:
        print(f"{token} {name}: no matched case")
        (out / "summary.json").write_text(json.dumps({"token": {"domain": domain, "token_id": disease_id,
                                                                "name": name}, "cases": cases_summary}, indent=1))
        return None
    pairs = pd.concat(pairs, ignore_index=True)

    # ── checks ──
    assert (np.abs(pairs.ctrl_age - pairs.case_age) <= args.age_tol_days).all()
    assert (np.abs(pairs.ctrl_year - pairs.case_year) <= args.year_tol).all()
    assert not pairs.duplicated(["case_i", "ctrl_subject_id"]).any(), "a control subject twice for one case"
    assert not pairs.ctrl_subject_id.isin(case_subjects).any()
    assert (extra["sex_of"].reindex(pairs.ctrl_subject_id).to_numpy() == pairs.sex.to_numpy()).all()
    assert np.allclose(extra["age"][pairs.ctrl_pos], pairs.ctrl_age)
    assert (extra["year"][pairs.ctrl_pos] == pairs.ctrl_year).all()
    assert (df["subject_id"].to_numpy()[pairs.ctrl_pos] == pairs.ctrl_subject_id).all()
    assert (pairs.groupby("case_i").size() <= args.n_controls).all()

    # ── matched AUROC ──
    pairs["case_score"] = scores_at(pairs.case_pos.to_numpy())
    pairs["ctrl_score"] = scores_at(pairs.ctrl_pos.to_numpy())
    win = (pairs.ctrl_score < pairs.case_score) + 0.5 * (pairs.ctrl_score == pairs.case_score)
    g = win.groupby(pairs.case_i)
    contrib = pd.DataFrame({"n_controls": g.size(), "contribution": g.mean(),
                            "n_ties": (win == 0.5).groupby(pairs.case_i).sum().astype(int)})
    matched_auc = float(contrib.contribution.mean())
    # Cases scored at age 0 sit on an at-birth token: with mask_ties it sees only the other at-birth tokens,
    # so it carries no history and ties with control tokens at age 0. evaluate_aucs drops them ((0, 5] bin).
    age_pos = occ.loc[contrib.index, "score_age"].to_numpy() > 0
    matched_auc_age_pos = float(contrib.contribution[age_pos].mean()) if age_pos.any() else None
    boot = np.random.default_rng(args.seed + 1)
    cv = contrib.contribution.to_numpy()
    bs = np.array([cv[boot.integers(0, len(cv), len(cv))].mean() for _ in range(args.n_bootstrap)])
    # SE over cases (control sampling not included): aggregate, safe to move between cohorts
    se_all = float(cv.std(ddof=1) / np.sqrt(len(cv))) if len(cv) > 1 else None
    cv_pos = contrib.contribution[age_pos].to_numpy()
    se_age_pos = float(cv_pos.std(ddof=1) / np.sqrt(len(cv_pos))) if len(cv_pos) > 1 else None
    # matched AUROC by 10-year band of the age of the case (cases scored at age > 0), for age standardisation
    band = np.floor(occ.loc[contrib.index, "score_age"].to_numpy()[age_pos] / DAYS_PER_YEAR / 10).astype(int) * 10
    by_band = []
    for b in np.unique(band):
        x = cv_pos[band == b]
        by_band.append({"age_from": int(b), "n_cases": int(len(x)), "matched_auc": float(x.mean()),
                        "se": float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else None})

    # ── current method restricted to the retained occurrences ──
    retained_pos = np.sort(occ.loc[occ.n_controls > 0, "score_pos"].to_numpy())
    cur_restr = current_method(scores_at, lookup, token, keep_case_positions=retained_pos)
    cur_restr.to_csv(out / "current_strata_matched_cases.csv", index=False)

    # ── outputs ──
    occ.join(contrib[["contribution", "n_ties"]], how="left").to_csv(out / "cases.csv", index=False)
    pairs.to_parquet(out / "pairs.parquet", index=False)
    dist = pd.Series(n_ctrl[n_ctrl > 0])
    dist.value_counts().sort_index().rename_axis("n_controls").rename("n_cases").to_csv(
        out / "n_controls_distribution.csv")

    summary = {
        "score": meta.get("score", "model"),
        "run_id": meta["run_id"], "checkpoint": meta["checkpoint"], "split": meta["split"],
        "subjects": meta["subjects"], "n_subjects_split": int(meta["n_subjects"]), "data_root": meta["data_root"],
        "block_size": meta["block_size"], "token": {"domain": domain, "token_id": disease_id, "name": name},
        "settings": {k: getattr(args, k) for k in ("washout_days", "age_tol_days", "year_tol", "n_controls", "seed",
                                                   "eval_batch_size", "num_workers", "birth_file")},
        "calendar_date": extra["dob_source"] + " + token age in days",
        "n_split_subjects_without_birth_date": extra["n_subj_no_dob"],
        "cases": cases_summary,
        "matched_auc": matched_auc,
        "matched_auc_score_age_gt0": matched_auc_age_pos, "n_cases_score_age_gt0": int(age_pos.sum()),
        "matched_auc_bootstrap_95ci_cases_only": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
        "matched_auc_se_cases_only": se_all, "matched_auc_score_age_gt0_se_cases_only": se_age_pos,
        "matched_auc_by_age_band_score_age_gt0": by_band,
        "n_controls_per_case": {"min": int(dist.min()), "q25": float(dist.quantile(.25)),
                                "median": float(dist.median()), "q75": float(dist.quantile(.75)),
                                "max": int(dist.max()), "mean": float(dist.mean()),
                                "n_cases_with_full_n_controls": int((dist == args.n_controls).sum())},
        "n_distinct_control_subjects": int(pairs.ctrl_subject_id.nunique()),
        "n_pairs": int(len(pairs)), "n_tied_pairs": int((pairs.case_score == pairs.ctrl_score).sum()),
        "current_all_cases": {**weighted_summary(cur_all),
                              "n_cases_in_strata_lookup": int(sum(len(c) for c, _ in lookup.values()))},
        "current_matched_cases": {**weighted_summary(cur_restr),
                                  "n_cases_in_strata_lookup": int(cur_restr.n_case.sum()) if len(cur_restr) else 0},
        "checks_passed": ["|age diff| <= age_tol_days", "|year diff| <= year_tol", "same sex",
                          "control subject without the token", "<= 1 token per control subject per case",
                          f"<= {args.n_controls} controls per case"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runid", default=None, help="MLflow run id. Optional with --ckpt")
    ap.add_argument("--ckpt", default=None, help="Checkpoint .pt (e.g. <run_dir>/artifacts/checkpoints/best_model.pt)")
    ap.add_argument("--split", choices=["test", "val"], default="test",
                    help="Without --subjects: the checkpoint's test_ids / valid_ids")
    ap.add_argument("--subjects", default=None, help="File of subject ids to evaluate instead of the checkpoint split")
    ap.add_argument("--data_root", default=None,
                    help="Directory that CONTAINS tokens/. Default: as compute_aucs_unified.py")
    ap.add_argument("--domain", default="diseases")
    ap.add_argument("--disease_id", "--disease_ids", dest="disease_ids", type=int, nargs="+", default=None,
                    help="token_id(s) in the domain's tokenizer.yaml")
    ap.add_argument("--disease_file", default=None,
                    help="TSV/CSV with a disease_id column (e.g. shap/params/pcmatch_autoimmune_diseases.tsv)")
    ap.add_argument("--diseases", default=None,
                    help="'all' (every token of the domain), or a file of names or ICD-10 codes (one per line, "
                         "or a yaml list)")
    ap.add_argument("--tag", default=None, help="Name of the default output directory (see --output_dir)")
    ap.add_argument("--washout_days", type=float, default=180.0)
    ap.add_argument("--age_tol_days", type=float, default=DAYS_PER_YEAR)
    ap.add_argument("--year_tol", type=int, default=1)
    ap.add_argument("--n_controls", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--score", choices=["model", "n_prior_diagnoses"], default="model",
                    help="model: the logit of the disease (default). n_prior_diagnoses: no model, the number of tokens "
                         "of --domain of the subject up to the scoring position (same score for every disease); "
                         "still reads (or builds) the embedding cache, for the token table")
    ap.add_argument("--n_bootstrap", type=int, default=1000, help="Case-level bootstrap of the matched AUROC")
    ap.add_argument("--birth_file", default="data/datasets/year_and_month_of_birth.txt",
                    help="UKB year_and_month_of_birth.txt (eid, year, month) or a CSV with subject_id, dob")
    ap.add_argument("--eval_batch_size", type=int, default=512, help="512, num_workers 4: as train.py --compute_aucs")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--cache_file", default=None, help="Embedding cache. Default: <output_dir>/emb_cache.pt")
    ap.add_argument("--cache_dir", default=None,
                    help="Per-batch forward-pass cache, to resume a failed forward pass. Default: <output_dir>/forward_cache")
    ap.add_argument("--keep_forward_cache", action="store_true",
                    help="Keep the per-batch cache (default: deleted once the embedding cache is written)")
    ap.add_argument("--chunk_size", type=int, default=100,
                    help="Tokens per case/control lookup of the current method (memory: ~0.2 GB per token per 100k subjects)")
    ap.add_argument("--max_subjects", type=int, default=None, help="Only the first N subjects (smoke test)")
    ap.add_argument("--output_dir", default=None,
                    help="Default: auc/matched_auc_pilot/<run>_<split or subjects file>_<tag>; tag: --tag, else "
                         "<domain><id> for one token, the stem of --disease_file / --diseases, or 'all'")
    args = ap.parse_args()
    if args.runid is None and args.ckpt is None:
        raise SystemExit("Pass --runid and/or --ckpt")
    for a in ("ckpt", "subjects", "data_root", "disease_file", "cache_file", "cache_dir", "output_dir"):
        if getattr(args, a):
            setattr(args, a, str(Path(getattr(args, a)).expanduser().resolve()))
    if args.diseases and args.diseases != "all":
        args.diseases = str(Path(args.diseases).expanduser().resolve())
    if args.birth_file:
        p = Path(args.birth_file).expanduser()
        args.birth_file = str(p.resolve() if p.exists() else (DELPHI_DIR / p))
    os.chdir(DELPHI_DIR)
    t_start = time.time()

    if args.output_dir:
        out = Path(args.output_dir)
    else:
        run = args.runid or run_id_from_path(Path(args.ckpt)) or Path(args.ckpt).stem
        where = Path(args.subjects).stem if args.subjects else args.split
        if args.tag:
            tag = args.tag
        elif args.disease_ids and len(args.disease_ids) == 1 and not (args.disease_file or args.diseases):
            tag = f"{args.domain}{args.disease_ids[0]}"
        else:
            tag = Path(args.disease_file or args.diseases or "multi").stem
        out = Path(f"auc/matched_auc_pilot/{run}_{where}_{tag}")
    out.mkdir(parents=True, exist_ok=True)
    cache_file = Path(args.cache_file) if args.cache_file else out / "emb_cache.pt"

    timing = {}
    t0 = time.time()
    if cache_file.exists():
        print(f"Loading {cache_file}")
        cache = torch.load(cache_file, map_location="cpu", weights_only=False)
        assert cache["meta"]["domain"] == args.domain, f"{cache_file} is for domain {cache['meta']['domain']}"
        timing["load_cache"] = time.time() - t0
    else:
        cache = compute_emb_cache(args, out, args.domain)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, cache_file)
        print(f"Saved {cache_file}")
        timing["forward_pass"] = cache["meta"]["forward_seconds"]
        timing["model_load_forward_and_save"] = time.time() - t0
    meta = cache["meta"]
    vocab = meta["vocab"]
    token_ids = resolve_tokens(args, vocab)
    tokens = [(args.domain, t) for t in token_ids]
    tokens_df = cache["tokens_df"]
    tokens_df = tokens_df.assign(domain=tokens_df["domain"].astype(str))  # categorical breaks groupby in aucs.py
    scorer = Scorer(cache) if args.score == "model" else None
    meta = {**meta, "score": args.score}
    del cache
    print(f"{meta['n_subjects']} subjects, block_size {meta['block_size']}, {len(tokens)} token(s)")

    # ── tokens: washout index, calendar year; one control index per sex ──
    t0 = time.time()
    lookup_cols = ["global_idx", "subject_idx", "subject_id", "age", "domain", "token_id", "sex"]
    df = add_washout_previous(tokens_df, args.washout_days)
    del tokens_df
    sid_by_subj = df.groupby("subject_idx")["subject_id"].first()
    dob, dob_source = load_dob_days(args.birth_file, sid_by_subj.to_numpy())
    dob_by_idx = np.full(int(df["subject_idx"].max()) + 1, np.nan)
    dob_by_idx[sid_by_subj.index.to_numpy()] = dob
    age = df["age"].to_numpy().astype(np.float64)
    subj_idx = df["subject_idx"].to_numpy().astype(np.int64)
    year = calendar_year(dob_by_idx[subj_idx], age)
    valid = age >= 0
    sex = df["sex"].to_numpy()
    extra = {"valid": valid, "age": age, "year": year, "n_subjects": len(dob_by_idx), "dob_source": dob_source,
             "n_subj_no_dob": int(np.isnan(dob).sum()), "sex_of": df.groupby("subject_id")["sex"].first()}
    indexes = {}
    for s in SEX_TOKENS.values():
        m = valid & (year >= 0) & (sex == s)
        indexes[s] = ControlIndex(df["subject_id"].to_numpy()[m], subj_idx[m], age[m], year[m],
                                  df["global_idx"].to_numpy()[m].astype(np.int64))
    if scorer is None:
        scorer = PriorCountScorer(df, args.domain)
    timing["prepare_tokens_and_index"] = time.time() - t0
    print(f"Birth dates: {dob_source}; {extra['n_subj_no_dob']} subjects without one")

    rows, bands, t_tokens = [], [], {}
    t_all = time.time()
    timing["current_method_lookup"] = 0.0
    lookup_all = {}
    for n, token in enumerate(tokens, 1):
        if (n - 1) % args.chunk_size == 0:
            # current method: case/control lookup of the next chunk of tokens (all at once does not fit in
            # memory: control indices per token x sex x age bin)
            t0 = time.time()
            chunk = tokens[n - 1:n - 1 + args.chunk_size]
            lookup_all = None
            lookup_all, case_offset = case_control_lookup(df[lookup_cols].copy(), chunk, args.washout_days, n_jobs=1)
            assert case_offset == 0
            timing["current_method_lookup"] += time.time() - t0
        t0 = time.time()
        name = vocab[token[1]]
        s = match_token(df, token, name, scorer.for_token(token[1]), lookup_all.get(token, {}), indexes, args,
                        out / f"{token[0]}{token[1]}", meta, extra)
        t_tokens[f"{token[0]}{token[1]}"] = time.time() - t0
        if s is None:
            continue
        rows.append({"domain": token[0], "token_id": token[1], "name": name,
                     "matched_auc": s["matched_auc"], "matched_auc_age_gt0": s["matched_auc_score_age_gt0"],
                     "se": s["matched_auc_se_cases_only"], "se_age_gt0": s["matched_auc_score_age_gt0_se_cases_only"],
                     "n_cases_matched": s["cases"]["matched"], "n_cases_age_gt0": s["n_cases_score_age_gt0"],
                     "current_auc": s["current_all_cases"]["auc_ncase_weighted"],
                     "n_cases_current": s["current_all_cases"]["n_cases"],
                     "current_auc_matched_cases": s["current_matched_cases"]["auc_ncase_weighted"],
                     "occurrences": s["cases"]["occurrences"],
                     "excl_no_washout": s["cases"]["excluded_no_washout_token"],
                     "excl_no_date": s["cases"]["excluded_no_calendar_date"],
                     "excl_no_controls": s["cases"]["excluded_no_controls"],
                     "scored_at_age0": s["cases"]["scored_at_age_0"],
                     "ctrl_min": s["n_controls_per_case"]["min"], "ctrl_median": s["n_controls_per_case"]["median"],
                     "seconds": t_tokens[f"{token[0]}{token[1]}"]})
        bands += [{"domain": token[0], "token_id": token[1], "name": name, **b}
                  for b in s["matched_auc_by_age_band_score_age_gt0"]]
        print(f"[{n}/{len(tokens)}] {token} {name}: matched {s['matched_auc']:.4f} "
              f"(age>0 {s['matched_auc_score_age_gt0']}), current {s['current_all_cases']['auc_ncase_weighted']}, "
              f"{s['cases']['matched']} cases, {t_tokens[f'{token[0]}{token[1]}']:.1f} s", flush=True)
    timing["all_tokens"] = time.time() - t_all
    timing["total"] = time.time() - t_start
    pd.DataFrame(rows).to_csv(out / "summary_tokens.tsv", sep="\t", index=False)
    pd.DataFrame(bands).to_csv(out / "summary_age_bands.tsv", sep="\t", index=False)
    (out / "timing.json").write_text(json.dumps({**timing, "n_tokens": len(tokens), "per_token": t_tokens}, indent=1))
    print(json.dumps(timing, indent=1))
    print(f"Outputs in {out.resolve()}")


if __name__ == "__main__":
    main()
