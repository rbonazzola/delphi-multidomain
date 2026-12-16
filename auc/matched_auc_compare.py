"""
Paired comparison of the matched AUROC (auc/matched_auc_pilot.py) between two models (B - A), per
disease, over several fold models.

The cases are the same in both models (same subjects, same case definition), but the matched
controls are not: the token sequences differ (e.g. MultiStream has HLA tokens at age 0), so the
eligible control tokens and the random draws differ. The comparison is therefore paired by case:
    d = matched AUROC(B) - matched AUROC(A) = mean over common cases of (c_B - c_A)
Variance: two-way Poisson bootstrap over persons. Each case gets a weight, each control person
(by subject id) gets a weight, and the same weights are applied to both models. This keeps the
case pairing, the reuse of a control person across cases and the control sampling of each model.

Two designs:
  - independent folds (default; disjoint test splits): one bootstrap per fold, then
      IVW: sum(d_k / se_k^2) / sum(1 / se_k^2), z = pooled / sqrt(1 / sum(1 / se_k^2))
      mean of folds, with the t-test of the fold differences (df = n_folds - 1)
  - --shared_subjects (every fold model scores the same subjects, e.g. an external cohort): one bootstrap with the same
    person weights in all folds, of the mean-of-folds difference d. se_eval = its SD (evaluation
    sampling). The spread of the fold differences is then training variation:
      z_eval = d / se_eval;  z_total = d / sqrt(se_eval^2 + sd_folds^2 / n_folds)
    and the t-test of the fold differences.

--a / --b: run ids (default layout of matched_auc_pilot.py: auc/matched_auc_pilot/<run>_test_<tag>/) or
output directories of matched_auc_pilot.py (--output_dir), in fold order.

Usage:
    python auc/matched_auc_compare.py --a RUN_A1,...,RUN_A5 --b RUN_B1,...,RUN_B5 --name_a vanilla_pcs --name_b multistream
    ... --tag pcmatch_autoimmune_diseases        # every disease of a multi-token run
    ... --a DIR_A1,...,DIR_A5 --b DIR_B1,...,DIR_B5 --shared_subjects --output <file.tsv>
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

DELPHI_DIR = Path(__file__).resolve().parent.parent
CASE_SETS = {"score_age>0": True, "all": False}


def base_dir(ref, tag):
    p = Path(ref).expanduser()
    return p if p.is_dir() else Path(f"auc/matched_auc_pilot/{ref}_test_{tag}")


def token_dir(ref, tag, token):
    """<base>/<token>/ (multi-token output) or auc/matched_auc_pilot/<run>_test_<token>/ (older single-token run)."""
    d = base_dir(ref, tag)
    return d / token if (d / token).is_dir() else Path(f"auc/matched_auc_pilot/{ref}_test_{token}")


def load(ref, tag, token):
    d = token_dir(ref, tag, token)
    p = pd.read_parquet(d / "pairs.parquet",
                        columns=["case_subject_id", "case_age", "ctrl_subject_id", "case_score", "ctrl_score"])
    p["win"] = (p.ctrl_score < p.case_score) + 0.5 * (p.ctrl_score == p.case_score)
    s = json.loads((d / "summary.json").read_text())
    return p, s


def per_case(win, key, ctrl_idx, n_cases, case_w, ctrl_w):
    """Weighted contribution per case (key = index of the case), and whether it has any control weight."""
    v = ctrl_w[ctrl_idx]
    num = np.bincount(key, weights=v * win, minlength=n_cases)
    den = np.bincount(key, weights=v, minlength=n_cases)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0), den > 0


class Pair:
    """The pairs of models A and B of one fold, restricted to their common cases, with indices into the
    case and control-person universes."""

    def __init__(self, pa, pb, age_gt0, case_ids=None, ctrl_ids=None):
        if age_gt0:
            pa, pb = pa[pa.case_age > 0], pb[pb.case_age > 0]
        ca, cb = set(pa.case_subject_id), set(pb.case_subject_id)
        self.common = np.array(sorted(ca & cb))
        self.only_a, self.only_b = len(ca - cb), len(cb - ca)
        pa, pb = pa[pa.case_subject_id.isin(self.common)], pb[pb.case_subject_id.isin(self.common)]
        self.case_ids = self.common if case_ids is None else case_ids
        self.ctrl_ids = (np.unique(np.r_[pa.ctrl_subject_id.to_numpy(), pb.ctrl_subject_id.to_numpy()])
                         if ctrl_ids is None else ctrl_ids)
        self.m = {}
        for lab, p in (("a", pa), ("b", pb)):
            self.m[lab] = (p.win.to_numpy(), np.searchsorted(self.common, p.case_subject_id.to_numpy()),
                           np.searchsorted(self.ctrl_ids, p.ctrl_subject_id.to_numpy()))
        self.case_pos = np.searchsorted(self.case_ids, self.common)  # common case -> universe index

    def diff(self, case_w=None, ctrl_w=None):
        """(auc_a, auc_b, d) with person weights over the universes (None: all 1)."""
        n = len(self.common)
        cw = np.ones(n) if case_w is None else case_w[self.case_pos]
        kw = np.ones(len(self.ctrl_ids)) if ctrl_w is None else ctrl_w
        ra, oka = per_case(*self.m["a"], n, cw, kw)
        rb, okb = per_case(*self.m["b"], n, cw, kw)
        w = cw * oka * okb
        if w.sum() == 0:
            return np.nan, np.nan, np.nan
        return (w * ra).sum() / w.sum(), (w * rb).sum() / w.sum(), (w * (rb - ra)).sum() / w.sum()


def nan_row(pair):
    return {"n_cases_common": len(pair.common), "n_cases_only_a": pair.only_a, "n_cases_only_b": pair.only_b,
            "auc_a": np.nan, "auc_b": np.nan, "diff": np.nan, "se_boot": np.nan, "z": np.nan, "p_two_sided": np.nan}


def compare_independent(folds, n_boot, seed):
    """folds: [(pa, pb)]. One bootstrap per fold."""
    rows = []
    rng = np.random.default_rng(seed)
    for k, (pa, pb) in enumerate(folds):
        for cs, age_gt0 in CASE_SETS.items():
            pair = Pair(pa, pb, age_gt0)
            if len(pair.common) < 2:
                rows.append({"fold": k + 1, "cases": cs, **nan_row(pair)})
                continue
            auc_a, auc_b, d = pair.diff()
            diffs = np.array([pair.diff(rng.poisson(1.0, len(pair.common)).astype(float),
                                        rng.poisson(1.0, len(pair.ctrl_ids)).astype(float))[2]
                              for _ in range(n_boot)])
            se = np.nanstd(diffs, ddof=1)
            rows.append({"fold": k + 1, "cases": cs, "n_cases_common": len(pair.common), "n_cases_only_a": pair.only_a,
                         "n_cases_only_b": pair.only_b, "auc_a": auc_a, "auc_b": auc_b, "diff": d, "se_boot": se,
                         "z": d / se, "p_two_sided": 2 * stats.norm.sf(abs(d / se))})
    return rows, []


def compare_shared(folds, n_boot, seed):
    """folds: [(pa, pb)] on the same subjects. One bootstrap with shared person weights."""
    rows, pooled = [], []
    rng = np.random.default_rng(seed)
    for cs, age_gt0 in CASE_SETS.items():
        pre = [Pair(pa, pb, age_gt0) for pa, pb in folds]
        case_ids = np.unique(np.concatenate([p.common for p in pre] + [np.empty(0, np.int64)]))
        ctrl_ids = np.unique(np.concatenate([p.ctrl_ids for p in pre] + [np.empty(0, np.int64)]))
        pairs = [Pair(pa, pb, age_gt0, case_ids, ctrl_ids) for pa, pb in folds]
        ok = [p for p in pairs if len(p.common) >= 2]
        for k, p in enumerate(pairs):
            if len(p.common) < 2:
                rows.append({"fold": k + 1, "cases": cs, **nan_row(p)})
                continue
            auc_a, auc_b, d = p.diff()
            rows.append({"fold": k + 1, "cases": cs, "n_cases_common": len(p.common), "n_cases_only_a": p.only_a,
                         "n_cases_only_b": p.only_b, "auc_a": auc_a, "auc_b": auc_b, "diff": d, "se_boot": np.nan,
                         "z": np.nan, "p_two_sided": np.nan})
        if not ok:
            continue
        reps = np.empty((n_boot, len(ok)))
        for r in range(n_boot):
            cw = rng.poisson(1.0, len(case_ids)).astype(float)
            kw = rng.poisson(1.0, len(ctrl_ids)).astype(float)
            reps[r] = [p.diff(cw, kw)[2] for p in ok]
        fold_d = np.array([p.diff()[2] for p in ok])
        for row, p, se in zip([x for x in rows if x["cases"] == cs and not np.isnan(x["diff"])], ok,
                              np.nanstd(reps, axis=0, ddof=1)):
            row.update(se_boot=se, z=row["diff"] / se, p_two_sided=2 * stats.norm.sf(abs(row["diff"] / se)))
        d = fold_d.mean()
        se_eval = np.nanstd(reps.mean(axis=1), ddof=1)
        sd = fold_d.std(ddof=1) if len(ok) > 1 else np.nan
        se_total = np.sqrt(se_eval ** 2 + (sd ** 2 / len(ok) if len(ok) > 1 else 0.0))
        t = stats.ttest_1samp(fold_d, 0.0) if len(ok) > 1 else None
        pooled.append({"cases": cs, "n_folds": len(ok), "mean_n_cases": np.mean([len(p.common) for p in ok]),
                       "mean_of_folds_diff": d, "se_eval_shared": se_eval, "z_eval": d / se_eval,
                       "p_eval": 2 * stats.norm.sf(abs(d / se_eval)), "sd_of_folds": sd, "se_total": se_total,
                       "z_total": d / se_total, "p_total": 2 * stats.norm.sf(abs(d / se_total)),
                       "t_folds": t.statistic if t else np.nan, "p_t_folds": t.pvalue if t else np.nan})
    return rows, pooled


def compare_token(token, A, B, tag, n_boot, seed, shared):
    folds, cur = [], []
    for ra, rb in zip(A, B):
        try:
            (pa, sa), (pb, sb) = load(ra, tag, token), load(rb, tag, token)
        except FileNotFoundError:
            continue
        folds.append((pa, pb))
        cur.append({"name": sa["token"]["name"],
                    "current_auc_a": sa["current_all_cases"]["auc_ncase_weighted"],
                    "current_auc_b": sb["current_all_cases"]["auc_ncase_weighted"],
                    "n_cases_current_a": sa["current_all_cases"]["n_cases"],
                    "n_cases_current_b": sb["current_all_cases"]["n_cases"], "run_a": ra, "run_b": rb})
    if not folds:
        return [], []
    rows, pooled = (compare_shared if shared else compare_independent)(folds, n_boot, seed)
    for r in rows:
        r.update(token=token, **cur[r["fold"] - 1])
    for p in pooled:
        p.update(token=token, name=cur[0]["name"])
    return rows, pooled


def pool_independent(df):
    pooled = []
    for (token, cs), g in df.groupby(["token", "cases"], sort=False):
        g = g[g.se_boot > 0]
        if len(g) == 0:
            continue
        w = 1 / g.se_boot ** 2
        ivw = (w * g["diff"]).sum() / w.sum()
        se_ivw = np.sqrt(1 / w.sum())
        t = stats.ttest_1samp(g["diff"], 0.0) if len(g) > 1 else None
        pooled.append({"token": token, "name": g["name"].iloc[0], "cases": cs, "n_folds": len(g),
                       "mean_n_cases": g.n_cases_common.mean(), "ivw_diff": ivw, "ivw_se": se_ivw,
                       "ivw_z": ivw / se_ivw, "ivw_p": 2 * stats.norm.sf(abs(ivw / se_ivw)),
                       "mean_of_folds_diff": g["diff"].mean(), "sd_of_folds": g["diff"].std(ddof=1),
                       "t_folds": t.statistic if t else np.nan, "p_t_folds": t.pvalue if t else np.nan})
    return pooled


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="Model A: run ids or output directories, comma-separated, fold order")
    ap.add_argument("--b", required=True, help="Model B: same, same fold order")
    ap.add_argument("--name_a", default="A")
    ap.add_argument("--name_b", default="B")
    ap.add_argument("--tag", default="diseases590",
                    help="With run ids: the output directory tag of matched_auc_pilot.py (e.g. pcmatch_autoimmune_diseases)")
    ap.add_argument("--tokens", nargs="+", default=None,
                    help="Diseases to compare, e.g. diseases590. Default: every <domain><id>/ of the first --a")
    ap.add_argument("--shared_subjects", action="store_true",
                    help="All fold models score the same subjects: shared bootstrap, see the docstring")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--n_jobs", type=int, default=1, help="Processes, one disease each")
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--output", default=None, help="Default: auc/matched_auc_pilot/compare_<b>_vs_<a>[_<tag>].tsv")
    args = ap.parse_args()
    A = [str(Path(x).expanduser().resolve()) if Path(x).expanduser().is_dir() else x for x in args.a.split(",")]
    B = [str(Path(x).expanduser().resolve()) if Path(x).expanduser().is_dir() else x for x in args.b.split(",")]
    out = Path(args.output).expanduser().resolve() if args.output else None
    os.chdir(DELPHI_DIR)
    assert len(A) == len(B)
    if args.tokens:
        tokens = args.tokens
    else:
        base = base_dir(A[0], args.tag)
        sub = sorted(p.name for p in base.iterdir() if p.is_dir() and (p / "pairs.parquet").exists())
        tokens = sub or [args.tag]
    print(f"{len(tokens)} diseases, {len(A)} fold models, {'shared' if args.shared_subjects else 'independent'} subjects")

    res = Parallel(n_jobs=args.n_jobs, verbose=5 if args.n_jobs != 1 else 0)(
        delayed(compare_token)(t, A, B, args.tag, args.n_boot, args.seed, args.shared_subjects) for t in tokens)
    df = pd.DataFrame([r for rows, _ in res for r in rows])
    if args.shared_subjects:
        pooled = pd.DataFrame([p for _, ps in res for p in ps])
    else:
        pooled = pd.DataFrame(pool_independent(df))
    if len(pooled):
        means = df.groupby(["token", "cases"]).agg(
            mean_auc_a=("auc_a", "mean"), mean_auc_b=("auc_b", "mean"),
            mean_current_auc_a=("current_auc_a", "mean"), mean_current_auc_b=("current_auc_b", "mean")).reset_index()
        pooled = pooled.merge(means, on=["token", "cases"], how="left")
        pooled["mean_current_diff"] = pooled.mean_current_auc_b - pooled.mean_current_auc_a

    out = out or Path(f"auc/matched_auc_pilot/compare_{args.name_b}_vs_{args.name_a}"
                      f"{'' if args.tag == 'diseases590' else '_' + args.tag}.tsv")
    df.to_csv(out, sep="\t", index=False)
    pooled.to_csv(out.with_name(out.stem + "_pooled.tsv"), sep="\t", index=False)
    pd.set_option("display.width", 250)
    print(f"\nd = {args.name_b} - {args.name_a}")
    print(pooled.round(5).to_string(index=False))
    print(f"-> {out}, {out.with_name(out.stem + '_pooled.tsv')}")


if __name__ == "__main__":
    main()
