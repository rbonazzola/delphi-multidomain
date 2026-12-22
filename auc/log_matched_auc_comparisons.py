"""Run matched-AUC comparisons and record them as first-class MLflow runs.

The source model runs are never modified.  Each invocation creates one run in an
experiment named ``Comparison-<candidate>-vs-<baseline>`` and uploads the
fold-level and pooled tables used to obtain the reported z-scores.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import mlflow
import pandas as pd
from joblib import Parallel, delayed

from matched_auc_compare import compare_token, pool_independent


DELPHI_DIR = Path(__file__).resolve().parent.parent


def _parse_refs(value: str) -> list[str]:
    refs = [x.strip() for x in value.split(",") if x.strip()]
    if not refs:
        raise ValueError("run list cannot be empty")
    return refs


def _tokens(ref: str, tag: str, requested: list[str] | None) -> list[str]:
    if requested:
        return requested
    base = Path(ref)
    if not base.is_dir():
        base = DELPHI_DIR / "auc" / "matched_auc_pilot" / f"{ref}_test_{tag}"
    found = sorted(p.name for p in base.iterdir() if p.is_dir() and (p / "pairs.parquet").exists())
    if found:
        return found
    return [tag]


def run_comparison(args: argparse.Namespace) -> str:
    A, B = _parse_refs(args.baseline), _parse_refs(args.candidate)
    if len(A) != len(B):
        raise ValueError(f"baseline and candidate need the same number of folds ({len(A)} != {len(B)})")
    tokens = _tokens(A[0], args.tag, args.tokens)

    results = Parallel(n_jobs=args.n_jobs, verbose=10 if args.n_jobs > 1 else 0)(
        delayed(compare_token)(token, A, B, args.tag, args.n_boot, args.seed, shared=False)
        for token in tokens
    )
    rows = pd.DataFrame([row for fold_rows, _ in results for row in fold_rows])
    if args.case_set != "both" and not rows.empty:
        rows = rows[rows["cases"] == args.case_set].copy()
    pooled = pd.DataFrame(pool_independent(rows)) if not rows.empty else pd.DataFrame()
    if not pooled.empty:
        means = rows.groupby(["token", "cases"], sort=False).agg(
            mean_auc_a=("auc_a", "mean"), mean_auc_b=("auc_b", "mean")
        ).reset_index()
        pooled = pooled.merge(means, on=["token", "cases"], how="left")

    experiment_name = f"Comparison-{args.candidate_name}-vs-{args.baseline_name}"
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(experiment_name)
    with tempfile.TemporaryDirectory(prefix="delphi_comparison_") as tmp:
        tmpdir = Path(tmp)
        fold_path = tmpdir / "fold_results.tsv"
        pooled_path = tmpdir / "pooled_results.tsv"
        metadata_path = tmpdir / "comparison.json"
        rows.to_csv(fold_path, sep="\t", index=False)
        pooled.to_csv(pooled_path, sep="\t", index=False)
        metadata = {
            "comparison": f"{args.candidate_name} - {args.baseline_name}",
            "baseline_name": args.baseline_name,
            "candidate_name": args.candidate_name,
            "baseline_run_ids": A,
            "candidate_run_ids": B,
            "tokens": tokens,
            "n_folds": len(A),
            "method": "two-way Poisson subject bootstrap, independent folds",
            "difference": "candidate minus baseline",
            "n_boot": args.n_boot,
            "seed": args.seed,
            "tag": args.tag,
            "case_set": args.case_set,
        }
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

        with mlflow.start_run(run_name=f"{args.candidate_name}_vs_{args.baseline_name}") as run:
            mlflow.set_tags({
                "run_type": "comparison",
                "comparison_type": "matched_auc",
                "baseline": args.baseline_name,
                "candidate": args.candidate_name,
                "method": "paired_subject_bootstrap",
                "fold_design": "independent",
            })
            mlflow.log_params({
                "n_folds": len(A), "n_tokens": len(tokens), "n_boot": args.n_boot,
                "seed": args.seed, "tag": args.tag,
                "baseline_run_ids": ",".join(A), "candidate_run_ids": ",".join(B),
            })
            if not pooled.empty:
                finite = pooled.dropna(subset=["ivw_diff", "ivw_se", "ivw_z"])
                if not finite.empty:
                    mlflow.log_metrics({
                        "mean_ivw_diff": float(finite.ivw_diff.mean()),
                        "mean_ivw_se": float(finite.ivw_se.mean()),
                        "mean_ivw_z": float(finite.ivw_z.mean()),
                        "n_pooled_rows": float(len(finite)),
                    })
            mlflow.log_artifacts(str(tmpdir))
            print(f"experiment={experiment_name} run_id={run.info.run_id}")
            print(pooled.to_string(index=False))
            return run.info.run_id


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True, help="comma-separated run IDs or output directories")
    ap.add_argument("--candidate", required=True, help="comma-separated run IDs or output directories")
    ap.add_argument("--baseline-name", required=True)
    ap.add_argument("--candidate-name", required=True)
    ap.add_argument("--tag", default="diseases590")
    ap.add_argument("--tokens", nargs="+")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-jobs", type=int, default=1,
                    help="Parallel disease workers; each worker reads source Parquet files")
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--case-set", choices=["all", "score_age>0", "both"], default="all",
                    help="Case subset to report; default all cases, including age-0 scores")
    ap.add_argument("--tracking-uri", default="/hps/nobackup/birney/users/bonazzola/delphi/mlruns")
    run_comparison(ap.parse_args())


if __name__ == "__main__":
    main()
