"""
Aggregate the outputs of auc/matched_auc_pilot.py: one row per run, plus the mean over folds per
model group. Also compares the current-method AUROC recomputed by the pilot with the run's logged
aucs/aucs_washout180d.csv (same token), as a check of the model reconstruction.

Usage:
    python auc/matched_auc_pilot_summary.py --groups vanilla=c86329f4... vanilla_pcs=632388bd...,af172266...
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DELPHI_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DELPHI_DIR))
from utils.mlflow_utils import setup_mlflow  # noqa: E402


def logged_current(run_id, domain, token_id, washout_days):
    import mlflow
    setup_mlflow()
    run = mlflow.tracking.MlflowClient().get_run(run_id)
    root = Path(run.info.artifact_uri.replace("file://", ""))
    f = root / "aucs" / f"aucs_washout{washout_days:g}d.csv"
    if not f.exists():
        return None, None, run.data.params.get("test_fold")
    d = pd.read_csv(f)
    d = d[(d.domain == domain) & (d.token_id == token_id)].dropna(subset=["auc_delong"])
    d = d[d.n_case > 0]
    return float(np.average(d.auc_delong, weights=d.n_case)), int(d.n_case.sum()), run.data.params.get("test_fold")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="+", required=True, help="NAME=RUNID[,RUNID...]")
    ap.add_argument("--token", default="diseases590")
    ap.add_argument("--split", default="test")
    ap.add_argument("--output", default="auc/matched_auc_pilot/summary_runs.tsv")
    args = ap.parse_args()
    os.chdir(DELPHI_DIR)

    rows = []
    for g in args.groups:
        name, ids = g.split("=")
        for rid in ids.split(","):
            f = Path(f"auc/matched_auc_pilot/{rid}_{args.split}_{args.token}/summary.json")
            if not f.exists():
                print(f"MISSING: {f}")
                continue
            s = json.loads(f.read_text())
            log_auc, log_n, fold = logged_current(rid, s["token"]["domain"], s["token"]["token_id"],
                                                  s["settings"]["washout_days"])
            rows.append({
                "group": name, "run_id": rid, "fold": fold, "n_subjects": s["n_subjects_split"],
                "matched_auc": s["matched_auc"], "matched_ci_lo": s["matched_auc_bootstrap_95ci_cases_only"][0],
                "matched_ci_hi": s["matched_auc_bootstrap_95ci_cases_only"][1],
                "n_cases_matched": s["cases"]["matched"],
                "matched_auc_age_gt0": s.get("matched_auc_score_age_gt0"),
                "n_cases_age_gt0": s.get("n_cases_score_age_gt0"),
                "current_auc": s["current_all_cases"]["auc_ncase_weighted"],
                "n_cases_current": s["current_all_cases"]["n_cases"],
                "current_auc_matched_cases": s["current_matched_cases"]["auc_ncase_weighted"],
                "n_cases_current_matched": s["current_matched_cases"]["n_cases"],
                "logged_current_auc": log_auc, "logged_n_cases": log_n,
                "occurrences": s["cases"]["occurrences"],
                "excl_no_washout": s["cases"]["excluded_no_washout_token"],
                "excl_no_date": s["cases"]["excluded_no_calendar_date"],
                "excl_no_controls": s["cases"]["excluded_no_controls"],
                "scored_at_age0": s["cases"]["scored_at_age_0"],
                "ctrl_min": s["n_controls_per_case"]["min"], "ctrl_median": s["n_controls_per_case"]["median"],
                "ctrl_max": s["n_controls_per_case"]["max"],
            })
    df = pd.DataFrame(rows).sort_values(["group", "fold"])
    df.to_csv(args.output, sep="\t", index=False)
    cols = ["matched_auc", "matched_auc_age_gt0", "current_auc", "current_auc_matched_cases", "logged_current_auc"]
    agg = df.groupby("group")[cols].agg(["mean", "std", "count"])
    agg.to_csv(Path(args.output).with_name("summary_groups.tsv"), sep="\t")
    pd.set_option("display.width", 250)
    print(df[["group", "fold", "matched_auc", "matched_auc_age_gt0", "current_auc", "logged_current_auc",
              "n_cases_matched", "n_cases_age_gt0", "n_cases_current", "excl_no_washout", "excl_no_controls",
              "scored_at_age0"]].to_string(index=False))
    print(agg.round(4).to_string())
    print(f"-> {args.output}, {Path(args.output).with_name('summary_groups.tsv')}")


if __name__ == "__main__":
    main()
