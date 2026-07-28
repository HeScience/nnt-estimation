#!/usr/bin/env python3
"""
Phase R4: Common-Item Restriction (M3) + Tier-Stratified Agreement Table (m8)

Addresses:
  M3 — Gemini 4-7% coverage invalidates cross-model comparisons
  m8 — Need tier-stratified agreement table (6 models x 4 tiers)

Sub-analyses:
  4a. Common-item set: identify pairs where all 4 full-coverage models responded
  4b. Re-run headline analyses on restricted set
  4c. Tier-stratified agreement table (6 models x 4 tiers, cells = bias/LoA/kappa/n)

Outputs:
  - analysis/restricted/common_item_results.json
  - analysis/restricted/tier_stratified_table.json

Usage:
  python scripts/13_restricted_analysis.py          # full
  python scripts/13_restricted_analysis.py --step 4a  # common-item only
  python scripts/13_restricted_analysis.py --step 4c  # tier table only
"""

import argparse
import json
import math
import warnings
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "nnt-paper.duckdb"
RESTRICTED_DIR = PROJECT_ROOT / "analysis" / "restricted"

FULL_COVERAGE_MODELS = ["claude-opus-4-6", "claude-sonnet-4-6", "o3-mini", "gpt-4o"]
ALL_MODELS = FULL_COVERAGE_MODELS + ["gemini-2.5-pro", "gemini-2.5-flash"]


def ensure_dirs():
    RESTRICTED_DIR.mkdir(parents=True, exist_ok=True)


def load_merged_estimates():
    """Load merged LLM estimates + reference NNTs."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    llm_df = con.execute("SELECT * FROM llm_estimates").fetchdf()
    ref_df = con.execute("SELECT * FROM unified_flat").fetchdf()
    canonical_df = con.execute("SELECT * FROM canonical_pairs").fetchdf()
    con.close()

    tier_num_map = {"1": 1, "2": 2, "3a": 3, "3b": 4}
    ref_df["tier_num"] = ref_df["tier"].map(tier_num_map)
    ref_df = ref_df.dropna(subset=["nnt"])
    ref_df = ref_df[ref_df["nnt"] > 0].copy()

    tier_medians = ref_df.groupby(
        ["intervention_normalized", "condition_normalized", "tier_num"], as_index=False
    ).agg(ref_nnt=("nnt", "median"), ref_direction=("direction", "first"))
    tier_medians = tier_medians.sort_values("tier_num")
    ref_best = tier_medians.drop_duplicates(
        subset=["intervention_normalized", "condition_normalized"], keep="first"
    ).copy()
    ref_best = ref_best.rename(columns={"tier_num": "best_tier"})

    merged = llm_df.merge(
        ref_best[["intervention_normalized", "condition_normalized",
                   "ref_nnt", "ref_direction", "best_tier"]],
        left_on=["intervention", "condition"],
        right_on=["intervention_normalized", "condition_normalized"],
        how="inner",
    )
    merged = merged.rename(columns={"direction": "est_direction", "tier_of_reference": "tier"})
    return merged


def compute_kappa(ref_cats, est_cats, n_categories=5):
    """Compute quadratic-weighted Cohen's kappa."""
    from sklearn.metrics import cohen_kappa_score
    return cohen_kappa_score(ref_cats, est_cats, weights="quadratic")


def categorize_nnt(nnt_values):
    """Categorize NNT into 5 standard bins."""
    cats = []
    for v in nnt_values:
        if v <= 5:
            cats.append(0)
        elif v <= 15:
            cats.append(1)
        elif v <= 40:
            cats.append(2)
        elif v <= 100:
            cats.append(3)
        else:
            cats.append(4)
    return np.array(cats)


def compute_agreement_metrics(df):
    """Compute standard agreement metrics for a subset of data."""
    log_ref = np.log(df["ref_nnt"].values.astype(float))
    log_est = np.log(df["nnt_estimate"].values.astype(float))
    valid = np.isfinite(log_ref) & np.isfinite(log_est)
    log_ref = log_ref[valid]
    log_est = log_est[valid]
    n = int(valid.sum())

    if n < 3:
        return {"n": n, "insufficient_data": True}

    diffs = log_est - log_ref
    mean_diff = float(np.mean(diffs))
    sd_diff = float(np.std(diffs, ddof=1))
    mult_bias = float(np.exp(mean_diff))
    loa_lower = float(np.exp(mean_diff - 1.96 * sd_diff))
    loa_upper = float(np.exp(mean_diff + 1.96 * sd_diff))

    # Direction agreement
    dir_agree = float(np.mean(
        df["est_direction"].values[valid] == df["ref_direction"].values[valid]
    ))

    # Spearman
    rho, rho_p = sp_stats.spearmanr(log_ref, log_est) if n >= 5 else (float("nan"), float("nan"))

    # Kappa
    try:
        ref_cats = categorize_nnt(df["ref_nnt"].values[valid])
        est_cats = categorize_nnt(df["nnt_estimate"].values[valid])
        kappa = compute_kappa(ref_cats, est_cats)
    except Exception:
        kappa = float("nan")

    return {
        "n": n,
        "mean_log_diff": mean_diff,
        "sd_log_diff": sd_diff,
        "mult_bias": mult_bias,
        "mult_loa_lower": loa_lower,
        "mult_loa_upper": loa_upper,
        "direction_agreement": dir_agree,
        "spearman_rho": float(rho) if np.isfinite(rho) else None,
        "kappa_quadratic_weighted": float(kappa) if np.isfinite(kappa) else None,
    }


# ---------------------------------------------------------------------------
# 4a + 4b: Common-Item Restriction
# ---------------------------------------------------------------------------
def run_common_item_analysis():
    """Identify common items and re-run analyses on restricted set."""
    print("\n=== 4a/4b: Common-Item Restriction Analysis ===")

    merged = load_merged_estimates()

    # Find pairs where all 4 full-coverage models have estimates
    pair_model_counts = merged[merged["model"].isin(FULL_COVERAGE_MODELS)].groupby("pair_id")["model"].nunique()
    common_pairs = pair_model_counts[pair_model_counts == 4].index.tolist()
    print(f"  Common item set: {len(common_pairs)} pairs (all 4 full-coverage models)")

    restricted = merged[
        (merged["pair_id"].isin(common_pairs)) &
        (merged["model"].isin(FULL_COVERAGE_MODELS))
    ].copy()
    print(f"  Restricted dataset: {len(restricted)} estimates")

    # Full dataset (full-coverage models only) for comparison
    full = merged[merged["model"].isin(FULL_COVERAGE_MODELS)].copy()

    # Per-model metrics on restricted set
    restricted_per_model = {}
    full_per_model = {}
    for model_name in FULL_COVERAGE_MODELS:
        rdf = restricted[restricted["model"] == model_name]
        fdf = full[full["model"] == model_name]
        restricted_per_model[model_name] = compute_agreement_metrics(rdf)
        full_per_model[model_name] = compute_agreement_metrics(fdf)

    # Pooled metrics
    restricted_pooled = compute_agreement_metrics(restricted)
    full_pooled = compute_agreement_metrics(full)

    # Gemini coverage report
    gemini_coverage = {}
    for model_name in ["gemini-2.5-pro", "gemini-2.5-flash"]:
        mdf = merged[merged["model"] == model_name]
        gemini_coverage[model_name] = {
            "n_estimates": len(mdf),
            "n_pairs": mdf["pair_id"].nunique(),
            "coverage_pct": len(mdf) / 576 * 100 if 576 > 0 else 0,
            "metrics": compute_agreement_metrics(mdf),
        }

    output = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "common_item_set": {
            "n_pairs": len(common_pairs),
            "total_estimates": len(restricted),
            "models": FULL_COVERAGE_MODELS,
        },
        "restricted_per_model": restricted_per_model,
        "restricted_pooled": restricted_pooled,
        "full_per_model": full_per_model,
        "full_pooled": full_pooled,
        "gemini_limited_coverage": gemini_coverage,
        "comparison_note": (
            "Restricted set excludes pairs where any of the 4 full-coverage models "
            "failed to respond. Gemini models reported separately due to 4-7% coverage."
        ),
    }

    out_path = RESTRICTED_DIR / "common_item_results.json"
    out_path.write_text(json.dumps(output, indent=2, default=str))
    print(f"  Saved: {out_path}")

    # Print comparison
    print("\n  Restricted vs Full Comparison (pooled):")
    print(f"    {'Metric':<25} {'Restricted':>12} {'Full':>12}")
    for key in ["mult_bias", "direction_agreement", "spearman_rho", "kappa_quadratic_weighted"]:
        rv = restricted_pooled.get(key)
        fv = full_pooled.get(key)
        rs = f"{rv:.3f}" if rv is not None else "N/A"
        fs = f"{fv:.3f}" if fv is not None else "N/A"
        print(f"    {key:<25} {rs:>12} {fs:>12}")

    return output


# ---------------------------------------------------------------------------
# 4c: Tier-Stratified Agreement Table
# ---------------------------------------------------------------------------
def run_tier_stratified_table():
    """Build 6 models x 4 tiers agreement table."""
    print("\n=== 4c: Tier-Stratified Agreement Table ===")

    merged = load_merged_estimates()

    tier_labels = {1: "Tier 1 (TheNNT)", 2: "Tier 2 (Cochrane)",
                   3: "Tier 3a (ClinicalTrials.gov)", 4: "Tier 3b (MIMIC-IV)"}

    table = {}
    for model_name in ALL_MODELS:
        mdf = merged[merged["model"] == model_name]
        model_row = {}

        for tier_num in [1, 2, 3, 4]:
            tdf = mdf[mdf["tier"] == tier_num]
            metrics = compute_agreement_metrics(tdf)
            model_row[f"tier_{tier_num}"] = metrics

        table[model_name] = model_row

    # Pooled across all models per tier
    pooled_row = {}
    for tier_num in [1, 2, 3, 4]:
        tdf = merged[merged["tier"] == tier_num]
        pooled_row[f"tier_{tier_num}"] = compute_agreement_metrics(tdf)
    table["pooled"] = pooled_row

    output = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tier_labels": tier_labels,
        "models": ALL_MODELS + ["pooled"],
        "table": table,
    }

    out_path = RESTRICTED_DIR / "tier_stratified_table.json"
    out_path.write_text(json.dumps(output, indent=2, default=str))
    print(f"  Saved: {out_path}")

    # Print table
    print("\n  Tier-Stratified Agreement (bias | dir_agree | n):")
    header = f"  {'Model':<25}"
    for t in [1, 2, 3, 4]:
        header += f" {'T' + str(t):>20}"
    print(header)

    for model_name in ALL_MODELS + ["pooled"]:
        row = f"  {model_name:<25}"
        for t in [1, 2, 3, 4]:
            m = table[model_name][f"tier_{t}"]
            if m.get("insufficient_data"):
                row += f" {'n=' + str(m['n']):>20}"
            else:
                bias = m.get("mult_bias", 0)
                da = m.get("direction_agreement", 0)
                n = m.get("n", 0)
                row += f" {bias:.2f}|{da:.0%}|n={n:>3}"
        print(row)

    return output


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Phase R4: Restricted Analysis")
    parser.add_argument("--step", type=str, default="all",
                        help="Which step: 4a (common-item), 4c (tier table), all")
    args = parser.parse_args()

    ensure_dirs()
    step = args.step.lower()

    if step in ("all", "4a"):
        run_common_item_analysis()

    if step in ("all", "4c"):
        run_tier_stratified_table()

    print("\n=== Phase R4 complete ===")


if __name__ == "__main__":
    main()
