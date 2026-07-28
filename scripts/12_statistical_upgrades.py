#!/usr/bin/env python3
"""
Phase 12: Statistical Upgrades -- 11 supplementary analyses for the NNT paper
revision, addressing reviewer/editor requests.

Analyses (each selectable via --analysis flag):
  3a  Non-parametric Limits of Agreement + Q-Q plots
  3b  Lin's Concordance Correlation Coefficient (CCC)
  3c  Mixed-effects model (crossed random intercepts)
  3d  Deconfound confidence from rarity/tier
  3e  Kappa sensitivity to category boundaries
  3f  BCa bootstrap CIs on key metrics
  3g  Deming regression (Orthogonal Distance Regression)
  3h  Holm-Bonferroni correction on between-model p-values
  3i  Harm subgroup bootstrap CIs
  3j  Extreme discrepancy analysis
  3k  ICC across 4 full-coverage models

Usage:
  python scripts/12_statistical_upgrades.py              # run all
  python scripts/12_statistical_upgrades.py --analysis 3a
  python scripts/12_statistical_upgrades.py --analysis 3a,3b,3c
"""

import argparse
import json
import math
import sys
import warnings
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy import odr

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "nnt-paper.duckdb"

ANALYSIS_DIR = PROJECT_ROOT / "analysis"
BA_DIR = ANALYSIS_DIR / "bland_altman"
CCC_DIR = ANALYSIS_DIR / "ccc"
MIXED_DIR = ANALYSIS_DIR / "mixed_effects"
SUB_DIR = ANALYSIS_DIR / "subgroups"
KAPPA_DIR = ANALYSIS_DIR / "kappa"
CAL_DIR = ANALYSIS_DIR / "calibration"
ICC_DIR = ANALYSIS_DIR / "icc"
FIG_DIR = PROJECT_ROOT / "figures"

# Ensure output directories exist
for d in [BA_DIR, CCC_DIR, MIXED_DIR, SUB_DIR, KAPPA_DIR, CAL_DIR, ICC_DIR,
          FIG_DIR, ANALYSIS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FULL_COVERAGE_MODELS = ["claude-opus-4-6", "claude-sonnet-4-6", "o3-mini", "gpt-4o"]

# Original 5-category NNT bins (from 07_analysis.py)
NNT_CATEGORIES_ORIG = [
    (1, 2, "very_strong"),   # NNT = 1
    (2, 5, "strong"),        # NNT 2-4
    (5, 10, "moderate"),     # NNT 5-9
    (10, 20, "weak"),        # NNT 10-19
    (20, float("inf"), "marginal"),  # NNT 20+
]
CATEGORY_LABELS_ORIG = ["very_strong", "strong", "moderate", "weak", "marginal"]

N_BOOTSTRAP = 10_000
RNG_SEED = 42


# ---------------------------------------------------------------------------
# JSON encoder for numpy/pandas types
# ---------------------------------------------------------------------------
class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy / pandas types."""
    def default(self, obj):
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            if np.isnan(obj) or np.isinf(obj):
                return None
            return float(obj)
        if isinstance(obj, np.ndarray):
            return [None if (isinstance(v, float) and (math.isnan(v) or math.isinf(v)))
                    else v for v in obj.tolist()]
        if isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        if isinstance(obj, (pd.Series, pd.Index)):
            return obj.tolist()
        if hasattr(obj, "item"):
            return obj.item()
        return super().default(obj)


def save_json(path: Path, data: dict):
    """Save dict to JSON with numpy-safe encoding."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, cls=NumpyEncoder)
    print(f"  -> Saved: {path.relative_to(PROJECT_ROOT)}")


# ---------------------------------------------------------------------------
# Data loading (matches 07_analysis.py conventions)
# ---------------------------------------------------------------------------
def load_merged_estimates():
    """Load merged LLM estimates + reference NNTs from DuckDB.

    Returns a DataFrame with columns including:
        model, pair_id, intervention, condition, nnt_estimate, direction,
        confidence, nnt_reference (ref_nnt), direction_ref (ref_direction),
        best_tier, arr_diff, condition_category, tier_label, ...
    """
    print("[DATA] Loading from DuckDB ...")
    con = duckdb.connect(str(DB_PATH), read_only=True)
    llm_df = con.execute("SELECT * FROM llm_estimates").fetchdf()
    ref_df = con.execute("SELECT * FROM unified_flat").fetchdf()
    canonical_df = con.execute("SELECT * FROM canonical_pairs").fetchdf()
    con.close()

    print(f"  Loaded {len(llm_df)} LLM estimates, "
          f"{len(ref_df)} unified rows, {len(canonical_df)} canonical pairs")

    # Build reference NNTs: best tier per pair
    tier_num_map = {"1": 1, "2": 2, "3a": 3, "3b": 4}
    ref_df["tier_num"] = ref_df["tier"].map(tier_num_map)
    ref_df = ref_df.dropna(subset=["nnt"])
    ref_df = ref_df[ref_df["nnt"] > 0].copy()

    tier_medians = ref_df.groupby(
        ["intervention_normalized", "condition_normalized", "tier_num"],
        as_index=False,
    ).agg(ref_nnt=("nnt", "median"), ref_direction=("direction", "first"))
    tier_medians = tier_medians.sort_values("tier_num")
    ref_best = tier_medians.drop_duplicates(
        subset=["intervention_normalized", "condition_normalized"], keep="first"
    ).copy()
    ref_best = ref_best.rename(columns={"tier_num": "best_tier"})

    # Join
    merged = llm_df.merge(
        ref_best[["intervention_normalized", "condition_normalized",
                   "ref_nnt", "ref_direction", "best_tier"]],
        left_on=["intervention", "condition"],
        right_on=["intervention_normalized", "condition_normalized"],
        how="inner",
    )
    merged = merged.rename(columns={
        "direction": "est_direction",
        "tier_of_reference": "tier",
    })

    # Clean up numerics
    merged["nnt_estimate"] = pd.to_numeric(merged["nnt_estimate"], errors="coerce")
    merged["ref_nnt"] = pd.to_numeric(merged["ref_nnt"], errors="coerce")
    merged["best_tier"] = pd.to_numeric(merged["best_tier"], errors="coerce")

    # Drop invalids
    merged = merged[
        (merged["nnt_estimate"] > 0) & (merged["ref_nnt"] > 0)
        & merged["nnt_estimate"].notna() & merged["ref_nnt"].notna()
    ].copy()

    # Signed ARR difference for primary analyses, plus log terms retained for
    # legacy sensitivity checks.
    merged["arr_reference"] = 1.0 / merged["ref_nnt"]
    ref_harm = merged["ref_direction"].fillna("benefit").str.lower().str.strip() == "harm"
    merged.loc[ref_harm, "arr_reference"] = -merged.loc[ref_harm, "arr_reference"]
    if "arr_estimate" in merged.columns:
        merged["arr_estimate_signed"] = pd.to_numeric(merged["arr_estimate"], errors="coerce")
    else:
        merged["arr_estimate_signed"] = 1.0 / merged["nnt_estimate"]
    est_harm = merged["est_direction"].fillna("benefit").str.lower().str.strip() == "harm"
    merged.loc[est_harm, "arr_estimate_signed"] = -merged.loc[est_harm, "arr_estimate_signed"]
    merged["arr_diff"] = merged["arr_estimate_signed"] - merged["arr_reference"]
    merged["arr_mean"] = (merged["arr_estimate_signed"] + merged["arr_reference"]) / 2.0

    # Log-difference retained for secondary multiplicative sensitivity analyses.
    merged["log_est"] = np.log(merged["nnt_estimate"])
    merged["log_ref"] = np.log(merged["ref_nnt"])
    merged["log_diff"] = merged["log_est"] - merged["log_ref"]
    merged["log_mean"] = (merged["log_est"] + merged["log_ref"]) / 2.0

    # Backward-compatible Bland-Altman field on the primary ARR scale.
    merged["ba_diff"] = merged["arr_diff"]

    # Tier labels
    tier_label_map = {1: "Tier 1", 2: "Tier 2", 3: "Tier 3a", 4: "Tier 3b"}
    merged["tier_label"] = merged["best_tier"].map(tier_label_map).fillna("Unknown")

    # Confidence: normalize
    if "confidence" in merged.columns:
        merged["confidence"] = merged["confidence"].str.lower().str.strip()
    else:
        merged["confidence"] = "medium"

    # Direction agreement
    merged["est_dir_lower"] = merged["est_direction"].fillna("benefit").str.lower().str.strip()
    merged["ref_dir_lower"] = merged["ref_direction"].fillna("benefit").str.lower().str.strip()
    merged["direction_agree"] = (merged["est_dir_lower"] == merged["ref_dir_lower"])

    # Condition category from canonical
    if "condition_category" not in merged.columns:
        cat_map = canonical_df.set_index(
            ["intervention_normalized", "condition_normalized"]
        )["condition_category"].to_dict()
        merged["condition_category"] = merged.apply(
            lambda r: cat_map.get(
                (r.get("intervention_normalized", ""),
                 r.get("condition_normalized", "")),
                "Other"
            ), axis=1,
        )

    # Pair key for grouping (string composite)
    if "pair_id" not in merged.columns:
        merged["pair_id"] = (
            merged["intervention"].str.lower() + " | " +
            merged["condition"].str.lower()
        )

    # Drop infinities
    merged = merged.replace([np.inf, -np.inf], np.nan)
    merged = merged.dropna(subset=["arr_diff"])

    n_models = merged["model"].nunique()
    print(f"  Final merged: {len(merged)} rows, {n_models} models, "
          f"{merged['pair_id'].nunique()} unique pairs")
    return merged


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------
def nnt_to_category_idx(nnt_val, bins):
    """Categorize NNT into a bin index given a list of (lo, hi, label) tuples."""
    nnt_val = abs(nnt_val)
    for idx, (lo, hi, _label) in enumerate(bins):
        if lo <= nnt_val < hi:
            return idx
    return len(bins) - 1


def quadratic_weighted_kappa(y1, y2, n_categories):
    """Compute quadratic-weighted Cohen's kappa."""
    y1 = np.asarray(y1, dtype=int)
    y2 = np.asarray(y2, dtype=int)
    n = len(y1)
    if n < 2:
        return float("nan")

    O = np.zeros((n_categories, n_categories), dtype=float)
    for a, b in zip(y1, y2):
        O[int(a), int(b)] += 1
    O /= n

    row_m = O.sum(axis=1)
    col_m = O.sum(axis=0)
    E = np.outer(row_m, col_m)

    W = np.zeros((n_categories, n_categories), dtype=float)
    for i in range(n_categories):
        for j in range(n_categories):
            W[i, j] = (i - j) ** 2 / max((n_categories - 1) ** 2, 1)

    denom = np.sum(W * E)
    if denom == 0:
        return float("nan")
    return float(1.0 - np.sum(W * O) / denom)


def bca_bootstrap_ci(data, stat_func, n_boot=N_BOOTSTRAP, alpha=0.05, rng=None):
    """BCa bootstrap confidence interval.

    Args:
        data: 1-D array or tuple of arrays (for multi-arg stat functions)
        stat_func: callable that takes the same shape as `data` and returns a scalar
        n_boot: number of bootstrap replicates
        alpha: significance level (default 0.05 for 95% CI)
        rng: numpy random generator

    Returns:
        (point_estimate, ci_lower, ci_upper, bootstrap_dist)
    """
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)

    is_tuple = isinstance(data, tuple)
    if is_tuple:
        n = len(data[0])
    else:
        data_arr = np.asarray(data)
        n = len(data_arr)

    if n < 3:
        point = stat_func(*data) if is_tuple else stat_func(data_arr)
        return float(point), float("nan"), float("nan"), np.array([])

    point = stat_func(*data) if is_tuple else stat_func(data_arr)

    # Bootstrap distribution
    boot_stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if is_tuple:
            sample = tuple(np.asarray(d)[idx] for d in data)
            boot_stats[b] = stat_func(*sample)
        else:
            boot_stats[b] = stat_func(data_arr[idx])

    # Remove NaN bootstrap samples
    boot_valid = boot_stats[~np.isnan(boot_stats)]
    if len(boot_valid) < 100:
        pct_lo = np.nanpercentile(boot_stats, 100 * alpha / 2)
        pct_hi = np.nanpercentile(boot_stats, 100 * (1 - alpha / 2))
        return float(point), float(pct_lo), float(pct_hi), boot_stats

    # BCa correction
    # Bias correction factor z0
    z0 = sp_stats.norm.ppf(np.mean(boot_valid < point))

    # Acceleration factor a (jackknife)
    jackknife_stats = np.empty(n)
    for i in range(n):
        idx_jack = np.concatenate([np.arange(i), np.arange(i + 1, n)])
        if is_tuple:
            sample = tuple(np.asarray(d)[idx_jack] for d in data)
            jackknife_stats[i] = stat_func(*sample)
        else:
            jackknife_stats[i] = stat_func(data_arr[idx_jack])

    jack_mean = np.nanmean(jackknife_stats)
    jack_diff = jack_mean - jackknife_stats
    denom_a = np.nansum(jack_diff ** 2)
    if denom_a == 0:
        a_hat = 0.0
    else:
        a_hat = np.nansum(jack_diff ** 3) / (6.0 * (denom_a ** 1.5))

    # Adjusted percentiles
    z_alpha_lo = sp_stats.norm.ppf(alpha / 2)
    z_alpha_hi = sp_stats.norm.ppf(1 - alpha / 2)

    def _adj_pct(z_alpha):
        numer = z0 + z_alpha
        denom_val = 1 - a_hat * numer
        if abs(denom_val) < 1e-12:
            return 0.5
        return sp_stats.norm.cdf(z0 + numer / denom_val)

    pct_lo = max(0, min(1, _adj_pct(z_alpha_lo)))
    pct_hi = max(0, min(1, _adj_pct(z_alpha_hi)))

    ci_lo = float(np.nanpercentile(boot_valid, 100 * pct_lo))
    ci_hi = float(np.nanpercentile(boot_valid, 100 * pct_hi))

    return float(point), ci_lo, ci_hi, boot_stats


# ============================================================================
# ANALYSIS 3a: Non-parametric Limits of Agreement + Q-Q plots
# ============================================================================
def analysis_3a(merged):
    """Non-parametric LoA with empirical percentiles and Q-Q plots."""
    print("\n=== Analysis 3a: Non-parametric LoA ===")
    results = {"per_model": {}, "pooled": {}, "timestamp": _timestamp()}

    # Load parametric LoA for coverage comparison
    ba_path = BA_DIR / "bland_altman_results.json"
    parametric_ba = {}
    if ba_path.exists():
        with open(ba_path) as f:
            parametric_ba = json.load(f)

    def _compute_nonparametric(diffs, label, parametric_stats=None):
        diffs = np.asarray(diffs, dtype=float)
        diffs = diffs[~np.isnan(diffs)]
        n = len(diffs)
        if n < 10:
            return {"n": n, "note": "too few observations"}

        # Empirical percentiles
        p2_5 = float(np.percentile(diffs, 2.5))
        p97_5 = float(np.percentile(diffs, 97.5))
        p5 = float(np.percentile(diffs, 5.0))
        p95 = float(np.percentile(diffs, 95.0))
        p25 = float(np.percentile(diffs, 25.0))
        p75 = float(np.percentile(diffs, 75.0))
        median = float(np.median(diffs))
        iqr = p75 - p25

        # Empirical coverage of parametric 95% LoA
        empirical_coverage_95 = None
        if parametric_stats and "loa_95_lower" in parametric_stats:
            lo = parametric_stats["loa_95_lower"]
            hi = parametric_stats["loa_95_upper"]
            within = np.sum((diffs >= lo) & (diffs <= hi))
            empirical_coverage_95 = float(within / n)

        # Shapiro-Wilk normality test
        if n <= 5000:
            sw_stat, sw_p = sp_stats.shapiro(diffs)
        else:
            # Sample for Shapiro-Wilk (limit of 5000)
            rng = np.random.default_rng(RNG_SEED)
            sample = rng.choice(diffs, size=5000, replace=False)
            sw_stat, sw_p = sp_stats.shapiro(sample)

        res = {
            "n": n,
            "median": median,
            "iqr": iqr,
            "nonparametric_loa_95": {"lower": p2_5, "upper": p97_5},
            "nonparametric_loa_90": {"lower": p5, "upper": p95},
            "nonparametric_loa_50": {"lower": p25, "upper": p75},
            "mult_nonparametric_loa_95": {
                "lower": float(np.exp(p2_5)),
                "upper": float(np.exp(p97_5)),
            },
            "empirical_coverage_of_parametric_95_loa": empirical_coverage_95,
            "shapiro_wilk_stat": float(sw_stat),
            "shapiro_wilk_p": float(sw_p),
            "normality_rejected_at_05": bool(sw_p < 0.05),
        }
        print(f"  {label}: n={n}, nonparam 95% LoA=[{p2_5:.3f}, {p97_5:.3f}], "
              f"coverage of param LoA={empirical_coverage_95}")
        return res

    # Per model
    for model_name in sorted(merged["model"].unique()):
        subset = merged[merged["model"] == model_name]
        param_stats = parametric_ba.get("per_model", {}).get(model_name, {})
        results["per_model"][model_name] = _compute_nonparametric(
            subset["log_diff"].values, model_name, param_stats
        )

    # Pooled
    param_pooled = parametric_ba.get("pooled", {})
    results["pooled"] = _compute_nonparametric(
        merged["log_diff"].values, "pooled", param_pooled
    )

    # Q-Q plots per model
    print("  Generating Q-Q plots ...")
    models = sorted(merged["model"].unique())
    n_models = len(models)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for i, model_name in enumerate(models):
        if i >= len(axes):
            break
        ax = axes[i]
        subset = merged[merged["model"] == model_name]
        diffs = subset["log_diff"].dropna().values
        sp_stats.probplot(diffs, dist="norm", plot=ax)
        ax.set_title(model_name, fontsize=10)
        ax.set_xlabel("Theoretical quantiles")
        ax.set_ylabel("Sample quantiles")

    # Hide unused axes
    for j in range(n_models, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Q-Q Plots of Log-Differences (Normal Probability Plots)", fontsize=13)
    fig.tight_layout()
    qq_path = FIG_DIR / "qq_plots_log_diff.png"
    fig.savefig(qq_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Saved: {qq_path.relative_to(PROJECT_ROOT)}")

    save_json(BA_DIR / "bland_altman_nonparametric.json", results)
    return results


# ============================================================================
# ANALYSIS 3b: Lin's Concordance Correlation Coefficient (CCC)
# ============================================================================
def analysis_3b(merged):
    """Lin's CCC per model + pooled with BCa bootstrap CIs."""
    print("\n=== Analysis 3b: Lin's CCC ===")
    results = {"per_model": {}, "pooled": {}, "timestamp": _timestamp()}

    def lins_ccc(x, y):
        """Compute Lin's CCC between two arrays."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        mask = ~(np.isnan(x) | np.isnan(y))
        x, y = x[mask], y[mask]
        n = len(x)
        if n < 3:
            return float("nan")

        mx, my = np.mean(x), np.mean(y)
        sx2, sy2 = np.var(x, ddof=1), np.var(y, ddof=1)
        sxy = np.sum((x - mx) * (y - my)) / (n - 1)

        denom = sx2 + sy2 + (mx - my) ** 2
        if denom == 0:
            return float("nan")
        return float(2 * sxy / denom)

    def _ccc_for_boot(log_est, log_ref):
        """Wrapper for bootstrap: takes two arrays."""
        return lins_ccc(log_est, log_ref)

    rng = np.random.default_rng(RNG_SEED)

    # Per model
    for model_name in sorted(merged["model"].unique()):
        subset = merged[merged["model"] == model_name].dropna(
            subset=["log_est", "log_ref"]
        )
        if len(subset) < 10:
            results["per_model"][model_name] = {"n": len(subset), "note": "too few"}
            continue

        x = subset["log_est"].values
        y = subset["log_ref"].values
        ccc_val = lins_ccc(x, y)

        # Bootstrap CI
        point, ci_lo, ci_hi, _ = bca_bootstrap_ci(
            (x, y), _ccc_for_boot, n_boot=N_BOOTSTRAP, rng=rng
        )

        # Also compute Pearson r and C_b (bias correction factor)
        r_pearson = float(np.corrcoef(x, y)[0, 1])
        c_b = ccc_val / r_pearson if abs(r_pearson) > 1e-12 else float("nan")

        results["per_model"][model_name] = {
            "n": len(subset),
            "ccc": ccc_val,
            "ccc_ci_95": [ci_lo, ci_hi],
            "pearson_r": r_pearson,
            "bias_correction_factor": c_b,
        }
        print(f"  {model_name}: CCC={ccc_val:.4f} [{ci_lo:.4f}, {ci_hi:.4f}], "
              f"r={r_pearson:.4f}, C_b={c_b:.4f}")

    # Pooled
    subset_all = merged.dropna(subset=["log_est", "log_ref"])
    x_all = subset_all["log_est"].values
    y_all = subset_all["log_ref"].values
    ccc_pooled = lins_ccc(x_all, y_all)
    point_p, ci_lo_p, ci_hi_p, _ = bca_bootstrap_ci(
        (x_all, y_all), _ccc_for_boot, n_boot=N_BOOTSTRAP, rng=rng
    )
    r_p = float(np.corrcoef(x_all, y_all)[0, 1])
    c_b_p = ccc_pooled / r_p if abs(r_p) > 1e-12 else float("nan")

    results["pooled"] = {
        "n": len(subset_all),
        "ccc": ccc_pooled,
        "ccc_ci_95": [ci_lo_p, ci_hi_p],
        "pearson_r": r_p,
        "bias_correction_factor": c_b_p,
    }
    print(f"  Pooled: CCC={ccc_pooled:.4f} [{ci_lo_p:.4f}, {ci_hi_p:.4f}]")

    save_json(CCC_DIR / "ccc_results.json", results)
    return results


# ============================================================================
# ANALYSIS 3c: Mixed-effects model (crossed random intercepts)
# ============================================================================
def analysis_3c(merged):
    """Mixed-effects model with random intercepts for pair_id and model."""
    print("\n=== Analysis 3c: Mixed-effects model ===")
    results = {"timestamp": _timestamp(), "scale": "signed ARR estimates"}

    try:
        from statsmodels.regression.mixed_linear_model import MixedLM
    except ImportError:
        print("  ERROR: statsmodels not available. Skipping.")
        results["error"] = "statsmodels not installed"
        save_json(MIXED_DIR / "mixed_model_results.json", results)
        return results

    df = merged[["arr_diff", "pair_id", "model"]].dropna().copy()
    n = len(df)
    if n < 50:
        results["error"] = f"too few observations (n={n})"
        save_json(MIXED_DIR / "mixed_model_results.json", results)
        return results

    print(f"  Fitting MixedLM: {n} observations, "
          f"{df['pair_id'].nunique()} pairs, {df['model'].nunique()} models")

    # Encode pair_id and model as categorical groups
    df["pair_id_str"] = df["pair_id"].astype(str)
    df["model_str"] = df["model"].astype(str)

    # Strategy: Fit two models for variance decomposition
    # Model A: random intercept for pair_id only -> gives pair variance
    # Model B: random intercept for pair_id + variance component for model
    try:
        # --- Model A: pair random intercept only ---
        print("  Fitting Model A (pair random intercept) ...")
        model_a = MixedLM.from_formula(
            "arr_diff ~ 1",
            groups="pair_id_str",
            data=df,
        )
        fit_a = model_a.fit(reml=True)

        # Extract pair variance from Model A
        cov_re = fit_a.cov_re
        if hasattr(cov_re, 'iloc'):
            pair_var = float(cov_re.iloc[0, 0])
        elif hasattr(cov_re, 'item'):
            pair_var = float(cov_re.item())
        elif isinstance(cov_re, (int, float, np.floating)):
            pair_var = float(cov_re)
        else:
            pair_var = float(np.array(cov_re).flatten()[0])

        resid_var_a = float(fit_a.scale)
        intercept_val = float(fit_a.fe_params.iloc[0])
        intercept_se = float(fit_a.bse_fe.iloc[0])
        intercept_p = float(fit_a.pvalues.iloc[0])

        print(f"  Model A: pair_var={pair_var:.4f}, resid={resid_var_a:.4f}, "
              f"intercept={intercept_val:.4f}")

        # --- Estimate model variance via ANOVA decomposition ---
        # Since MixedLM vc_formula can be tricky, compute model variance
        # component from a manual one-way ANOVA approach on pair-level residuals,
        # or more simply: estimate the between-model variance by comparing
        # Model A (pair-only) with the marginal variance after accounting for pair.
        #
        # Alternative: compute variance of model means of ARR differences, controlling
        # for pair effects.
        print("  Estimating model variance component ...")
        resid_var = resid_var_a

        # Method: compute mean ARR difference per model (after removing pair effects)
        # pair residuals from Model A
        pair_means = df.groupby("pair_id_str")["arr_diff"].mean()
        df["pair_mean"] = df["pair_id_str"].map(pair_means)
        df["pair_residual"] = df["arr_diff"] - df["pair_mean"]

        # Variance of model means of the pair-residuals
        model_means_of_resid = df.groupby("model_str")["pair_residual"].mean()
        # This is the between-model variance of residuals
        model_var = float(np.var(model_means_of_resid, ddof=1))

        # Adjust residual: subtract model variance from total residual
        # total within-pair variance = model_var + pure_residual
        pure_resid_var = max(resid_var_a - model_var, 0.001)
        resid_var = pure_resid_var

        print(f"  Model means of pair-residuals: {dict(model_means_of_resid)}")
        print(f"  Model variance component: {model_var:.6f}")

        total_var = pair_var + model_var + resid_var

        results["fixed_effects"] = {
            "intercept": intercept_val,
            "intercept_se": intercept_se,
            "intercept_pvalue": intercept_p,
        }
        results["variance_components"] = {
            "pair_variance": pair_var,
            "model_variance": model_var,
            "residual_variance": resid_var,
            "total_variance": total_var,
        }
        results["variance_proportions"] = {
            "pair_proportion": pair_var / total_var if total_var > 0 else None,
            "model_proportion": model_var / total_var if total_var > 0 else None,
            "residual_proportion": resid_var / total_var if total_var > 0 else None,
        }
        results["model_fit"] = {
            "n_observations": n,
            "n_pairs": df["pair_id"].nunique(),
            "n_models": df["model"].nunique(),
            "log_likelihood": float(fit_a.llf),
            "converged": fit_a.converged,
        }

        pair_pct = 100 * pair_var / total_var if total_var > 0 else 0
        model_pct = 100 * model_var / total_var if total_var > 0 else 0
        resid_pct = 100 * resid_var / total_var if total_var > 0 else 0
        print(f"  Variance decomposition:")
        print(f"    Pair:     {pair_var:.4f} ({pair_pct:.1f}%)")
        print(f"    Model:    {model_var:.4f} ({model_pct:.1f}%)")
        print(f"    Residual: {resid_var:.4f} ({resid_pct:.1f}%)")
        print(f"  Fixed intercept (mean bias): {intercept_val:.4f} "
              f"(p={intercept_p:.4f})")

    except Exception as e:
        err_msg = str(e)[:200]
        print(f"  MixedLM fitting failed: {err_msg}")
        results["error"] = err_msg

    save_json(MIXED_DIR / "mixed_model_results.json", results)
    return results


# ============================================================================
# ANALYSIS 3d: Deconfound confidence from rarity and tier
# ============================================================================
def analysis_3d(merged):
    """Regress |log_diff| ~ confidence + log(pubmed_hits) + tier."""
    print("\n=== Analysis 3d: Deconfound confidence ===")
    results = {"timestamp": _timestamp()}

    import statsmodels.api as sm

    df = merged[["log_diff", "confidence", "best_tier"]].copy()
    df["abs_log_diff"] = np.abs(df["log_diff"])

    # Try to load PubMed hit counts from rarity stratification
    rarity_path = ANALYSIS_DIR / "contamination" / "rarity_stratification.json"
    has_hits = False
    if rarity_path.exists():
        with open(rarity_path) as f:
            rarity_data = json.load(f)
        hit_counts = rarity_data.get("hit_counts", {})
        if hit_counts:
            # hit_counts is keyed by string index (row number in canonical pairs)
            # We need to map pair_id to hit count
            # The keys are string indices mapping to hit counts
            # We'll add hit count as a column if available
            # Since the hit_counts dict maps index -> count, we match by pair index
            if "pair_id" in merged.columns:
                pair_ids = sorted(merged["pair_id"].unique())
                # The hit_counts keys correspond to pair indices (1-based)
                hit_map = {}
                for k, v in hit_counts.items():
                    idx = int(k) - 1  # Convert to 0-based
                    if 0 <= idx < len(pair_ids):
                        hit_map[pair_ids[idx]] = max(v, 1)  # avoid log(0)

                df["pair_id"] = merged["pair_id"].values
                df["pubmed_hits"] = df["pair_id"].map(hit_map)
                df["log_pubmed_hits"] = np.log(df["pubmed_hits"].fillna(1).clip(lower=1))
                has_hits = df["pubmed_hits"].notna().sum() > 50
                print(f"  PubMed hit counts available for {df['pubmed_hits'].notna().sum()} rows")

    # Encode confidence as numeric: high=3, medium=2, low=1
    conf_map = {"high": 3, "medium": 2, "low": 1}
    df["confidence_num"] = df["confidence"].map(conf_map).fillna(2)
    df["tier_num"] = df["best_tier"].fillna(2)

    df_clean = df.dropna(subset=["abs_log_diff", "confidence_num", "tier_num"])
    if len(df_clean) < 20:
        results["error"] = f"too few observations (n={len(df_clean)})"
        save_json(SUB_DIR / "confidence_deconfounded.json", results)
        return results

    # Model 1: confidence only
    X1 = sm.add_constant(df_clean[["confidence_num"]])
    y = df_clean["abs_log_diff"]
    model1 = sm.OLS(y, X1).fit()

    results["model_confidence_only"] = {
        "n": len(df_clean),
        "r_squared": float(model1.rsquared),
        "adj_r_squared": float(model1.rsquared_adj),
        "confidence_coef": float(model1.params.get("confidence_num", 0)),
        "confidence_pvalue": float(model1.pvalues.get("confidence_num", 1)),
    }
    print(f"  Model 1 (confidence only): R2={model1.rsquared:.4f}, "
          f"coef={model1.params.get('confidence_num', 0):.4f}, "
          f"p={model1.pvalues.get('confidence_num', 1):.4f}")

    # Model 2: confidence + tier
    X2 = sm.add_constant(df_clean[["confidence_num", "tier_num"]])
    model2 = sm.OLS(y, X2).fit()

    results["model_confidence_tier"] = {
        "n": len(df_clean),
        "r_squared": float(model2.rsquared),
        "adj_r_squared": float(model2.rsquared_adj),
        "confidence_coef": float(model2.params.get("confidence_num", 0)),
        "confidence_pvalue": float(model2.pvalues.get("confidence_num", 1)),
        "tier_coef": float(model2.params.get("tier_num", 0)),
        "tier_pvalue": float(model2.pvalues.get("tier_num", 1)),
    }

    # Partial R2 for confidence after controlling for tier
    # partial R2 = (R2_full - R2_reduced) / (1 - R2_reduced)
    X_tier_only = sm.add_constant(df_clean[["tier_num"]])
    model_tier_only = sm.OLS(y, X_tier_only).fit()
    partial_r2_conf = (model2.rsquared - model_tier_only.rsquared) / (
        1 - model_tier_only.rsquared
    ) if model_tier_only.rsquared < 1 else 0
    results["partial_r2_confidence_after_tier"] = float(partial_r2_conf)
    print(f"  Model 2 (conf + tier): R2={model2.rsquared:.4f}, "
          f"partial R2(conf|tier)={partial_r2_conf:.4f}")

    # Model 3: full model with pubmed hits (if available)
    if has_hits:
        df_full = df_clean.dropna(subset=["log_pubmed_hits"])
        if len(df_full) > 30:
            X3 = sm.add_constant(
                df_full[["confidence_num", "tier_num", "log_pubmed_hits"]]
            )
            y3 = df_full["abs_log_diff"]
            model3 = sm.OLS(y3, X3).fit()

            # Partial R2 for confidence after controlling for tier + hits
            X_no_conf = sm.add_constant(df_full[["tier_num", "log_pubmed_hits"]])
            model_no_conf = sm.OLS(y3, X_no_conf).fit()
            partial_r2_full = (model3.rsquared - model_no_conf.rsquared) / (
                1 - model_no_conf.rsquared
            ) if model_no_conf.rsquared < 1 else 0

            results["model_full"] = {
                "n": len(df_full),
                "r_squared": float(model3.rsquared),
                "adj_r_squared": float(model3.rsquared_adj),
                "confidence_coef": float(model3.params.get("confidence_num", 0)),
                "confidence_pvalue": float(model3.pvalues.get("confidence_num", 1)),
                "tier_coef": float(model3.params.get("tier_num", 0)),
                "tier_pvalue": float(model3.pvalues.get("tier_num", 1)),
                "log_pubmed_hits_coef": float(model3.params.get("log_pubmed_hits", 0)),
                "log_pubmed_hits_pvalue": float(model3.pvalues.get("log_pubmed_hits", 1)),
            }
            results["partial_r2_confidence_after_tier_and_hits"] = float(partial_r2_full)
            print(f"  Model 3 (full): R2={model3.rsquared:.4f}, "
                  f"partial R2(conf|tier+hits)={partial_r2_full:.4f}")
    else:
        print("  PubMed hit counts not available; skipping full model.")

    save_json(SUB_DIR / "confidence_deconfounded.json", results)
    return results


# ============================================================================
# ANALYSIS 3e: Kappa sensitivity to category boundaries
# ============================================================================
def analysis_3e(merged):
    """Compute quadratic-weighted kappa under alternative binning schemes."""
    print("\n=== Analysis 3e: Kappa sensitivity ===")
    results = {"schemes": {}, "timestamp": _timestamp()}

    # Define binning schemes
    # Scheme 0 (current): 5 categories from 07_analysis
    schemes = {
        "original_5cat": {
            "bins": NNT_CATEGORIES_ORIG,
            "labels": CATEGORY_LABELS_ORIG,
            "description": "Original 5-category (1, 2-4, 5-9, 10-19, 20+)",
        },
        "alt1_3cat": {
            "bins": [
                (1, 11, "strong"),
                (11, 51, "moderate"),
                (51, float("inf"), "weak"),
            ],
            "labels": ["strong", "moderate", "weak"],
            "description": "3-category (1-10, 11-50, 51+)",
        },
        "alt2_4cat": {
            "bins": [
                (1, 6, "very_strong"),
                (6, 21, "strong"),
                (21, 101, "moderate"),
                (101, float("inf"), "weak"),
            ],
            "labels": ["very_strong", "strong", "moderate", "weak"],
            "description": "4-category (1-5, 6-20, 21-100, 101+)",
        },
    }

    # Scheme 3: Quartile-based (data-driven)
    ref_nnts = merged["ref_nnt"].dropna().values
    ref_nnts = ref_nnts[ref_nnts > 0]
    q25, q50, q75 = np.percentile(ref_nnts, [25, 50, 75])
    schemes["quartile_based"] = {
        "bins": [
            (0, q25, "Q1"),
            (q25, q50, "Q2"),
            (q50, q75, "Q3"),
            (q75, float("inf"), "Q4"),
        ],
        "labels": ["Q1", "Q2", "Q3", "Q4"],
        "description": f"Quartile-based (Q1<{q25:.0f}, Q2<{q50:.0f}, Q3<{q75:.0f}, Q4>={q75:.0f})",
    }

    for scheme_name, scheme in schemes.items():
        bins = scheme["bins"]
        labels = scheme["labels"]
        n_cats = len(labels)

        # Categorize
        ref_cats = np.array([nnt_to_category_idx(v, bins)
                             for v in merged["ref_nnt"].values])
        est_cats = np.array([nnt_to_category_idx(v, bins)
                             for v in merged["nnt_estimate"].values])

        scheme_results = {
            "description": scheme["description"],
            "n_categories": n_cats,
            "category_labels": labels,
            "per_model": {},
            "pooled": {},
        }

        # Per model
        models = sorted(merged["model"].unique())
        for model_name in models:
            mask = merged["model"].values == model_name
            if mask.sum() < 5:
                continue
            kw = quadratic_weighted_kappa(ref_cats[mask], est_cats[mask], n_cats)
            exact = float(np.mean(ref_cats[mask] == est_cats[mask]))
            scheme_results["per_model"][model_name] = {
                "n": int(mask.sum()),
                "kappa_quadratic_weighted": kw,
                "exact_agreement": exact,
            }

        # Pooled
        kw_pooled = quadratic_weighted_kappa(ref_cats, est_cats, n_cats)
        exact_pooled = float(np.mean(ref_cats == est_cats))
        scheme_results["pooled"] = {
            "n": len(ref_cats),
            "kappa_quadratic_weighted": kw_pooled,
            "exact_agreement": exact_pooled,
        }

        results["schemes"][scheme_name] = scheme_results
        print(f"  {scheme_name}: pooled kappa={kw_pooled:.4f}, "
              f"exact={exact_pooled:.1%} ({n_cats} categories)")

    # Quartile boundaries
    results["quartile_boundaries"] = {
        "q25": float(q25), "q50": float(q50), "q75": float(q75),
    }

    save_json(KAPPA_DIR / "kappa_sensitivity.json", results)
    return results


# ============================================================================
# ANALYSIS 3f: Bootstrap CIs on key metrics
# ============================================================================
def analysis_3f(merged):
    """BCa bootstrap CIs on mean log-diff, pooled kappa, direction agreement,
    and Spearman rho -- per model and pooled."""
    print("\n=== Analysis 3f: Bootstrap CIs ===")
    results = {"per_model": {}, "pooled": {}, "timestamp": _timestamp()}
    rng = np.random.default_rng(RNG_SEED)

    def _mean_log_diff(diffs):
        return float(np.mean(diffs))

    def _spearman_rho(log_est, log_ref):
        if len(log_est) < 3:
            return float("nan")
        rho, _ = sp_stats.spearmanr(log_est, log_ref)
        return float(rho)

    def _direction_agreement(dir_agree):
        return float(np.mean(dir_agree))

    def _kappa_from_arrays(ref_nnt, est_nnt):
        """Compute pooled kappa from NNT arrays using original bins."""
        n_cats = len(CATEGORY_LABELS_ORIG)
        ref_cats = np.array([nnt_to_category_idx(v, NNT_CATEGORIES_ORIG) for v in ref_nnt])
        est_cats = np.array([nnt_to_category_idx(v, NNT_CATEGORIES_ORIG) for v in est_nnt])
        return quadratic_weighted_kappa(ref_cats, est_cats, n_cats)

    # Per model
    for model_name in sorted(merged["model"].unique()):
        subset = merged[merged["model"] == model_name].copy()
        n = len(subset)
        if n < 10:
            results["per_model"][model_name] = {"n": n, "note": "too few"}
            continue

        print(f"  Bootstrapping {model_name} (n={n}) ...")

        # Mean log-diff (bias)
        diffs = subset["log_diff"].values
        pt_bias, lo_bias, hi_bias, _ = bca_bootstrap_ci(
            diffs, _mean_log_diff, n_boot=N_BOOTSTRAP, rng=rng
        )

        # Spearman rho
        le = subset["log_est"].values
        lr = subset["log_ref"].values
        pt_rho, lo_rho, hi_rho, _ = bca_bootstrap_ci(
            (le, lr), _spearman_rho, n_boot=N_BOOTSTRAP, rng=rng
        )

        # Direction agreement
        da = subset["direction_agree"].astype(float).values
        pt_da, lo_da, hi_da, _ = bca_bootstrap_ci(
            da, _direction_agreement, n_boot=N_BOOTSTRAP, rng=rng
        )

        # Kappa
        rn = subset["ref_nnt"].values
        en = subset["nnt_estimate"].values
        pt_kappa, lo_kappa, hi_kappa, _ = bca_bootstrap_ci(
            (rn, en), _kappa_from_arrays, n_boot=N_BOOTSTRAP, rng=rng
        )

        results["per_model"][model_name] = {
            "n": n,
            "mean_log_diff": {"point": pt_bias, "ci_95": [lo_bias, hi_bias]},
            "spearman_rho": {"point": pt_rho, "ci_95": [lo_rho, hi_rho]},
            "direction_agreement": {"point": pt_da, "ci_95": [lo_da, hi_da]},
            "kappa_quadratic_weighted": {"point": pt_kappa, "ci_95": [lo_kappa, hi_kappa]},
        }
        print(f"    bias={pt_bias:.4f} [{lo_bias:.4f},{hi_bias:.4f}], "
              f"rho={pt_rho:.4f}, dir_agree={pt_da:.3f}, kappa={pt_kappa:.4f}")

    # Pooled
    print(f"  Bootstrapping pooled (n={len(merged)}) ...")
    diffs_all = merged["log_diff"].values
    pt_b, lo_b, hi_b, _ = bca_bootstrap_ci(
        diffs_all, _mean_log_diff, n_boot=N_BOOTSTRAP, rng=rng
    )

    le_all = merged["log_est"].values
    lr_all = merged["log_ref"].values
    pt_r, lo_r, hi_r, _ = bca_bootstrap_ci(
        (le_all, lr_all), _spearman_rho, n_boot=N_BOOTSTRAP, rng=rng
    )

    da_all = merged["direction_agree"].astype(float).values
    pt_d, lo_d, hi_d, _ = bca_bootstrap_ci(
        da_all, _direction_agreement, n_boot=N_BOOTSTRAP, rng=rng
    )

    rn_all = merged["ref_nnt"].values
    en_all = merged["nnt_estimate"].values
    pt_k, lo_k, hi_k, _ = bca_bootstrap_ci(
        (rn_all, en_all), _kappa_from_arrays, n_boot=N_BOOTSTRAP, rng=rng
    )

    results["pooled"] = {
        "n": len(merged),
        "mean_log_diff": {"point": pt_b, "ci_95": [lo_b, hi_b]},
        "spearman_rho": {"point": pt_r, "ci_95": [lo_r, hi_r]},
        "direction_agreement": {"point": pt_d, "ci_95": [lo_d, hi_d]},
        "kappa_quadratic_weighted": {"point": pt_k, "ci_95": [lo_k, hi_k]},
    }
    print(f"    pooled: bias={pt_b:.4f}, rho={pt_r:.4f}, "
          f"dir_agree={pt_d:.3f}, kappa={pt_k:.4f}")

    save_json(ANALYSIS_DIR / "bootstrap_cis.json", results)
    return results


# ============================================================================
# ANALYSIS 3g: Deming regression (Orthogonal Distance Regression)
# ============================================================================
def analysis_3g(merged):
    """Deming regression via scipy.odr (lambda=1, equal error variances)."""
    print("\n=== Analysis 3g: Deming regression ===")
    results = {"per_model": {}, "pooled": {}, "timestamp": _timestamp()}

    # Load existing OLS calibration for comparison
    cal_path = CAL_DIR / "calibration_results.json"
    ols_results = {}
    if cal_path.exists():
        with open(cal_path) as f:
            ols_results = json.load(f)

    def _fit_deming(x, y, label):
        """Fit Deming regression (ODR with equal variances)."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        mask = ~(np.isnan(x) | np.isnan(y))
        x, y = x[mask], y[mask]
        n = len(x)
        if n < 10:
            return {"n": n, "note": "too few observations"}

        # Define linear model for ODR
        def linear_func(B, x_val):
            return B[0] + B[1] * x_val

        linear_model = odr.Model(linear_func)
        data = odr.RealData(x, y)

        # Initial guess from OLS
        slope_init = np.cov(y, x)[0, 1] / np.var(x) if np.var(x) > 0 else 1.0
        intercept_init = np.mean(y) - slope_init * np.mean(x)

        odr_fit = odr.ODR(data, linear_model, beta0=[intercept_init, slope_init])
        output = odr_fit.run()

        intercept = float(output.beta[0])
        slope = float(output.beta[1])
        intercept_se = float(output.sd_beta[0])
        slope_se = float(output.sd_beta[1])

        # 95% CI for slope (using t-distribution)
        t_crit = sp_stats.t.ppf(0.975, df=n - 2)
        slope_ci = [slope - t_crit * slope_se, slope + t_crit * slope_se]
        intercept_ci = [intercept - t_crit * intercept_se,
                        intercept + t_crit * intercept_se]

        # Test slope = 1 (no proportional bias)
        t_slope_1 = (slope - 1.0) / slope_se if slope_se > 0 else float("inf")
        p_slope_1 = 2 * sp_stats.t.sf(abs(t_slope_1), df=n - 2)

        return {
            "n": n,
            "intercept": intercept,
            "intercept_se": intercept_se,
            "intercept_ci_95": intercept_ci,
            "slope": slope,
            "slope_se": slope_se,
            "slope_ci_95": slope_ci,
            "test_slope_eq_1": {
                "t_stat": float(t_slope_1),
                "p_value": float(p_slope_1),
            },
            "residual_variance": float(output.res_var) if hasattr(output, 'res_var') else None,
        }

    # Per model
    for model_name in sorted(merged["model"].unique()):
        subset = merged[merged["model"] == model_name].dropna(
            subset=["log_ref", "log_est"]
        )
        res = _fit_deming(subset["log_ref"].values, subset["log_est"].values,
                          model_name)

        # Compare with OLS
        ols_model = ols_results.get("per_model", {}).get(model_name, {})
        if ols_model:
            res["ols_comparison"] = {
                "ols_slope": ols_model.get("slope"),
                "ols_intercept": ols_model.get("intercept"),
                "slope_difference": (res.get("slope", 0) or 0) - (ols_model.get("slope", 0) or 0),
            }

        results["per_model"][model_name] = res
        s = res.get("slope", "N/A")
        i = res.get("intercept", "N/A")
        if isinstance(s, float):
            print(f"  {model_name}: slope={s:.4f}, intercept={i:.4f}")
        else:
            print(f"  {model_name}: {res.get('note', 'N/A')}")

    # Pooled
    subset_all = merged.dropna(subset=["log_ref", "log_est"])
    res_pooled = _fit_deming(subset_all["log_ref"].values,
                             subset_all["log_est"].values, "pooled")
    ols_pooled = ols_results.get("pooled", {})
    if ols_pooled:
        res_pooled["ols_comparison"] = {
            "ols_slope": ols_pooled.get("slope"),
            "ols_intercept": ols_pooled.get("intercept"),
            "slope_difference": (res_pooled.get("slope", 0) or 0) - (ols_pooled.get("slope", 0) or 0),
        }
    results["pooled"] = res_pooled
    print(f"  Pooled: slope={res_pooled.get('slope', 'N/A'):.4f}, "
          f"intercept={res_pooled.get('intercept', 'N/A'):.4f}")

    save_json(CAL_DIR / "deming_results.json", results)
    return results


# ============================================================================
# ANALYSIS 3h: Holm-Bonferroni correction on between-model comparisons
# ============================================================================
def analysis_3h(merged):
    """Collect p-values from between-model comparisons and apply Holm-Bonferroni."""
    print("\n=== Analysis 3h: Holm-Bonferroni correction ===")
    results = {"timestamp": _timestamp()}

    # Load existing between-model comparisons
    bmc_path = BA_DIR / "between_model_comparisons.json"
    if not bmc_path.exists():
        print("  ERROR: between_model_comparisons.json not found.")
        results["error"] = "between_model_comparisons.json not found"
        save_json(ANALYSIS_DIR / "multiple_testing_correction.json", results)
        return results

    with open(bmc_path) as f:
        bmc = json.load(f)

    # Collect all p-values
    pval_records = []

    # Pairwise bias tests
    for key, data in bmc.get("pairwise", {}).items():
        if "paired_t_pvalue" in data and data["paired_t_pvalue"] is not None:
            pval_records.append({
                "comparison": key,
                "test": "paired_t_bias",
                "p_value": data["paired_t_pvalue"],
            })
        pm = data.get("pitman_morgan", {})
        if "p_value" in pm and pm["p_value"] is not None:
            pval_records.append({
                "comparison": key,
                "test": "pitman_morgan_variance",
                "p_value": pm["p_value"],
            })

    # Cross-vendor tests
    for key, data in bmc.get("cross_vendor", {}).items():
        if "paired_t_pvalue" in data and data["paired_t_pvalue"] is not None:
            pval_records.append({
                "comparison": f"vendor: {key}",
                "test": "paired_t_bias",
                "p_value": data["paired_t_pvalue"],
            })
        pm = data.get("pitman_morgan", {})
        if "p_value" in pm and pm["p_value"] is not None:
            pval_records.append({
                "comparison": f"vendor: {key}",
                "test": "pitman_morgan_variance",
                "p_value": pm["p_value"],
            })

    if not pval_records:
        results["error"] = "No p-values found in between-model comparisons"
        save_json(ANALYSIS_DIR / "multiple_testing_correction.json", results)
        return results

    # Sort by p-value for Holm-Bonferroni
    pval_records.sort(key=lambda x: x["p_value"])
    m = len(pval_records)

    # Apply Holm-Bonferroni
    alpha = 0.05
    for rank, rec in enumerate(pval_records, start=1):
        adjusted_alpha = alpha / (m - rank + 1)
        rec["rank"] = rank
        rec["holm_adjusted_alpha"] = adjusted_alpha
        rec["significant_before_correction"] = rec["p_value"] < alpha
        rec["significant_after_holm"] = rec["p_value"] < adjusted_alpha

    # Also compute Bonferroni-adjusted p-values
    for rec in pval_records:
        rec["bonferroni_p"] = min(rec["p_value"] * m, 1.0)

    # Summary
    n_sig_before = sum(1 for r in pval_records if r["significant_before_correction"])
    n_sig_after = sum(1 for r in pval_records if r["significant_after_holm"])

    results["n_tests"] = m
    results["alpha"] = alpha
    results["n_significant_before_correction"] = n_sig_before
    results["n_significant_after_holm_bonferroni"] = n_sig_after
    results["tests"] = pval_records

    print(f"  {m} total tests")
    print(f"  Significant before correction: {n_sig_before}/{m}")
    print(f"  Significant after Holm-Bonferroni: {n_sig_after}/{m}")

    # Print which remain significant
    for rec in pval_records:
        if rec["significant_after_holm"]:
            print(f"    SIGNIFICANT: {rec['comparison']} ({rec['test']}): "
                  f"p={rec['p_value']:.6f}")

    save_json(ANALYSIS_DIR / "multiple_testing_correction.json", results)
    return results


# ============================================================================
# ANALYSIS 3i: Harm subgroup bootstrap CIs
# ============================================================================
def analysis_3i(merged):
    """Bootstrap CIs for the harm-direction subgroup."""
    print("\n=== Analysis 3i: Harm subgroup bootstrap CIs ===")
    results = {"timestamp": _timestamp()}

    # Filter harm estimates (using LLM's direction call)
    harm_mask = merged["est_dir_lower"] == "harm"
    harm_df = merged[harm_mask].copy()
    n_harm = len(harm_df)

    print(f"  Harm estimates: n={n_harm}")
    if n_harm < 10:
        results["error"] = f"too few harm estimates (n={n_harm})"
        save_json(SUB_DIR / "harm_subgroup_cis.json", results)
        return results

    rng = np.random.default_rng(RNG_SEED)

    def _mean_log_diff(diffs):
        return float(np.mean(diffs))

    def _direction_agreement(da):
        return float(np.mean(da))

    def _kappa_from_arrays(ref_nnt, est_nnt):
        n_cats = len(CATEGORY_LABELS_ORIG)
        rc = np.array([nnt_to_category_idx(v, NNT_CATEGORIES_ORIG) for v in ref_nnt])
        ec = np.array([nnt_to_category_idx(v, NNT_CATEGORIES_ORIG) for v in est_nnt])
        return quadratic_weighted_kappa(rc, ec, n_cats)

    # Bias
    diffs = harm_df["log_diff"].values
    pt_b, lo_b, hi_b, _ = bca_bootstrap_ci(diffs, _mean_log_diff,
                                             n_boot=N_BOOTSTRAP, rng=rng)

    # Direction agreement
    da = harm_df["direction_agree"].astype(float).values
    pt_d, lo_d, hi_d, _ = bca_bootstrap_ci(da, _direction_agreement,
                                             n_boot=N_BOOTSTRAP, rng=rng)

    # Kappa
    rn = harm_df["ref_nnt"].values
    en = harm_df["nnt_estimate"].values
    pt_k, lo_k, hi_k, _ = bca_bootstrap_ci((rn, en), _kappa_from_arrays,
                                             n_boot=N_BOOTSTRAP, rng=rng)

    results["n"] = n_harm
    results["n_unique_pairs"] = int(harm_df["pair_id"].nunique())
    results["n_models"] = int(harm_df["model"].nunique())
    results["mean_log_diff"] = {"point": pt_b, "ci_95": [lo_b, hi_b]}
    results["direction_agreement"] = {"point": pt_d, "ci_95": [lo_d, hi_d]}
    results["kappa_quadratic_weighted"] = {"point": pt_k, "ci_95": [lo_k, hi_k]}
    results["mult_bias"] = float(np.exp(pt_b))

    # Per-model breakdown
    results["per_model"] = {}
    for model_name in sorted(harm_df["model"].unique()):
        sub = harm_df[harm_df["model"] == model_name]
        if len(sub) < 5:
            results["per_model"][model_name] = {"n": len(sub), "note": "too few"}
            continue
        results["per_model"][model_name] = {
            "n": len(sub),
            "mean_log_diff": float(np.mean(sub["log_diff"])),
            "sd_log_diff": float(np.std(sub["log_diff"], ddof=1)),
            "mult_bias": float(np.exp(np.mean(sub["log_diff"]))),
            "direction_agreement": float(sub["direction_agree"].mean()),
        }

    print(f"  Harm subgroup: bias={pt_b:.4f} [{lo_b:.4f},{hi_b:.4f}], "
          f"dir_agree={pt_d:.3f} [{lo_d:.3f},{hi_d:.3f}], "
          f"kappa={pt_k:.4f} [{lo_k:.4f},{hi_k:.4f}]")

    save_json(SUB_DIR / "harm_subgroup_cis.json", results)
    return results


# ============================================================================
# ANALYSIS 3j: Extreme discrepancy analysis
# ============================================================================
def analysis_3j(merged):
    """Identify and characterize top 5% most extreme ARR differences."""
    print("\n=== Analysis 3j: Extreme discrepancy analysis ===")
    results = {"timestamp": _timestamp()}

    abs_diffs = np.abs(merged["arr_diff"].values) * 100.0
    threshold_pct = 95
    threshold = float(np.percentile(abs_diffs, threshold_pct))
    extreme_mask = abs_diffs >= threshold
    n_extreme = int(extreme_mask.sum())

    extreme_df = merged[extreme_mask].copy()
    extreme_df["abs_arr_diff_pp"] = np.abs(extreme_df["arr_diff"]) * 100.0
    extreme_df = extreme_df.sort_values("abs_arr_diff_pp", ascending=False)

    results["threshold_percentile"] = threshold_pct
    results["threshold_abs_arr_pp"] = threshold
    results["n_extreme"] = n_extreme
    results["n_total"] = len(merged)
    results["pct_extreme"] = float(n_extreme / len(merged) * 100)

    # Characterize by model
    model_counts = extreme_df["model"].value_counts().to_dict()
    model_expected = {}
    for model_name in merged["model"].unique():
        n_model = int((merged["model"] == model_name).sum())
        expected = n_model * (100 - threshold_pct) / 100.0
        model_expected[model_name] = {
            "n_extreme": int(model_counts.get(model_name, 0)),
            "n_total": n_model,
            "expected": float(expected),
            "ratio": float(model_counts.get(model_name, 0) / expected) if expected > 0 else None,
        }
    results["by_model"] = model_expected

    # Characterize by tier
    tier_counts = extreme_df["tier_label"].value_counts().to_dict()
    tier_total = merged["tier_label"].value_counts().to_dict()
    results["by_tier"] = {
        tier: {
            "n_extreme": int(tier_counts.get(tier, 0)),
            "n_total": int(tier_total.get(tier, 0)),
            "pct_extreme": float(tier_counts.get(tier, 0) / tier_total.get(tier, 1) * 100),
        }
        for tier in sorted(set(list(tier_counts.keys()) + list(tier_total.keys())))
    }

    # Characterize by direction
    dir_counts = extreme_df["est_dir_lower"].value_counts().to_dict()
    dir_total = merged["est_dir_lower"].value_counts().to_dict()
    results["by_direction"] = {
        d: {
            "n_extreme": int(dir_counts.get(d, 0)),
            "n_total": int(dir_total.get(d, 0)),
            "pct_extreme": float(dir_counts.get(d, 0) / dir_total.get(d, 1) * 100),
        }
        for d in sorted(set(list(dir_counts.keys()) + list(dir_total.keys())))
    }

    # Characterize by domain
    if "condition_category" in extreme_df.columns:
        domain_counts = extreme_df["condition_category"].value_counts().head(10).to_dict()
        domain_total = merged["condition_category"].value_counts().to_dict()
        results["by_domain"] = {
            d: {
                "n_extreme": int(domain_counts.get(d, 0)),
                "n_total": int(domain_total.get(d, 0)),
                "pct_extreme": float(domain_counts.get(d, 0) / max(domain_total.get(d, 1), 1) * 100),
            }
            for d in sorted(domain_counts.keys())
        }

    # Top 20 most extreme individual estimates
    top_records = []
    for _, row in extreme_df.head(20).iterrows():
        top_records.append({
            "intervention": str(row.get("intervention", "")),
            "condition": str(row.get("condition", "")),
            "model": str(row.get("model", "")),
            "nnt_estimate": float(row.get("nnt_estimate", 0)),
            "ref_nnt": float(row.get("ref_nnt", 0)),
            "arr_diff_pp": float(row.get("arr_diff", 0) * 100.0),
            "abs_arr_diff_pp": float(row.get("abs_arr_diff_pp", 0)),
            "direction_est": str(row.get("est_dir_lower", "")),
            "direction_ref": str(row.get("ref_dir_lower", "")),
            "tier": str(row.get("tier_label", "")),
            "domain": str(row.get("condition_category", "")),
            "confidence": str(row.get("confidence", "")),
        })
    results["top_20_extreme"] = top_records

    # Over- vs under-estimation pattern
    extreme_overest = int((extreme_df["arr_diff"] > 0).sum())
    extreme_underest = int((extreme_df["arr_diff"] < 0).sum())
    results["overestimate_vs_underestimate"] = {
        "n_overestimate": extreme_overest,
        "n_underestimate": extreme_underest,
        "ratio": float(extreme_overest / max(extreme_underest, 1)),
    }

    print(f"  Threshold: |ARR error| >= {threshold:.3f} pp")
    print(f"  Extreme estimates: {n_extreme}/{len(merged)} ({n_extreme/len(merged)*100:.1f}%)")
    print(f"  Over/Under: {extreme_overest}/{extreme_underest}")

    # Print model distribution
    for model_name in sorted(model_expected.keys()):
        me = model_expected[model_name]
        print(f"    {model_name}: {me['n_extreme']} extreme "
              f"(expected {me['expected']:.0f}, ratio={me.get('ratio', 0):.2f})")

    save_json(ANALYSIS_DIR / "extreme_discrepancies.json", results)
    return results


# ============================================================================
# ANALYSIS 3k: ICC across 4 full-coverage models
# ============================================================================
def analysis_3k(merged):
    """ICC(2,1) and ICC(2,k) across the 4 full-coverage models."""
    print("\n=== Analysis 3k: ICC ===")
    results = {"timestamp": _timestamp()}

    # Filter to full-coverage models only
    fc_models = FULL_COVERAGE_MODELS
    fc_df = merged[merged["model"].isin(fc_models)].copy()

    # Pivot: pair_id x model -> signed ARR estimates for ICC.
    pivot = fc_df.pivot_table(
        index="pair_id",
        columns="model",
        values="arr_estimate_signed",
        aggfunc="first",
    )

    # Only keep pairs where ALL 4 models responded
    present_models = [m for m in fc_models if m in pivot.columns]
    k = len(present_models)
    if k < 2:
        results["error"] = f"fewer than 2 full-coverage models found ({k})"
        save_json(ICC_DIR / "icc_results.json", results)
        return results

    pivot_complete = pivot[present_models].dropna()
    n = len(pivot_complete)
    print(f"  {n} pairs with all {k} models responding")

    if n < 10:
        results["error"] = f"too few complete cases (n={n})"
        save_json(ICC_DIR / "icc_results.json", results)
        return results

    # Compute ICC using Shrout & Fleiss (1979) formulas
    # ICC(2,1) and ICC(2,k) -- two-way random, consistency
    Y = pivot_complete.values  # n x k matrix

    grand_mean = np.mean(Y)
    row_means = np.mean(Y, axis=1)  # subject means
    col_means = np.mean(Y, axis=0)  # rater means

    # Sum of squares
    SS_total = np.sum((Y - grand_mean) ** 2)
    SS_rows = k * np.sum((row_means - grand_mean) ** 2)      # BMS (between subjects)
    SS_cols = n * np.sum((col_means - grand_mean) ** 2)      # JMS (between raters)
    SS_error = SS_total - SS_rows - SS_cols                   # EMS (residual)

    # Mean squares
    df_rows = n - 1
    df_cols = k - 1
    df_error = (n - 1) * (k - 1)

    BMS = SS_rows / df_rows if df_rows > 0 else 0  # Between-subjects MS
    JMS = SS_cols / df_cols if df_cols > 0 else 0   # Between-raters (judges) MS
    EMS = SS_error / df_error if df_error > 0 else 0  # Error MS

    # ICC(2,1) -- single measures, random raters
    # ICC(2,1) = (BMS - EMS) / (BMS + (k-1)*EMS + k*(JMS - EMS)/n)
    denom_21 = BMS + (k - 1) * EMS + k * (JMS - EMS) / n
    icc_2_1 = (BMS - EMS) / denom_21 if denom_21 != 0 else float("nan")

    # ICC(2,k) -- average measures, random raters
    # ICC(2,k) = (BMS - EMS) / (BMS + (JMS - EMS)/n)
    denom_2k = BMS + (JMS - EMS) / n
    icc_2_k = (BMS - EMS) / denom_2k if denom_2k != 0 else float("nan")

    # F-test for ICC(2,1)
    F_stat = BMS / EMS if EMS > 0 else float("inf")
    F_p = 1 - sp_stats.f.cdf(F_stat, df_rows, df_error) if df_error > 0 else float("nan")

    # 95% CI for ICC(2,1) using Shrout & Fleiss formulas
    # (approximate F-based confidence intervals)
    F_L = F_stat / sp_stats.f.ppf(0.975, df_rows, df_error) if df_error > 0 else 0
    F_U = F_stat * sp_stats.f.ppf(0.975, df_error, df_rows) if df_rows > 0 else 0

    # For ICC(2,1):
    # CI lower = (F_L - 1) / (F_L + (k-1) + k*(JMS/BMS - 1)/n)
    # CI upper = (F_U - 1) / (F_U + (k-1) + k*(JMS/BMS - 1)/n)
    jms_over_bms = JMS / BMS if BMS > 0 else 0
    ci_lo_denom = F_L + (k - 1) + k * (jms_over_bms - 1) / n
    ci_hi_denom = F_U + (k - 1) + k * (jms_over_bms - 1) / n
    icc_21_ci_lo = (F_L - 1) / ci_lo_denom if ci_lo_denom != 0 else float("nan")
    icc_21_ci_hi = (F_U - 1) / ci_hi_denom if ci_hi_denom != 0 else float("nan")

    results["n_subjects"] = n
    results["n_raters"] = k
    results["models_used"] = present_models
    results["icc_2_1"] = {
        "value": float(icc_2_1),
        "ci_95": [float(icc_21_ci_lo), float(icc_21_ci_hi)],
        "description": "ICC(2,1) - single measures, two-way random, signed ARR estimates",
        "f_stat": float(F_stat),
        "f_p_value": float(F_p),
    }
    results["icc_2_k"] = {
        "value": float(icc_2_k),
        "ci_95_note": "derived from ICC(2,1) CI via Spearman-Brown",
        "description": f"ICC(2,{k}) - average of {k} measures, two-way random, signed ARR estimates",
    }

    # Spearman-Brown prophecy for ICC(2,k) CI
    def _sb(icc1, k_val):
        return k_val * icc1 / (1 + (k_val - 1) * icc1) if (1 + (k_val - 1) * icc1) != 0 else float("nan")

    icc_2k_ci_lo = _sb(icc_21_ci_lo, k)
    icc_2k_ci_hi = _sb(icc_21_ci_hi, k)
    results["icc_2_k"]["ci_95"] = [float(icc_2k_ci_lo), float(icc_2k_ci_hi)]

    results["anova_table"] = {
        "BMS": float(BMS),
        "JMS": float(JMS),
        "EMS": float(EMS),
        "SS_subjects": float(SS_rows),
        "SS_raters": float(SS_cols),
        "SS_error": float(SS_error),
        "SS_total": float(SS_total),
        "df_subjects": int(df_rows),
        "df_raters": int(df_cols),
        "df_error": int(df_error),
    }

    print(f"  ICC(2,1) = {icc_2_1:.4f} [{icc_21_ci_lo:.4f}, {icc_21_ci_hi:.4f}]")
    print(f"  ICC(2,{k}) = {icc_2_k:.4f} [{icc_2k_ci_lo:.4f}, {icc_2k_ci_hi:.4f}]")
    print(f"  F({df_rows},{df_error}) = {F_stat:.2f}, p = {F_p:.2e}")

    # Also compute ICC on ARR differences (agreement on deviation from reference)
    pivot_diff = fc_df.pivot_table(
        index="pair_id", columns="model", values="arr_diff", aggfunc="first",
    )
    pivot_diff_complete = pivot_diff[present_models].dropna()
    if len(pivot_diff_complete) >= 10:
        Y_diff = pivot_diff_complete.values
        gm_d = np.mean(Y_diff)
        rm_d = np.mean(Y_diff, axis=1)
        cm_d = np.mean(Y_diff, axis=0)
        SS_r_d = k * np.sum((rm_d - gm_d) ** 2)
        SS_c_d = n * np.sum((cm_d - gm_d) ** 2)
        SS_t_d = np.sum((Y_diff - gm_d) ** 2)
        SS_e_d = SS_t_d - SS_r_d - SS_c_d
        BMS_d = SS_r_d / df_rows if df_rows > 0 else 0
        JMS_d = SS_c_d / df_cols if df_cols > 0 else 0
        EMS_d = SS_e_d / df_error if df_error > 0 else 0
        denom_d = BMS_d + (k - 1) * EMS_d + k * (JMS_d - EMS_d) / n
        icc_diff = (BMS_d - EMS_d) / denom_d if denom_d != 0 else float("nan")
        results["icc_on_arr_diff"] = {
            "value": float(icc_diff),
            "description": "ICC(2,1) on signed ARR differences (agreement on errors)",
        }
        print(f"  ICC(2,1) on ARR difference = {icc_diff:.4f}")

    save_json(ICC_DIR / "icc_results.json", results)
    return results


# ============================================================================
# Helper
# ============================================================================
def _timestamp():
    return datetime.now(timezone.utc).isoformat()


# ============================================================================
# Main
# ============================================================================
ANALYSIS_MAP = {
    "3a": ("Non-parametric LoA + Q-Q plots", analysis_3a),
    "3b": ("Lin's CCC", analysis_3b),
    "3c": ("Mixed-effects model", analysis_3c),
    "3d": ("Deconfound confidence", analysis_3d),
    "3e": ("Kappa sensitivity", analysis_3e),
    "3f": ("Bootstrap CIs", analysis_3f),
    "3g": ("Deming regression", analysis_3g),
    "3h": ("Holm-Bonferroni correction", analysis_3h),
    "3i": ("Harm subgroup CIs", analysis_3i),
    "3j": ("Extreme discrepancy analysis", analysis_3j),
    "3k": ("ICC", analysis_3k),
}


def main():
    parser = argparse.ArgumentParser(
        description="Statistical upgrades for NNT paper revision"
    )
    parser.add_argument(
        "--analysis",
        type=str,
        default=None,
        help="Comma-separated list of analyses to run (e.g. 3a,3b,3c). "
             "Default: run all.",
    )
    args = parser.parse_args()

    # Determine which analyses to run
    if args.analysis:
        requested = [a.strip() for a in args.analysis.split(",")]
        invalid = [a for a in requested if a not in ANALYSIS_MAP]
        if invalid:
            print(f"ERROR: Unknown analysis IDs: {', '.join(invalid)}")
            print(f"Valid IDs: {', '.join(sorted(ANALYSIS_MAP.keys()))}")
            sys.exit(1)
        to_run = requested
    else:
        to_run = sorted(ANALYSIS_MAP.keys())

    print(f"Analyses to run: {', '.join(to_run)}")
    print(f"{'=' * 60}")

    # Load data once
    merged = load_merged_estimates()

    # Run analyses
    all_results = {}
    for analysis_id in to_run:
        name, func = ANALYSIS_MAP[analysis_id]
        print(f"\n{'=' * 60}")
        print(f"Running {analysis_id}: {name}")
        print(f"{'=' * 60}")
        try:
            result = func(merged)
            all_results[analysis_id] = {"status": "success"}
        except Exception as e:
            import traceback
            err = traceback.format_exc()
            print(f"\n  ERROR in {analysis_id}: {str(e)[:200]}")
            print(err[-500:])
            all_results[analysis_id] = {"status": "error", "error": str(e)[:200]}

    # Summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    for aid in to_run:
        status = all_results.get(aid, {}).get("status", "not_run")
        name = ANALYSIS_MAP[aid][0]
        marker = "[OK]" if status == "success" else "[FAIL]"
        print(f"  {marker} {aid}: {name}")

    n_ok = sum(1 for v in all_results.values() if v.get("status") == "success")
    n_fail = sum(1 for v in all_results.values() if v.get("status") == "error")
    print(f"\n  {n_ok} succeeded, {n_fail} failed out of {len(to_run)} total")


if __name__ == "__main__":
    main()
