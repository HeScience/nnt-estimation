#!/usr/bin/env python3
"""
Phase 5: Publication-Quality Figures for the NNT Estimation Paper.

Generates all main (5) and supplementary (6) figures for the manuscript.
All data is loaded from DuckDB (with CSV fallback) and pre-computed analysis
JSONs in analysis/ subdirectories.

Figures:
  Main:
    Fig 1  - Distribution of reference NNTs across tiers
    Fig 2  - Bland-Altman plots, four full-coverage models (2x2 grid)
    Fig 3  - Agreement by tier (heatmap: 6 models x 4 tiers)
    Fig 4  - Hypothesis generation: top predictions dot plot
    Fig 5  - MIMIC-IV quasi-prospective validation Bland-Altman

  Supplementary:
    Supp 1 - Bland-Altman by direction (benefit vs harm)
    Supp 2 - Calibration regression per model
    Supp 3 - Qualitative agreement matrices per model
    Supp 4 - Confidence calibration: error by self-reported confidence
    Supp 5 - Cross-tier agreement scatter
    Supp 6 - Love plots for MIMIC-IV propensity balance

Outputs:
  figures/fig1_reference_distribution.png
  figures/fig2_bland_altman_per_model.png
  figures/fig3_agreement_by_tier.png
  figures/fig4_hypothesis_predictions.png
  figures/fig5_mimic_quasi_prospective.png
  figures/supp_fig1_bland_altman_direction.png
  figures/supp_fig2_calibration_regression.png
  figures/supp_fig3_agreement_matrices.png
  figures/supp_fig4_confidence_calibration.png
  figures/supp_fig5_cross_tier_agreement.png
  figures/supp_fig6_mimic_love_plots.png

Usage:
  python scripts/09_figures.py               # all figures
  python scripts/09_figures.py --quick       # main figures only
  python scripts/09_figures.py --figure 1    # single figure (1-5 main, s1-s6 supp)
  python scripts/09_figures.py --figure s3   # single supplementary figure
"""

import argparse
import json
import math
import os
import runpy
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats as sp_stats
import statsmodels.api as sm

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value")
warnings.filterwarnings("ignore", category=UserWarning, message=".*tight_layout.*")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "nnt-paper.duckdb"
CSV_PATH = PROJECT_ROOT / "data" / "llm_estimates" / "llm_estimates.csv"
FIG_DIR = PROJECT_ROOT / "figures"
ANALYSIS_DIR = PROJECT_ROOT / "analysis"

BA_JSON = ANALYSIS_DIR / "bland_altman" / "bland_altman_results.json"
CAL_JSON = ANALYSIS_DIR / "calibration" / "calibration_results.json"
KAPPA_JSON = ANALYSIS_DIR / "kappa" / "kappa_results.json"
SUBGROUP_JSON = ANALYSIS_DIR / "subgroups" / "subgroup_results.json"
CONFIDENCE_JSON = ANALYSIS_DIR / "subgroups" / "confidence_calibration.json"
SUMMARY_JSON = ANALYSIS_DIR / "summary_tables.json"
MIMIC_COHORT_JSON = PROJECT_ROOT / "data" / "tier3b_mimic" / "cohort_summaries.json"
MIMIC_BALANCE_DIR = PROJECT_ROOT / "data" / "tier3b_mimic" / "balance_diagnostics"

TIER_CSVS = [
    (PROJECT_ROOT / "data" / "tier1_thennt" / "thennt_nnt.csv", 1, "Tier 1"),
    (PROJECT_ROOT / "data" / "tier2_cochrane" / "cochrane_nnt.csv", 2, "Tier 2"),
    (PROJECT_ROOT / "data" / "tier3a_ctgov" / "ctgov_computed_nnt.csv", 3, "Tier 3a"),
    (PROJECT_ROOT / "data" / "tier3b_mimic" / "mimic_nnt.csv", 4, "Tier 3b"),
]

FIG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Visual constants -- publication quality
# ---------------------------------------------------------------------------
DPI = 300
SINGLE_COL_W = 3.5   # inches
DOUBLE_COL_W = 7.0
FULL_PAGE_H = 9.0

# Color-blind friendly tier palette
TIER_COLORS = {
    "Tier 1": "#1f77b4",   # blue
    "Tier 2": "#ff7f0e",   # orange
    "Tier 3a": "#2ca02c",  # green
    "Tier 3b": "#d62728",  # red
}
TIER_ORDER = ["Tier 1", "Tier 2", "Tier 3a", "Tier 3b"]

# Model colors -- consistent across all figures
# Using colorblind-friendly seaborn palette, extended as needed
_CB_PAL = sns.color_palette("colorblind", 8)
MODEL_COLORS = {
    "claude-opus-4-6":   _CB_PAL[0],  # blue
    "claude-sonnet-4-6": _CB_PAL[1],  # orange
    "o3-mini":           _CB_PAL[2],  # green
    "gpt-4o":            _CB_PAL[3],  # red
    "gemini-2.5-pro":    _CB_PAL[4],  # purple
    "gemini-2.0-flash":  _CB_PAL[5],  # brown
}

# Direct-estimate models with full reference coverage (used for the continuous
# ARR Bland-Altman analysis; the two low-coverage Gemini models go to the supplement).
FIG2_FULL_COVERAGE_MODELS = ["claude-opus-4-6", "claude-sonnet-4-6", "o3-mini", "gpt-4o"]

MODEL_DISPLAY = {
    "claude-opus-4-6":   "Claude Opus 4.6",
    "claude-sonnet-4-6": "Claude Sonnet 4.6",
    "o3-mini":           "o3-mini",
    "gpt-4o":            "GPT-4o",
    "gemini-2.5-pro":    "Gemini 2.5 Pro",
    "gemini-2.0-flash":  "Gemini 2.0 Flash",
}

CONFIDENCE_COLORS = {
    "high":   "#2ca02c",
    "medium": "#ff7f0e",
    "low":    "#d62728",
}

# NNT strength categories (matches 07_analysis.py)
NNT_CATEGORIES = [
    (1, 2, "very_strong"),
    (2, 5, "strong"),
    (5, 10, "moderate"),
    (10, 20, "weak"),
    (20, float("inf"), "marginal"),
]
CATEGORY_LABELS = ["very_strong", "strong", "moderate", "weak", "marginal"]
CATEGORY_DISPLAY = {
    "very_strong": "Very Strong\n(1-2)",
    "strong": "Strong\n(2-5)",
    "moderate": "Moderate\n(5-10)",
    "weak": "Weak\n(10-20)",
    "marginal": "Marginal\n(>20)",
}


def _set_pub_style():
    """Set matplotlib defaults for publication-quality output."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.0,
        "axes.grid": False,
    })
    sns.set_style("whitegrid", {
        "axes.edgecolor": "0.2",
        "grid.color": "0.9",
        "grid.linewidth": 0.4,
    })


# ---------------------------------------------------------------------------
# Data loading utilities
# ---------------------------------------------------------------------------
def load_json(path: Path) -> dict:
    """Load a JSON file, return empty dict if missing."""
    if not path.exists():
        print(f"  WARN: Missing {path.name}, will use fallback data")
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_llm_estimates() -> pd.DataFrame:
    """Load LLM estimates from CSV (always available, DuckDB may be locked)."""
    if not CSV_PATH.exists():
        print(f"  ERROR: LLM estimates CSV not found: {CSV_PATH}")
        return pd.DataFrame()
    df = pd.read_csv(CSV_PATH, encoding="utf-8")
    df["nnt_estimate"] = pd.to_numeric(df["nnt_estimate"], errors="coerce")
    df["arr_estimate"] = pd.to_numeric(df["arr_estimate"], errors="coerce")
    return df


def load_reference_nnt() -> pd.DataFrame:
    """Load all reference NNTs from tier CSVs."""
    frames = []
    for path, tier_num, tier_name in TIER_CSVS:
        if not path.exists():
            print(f"  WARN: Missing tier file: {path.name}")
            continue
        df = pd.read_csv(path, encoding="utf-8")
        df["tier_num"] = tier_num
        df["tier_name"] = tier_name
        # Normalize column name
        if "nnt" not in df.columns and "nnt_point" in df.columns:
            df = df.rename(columns={"nnt_point": "nnt"})
        df["nnt"] = pd.to_numeric(df.get("nnt", pd.Series(dtype=float)), errors="coerce")
        df = df[df["nnt"] > 0].dropna(subset=["nnt"])
        if "direction" not in df.columns:
            df["direction"] = "benefit"
        df["direction"] = df["direction"].fillna("benefit").str.lower().str.strip()
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    ref = pd.concat(frames, ignore_index=True)
    # Reconcile to the canonical harmonized reference set (Tier 1 = 457,
    # total = 2,357; see data/harmonization_report.json and manuscript Methods).
    # The raw TheNNT (Tier 1) export contains one exact clinical duplicate
    # (Vitamin D for preventing fractures, NNT=36) that differs only in a
    # scrape-side color_rating field; the harmonization DB build drops it.
    # Deduplicate ONLY within Tier 1 on the clinical fields, leaving the other
    # tiers (which already match the canonical counts) untouched.
    clinical_key = [c for c in [
        "condition", "intervention", "comparator", "outcome",
        "nnt", "direction", "ci_low", "ci_high", "timeframe",
    ] if c in ref.columns]
    t1 = ref["tier_name"] == "Tier 1"
    ref = pd.concat(
        [ref[t1].drop_duplicates(subset=clinical_key), ref[~t1]],
        ignore_index=True,
    )
    return ref


def build_merged_data() -> pd.DataFrame:
    """Build the merged dataframe of LLM estimates + reference NNTs.

    Mirrors the approach in 07_analysis.py: fuzzy-match tier CSV pairs to
    the LLM normalized intervention/condition names.
    """
    llm_df = load_llm_estimates()
    ref_df = load_reference_nnt()

    if llm_df.empty or ref_df.empty:
        return pd.DataFrame()

    harmonize_path = PROJECT_ROOT / "scripts" / "05_harmonize.py"
    helpers = runpy.run_path(str(harmonize_path))
    normalize_intervention = helpers["normalize_intervention"]
    normalize_condition = helpers["normalize_condition"]

    llm_pairs = llm_df[["pair_id", "intervention", "condition"]].drop_duplicates().copy()
    llm_pairs["intervention_normalized"] = llm_pairs["intervention"].fillna("").str.strip()
    llm_pairs["condition_normalized"] = llm_pairs["condition"].fillna("").str.strip()

    ref_norm = ref_df.copy()
    ref_norm[["intervention_normalized", "drug_class"]] = ref_norm["intervention"].fillna(
        ""
    ).apply(lambda x: pd.Series(normalize_intervention(str(x))))
    ref_norm[["condition_normalized", "condition_category"]] = ref_norm["condition"].fillna(
        ""
    ).apply(lambda x: pd.Series(normalize_condition(str(x))))

    matched = ref_norm.merge(
        llm_pairs[
            [
                "pair_id",
                "intervention",
                "condition",
                "intervention_normalized",
                "condition_normalized",
            ]
        ],
        on=["intervention_normalized", "condition_normalized"],
        how="inner",
    )

    if matched.empty:
        return pd.DataFrame()

    # Keep best tier per (intervention, condition) pair
    ref_matched = matched.sort_values("tier_num")
    ref_best = (
        ref_matched.groupby(["pair_id"], as_index=False)
        .agg(
            intervention=("intervention_y", "first"),
            condition=("condition_y", "first"),
            nnt_reference=("nnt", "median"),
            direction_ref=("direction", "first"),
            tier_num=("tier_num", "first"),
            tier_name=("tier_name", "first"),
        )
    )

    # Merge with LLM estimates
    merged = llm_df.merge(
        ref_best,
        on=["pair_id", "intervention", "condition"],
        how="inner",
    )

    # Compute signed ARR values for Bland-Altman and calibration figures.
    merged["arr_reference"] = 1.0 / merged["nnt_reference"]
    harm_ref = merged["direction_ref"].fillna("benefit").str.lower().str.strip() == "harm"
    merged.loc[harm_ref, "arr_reference"] = -merged.loc[harm_ref, "arr_reference"]

    if "arr_estimate" not in merged.columns:
        merged["arr_estimate"] = 1.0 / merged["nnt_estimate"]
    merged["arr_llm"] = pd.to_numeric(merged["arr_estimate"], errors="coerce")
    harm_llm = merged["direction"].fillna("benefit").str.lower().str.strip() == "harm"
    merged.loc[harm_llm, "arr_llm"] = -merged.loc[harm_llm, "arr_llm"]

    merged["log_arr_ref"] = np.log10(np.abs(merged["arr_reference"]).clip(lower=1e-6))
    merged["log_arr_llm"] = np.log10(np.abs(merged["arr_llm"]).clip(lower=1e-6))
    merged["ba_mean"] = (merged["arr_reference"] + merged["arr_llm"]) / 2.0
    merged["ba_diff"] = merged["arr_llm"] - merged["arr_reference"]

    return merged


def _tier_name(tier_num: int) -> str:
    """Convert tier number to display name."""
    return {1: "Tier 1", 2: "Tier 2", 3: "Tier 3a", 4: "Tier 3b"}.get(tier_num, f"Tier {tier_num}")


# ---------------------------------------------------------------------------
# Figure 1: Distribution of Reference NNTs Across Tiers
# ---------------------------------------------------------------------------
def fig1_reference_distribution():
    """Stacked histogram of reference NNTs on log10 scale, colored by tier."""
    print("  [Fig 1] Reference NNT distribution ...")
    ref_df = load_reference_nnt()
    if ref_df.empty:
        print("    SKIP: No reference data available")
        return

    fig, ax = plt.subplots(figsize=(DOUBLE_COL_W, 4.0))

    # Create log10-spaced bins from 1 to 10000
    bin_edges = np.logspace(0, 4, 30)

    tier_data = []
    tier_labels = []
    tier_colors_list = []
    for tier_name in TIER_ORDER:
        subset = ref_df[ref_df["tier_name"] == tier_name]["nnt"].values
        if len(subset) > 0:
            tier_data.append(subset)
            n = len(subset)
            tier_labels.append(f"{tier_name} (N={n})")
            tier_colors_list.append(TIER_COLORS[tier_name])

    if not tier_data:
        print("    SKIP: No tier data to plot")
        plt.close(fig)
        return

    ax.hist(
        tier_data,
        bins=bin_edges,
        stacked=True,
        color=tier_colors_list,
        label=tier_labels,
        edgecolor="white",
        linewidth=0.4,
        alpha=0.85,
    )

    ax.set_xscale("log")
    ax.set_xlabel("Number Needed to Treat (NNT, log scale)")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of Reference NNTs by Evidence Tier", fontweight="bold")

    # Custom x-ticks
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 5000])
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.set_xlim(0.8, 12000)

    # Annotation with summary stats
    all_nnt = ref_df["nnt"].values
    median_nnt = np.median(all_nnt)
    q25, q75 = np.percentile(all_nnt, [25, 75])
    total_n = len(all_nnt)
    stats_text = (
        f"Total N = {total_n}\n"
        f"Median = {median_nnt:.1f}\n"
        f"IQR = [{q25:.1f}, {q75:.1f}]"
    )
    ax.text(
        0.97, 0.95, stats_text,
        transform=ax.transAxes, fontsize=8,
        verticalalignment="top", horizontalalignment="right",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="0.7", alpha=0.9),
    )

    ax.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="0.7")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    out_path = FIG_DIR / "fig1_reference_distribution.png"
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"    Saved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 2: Bland-Altman Per Model (four full-coverage models, 2x2 grid)
# ---------------------------------------------------------------------------
def fig2_bland_altman_per_model():
    """2x2 grid of Bland-Altman plots for the four full-coverage models.

    Agreement limits are the non-parametric 95% range of agreement (2.5th-97.5th
    percentile of signed ARR differences) from the analysis pipeline, consistent
    with the Methods (the differences are non-normal). The low-coverage Gemini
    models are shown in the supplement, not here.
    """
    print("  [Fig 2] Bland-Altman per model ...")
    merged = build_merged_data()
    ba_data = load_json(BA_JSON)

    if merged.empty:
        print("    SKIP: No merged data")
        return

    models = [m for m in FIG2_FULL_COVERAGE_MODELS if m in set(merged["model"].unique())]
    n_models = len(models)

    if n_models == 4:
        nrows, ncols = 2, 2
        fig_h = 7.0
    elif n_models <= 3:
        nrows, ncols = 1, n_models
        fig_h = 3.8
    elif n_models <= 6:
        nrows, ncols = 2, 3
        fig_h = 7.0
    else:
        nrows, ncols = 3, 3
        fig_h = FULL_PAGE_H

    fig, axes = plt.subplots(nrows, ncols, figsize=(DOUBLE_COL_W, fig_h))
    if n_models == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    per_model = ba_data.get("per_model", {})

    for idx, model in enumerate(models):
        ax = axes[idx]
        subset = merged[merged["model"] == model].copy()

        if subset.empty:
            ax.set_visible(False)
            continue

        # Plot points colored by tier
        for tier_name in TIER_ORDER:
            tier_sub = subset[subset["tier_name"] == tier_name]
            if tier_sub.empty:
                continue
            ax.scatter(
                tier_sub["ba_mean"] * 100.0, tier_sub["ba_diff"] * 100.0,
                c=TIER_COLORS[tier_name],
                s=12, alpha=0.55, edgecolors="none",
                label=tier_name, zorder=3,
            )

        # Reference lines from the pre-computed analysis (non-parametric 95% RoA).
        model_stats = per_model.get(model, {})
        mean_d = model_stats.get("mean_diff_pct_points", subset["ba_diff"].mean() * 100.0)
        loa_upper = model_stats.get(
            "loa_np_95_upper_pct_points",
            float(np.nanpercentile(subset["ba_diff"].values.astype(float) * 100.0, 97.5)),
        )
        loa_lower = model_stats.get(
            "loa_np_95_lower_pct_points",
            float(np.nanpercentile(subset["ba_diff"].values.astype(float) * 100.0, 2.5)),
        )

        ax.axhline(mean_d, color="0.3", linewidth=1.1, linestyle="-", zorder=2)
        ax.axhline(loa_upper, color="#2563EB", linewidth=1.1, linestyle="-", alpha=0.85, zorder=2)
        ax.axhline(loa_lower, color="#2563EB", linewidth=1.1, linestyle="-", alpha=0.85, zorder=2)
        ax.axhline(0, color="0.7", linewidth=0.5, linestyle=":", zorder=1)

        # Annotate
        display_name = MODEL_DISPLAY.get(model, model)
        ax.set_title(display_name, fontsize=10, fontweight="bold")
        ax.set_xlabel("Mean ARR (pp)", fontsize=8)
        ax.set_ylabel("ARR difference (pp)", fontsize=8)

        # Stats annotation
        n = len(subset)
        ann = (
            f"N={n}\n"
            f"Bias: {mean_d:.2f} pp\n"
            f"NP 95% RoA: [{loa_lower:.1f}, {loa_upper:.1f}] pp"
        )
        ax.text(
            0.03, 0.97, ann, transform=ax.transAxes, fontsize=7,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.7", alpha=0.85),
        )

        ax.tick_params(labelsize=7)

    # Hide unused panels
    for idx in range(n_models, len(axes)):
        axes[idx].set_visible(False)

    # Add shared legend
    tier_handles = [
        Patch(facecolor=TIER_COLORS[t], label=t, alpha=0.7) for t in TIER_ORDER
    ]
    line_handles = [
        Line2D([0], [0], color="0.3", linewidth=1.1, linestyle="-", label="Mean bias"),
        Line2D([0], [0], color="#2563EB", linewidth=1.1, linestyle="-", label="Non-parametric 95% RoA"),
    ]
    fig.legend(
        handles=tier_handles + line_handles,
        loc="lower center", ncol=6, fontsize=7,
        frameon=True, framealpha=0.9, edgecolor="0.7",
        bbox_to_anchor=(0.5, -0.02),
    )

    fig.suptitle(
        "Bland-Altman Agreement: LLM vs Reference ARR",
        fontsize=11, fontweight="bold", y=1.02,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    out_path = FIG_DIR / "fig2_bland_altman_per_model.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 3: Agreement by Tier (heatmap)
# ---------------------------------------------------------------------------
def fig3_agreement_by_tier():
    """Heatmap of mean ARR bias and RoA width for each model x tier."""
    print("  [Fig 3] Agreement by tier ...")
    ba_data = load_json(BA_JSON)
    per_model_tier = ba_data.get("per_model_tier", {})

    if not per_model_tier:
        print("    SKIP: No per_model_tier data in BA JSON")
        return

    # Build matrix: models (rows) x tiers (cols) -> ARR bias
    models = sorted(set(k.split("|")[0] for k in per_model_tier.keys()))
    tiers = TIER_ORDER

    # Prepare three metrics: mean bias, RoA width, n
    bias_matrix = np.full((len(models), len(tiers)), np.nan)
    loa_width_matrix = np.full((len(models), len(tiers)), np.nan)
    n_matrix = np.full((len(models), len(tiers)), np.nan)

    for i, model in enumerate(models):
        for j, tier in enumerate(tiers):
            key = f"{model}|{tier}"
            if key in per_model_tier:
                d = per_model_tier[key]
                bias_matrix[i, j] = d.get("mean_diff_pct_points", np.nan)
                upper = d.get("loa_np_95_upper_pct_points", np.nan)
                lower = d.get("loa_np_95_lower_pct_points", np.nan)
                if not (np.isnan(upper) or np.isnan(lower)):
                    loa_width_matrix[i, j] = upper - lower
                n_matrix[i, j] = d.get("n", 0)

    # Create figure with two side-by-side heatmaps
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL_W, 3.2))

    model_labels = [MODEL_DISPLAY.get(m, m) for m in models]
    tier_labels = tiers

    # --- Panel A: Mean ARR bias ---
    vmax = max(abs(np.nanmin(bias_matrix)), abs(np.nanmax(bias_matrix)), 5.0)

    im1 = ax1.imshow(
        bias_matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
        aspect="auto", interpolation="nearest",
    )
    ax1.set_xticks(range(len(tier_labels)))
    ax1.set_xticklabels(tier_labels, fontsize=8)
    ax1.set_yticks(range(len(model_labels)))
    ax1.set_yticklabels(model_labels, fontsize=8)
    ax1.set_title("A. Mean ARR Bias", fontsize=10, fontweight="bold")

    # Annotate cells with actual bias value and N
    for i in range(len(models)):
        for j in range(len(tiers)):
            val = bias_matrix[i, j]
            n = n_matrix[i, j]
            if not np.isnan(val):
                text_color = "white" if abs(val) > vmax * 0.6 else "black"
                ax1.text(
                    j, i, f"{val:.1f}\n(n={int(n)})",
                    ha="center", va="center", fontsize=6.5, color=text_color,
                )

    cb1 = fig.colorbar(im1, ax=ax1, shrink=0.8, pad=0.02)
    cb1.set_label("Mean ARR bias (pp)", fontsize=8)
    cb1.ax.tick_params(labelsize=7)

    # --- Panel B: non-parametric 95% range width ---
    vmax2 = np.nanmax(loa_width_matrix) if not np.all(np.isnan(loa_width_matrix)) else 20.0
    im2 = ax2.imshow(
        loa_width_matrix, cmap="YlOrRd", vmin=0, vmax=vmax2,
        aspect="auto", interpolation="nearest",
    )
    ax2.set_xticks(range(len(tier_labels)))
    ax2.set_xticklabels(tier_labels, fontsize=8)
    ax2.set_yticks(range(len(model_labels)))
    ax2.set_yticklabels(model_labels, fontsize=8)
    ax2.set_title("B. 95% RoA Width", fontsize=10, fontweight="bold")

    for i in range(len(models)):
        for j in range(len(tiers)):
            val = loa_width_matrix[i, j]
            if not np.isnan(val):
                text_color = "white" if val > vmax2 * 0.6 else "black"
                ax2.text(
                    j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=7, color=text_color,
                )

    cb2 = fig.colorbar(im2, ax=ax2, shrink=0.8, pad=0.02)
    cb2.set_label("Non-parametric 95% RoA width (pp)", fontsize=8)
    cb2.ax.tick_params(labelsize=7)

    fig.suptitle(
        "Agreement Metrics by Model and Evidence Tier",
        fontsize=11, fontweight="bold", y=1.03,
    )
    fig.tight_layout()
    out_path = FIG_DIR / "fig3_agreement_by_tier.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 4: Hypothesis Generation -- Top Predictions Dot Plot
# ---------------------------------------------------------------------------
def fig4_hypothesis_predictions():
    """Dot plot of top LLM-predicted NNTs for unstudied pairs.

    If 08_hypothesis_generation.py has not yet been run, we identify
    "hypothesis" pairs as those LLM-estimated pairs that have NO match
    in the reference tier CSVs (i.e., truly unstudied treatment pairs
    where LLMs are generating novel predictions).
    """
    print("  [Fig 4] Hypothesis predictions ...")

    # Try to load pre-computed hypothesis list first
    hyp_dir = ANALYSIS_DIR / "hypothesis_list"
    hyp_files = list(hyp_dir.glob("*.json")) if hyp_dir.exists() else []
    hyp_csv = list(hyp_dir.glob("*.csv")) if hyp_dir.exists() else []

    llm_df = load_llm_estimates()
    if llm_df.empty:
        print("    SKIP: No LLM estimates")
        return

    # Build reference pair set for exclusion
    ref_df = load_reference_nnt()
    ref_pairs = set()
    if not ref_df.empty:
        for _, row in ref_df.iterrows():
            intv = str(row.get("intervention", "")).lower().strip()
            cond = str(row.get("condition", "")).lower().strip()
            ref_pairs.add((intv, cond))

    # Identify unstudied pairs (in LLM but NOT in reference)
    llm_df["_intv_l"] = llm_df["intervention"].str.lower().str.strip()
    llm_df["_cond_l"] = llm_df["condition"].str.lower().str.strip()

    # A pair is "studied" if it fuzzy-matches a reference pair
    # For simplicity, use exact lower match here
    llm_df["_has_ref"] = llm_df.apply(
        lambda r: (r["_intv_l"], r["_cond_l"]) in ref_pairs, axis=1
    )

    # Unstudied pairs with estimates from multiple models
    unstudied = llm_df[~llm_df["_has_ref"]].copy()

    # Drop scrape-artifact placeholder pairs (e.g. condition "See title") so they
    # do not surface as spurious "predictions" in the figure.
    _placeholders = {"see title", "", "nan", "none", "title"}
    unstudied = unstudied[
        ~unstudied["_cond_l"].isin(_placeholders)
        & ~unstudied["_intv_l"].isin(_placeholders)
    ].copy()

    if unstudied.empty:
        # Fallback: use all pairs but sort by cross-model agreement
        print("    No clearly unstudied pairs; using top cross-model agreement pairs")
        unstudied = llm_df.copy()

    # Aggregate per pair across models
    pair_stats = (
        unstudied.groupby(["intervention", "condition"])
        .agg(
            n_models=("model", "nunique"),
            mean_nnt=("nnt_estimate", "mean"),
            median_nnt=("nnt_estimate", "median"),
            min_nnt=("nnt_estimate", "min"),
            max_nnt=("nnt_estimate", "max"),
            sd_nnt=("nnt_estimate", "std"),
            mean_confidence=("confidence", lambda x: x.mode().iloc[0] if len(x) > 0 else "medium"),
            direction=("direction", "first"),
        )
        .reset_index()
    )

    # Cross-model agreement: lower SD/mean ratio = better agreement
    pair_stats["cv"] = pair_stats["sd_nnt"].fillna(0) / pair_stats["mean_nnt"].clip(lower=0.1)

    # Filter to pairs with at least 2 model estimates
    pair_stats = pair_stats[pair_stats["n_models"] >= 2].copy()

    # Sort by cross-model agreement (low CV first) and pick top 25
    pair_stats = pair_stats.sort_values("cv").head(25)

    # Also get back all individual model estimates for these pairs
    top_pairs = set(zip(pair_stats["intervention"], pair_stats["condition"]))
    individual = unstudied[
        unstudied.apply(lambda r: (r["intervention"], r["condition"]) in top_pairs, axis=1)
    ].copy()

    if pair_stats.empty:
        print("    SKIP: No hypothesis pairs found")
        return

    # Sort by median NNT for visual ordering
    pair_stats = pair_stats.sort_values("median_nnt", ascending=True)

    # Create pair label — truncate with an ellipsis only when needed so labels
    # never read as unfinished fragments.
    def _clip(text: str, n: int) -> str:
        text = str(text).strip()
        return text if len(text) <= n else text[: n - 1].rstrip() + "…"

    pair_stats["label"] = pair_stats.apply(
        lambda r: f"{_clip(r['intervention'], 38)} / {_clip(r['condition'], 32)}", axis=1
    )

    fig, ax = plt.subplots(figsize=(DOUBLE_COL_W, max(4.5, len(pair_stats) * 0.22)))

    y_positions = range(len(pair_stats))
    labels = pair_stats["label"].tolist()

    # Plot cross-model range as horizontal bars
    for i, (_, row) in enumerate(pair_stats.iterrows()):
        conf = str(row["mean_confidence"]).lower()
        bar_color = CONFIDENCE_COLORS.get(conf, "#999999")

        # Range bar
        ax.plot(
            [row["min_nnt"], row["max_nnt"]], [i, i],
            color=bar_color, linewidth=2.5, alpha=0.4, solid_capstyle="round",
        )
        # Mean marker
        ax.plot(
            row["median_nnt"], i,
            marker="|", color=bar_color, markersize=10, markeredgewidth=2,
        )

    # Overlay individual model dots
    pair_label_map = dict(zip(
        zip(pair_stats["intervention"], pair_stats["condition"]),
        range(len(pair_stats)),
    ))
    models_present = sorted(individual["model"].unique())

    for model in models_present:
        model_sub = individual[individual["model"] == model]
        ys = []
        xs = []
        for _, row in model_sub.iterrows():
            key = (row["intervention"], row["condition"])
            if key in pair_label_map:
                ys.append(pair_label_map[key])
                xs.append(row["nnt_estimate"])
        if xs:
            ax.scatter(
                xs, ys,
                c=[MODEL_COLORS.get(model, "gray")],
                s=20, alpha=0.8, edgecolors="white", linewidths=0.3,
                label=MODEL_DISPLAY.get(model, model),
                zorder=4,
            )

    ax.set_xscale("log")
    ax.set_xlabel("Predicted NNT (log scale)")
    ax.set_yticks(list(y_positions))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_title(
        "High-Agreement Treatment-Effect Predictions Before Literature Verification",
        fontsize=10, fontweight="bold",
    )

    # Add confidence legend
    conf_handles = [
        Patch(facecolor=CONFIDENCE_COLORS[c], label=f"{c.title()} confidence", alpha=0.6)
        for c in ["high", "medium", "low"]
    ]
    model_handles = [
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=MODEL_COLORS.get(m, "gray"),
               markersize=5, label=MODEL_DISPLAY.get(m, m))
        for m in models_present
    ]
    ax.legend(
        handles=model_handles + conf_handles,
        loc="lower right", fontsize=6, frameon=True,
        framealpha=0.9, edgecolor="0.7", ncol=2,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.invert_yaxis()

    fig.tight_layout()
    out_path = FIG_DIR / "fig4_hypothesis_predictions.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 5: MIMIC-IV Quasi-Prospective Validation
# ---------------------------------------------------------------------------
def fig5_mimic_quasi_prospective():
    """Bland-Altman for MIMIC-IV subset: LLM predictions vs computed NNTs."""
    print("  [Fig 5] MIMIC quasi-prospective validation ...")

    merged = build_merged_data()
    mimic_cohort = load_json(MIMIC_COHORT_JSON)

    if merged.empty:
        print("    SKIP: No merged data")
        return

    # Filter to Tier 3b (MIMIC) pairs
    mimic_subset = merged[merged["tier_name"] == "Tier 3b"].copy()

    if mimic_subset.empty:
        print("    SKIP: No Tier 3b data in merged set")
        return

    # Drop models with fewer than 2 MIMIC pairs (e.g. Gemini 2.5 Pro with N=1),
    # which are not interpretable on a Bland-Altman panel (note 5).
    MIN_MIMIC_PAIRS = 2
    model_counts = mimic_subset.groupby("model").size()
    keep_models = [m for m in sorted(mimic_subset["model"].unique())
                   if model_counts.get(m, 0) >= MIN_MIMIC_PAIRS]
    dropped = [m for m in sorted(mimic_subset["model"].unique()) if m not in keep_models]
    if dropped:
        print(f"    Excluding low-coverage MIMIC panels (N<{MIN_MIMIC_PAIRS}): {dropped}")
    mimic_subset = mimic_subset[mimic_subset["model"].isin(keep_models)].copy()
    models = keep_models
    n_models = len(models)

    # Deterministic intervention numbering shared across all panels, so a single
    # key below the figure resolves every numbered point (note 5).
    intv_order = sorted(mimic_subset["intervention"].unique())
    intv_num = {name: i + 1 for i, name in enumerate(intv_order)}

    # Adaptive layout
    if n_models <= 3:
        fig, axes_row = plt.subplots(1, n_models, figsize=(DOUBLE_COL_W, 4.2))
        if n_models == 1:
            axes_row = [axes_row]
    else:
        nrows = (n_models + 2) // 3
        fig, axes_arr = plt.subplots(nrows, 3, figsize=(DOUBLE_COL_W, 3.5 * nrows))
        axes_row = axes_arr.flatten()

    for idx, model in enumerate(models):
        ax = axes_row[idx]
        sub = mimic_subset[mimic_subset["model"] == model]

        if sub.empty:
            ax.set_visible(False)
            continue

        mean_d = sub["ba_diff"].mean() * 100.0
        sd_d = sub["ba_diff"].std() * 100.0
        loa_upper = mean_d + 1.96 * sd_d
        loa_lower = mean_d - 1.96 * sd_d

        # Scatter
        ax.scatter(
            sub["ba_mean"] * 100.0, sub["ba_diff"] * 100.0,
            c=TIER_COLORS["Tier 3b"], s=30, alpha=0.7,
            edgecolors="white", linewidths=0.3, zorder=3,
        )

        # Lines
        ax.axhline(mean_d, color="0.3", linewidth=1.0, linestyle="-")
        ax.axhline(loa_upper, color="0.5", linewidth=0.8, linestyle="--")
        ax.axhline(loa_lower, color="0.5", linewidth=0.8, linestyle="--")
        ax.axhline(0, color="0.7", linewidth=0.5, linestyle=":")

        # Number each point; the shared key below the figure resolves the names,
        # so dense MIMIC points do not overlap with truncated labels (note 5).
        for _, row in sub.iterrows():
            ax.annotate(
                str(intv_num[row["intervention"]]),
                (row["ba_mean"] * 100.0, row["ba_diff"] * 100.0),
                fontsize=7, fontweight="bold", alpha=0.85,
                xytext=(3, 3), textcoords="offset points",
            )

        display_name = MODEL_DISPLAY.get(model, model)
        ax.set_title(display_name, fontsize=9, fontweight="bold")
        ax.set_xlabel("Mean ARR (pp)", fontsize=8)
        ax.set_ylabel("ARR difference (pp)", fontsize=8)
        ax.tick_params(labelsize=7)

        ann = f"N={len(sub)}\nBias: {mean_d:.2f} pp"
        ax.text(
            0.03, 0.97, ann, transform=ax.transAxes, fontsize=7,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.7", alpha=0.85),
        )

    # Hide extra axes
    for idx in range(n_models, len(axes_row)):
        axes_row[idx].set_visible(False)

    fig.suptitle(
        "MIMIC-IV Feasibility Pilot: LLM Estimates Versus "
        "Propensity-Matched Observational Estimates",
        fontsize=10, fontweight="bold", y=1.02,
    )
    # Shared numbered key (two columns) beneath the panels.
    half = (len(intv_order) + 1) // 2
    col1 = "\n".join(f"{intv_num[n]}. {n[:34]}" for n in intv_order[:half])
    col2 = "\n".join(f"{intv_num[n]}. {n[:34]}" for n in intv_order[half:])
    fig.text(0.07, 0.02, col1, fontsize=6, va="bottom", ha="left", color="0.25")
    fig.text(0.55, 0.02, col2, fontsize=6, va="bottom", ha="left", color="0.25")

    fig.tight_layout(rect=(0, 0.16, 1, 1))
    out_path = FIG_DIR / "fig5_mimic_quasi_prospective.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path}")

    # Also produce a summary table as a companion
    _print_mimic_table(mimic_subset, mimic_cohort)


def _print_mimic_table(mimic_subset: pd.DataFrame, mimic_cohort: dict):
    """Print a summary table of MIMIC validation to the console."""
    if mimic_subset.empty:
        return
    pairs = mimic_subset.groupby(["intervention", "condition"]).agg(
        nnt_ref=("nnt_reference", "first"),
        nnt_llm_mean=("nnt_estimate", "mean"),
        n_models=("model", "nunique"),
    ).reset_index()

    print("    --- MIMIC-IV Validation Summary ---")
    print(f"    {'Intervention':<35} {'Ref NNT':>8} {'LLM Mean':>9} {'Models':>6}")
    print("    " + "-" * 62)
    for _, r in pairs.iterrows():
        print(f"    {r['intervention'][:35]:<35} {r['nnt_ref']:>8.1f} {r['nnt_llm_mean']:>9.1f} {r['n_models']:>6}")


# ---------------------------------------------------------------------------
# Supplementary Figure 1: Bland-Altman by Direction
# ---------------------------------------------------------------------------
def supp_fig1_bland_altman_direction():
    """Bland-Altman split by benefit vs harm direction."""
    print("  [Supp 1] Bland-Altman by direction ...")
    merged = build_merged_data()
    if merged.empty:
        print("    SKIP: No merged data")
        return

    directions = ["benefit", "harm"]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL_W, 3.8))

    for idx, direction in enumerate(directions):
        ax = axes[idx]
        subset = merged[merged["direction_ref"] == direction]

        if subset.empty:
            ax.set_title(f"{direction.title()} (N=0)", fontsize=10)
            continue

        mean_d = subset["ba_diff"].mean()
        sd_d = subset["ba_diff"].std()
        loa_upper = mean_d + 1.96 * sd_d
        loa_lower = mean_d - 1.96 * sd_d

        for tier_name in TIER_ORDER:
            tier_sub = subset[subset["tier_name"] == tier_name]
            if tier_sub.empty:
                continue
            ax.scatter(
                tier_sub["ba_mean"] * 100.0, tier_sub["ba_diff"] * 100.0,
                c=TIER_COLORS[tier_name], s=10, alpha=0.5,
                edgecolors="none", label=tier_name,
            )

        ax.axhline(mean_d * 100.0, color="0.3", linewidth=1.0, linestyle="-")
        ax.axhline(loa_upper * 100.0, color="0.5", linewidth=0.8, linestyle="--")
        ax.axhline(loa_lower * 100.0, color="0.5", linewidth=0.8, linestyle="--")
        ax.axhline(0, color="0.7", linewidth=0.5, linestyle=":")

        n = len(subset)
        ax.set_title(f"{direction.title()} (N={n})", fontsize=10, fontweight="bold")
        ax.set_xlabel("Mean ARR (pp)", fontsize=8)
        ax.set_ylabel("ARR difference (pp)", fontsize=8)

        ann = f"Bias: {mean_d * 100.0:.2f} pp"
        ax.text(
            0.03, 0.97, ann, transform=ax.transAxes, fontsize=7,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.7", alpha=0.85),
        )
        ax.tick_params(labelsize=7)

    # Shared legend
    tier_handles = [Patch(facecolor=TIER_COLORS[t], label=t, alpha=0.7) for t in TIER_ORDER]
    fig.legend(
        handles=tier_handles, loc="lower center", ncol=4, fontsize=7,
        frameon=True, framealpha=0.9, edgecolor="0.7",
        bbox_to_anchor=(0.5, -0.04),
    )

    fig.suptitle(
        "Bland-Altman Agreement by Direction (Benefit vs Harm)",
        fontsize=10, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    out_path = FIG_DIR / "supp_fig1_bland_altman_direction.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path}")


# ---------------------------------------------------------------------------
# Supplementary Figure 2: Calibration Regression Per Model
# ---------------------------------------------------------------------------
def supp_fig2_calibration_regression():
    """Calibration scatter + regression line for each model."""
    print("  [Supp 2] Calibration regression ...")
    merged = build_merged_data()
    cal_data = load_json(CAL_JSON)

    if merged.empty:
        print("    SKIP: No merged data")
        return

    models = sorted(merged["model"].unique())
    n_models = len(models)

    if n_models <= 3:
        nrows, ncols = 1, n_models
        fig_h = 3.8
    else:
        nrows, ncols = 2, 3
        fig_h = 7.0

    fig, axes = plt.subplots(nrows, ncols, figsize=(DOUBLE_COL_W, fig_h))
    if n_models == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    per_model_cal = cal_data.get("per_model", {})

    for idx, model in enumerate(models):
        ax = axes[idx]
        subset = merged[merged["model"] == model].copy()

        if subset.empty:
            ax.set_visible(False)
            continue

        x = subset["arr_reference"].values * 100.0
        y = subset["arr_llm"].values * 100.0

        # Filter out invalid values
        valid = np.isfinite(x) & np.isfinite(y)
        x, y = x[valid], y[valid]

        # Scatter colored by tier
        subset_valid = subset[valid].copy()
        for tier_name in TIER_ORDER:
            tier_mask = subset_valid["tier_name"] == tier_name
            if tier_mask.sum() == 0:
                continue
            ax.scatter(
                x[tier_mask.values], y[tier_mask.values],
                c=TIER_COLORS[tier_name], s=10, alpha=0.4,
                edgecolors="none",
            )

        # Identity line
        lims = [min(x.min(), y.min()) - 0.2, max(x.max(), y.max()) + 0.2]
        ax.plot(lims, lims, "k--", linewidth=0.6, alpha=0.5, label="Identity")

        # Regression line on the native ARR percentage-point scale.
        slope = intercept = r2 = None
        if len(x) > 2:
            X_sm = sm.add_constant(x)
            ols = sm.OLS(y, X_sm).fit()
            intercept = ols.params[0]
            slope = ols.params[1]
            r2 = ols.rsquared

        if slope is not None and intercept is not None:
            x_line = np.linspace(lims[0], lims[1], 100)
            y_line = intercept + slope * x_line
            ax.plot(x_line, y_line, color=MODEL_COLORS.get(model, "blue"),
                    linewidth=1.2, label="OLS fit")

        display_name = MODEL_DISPLAY.get(model, model)
        ax.set_title(display_name, fontsize=9, fontweight="bold")
        ax.set_xlabel("Reference ARR (pp)", fontsize=8)
        ax.set_ylabel("LLM-estimated ARR (pp)", fontsize=8)
        ax.tick_params(labelsize=7)

        # Stats annotation
        ann_parts = [f"N={len(x)}"]
        if slope is not None:
            ann_parts.append(f"Slope={slope:.3f}")
        if r2 is not None:
            ann_parts.append(f"R$^2$={r2:.3f}")
        ax.text(
            0.03, 0.97, "\n".join(ann_parts), transform=ax.transAxes, fontsize=7,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.7", alpha=0.85),
        )

        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect("equal", adjustable="box")

    for idx in range(n_models, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(
        "Calibration: LLM-Predicted vs Reference ARR",
        fontsize=10, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    out_path = FIG_DIR / "supp_fig2_calibration_regression.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path}")


# ---------------------------------------------------------------------------
# Supplementary Figure 3: Qualitative Agreement Matrices Per Model
# ---------------------------------------------------------------------------
def supp_fig3_agreement_matrices():
    """Confusion matrix heatmaps of NNT strength categories per model."""
    print("  [Supp 3] Agreement matrices ...")
    kappa_data = load_json(KAPPA_JSON)
    per_model = kappa_data.get("per_model", {})

    if not per_model:
        print("    SKIP: No kappa data")
        return

    models = sorted(per_model.keys())
    n_models = len(models)

    if n_models <= 3:
        nrows, ncols = 1, n_models
        fig_h = 3.8
    else:
        nrows, ncols = 2, 3
        fig_h = 7.0

    fig, axes = plt.subplots(nrows, ncols, figsize=(DOUBLE_COL_W, fig_h))
    if n_models == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    cat_short = ["VS", "S", "M", "W", "Mg"]

    for idx, model in enumerate(models):
        ax = axes[idx]
        d = per_model[model]
        cm = np.array(d["confusion_matrix"])
        kappa = d.get("kappa_quadratic_weighted", d.get("kappa", 0))
        exact = d.get("exact_agreement", 0)

        # Normalize rows to percentages for visual clarity
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = np.where(row_sums > 0, cm / row_sums * 100, 0)

        sns.heatmap(
            cm_pct, ax=ax, annot=True, fmt=".0f", cmap="Blues",
            xticklabels=cat_short, yticklabels=cat_short,
            cbar=False, linewidths=0.5, linecolor="white",
            annot_kws={"size": 7},
        )

        # Overlay raw counts in smaller font
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j] > 0:
                    ax.text(
                        j + 0.5, i + 0.75, f"({cm[i, j]})",
                        ha="center", va="center", fontsize=5, color="0.4",
                    )

        display_name = MODEL_DISPLAY.get(model, model)
        ax.set_title(
            f"{display_name}\n"
            f"kappa={kappa:.3f}, exact={exact:.1%}",
            fontsize=8, fontweight="bold",
        )
        ax.set_xlabel("LLM Category", fontsize=7)
        ax.set_ylabel("Reference Category", fontsize=7)
        ax.tick_params(labelsize=6)

    for idx in range(n_models, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(
        "Five-Category NNT Sensitivity Agreement (row-normalized %)",
        fontsize=10, fontweight="bold", y=1.03,
    )

    # Category legend
    cat_legend = "Sensitivity scheme: VS=Very Strong (1-2), S=Strong (2-5), M=Moderate (5-10), W=Weak (10-20), Mg=Marginal (>20)"
    fig.text(0.5, -0.02, cat_legend, ha="center", fontsize=6.5, style="italic")

    fig.tight_layout()
    out_path = FIG_DIR / "supp_fig3_agreement_matrices.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path}")


# ---------------------------------------------------------------------------
# Supplementary Figure 4: Confidence Calibration
# ---------------------------------------------------------------------------
def supp_fig4_confidence_calibration():
    """Box/violin plot: absolute error grouped by self-reported confidence."""
    print("  [Supp 4] Confidence calibration ...")
    merged = build_merged_data()
    conf_data = load_json(CONFIDENCE_JSON)

    if merged.empty:
        print("    SKIP: No merged data")
        return

    merged["abs_error_arr_pp"] = merged["ba_diff"].abs() * 100.0
    merged["confidence"] = merged["confidence"].str.lower().str.strip()

    # Filter to known confidence levels
    valid_conf = ["high", "medium", "low"]
    plot_data = merged[merged["confidence"].isin(valid_conf)].copy()

    if plot_data.empty:
        print("    SKIP: No confidence data")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL_W, 3.8))

    # --- Panel A: Overall violin plot ---
    conf_order = ["high", "medium", "low"]
    palette = {c: CONFIDENCE_COLORS[c] for c in conf_order}

    sns.violinplot(
        data=plot_data, x="confidence", y="abs_error_arr_pp",
        order=conf_order, palette=palette,
        inner="box", ax=ax1, linewidth=0.8, saturation=0.7,
        cut=0,
    )

    # Overlay individual points
    sns.stripplot(
        data=plot_data, x="confidence", y="abs_error_arr_pp",
        order=conf_order, color="0.3", size=2, alpha=0.15,
        jitter=0.2, ax=ax1, zorder=1,
    )

    ax1.set_xlabel("Self-Reported Confidence")
    ax1.set_ylabel("|ARR error| (pp)")
    ax1.set_title("A. Error by Confidence Level", fontsize=10, fontweight="bold")

    # Add annotation from pre-computed data
    if conf_data and "overall" in conf_data:
        ann_parts = []
        for conf in conf_order:
            d = conf_data["overall"].get(conf, {})
            n = d.get("n", 0)
            mae = d.get("mae_arr_pct_points", 0)
            ann_parts.append(f"{conf}: N={n}, MAE={mae:.3f}")
        ann = "\n".join(ann_parts)
        ax1.text(
            0.97, 0.97, ann, transform=ax1.transAxes, fontsize=6.5,
            verticalalignment="top", horizontalalignment="right",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="0.7", alpha=0.85),
        )

    if conf_data and "kruskal_wallis" in conf_data:
        kw = conf_data["kruskal_wallis"]
        p = kw.get("p_value", 1)
        p_str = f"p < 0.001" if p < 0.001 else f"p = {p:.3f}"
        ax1.text(
            0.5, 1.02, f"Kruskal-Wallis {p_str}",
            transform=ax1.transAxes, fontsize=7, ha="center", style="italic",
        )

    # --- Panel B: Per-model breakdown ---
    models = sorted(plot_data["model"].unique())
    conf_means = []
    for model in models:
        for conf in conf_order:
            sub = plot_data[(plot_data["model"] == model) & (plot_data["confidence"] == conf)]
            if len(sub) > 0:
                conf_means.append({
                    "model": MODEL_DISPLAY.get(model, model),
                    "confidence": conf,
                    "mae": sub["abs_error_arr_pp"].mean(),
                    "n": len(sub),
                })

    if conf_means:
        cm_df = pd.DataFrame(conf_means)
        bar_data = cm_df.pivot(index="model", columns="confidence", values="mae")
        bar_data = bar_data.reindex(columns=conf_order)
        bar_data.plot(
            kind="bar", ax=ax2,
            color=[CONFIDENCE_COLORS[c] for c in conf_order],
            edgecolor="white", linewidth=0.5,
        )
        ax2.set_xlabel("")
        ax2.set_ylabel("Mean |ARR error| (pp)")
        ax2.set_title("B. MAE by Model and Confidence", fontsize=10, fontweight="bold")
        ax2.legend(title="Confidence", fontsize=6, title_fontsize=7)
        ax2.tick_params(axis="x", rotation=25, labelsize=7)
    else:
        ax2.text(0.5, 0.5, "Insufficient data", transform=ax2.transAxes,
                 ha="center", va="center")

    fig.tight_layout()
    out_path = FIG_DIR / "supp_fig4_confidence_calibration.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path}")


# ---------------------------------------------------------------------------
# Supplementary Figure 5: Cross-Tier Agreement
# ---------------------------------------------------------------------------
def supp_fig5_cross_tier_agreement():
    """Scatter plots comparing NNTs of overlapping pairs across tiers."""
    print("  [Supp 5] Cross-tier agreement ...")

    ref_df = load_reference_nnt()
    if ref_df.empty:
        print("    SKIP: No reference data")
        return

    # Normalize intervention/condition for matching across tiers
    ref_df["intv_lower"] = ref_df["intervention"].astype(str).str.lower().str.strip()
    ref_df["cond_lower"] = ref_df["condition"].astype(str).str.lower().str.strip()

    # Get median NNT per (intervention, condition, tier)
    tier_medians = (
        ref_df.groupby(["intv_lower", "cond_lower", "tier_name"])["nnt"]
        .median()
        .reset_index()
    )

    # Find pairs that appear in multiple tiers
    pair_tier_counts = (
        tier_medians.groupby(["intv_lower", "cond_lower"])["tier_name"]
        .nunique()
        .reset_index()
        .rename(columns={"tier_name": "n_tiers"})
    )
    multi_tier_pairs = pair_tier_counts[pair_tier_counts["n_tiers"] >= 2]

    if multi_tier_pairs.empty:
        print("    SKIP: No pairs appear in multiple tiers")
        # Fallback: compare tier-level distributions instead
        _supp_fig5_distribution_fallback(ref_df)
        return

    # Pivot: rows = pairs, columns = tiers
    pivot = tier_medians.merge(multi_tier_pairs[["intv_lower", "cond_lower"]],
                                on=["intv_lower", "cond_lower"])
    pivot_wide = pivot.pivot_table(
        index=["intv_lower", "cond_lower"],
        columns="tier_name",
        values="nnt",
    )

    # Create pairwise tier comparison scatter plots
    tier_pairs_to_compare = []
    available_tiers = [t for t in TIER_ORDER if t in pivot_wide.columns]
    for i in range(len(available_tiers)):
        for j in range(i + 1, len(available_tiers)):
            t1, t2 = available_tiers[i], available_tiers[j]
            valid = pivot_wide[[t1, t2]].dropna()
            if len(valid) >= 3:
                tier_pairs_to_compare.append((t1, t2, valid))

    if not tier_pairs_to_compare:
        print("    SKIP: Not enough overlapping pairs across tiers")
        _supp_fig5_distribution_fallback(ref_df)
        return

    n_plots = len(tier_pairs_to_compare)
    ncols = min(n_plots, 3)
    nrows = (n_plots + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(DOUBLE_COL_W, 3.5 * nrows))
    if n_plots == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes).flatten()

    for idx, (t1, t2, valid) in enumerate(tier_pairs_to_compare):
        ax = axes[idx]
        x = valid[t1].values
        y = valid[t2].values

        ax.scatter(x, y, c="0.3", s=25, alpha=0.6, edgecolors="white", linewidths=0.3)

        # Identity line
        max_val = max(x.max(), y.max()) * 1.2
        min_val = min(x.min(), y.min()) * 0.8
        ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=0.8, alpha=0.5)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"{t1} NNT", fontsize=8)
        ax.set_ylabel(f"{t2} NNT", fontsize=8)
        ax.set_title(f"{t1} vs {t2} (N={len(valid)})", fontsize=9, fontweight="bold")

        # Correlation
        if len(x) >= 3:
            log_x, log_y = np.log10(x), np.log10(y)
            r, p = sp_stats.pearsonr(log_x, log_y)
            p_str = "p < 0.001" if p < 0.001 else f"p={p:.3f}"
            ax.text(
                0.03, 0.97, f"r={r:.3f} ({p_str})",
                transform=ax.transAxes, fontsize=7, verticalalignment="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor="0.7", alpha=0.85),
            )
        ax.tick_params(labelsize=7)

    for idx in range(n_plots, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(
        "Cross-Tier Agreement: Reference NNTs from Overlapping Pairs",
        fontsize=10, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    out_path = FIG_DIR / "supp_fig5_cross_tier_agreement.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path}")


def _supp_fig5_distribution_fallback(ref_df: pd.DataFrame):
    """Fallback: compare tier-level NNT distributions when no overlapping pairs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(DOUBLE_COL_W, 3.8))

    # Panel A: Box plot of log NNT by tier
    ref_df["log_nnt"] = np.log10(ref_df["nnt"].clip(lower=0.5))
    order = [t for t in TIER_ORDER if t in ref_df["tier_name"].unique()]
    palette = {t: TIER_COLORS[t] for t in order}

    sns.boxplot(
        data=ref_df, x="tier_name", y="log_nnt",
        order=order, palette=palette, ax=ax1,
        linewidth=0.8, flierprops=dict(marker=".", markersize=2, alpha=0.3),
    )
    ax1.set_xlabel("Evidence Tier")
    ax1.set_ylabel("log$_{10}$(NNT)")
    ax1.set_title("A. NNT Distribution by Tier", fontsize=10, fontweight="bold")
    ax1.tick_params(labelsize=8)

    # Panel B: ECDF per tier
    for tier_name in order:
        subset = ref_df[ref_df["tier_name"] == tier_name]["nnt"].sort_values()
        ecdf = np.arange(1, len(subset) + 1) / len(subset)
        ax2.plot(subset, ecdf, label=tier_name, color=TIER_COLORS[tier_name], linewidth=1.2)

    ax2.set_xscale("log")
    ax2.set_xlabel("NNT (log scale)")
    ax2.set_ylabel("Cumulative Proportion")
    ax2.set_title("B. Empirical CDF by Tier", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=7, frameon=True)
    ax2.tick_params(labelsize=8)

    fig.suptitle(
        "NNT Distributions Across Evidence Tiers",
        fontsize=10, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    out_path = FIG_DIR / "supp_fig5_cross_tier_agreement.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path} (distribution fallback)")


# ---------------------------------------------------------------------------
# Supplementary Figure 6: MIMIC Love Plots
# ---------------------------------------------------------------------------
def supp_fig6_mimic_love_plots():
    """Love plots showing covariate balance (SMD) for MIMIC-IV propensity matching."""
    print("  [Supp 6] MIMIC love plots ...")

    if not MIMIC_BALANCE_DIR.exists():
        print(f"    SKIP: Balance diagnostics directory not found: {MIMIC_BALANCE_DIR}")
        return

    balance_files = sorted(MIMIC_BALANCE_DIR.glob("*.json"))
    if not balance_files:
        print("    SKIP: No balance diagnostic files found")
        return

    # Load cohort summaries for before/after comparison
    mimic_cohort = load_json(MIMIC_COHORT_JSON)

    # Load all balance data
    balance_data = {}
    for bf in balance_files:
        name = bf.stem.replace("_", " ")
        with open(bf, "r", encoding="utf-8") as f:
            balance_data[name] = json.load(f)

    n_interventions = len(balance_data)
    ncols = min(3, n_interventions)
    nrows = (n_interventions + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(DOUBLE_COL_W, max(3.5, 2.5 * nrows)),
    )
    if n_interventions == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes).flatten()

    COVARIATE_DISPLAY = {
        "age": "Age",
        "gender_m": "Male sex",
        "adm_emergency": "Emergency admit",
        "adm_elective": "Elective admit",
        "adm_urgent": "Urgent admit",
        "cm_chf": "CHF",
        "cm_diabetes": "Diabetes",
        "cm_renal": "Renal disease",
        "cm_liver": "Liver disease",
        "cm_copd": "COPD",
        "cm_cancer": "Cancer",
        "cm_hypertension": "Hypertension",
        "icu_los": "ICU LOS",
    }

    for idx, (name, data) in enumerate(sorted(balance_data.items())):
        ax = axes[idx]
        smds = data.get("covariate_smds", {})

        if not smds:
            ax.set_visible(False)
            continue

        covariates = list(smds.keys())
        smd_values = [abs(smds[c]) for c in covariates]
        display_names = [COVARIATE_DISPLAY.get(c, c) for c in covariates]

        y_pos = range(len(covariates))

        # After matching (available data)
        ax.scatter(
            smd_values, y_pos,
            c="#2ca02c", s=30, zorder=3, marker="o", edgecolors="white", linewidths=0.3,
            label="After matching",
        )

        # Threshold line at 0.1
        ax.axvline(0.1, color="#d62728", linewidth=0.8, linestyle="--", alpha=0.7, label="SMD=0.1")

        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(display_names, fontsize=6)
        ax.set_xlabel("|SMD|", fontsize=7)

        # Title with balance status
        all_balanced = data.get("all_balanced", False)
        max_smd = data.get("max_smd", max(smd_values) if smd_values else 0)
        status = "Balanced" if all_balanced else "Imbalanced"
        status_color = "#2ca02c" if all_balanced else "#d62728"

        title_short = name[:28]
        ax.set_title(
            f"{title_short}\nmax|SMD|={max_smd:.3f}",
            fontsize=7, fontweight="bold", color=status_color,
        )
        ax.set_xlim(-0.01, max(0.15, max(smd_values) * 1.2))
        ax.tick_params(labelsize=6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for idx in range(n_interventions, len(axes)):
        axes[idx].set_visible(False)

    # Shared legend
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2ca02c",
               markersize=6, label="After matching"),
        Line2D([0], [0], color="#d62728", linewidth=0.8, linestyle="--",
               label="SMD threshold (0.1)"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=2, fontsize=7,
        frameon=True, framealpha=0.9, edgecolor="0.7",
        bbox_to_anchor=(0.5, -0.03),
    )

    fig.suptitle(
        "MIMIC-IV Propensity Score Balance: Covariate Standardized Mean Differences",
        fontsize=10, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    out_path = FIG_DIR / "supp_fig6_mimic_love_plots.png"
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_path}")


# ---------------------------------------------------------------------------
# CLI and orchestration
# ---------------------------------------------------------------------------
MAIN_FIGURES = {
    "1": ("Fig 1: Reference NNT Distribution", fig1_reference_distribution),
    "2": ("Fig 2: Bland-Altman Per Model", fig2_bland_altman_per_model),
    "3": ("Fig 3: Agreement by Tier", fig3_agreement_by_tier),
    "4": ("Fig 4: Hypothesis Predictions", fig4_hypothesis_predictions),
    "5": ("Fig 5: MIMIC Quasi-Prospective", fig5_mimic_quasi_prospective),
}

SUPP_FIGURES = {
    "s1": ("Supp Fig 1: Bland-Altman by Direction", supp_fig1_bland_altman_direction),
    "s2": ("Supp Fig 2: Calibration Regression", supp_fig2_calibration_regression),
    "s3": ("Supp Fig 3: Agreement Matrices", supp_fig3_agreement_matrices),
    "s4": ("Supp Fig 4: Confidence Calibration", supp_fig4_confidence_calibration),
    "s5": ("Supp Fig 5: Cross-Tier Agreement", supp_fig5_cross_tier_agreement),
    "s6": ("Supp Fig 6: MIMIC Love Plots", supp_fig6_mimic_love_plots),
}

ALL_FIGURES = {**MAIN_FIGURES, **SUPP_FIGURES}


def main():
    parser = argparse.ArgumentParser(
        description="Generate publication-quality figures for the NNT estimation paper."
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Generate only main figures (skip supplementary)",
    )
    parser.add_argument(
        "--figure", type=str, default=None,
        help="Generate a single figure. Use 1-5 for main, s1-s6 for supplementary.",
    )
    args = parser.parse_args()

    _set_pub_style()
    print("=" * 70)
    print("NNT Paper -- Publication Figure Generation")
    print("=" * 70)
    print(f"  Output directory: {FIG_DIR}")
    print()

    if args.figure:
        key = args.figure.lower()
        if key in ALL_FIGURES:
            name, func = ALL_FIGURES[key]
            print(f"Generating: {name}")
            func()
        else:
            print(f"ERROR: Unknown figure '{args.figure}'.")
            print(f"  Valid: {', '.join(sorted(ALL_FIGURES.keys()))}")
            sys.exit(1)
    elif args.quick:
        print("Generating MAIN figures only (--quick mode) ...")
        print()
        for key in sorted(MAIN_FIGURES.keys()):
            name, func = MAIN_FIGURES[key]
            print(f"--- {name} ---")
            func()
            print()
    else:
        print("Generating ALL figures (5 main + 6 supplementary) ...")
        print()
        for key in sorted(MAIN_FIGURES.keys()):
            name, func = MAIN_FIGURES[key]
            print(f"--- {name} ---")
            func()
            print()
        for key in sorted(SUPP_FIGURES.keys(), key=lambda k: int(k[1:])):
            name, func = SUPP_FIGURES[key]
            print(f"--- {name} ---")
            func()
            print()

    print("=" * 70)
    print("Done. All figures saved to: figures/")
    print("=" * 70)


if __name__ == "__main__":
    main()
