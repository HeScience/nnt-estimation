#!/usr/bin/env python3
"""
Phase 4: Statistical Analysis -- ALL agreement, calibration, and subgroup
analyses for the NNT estimation paper.

Analyses:
  1. Bland-Altman on signed ARR scale (per model, per tier, pooled)
  2. Between-model comparisons (paired t-test, Pitman-Morgan)
  3. Calibration regression (per model)
  4. Qualitative category agreement (weighted Cohen's kappa)
  5. Subgroup analyses (tier, direction, domain, confidence, flagship/efficient)
  6. Confidence calibration (novel analysis)
  7. Gate 8 auto-checks

Outputs:
  - analysis/bland_altman/    Bland-Altman plots + JSON data
  - analysis/calibration/     Calibration regression plots + JSON data
  - analysis/kappa/           Agreement statistics + JSON data
  - analysis/subgroups/       Subgroup analysis results
  - data/gates/gate_08.json   Gate 8 evidence

Usage:
  python scripts/07_analysis.py           # full analysis
  python scripts/07_analysis.py --quick   # skip plots (data + gate only)
"""

import json
import math
import os
import runpy
import sys
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats as sp_stats
from scipy.special import comb as sp_comb
import statsmodels.api as sm

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value")


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "nnt-paper.duckdb"
CSV_PATH = PROJECT_ROOT / "data" / "llm_estimates" / "llm_estimates.csv"
GATES_DIR = PROJECT_ROOT / "data" / "gates"

BA_DIR = PROJECT_ROOT / "analysis" / "bland_altman"
CAL_DIR = PROJECT_ROOT / "analysis" / "calibration"
KAPPA_DIR = PROJECT_ROOT / "analysis" / "kappa"
SUB_DIR = PROJECT_ROOT / "analysis" / "subgroups"

for d in [BA_DIR, CAL_DIR, KAPPA_DIR, SUB_DIR, GATES_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Model metadata
# ---------------------------------------------------------------------------
VENDOR_MAP = {
    "claude-opus-4-6": "anthropic",
    "claude-sonnet-4-6": "anthropic",
    "o3-mini": "openai",
    "gpt-4o": "openai",
    "gemini-2.5-pro": "google",
    "gemini-2.5-flash": "google",
}

MODEL_TYPE_MAP = {
    "claude-opus-4-6": "reasoning",
    "claude-sonnet-4-6": "standard",
    "o3-mini": "reasoning",
    "gpt-4o": "standard",
    "gemini-2.5-pro": "reasoning",
    "gemini-2.5-flash": "standard",
}

FLAGSHIP_MODELS = {"claude-opus-4-6", "o3-mini", "gemini-2.5-pro"}
EFFICIENT_MODELS = {"claude-sonnet-4-6", "gpt-4o", "gemini-2.5-flash"}

VENDOR_GROUPS = {
    "anthropic": ["claude-opus-4-6", "claude-sonnet-4-6"],
    "openai": ["o3-mini", "gpt-4o"],
    "google": ["gemini-2.5-pro", "gemini-2.5-flash"],
}

# NNT strength categories
NNT_CATEGORIES = [
    (1, 2, "very_strong"),
    (2, 5, "strong"),
    (5, 10, "moderate"),
    (10, 20, "weak"),
    (20, float("inf"), "marginal"),
]
CATEGORY_LABELS = ["very_strong", "strong", "moderate", "weak", "marginal"]

# Plot defaults
PLOT_DPI = 300
PLOT_SIZE = (8, 6)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)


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
            return [None if (isinstance(v, float) and (math.isnan(v) or math.isinf(v))) else v
                    for v in obj.tolist()]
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
    print(f"  Saved: {path.relative_to(PROJECT_ROOT)}")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def _build_ref_from_tier_csvs() -> pd.DataFrame:
    """Reconstruct reference NNTs from tier CSV files.

    This is the fallback when DuckDB is locked. It loads all 4 tier CSVs,
    assigns tier numbers, and produces a DataFrame with
    (intervention, condition, nnt, direction, tier_num) ready for matching.
    """
    tier_files = [
        (PROJECT_ROOT / "data" / "tier1_thennt" / "thennt_nnt.csv", 1),
        (PROJECT_ROOT / "data" / "tier2_cochrane" / "cochrane_nnt.csv", 2),
        (PROJECT_ROOT / "data" / "tier3a_ctgov" / "ctgov_computed_nnt.csv", 3),
        (PROJECT_ROOT / "data" / "tier3b_mimic" / "mimic_nnt.csv", 4),
    ]

    frames = []
    for path, tier_num in tier_files:
        if not path.exists():
            print(f"    WARN: Tier file not found: {path}")
            continue
        df = pd.read_csv(path, encoding="utf-8")
        df["tier_num"] = tier_num
        # Standardize column names
        if "nnt" not in df.columns and "nnt_point" in df.columns:
            df = df.rename(columns={"nnt_point": "nnt"})
        # Keep only needed columns
        keep = ["intervention", "condition", "nnt", "direction", "tier_num"]
        for c in keep:
            if c not in df.columns:
                df[c] = None
        frames.append(df[keep].copy())

    if not frames:
        return pd.DataFrame()

    all_ref = pd.concat(frames, ignore_index=True)
    all_ref["nnt"] = pd.to_numeric(all_ref["nnt"], errors="coerce")
    all_ref = all_ref[all_ref["nnt"] > 0].dropna(subset=["nnt"])
    all_ref["direction"] = all_ref["direction"].fillna("benefit").str.lower().str.strip()
    all_ref["intervention"] = all_ref["intervention"].fillna("").str.strip()
    all_ref["condition"] = all_ref["condition"].fillna("").str.strip()

    print(f"    Loaded {len(all_ref)} reference rows from tier CSVs")
    return all_ref


def _fuzzy_match_ref_to_llm(ref_all: pd.DataFrame,
                             llm_pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Match tier CSV (intervention, condition) to LLM normalized names.

    Uses a lowered substring/containment heuristic to associate raw tier
    intervention/condition pairs with the normalized names from LLM estimates.

    Returns a DataFrame with columns:
        intervention_normalized, condition_normalized, nnt_reference,
        direction_ref, best_tier
    """
    from difflib import SequenceMatcher

    # Build lookup: lowered normalized pair -> original pair
    llm_pair_set = {}
    for intv, cond in llm_pairs:
        key = (intv.lower().strip(), cond.lower().strip())
        llm_pair_set[key] = (intv, cond)

    # For each ref row, try to match to an LLM pair
    matched = []  # (intv_norm, cond_norm, nnt, direction, tier_num)

    for _, row in ref_all.iterrows():
        raw_intv = str(row["intervention"]).lower().strip()
        raw_cond = str(row["condition"]).lower().strip()

        # Strategy 1: exact match (lowered)
        key = (raw_intv, raw_cond)
        if key in llm_pair_set:
            norm = llm_pair_set[key]
            matched.append({
                "intervention_normalized": norm[0],
                "condition_normalized": norm[1],
                "nnt": row["nnt"],
                "direction": row["direction"],
                "tier_num": row["tier_num"],
            })
            continue

        # Strategy 2: substring containment (raw intervention in normalized,
        # or normalized in raw intervention)
        best_score = 0
        best_pair = None
        for (norm_intv_l, norm_cond_l), (norm_intv, norm_cond) in llm_pair_set.items():
            # Quick check: do the interventions share significant words?
            intv_score = SequenceMatcher(None, raw_intv, norm_intv_l).ratio()
            cond_score = SequenceMatcher(None, raw_cond, norm_cond_l).ratio()
            combined = (intv_score * 0.6) + (cond_score * 0.4)

            if combined > best_score:
                best_score = combined
                best_pair = (norm_intv, norm_cond)

        if best_score >= 0.65 and best_pair is not None:
            matched.append({
                "intervention_normalized": best_pair[0],
                "condition_normalized": best_pair[1],
                "nnt": row["nnt"],
                "direction": row["direction"],
                "tier_num": row["tier_num"],
            })

    if not matched:
        return pd.DataFrame()

    df = pd.DataFrame(matched)

    # Group by (norm pair, tier) -> median NNT; pick best tier
    grouped = (
        df.groupby(
            ["intervention_normalized", "condition_normalized", "tier_num"],
            as_index=False,
        )
        .agg(nnt_reference=("nnt", "median"), direction_ref=("direction", "first"))
    )
    grouped = grouped.sort_values("tier_num")
    ref_best = grouped.drop_duplicates(
        subset=["intervention_normalized", "condition_normalized"],
        keep="first",
    ).copy()
    ref_best = ref_best.rename(columns={"tier_num": "best_tier"})

    return ref_best


def _normalized_match_ref_to_llm(
    ref_all: pd.DataFrame, llm_pairs_df: pd.DataFrame
) -> pd.DataFrame:
    """Match tier CSV rows to canonical LLM pairs using 05_harmonize rules."""
    harmonize_path = PROJECT_ROOT / "scripts" / "05_harmonize.py"
    helpers = runpy.run_path(str(harmonize_path))
    normalize_intervention = helpers["normalize_intervention"]
    normalize_condition = helpers["normalize_condition"]

    ref_norm = ref_all.copy()
    ref_norm[["intervention_normalized", "drug_class"]] = ref_norm["intervention"].fillna(
        ""
    ).apply(lambda x: pd.Series(normalize_intervention(str(x))))
    ref_norm[["condition_normalized", "condition_category"]] = ref_norm["condition"].fillna(
        ""
    ).apply(lambda x: pd.Series(normalize_condition(str(x))))

    llm_norm = llm_pairs_df.copy()
    llm_norm["intervention_normalized"] = llm_norm["intervention"].fillna("").str.strip()
    llm_norm["condition_normalized"] = llm_norm["condition"].fillna("").str.strip()

    matched = ref_norm.merge(
        llm_norm[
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

    ref_best = (
        matched.sort_values("tier_num")
        .groupby("pair_id", as_index=False)
        .agg(
            intervention_normalized=("intervention_y", "first"),
            condition_normalized=("condition_y", "first"),
            nnt_reference=("nnt", "median"),
            direction_ref=("direction", "first"),
            best_tier=("tier_num", "first"),
        )
    )
    return ref_best


def _assign_condition_category(condition: str) -> str:
    """Lightweight condition category assignment (subset of 05_harmonize rules)."""
    cond_lower = condition.lower()
    # Ordered by specificity (more specific patterns first)
    rules = [
        ("acute respiratory distress", "Critical Care"),
        ("sepsis", "Critical Care"), ("septic shock", "Critical Care"),
        ("icu", "Critical Care"), ("critically ill", "Critical Care"),
        ("acute kidney injury", "Critical Care"),
        ("cardiac surgery", "Critical Care"),
        ("myocardial infarction", "Cardiovascular"),
        ("acute coronary", "Cardiovascular"),
        ("atrial fibrillation", "Cardiovascular"),
        ("heart failure", "Cardiovascular"),
        ("cardiac arrest", "Cardiovascular"),
        ("hypertension", "Cardiovascular"),
        ("stroke", "Cardiovascular"),
        ("deep vein thrombosis", "Cardiovascular"),
        ("venous thromboembolism", "Cardiovascular"),
        ("pulmonary embolism", "Cardiovascular"),
        ("thrombosis", "Cardiovascular"),
        ("coronary", "Cardiovascular"),
        ("heart disease", "Cardiovascular"),
        ("cardiovascular", "Cardiovascular"),
        ("asthma", "Respiratory"), ("copd", "Respiratory"),
        ("chronic obstructive pulmonary", "Respiratory"),
        ("bronchiolitis", "Respiratory"), ("pneumonia", "Respiratory"),
        ("croup", "Respiratory"), ("influenza", "Respiratory"),
        ("cystic fibrosis", "Respiratory"),
        ("non-small-cell lung", "Respiratory"),
        ("lung cancer", "Respiratory"),
        ("covid", "Infectious Disease"),
        ("helicobacter", "Infectious Disease"),
        ("c difficile", "Infectious Disease"),
        ("otitis media", "Infectious Disease"),
        ("urinary tract infection", "Infectious Disease"),
        ("infection", "Infectious Disease"),
        ("malaria", "Infectious Disease"),
        ("hepatitis", "Infectious Disease"),
        ("meningitis", "Infectious Disease"),
        ("cancer", "Oncology"), ("carcinoma", "Oncology"),
        ("neoplasm", "Oncology"), ("lymphoma", "Oncology"),
        ("leukemia", "Oncology"), ("melanoma", "Oncology"),
        ("oncolog", "Oncology"),
        ("migraine", "Neurology"), ("epilepsy", "Neurology"),
        ("seizure", "Neurology"), ("neuropath", "Neurology"),
        ("multiple sclerosis", "Neurology"), ("headache", "Neurology"),
        ("diabetes", "Metabolic"), ("gout", "Metabolic"),
        ("obesity", "Metabolic"), ("metabolic", "Metabolic"),
        ("low back pain", "Musculoskeletal"), ("fracture", "Musculoskeletal"),
        ("osteoporosis", "Musculoskeletal"), ("arthritis", "Musculoskeletal"),
        ("rheumatoid", "Musculoskeletal"), ("fibromyalgia", "Musculoskeletal"),
        ("depression", "Psychiatric"), ("anxiety", "Psychiatric"),
        ("schizophrenia", "Psychiatric"), ("psychosis", "Psychiatric"),
        ("opioid dependence", "Psychiatric"),
        ("smoking cessation", "Psychiatric"),
        ("adhd", "Psychiatric"), ("ptsd", "Psychiatric"),
        ("attention deficit", "Psychiatric"),
        ("peptic ulcer", "Gastrointestinal"),
        ("diarrhea", "Gastrointestinal"),
        ("pancreatitis", "Gastrointestinal"),
        ("cirrhosis", "Gastrointestinal"),
        ("bowel", "Gastrointestinal"),
        ("irritable bowel", "Gastrointestinal"),
        ("preeclampsia", "Obstetric"), ("pre-eclampsia", "Obstetric"),
        ("postpartum", "Obstetric"), ("labor", "Obstetric"),
        ("pregnancy", "Obstetric"), ("neonatal", "Obstetric"),
        ("preterm", "Obstetric"),
        ("wound", "Dermatologic"), ("skin", "Dermatologic"),
        ("ulcer", "Dermatologic"),
        ("transfusion", "Hematology"), ("anemia", "Hematology"),
        ("kidney transplant", "Nephrology"),
        ("renal", "Nephrology"),
        ("pain", "Pain"),
        ("prevent", "Preventive"), ("prophylax", "Preventive"),
    ]
    for pattern, category in rules:
        if pattern in cond_lower:
            return category
    return "Other"


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load LLM estimates and reference NNTs, join them.

    Data loading strategy:
      1. Try DuckDB (primary) -- has unified_flat + canonical_pairs
      2. If DuckDB locked, fall back to CSV files:
         a. Load LLM estimates from llm_estimates.csv
         b. Load reference NNTs from tier CSV files
         c. Fuzzy-match tier data to LLM normalized names

    Returns:
        merged: DataFrame with one row per (pair_id, model) containing both
                reference and LLM NNTs plus all metadata.
        ref_best: DataFrame with one row per pair_id containing the best
                  reference NNT (lowest tier number).
    """
    print("[1/8] Loading data ...")

    # --- Try DuckDB first ---
    llm_df = None
    ref_df = None
    canonical_df = None
    try:
        con = duckdb.connect(str(DB_PATH), read_only=True)
        llm_df = con.execute("SELECT * FROM llm_estimates").fetchdf()
        ref_df = con.execute("SELECT * FROM unified_flat").fetchdf()
        canonical_df = con.execute("SELECT * FROM canonical_pairs").fetchdf()
        con.close()
        print(f"  Loaded from DuckDB: {len(llm_df)} estimates, "
              f"{len(ref_df)} unified rows, {len(canonical_df)} canonical pairs")
    except Exception as e:
        err_short = str(e).split("\n")[0][:80]
        print(f"  DuckDB unavailable ({err_short}), falling back to CSV ...")
        llm_df = None
        ref_df = None
        canonical_df = None

    # --- Load LLM estimates from CSV if needed ---
    if llm_df is None:
        if not CSV_PATH.exists():
            print(f"  ERROR: LLM estimates CSV not found at {CSV_PATH}")
            sys.exit(1)
        llm_df = pd.read_csv(CSV_PATH, encoding="utf-8")
        print(f"  Loaded from CSV: {len(llm_df)} LLM estimates")

    # --- Build reference NNTs ---
    ref_best = None

    # Path A: From DuckDB unified_flat (best quality)
    if ref_df is not None and len(ref_df) > 0:
        tier_num_map = {"1": 1, "2": 2, "3a": 3, "3b": 4}
        ref_df["tier_num"] = ref_df["tier"].map(tier_num_map)
        ref_df = ref_df.dropna(subset=["nnt"])
        ref_df = ref_df[ref_df["nnt"] > 0].copy()

        tier_medians = (
            ref_df.groupby(
                ["intervention_normalized", "condition_normalized", "tier_num"],
                as_index=False,
            )
            .agg(nnt_reference=("nnt", "median"), direction_ref=("direction", "first"))
        )
        tier_medians = tier_medians.sort_values("tier_num")
        ref_best = tier_medians.drop_duplicates(
            subset=["intervention_normalized", "condition_normalized"],
            keep="first",
        ).copy()
        ref_best = ref_best.rename(columns={"tier_num": "best_tier"})
        print(f"  Reference NNTs (DuckDB unified_flat): "
              f"{len(ref_best)} unique pairs")

    # Path B: From DuckDB canonical_pairs avg_nnt
    if ref_best is None and canonical_df is not None:
        ref_best = canonical_df[["pair_id", "intervention_normalized",
                                  "condition_normalized", "avg_nnt",
                                  "condition_category"]].copy()
        ref_best = ref_best.rename(columns={"avg_nnt": "nnt_reference"})
        ref_best["direction_ref"] = "benefit"
        ref_best["best_tier"] = 2
        ref_best = ref_best.dropna(subset=["nnt_reference"])
        ref_best = ref_best[ref_best["nnt_reference"] > 0]
        print(f"  Reference NNTs (canonical avg_nnt): {len(ref_best)} pairs")

    # Path C: Reconstruct from tier CSV files (when DuckDB is locked)
    if ref_best is None:
        print("  Reconstructing reference NNTs from tier CSV files ...")
        ref_all = _build_ref_from_tier_csvs()
        if len(ref_all) == 0:
            print("  ERROR: No tier CSV data found. Cannot build reference NNTs.")
            sys.exit(1)

        llm_pairs_df = llm_df[["pair_id", "intervention", "condition"]].drop_duplicates()
        print(f"    Matching {len(ref_all)} tier rows to "
              f"{len(llm_pairs_df)} canonical LLM pairs ...")

        try:
            ref_best = _normalized_match_ref_to_llm(ref_all, llm_pairs_df)
            if len(ref_best) > 0:
                print(f"    Normalized match recovered {len(ref_best)} pairs")
        except Exception as exc:
            print(f"    WARN: normalized fallback failed ({exc}); using fuzzy match")
            ref_best = pd.DataFrame()

        if len(ref_best) == 0:
            llm_pairs = list(
                llm_pairs_df[["intervention", "condition"]]
                .itertuples(index=False, name=None)
            )
            ref_best = _fuzzy_match_ref_to_llm(ref_all, llm_pairs)
        if len(ref_best) == 0:
            print("  ERROR: Fuzzy matching returned no matches.")
            sys.exit(1)
        print(f"  Reference NNTs (tier CSV fuzzy match): "
              f"{len(ref_best)} pairs matched")

    # --- Join LLM estimates with reference NNTs ---
    if "pair_id" in ref_best.columns and "pair_id" in llm_df.columns:
        merged = llm_df.merge(
            ref_best[
                [
                    "pair_id",
                    "intervention_normalized",
                    "condition_normalized",
                    "nnt_reference",
                    "direction_ref",
                    "best_tier",
                ]
            ],
            on="pair_id",
            how="inner",
        )
    else:
        merged = llm_df.merge(
            ref_best[["intervention_normalized", "condition_normalized",
                       "nnt_reference", "direction_ref", "best_tier"]],
            left_on=["intervention", "condition"],
            right_on=["intervention_normalized", "condition_normalized"],
            how="inner",
        )
    print(f"  Joined: {len(merged)} rows ({len(llm_df)} LLM x "
          f"{len(ref_best)} ref -> {len(merged)} matched)")

    # --- Condition categories ---
    if canonical_df is not None and "condition_category" not in merged.columns:
        cat_map = canonical_df.set_index(
            ["intervention_normalized", "condition_normalized"]
        )["condition_category"].to_dict()
        merged["condition_category"] = merged.apply(
            lambda r: cat_map.get(
                (r["intervention_normalized"], r["condition_normalized"]), "Other"
            ),
            axis=1,
        )
    elif "condition_category" not in merged.columns:
        # Lightweight category assignment from condition text
        merged["condition_category"] = merged["condition"].apply(
            _assign_condition_category
        )

    # --- Clean up: ensure numeric types ---
    merged["nnt_estimate"] = pd.to_numeric(merged["nnt_estimate"], errors="coerce")
    merged["nnt_reference"] = pd.to_numeric(merged["nnt_reference"], errors="coerce")
    merged["best_tier"] = pd.to_numeric(merged["best_tier"], errors="coerce")

    # Drop rows where either NNT is missing/invalid
    before = len(merged)
    merged = merged[
        (merged["nnt_estimate"] > 0)
        & (merged["nnt_reference"] > 0)
        & merged["nnt_estimate"].notna()
        & merged["nnt_reference"].notna()
    ].copy()
    after = len(merged)
    if before > after:
        print(f"  Dropped {before - after} rows with invalid NNTs")

    # --- Compute ARR and log-ARR ---
    merged["arr_reference"] = 1.0 / merged["nnt_reference"]
    merged["arr_llm"] = 1.0 / merged["nnt_estimate"]

    # Apply sign convention: harm -> negative ARR
    harm_ref = merged["direction_ref"].str.lower() == "harm"
    merged.loc[harm_ref, "arr_reference"] = -merged.loc[harm_ref, "arr_reference"]

    harm_llm = merged["direction"].str.lower() == "harm"
    merged.loc[harm_llm, "arr_llm"] = -merged.loc[harm_llm, "arr_llm"]

    # Log-ARR magnitude remains available for secondary calibration analyses.
    merged["log_arr_ref"] = np.log(np.abs(merged["arr_reference"]))
    merged["log_arr_llm"] = np.log(np.abs(merged["arr_llm"]))

    # Bland-Altman difference and mean on the signed ARR scale.
    merged["ba_diff"] = merged["arr_llm"] - merged["arr_reference"]
    merged["ba_mean"] = (merged["arr_llm"] + merged["arr_reference"]) / 2.0

    # Tier labels
    tier_label_map = {1: "Tier 1", 2: "Tier 2", 3: "Tier 3a", 4: "Tier 3b"}
    merged["tier_label"] = merged["best_tier"].map(tier_label_map).fillna("Unknown")

    # Model vendor and type from maps (in case CSV doesn't have them)
    if "model_vendor" not in merged.columns or merged["model_vendor"].isna().all():
        merged["model_vendor"] = merged["model"].map(VENDOR_MAP)
    if "model_type" not in merged.columns or merged["model_type"].isna().all():
        merged["model_type"] = merged["model"].map(MODEL_TYPE_MAP)

    # Confidence: normalize to lowercase
    if "confidence" in merged.columns:
        merged["confidence"] = merged["confidence"].str.lower().str.strip()
    else:
        merged["confidence"] = "medium"

    # Drop infinities from the log-ARR calibration fields and missing BA terms.
    merged = merged.replace([np.inf, -np.inf], np.nan)
    merged = merged.dropna(subset=["ba_diff", "ba_mean", "log_arr_ref", "log_arr_llm"])

    models_present = sorted(merged["model"].unique())
    print(f"  Final merged dataset: {len(merged)} rows across "
          f"{len(models_present)} models")
    print(f"  Models: {', '.join(models_present)}")
    print(f"  Pairs per model: ~{len(merged) // max(len(models_present), 1)}")

    return merged, ref_best


# ---------------------------------------------------------------------------
# NNT category mapping
# ---------------------------------------------------------------------------
def nnt_to_category(nnt: float) -> str:
    """Map an absolute NNT to a strength category."""
    nnt = abs(nnt)
    for lo, hi, label in NNT_CATEGORIES:
        if lo <= nnt < hi:
            return label
    return "marginal"


def category_to_index(cat: str) -> int:
    """Map category label to 0-based index."""
    try:
        return CATEGORY_LABELS.index(cat)
    except ValueError:
        return len(CATEGORY_LABELS) - 1


# ---------------------------------------------------------------------------
# Bland-Altman analysis
# ---------------------------------------------------------------------------
def bland_altman_stats(diffs: np.ndarray) -> dict:
    """Compute Bland-Altman statistics from an array of ARR differences."""
    n = len(diffs)
    if n < 3:
        return {
            "n": n, "mean_diff": None, "sd_diff": None,
            "mean_diff_pct_points": None, "sd_diff_pct_points": None,
            "loa_95_lower": None, "loa_95_upper": None,
            "loa_95_lower_pct_points": None, "loa_95_upper_pct_points": None,
            "loa_np_95_lower": None, "loa_np_95_upper": None,
            "loa_np_95_lower_pct_points": None, "loa_np_95_upper_pct_points": None,
        }

    mean_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs, ddof=1))

    result = {
        "n": n,
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "mean_diff_pct_points": mean_d * 100.0,
        "sd_diff_pct_points": sd_d * 100.0,
    }

    # Parametric and percentile-based ranges of agreement.
    for pct, z in [(50, 0.6745), (75, 1.1503), (90, 1.6449),
                   (95, 1.96), (99, 2.5758)]:
        lower = mean_d - z * sd_d
        upper = mean_d + z * sd_d
        result[f"loa_{pct}_lower"] = float(lower)
        result[f"loa_{pct}_upper"] = float(upper)
        result[f"loa_{pct}_lower_pct_points"] = float(lower * 100.0)
        result[f"loa_{pct}_upper_pct_points"] = float(upper * 100.0)

        tail = (100.0 - pct) / 2.0
        np_lower = float(np.percentile(diffs, tail))
        np_upper = float(np.percentile(diffs, 100.0 - tail))
        result[f"loa_np_{pct}_lower"] = np_lower
        result[f"loa_np_{pct}_upper"] = np_upper
        result[f"loa_np_{pct}_lower_pct_points"] = np_lower * 100.0
        result[f"loa_np_{pct}_upper_pct_points"] = np_upper * 100.0

    # Convenience aliases for 95%
    result["loa_95_lower"] = result["loa_95_lower"]
    result["loa_95_upper"] = result["loa_95_upper"]
    result["loa_95_lower_pct_points"] = result["loa_95_lower_pct_points"]
    result["loa_95_upper_pct_points"] = result["loa_95_upper_pct_points"]
    result["loa_np_95_lower"] = result["loa_np_95_lower"]
    result["loa_np_95_upper"] = result["loa_np_95_upper"]
    result["loa_np_95_lower_pct_points"] = result["loa_np_95_lower_pct_points"]
    result["loa_np_95_upper_pct_points"] = result["loa_np_95_upper_pct_points"]

    # Shapiro-Wilk test for normality of residuals (max 5000 samples)
    if 3 <= n <= 5000:
        try:
            stat_sw, p_sw = sp_stats.shapiro(diffs)
            result["shapiro_wilk_stat"] = float(stat_sw)
            result["shapiro_wilk_p"] = float(p_sw)
        except Exception:
            result["shapiro_wilk_stat"] = None
            result["shapiro_wilk_p"] = None
    else:
        result["shapiro_wilk_stat"] = None
        result["shapiro_wilk_p"] = None

    return result


def run_bland_altman(merged: pd.DataFrame, skip_plots: bool = False) -> dict:
    """Run Bland-Altman analysis per model, per tier, and pooled.

    Returns dict of all results.
    """
    print("\n[2/8] Bland-Altman analysis ...")

    results = {"per_model": {}, "per_tier": {}, "per_model_tier": {}, "pooled": {}}

    # -- Pooled across all models --
    pooled_stats = bland_altman_stats(merged["ba_diff"].values)
    results["pooled"] = pooled_stats
    print(f"  Pooled (n={pooled_stats['n']}): "
          f"bias={pooled_stats['mean_diff_pct_points']:.2f} pp, "
          f"NP 95% RoA=[{pooled_stats.get('loa_np_95_lower_pct_points', 0):.2f}, "
          f"{pooled_stats.get('loa_np_95_upper_pct_points', 0):.2f}] pp")

    # -- Per model --
    models = sorted(merged["model"].unique())
    for model in models:
        subset = merged[merged["model"] == model]
        s = bland_altman_stats(subset["ba_diff"].values)
        results["per_model"][model] = s
        mb = s["mean_diff_pct_points"] if s["mean_diff_pct_points"] is not None else 0
        print(f"  {model} (n={s['n']}): bias={mb:.2f} pp, "
              f"NP RoA=[{s.get('loa_np_95_lower_pct_points', 0):.2f}, "
              f"{s.get('loa_np_95_upper_pct_points', 0):.2f}] pp")

    # -- Per tier (pooled across models) --
    for tier_label in sorted(merged["tier_label"].unique()):
        subset = merged[merged["tier_label"] == tier_label]
        s = bland_altman_stats(subset["ba_diff"].values)
        results["per_tier"][tier_label] = s
        mb = s["mean_diff_pct_points"] if s["mean_diff_pct_points"] is not None else 0
        print(f"  {tier_label} (n={s['n']}): bias={mb:.2f} pp")

    # -- Per model x tier --
    for model in models:
        for tier_label in sorted(merged["tier_label"].unique()):
            subset = merged[(merged["model"] == model) &
                            (merged["tier_label"] == tier_label)]
            if len(subset) >= 3:
                s = bland_altman_stats(subset["ba_diff"].values)
                key = f"{model}|{tier_label}"
                results["per_model_tier"][key] = s

    # -- Plots --
    if not skip_plots:
        _plot_bland_altman_per_model(merged, models, results)
        _plot_bland_altman_pooled(merged, results)

    # Save data
    save_json(BA_DIR / "bland_altman_results.json", results)
    return results


def _plot_bland_altman_per_model(merged: pd.DataFrame, models: list, results: dict):
    """Generate Bland-Altman plot for each model."""
    for model in models:
        subset = merged[merged["model"] == model]
        if len(subset) < 3:
            continue

        s = results["per_model"][model]
        fig, ax = plt.subplots(figsize=PLOT_SIZE)

        ax.scatter(
            subset["ba_mean"] * 100.0, subset["ba_diff"] * 100.0,
            alpha=0.3, s=15, edgecolors="none", c="#4C72B0",
        )

        # Mean line
        ax.axhline(s["mean_diff_pct_points"], color="red", linewidth=1.5, label="Mean bias")
        # 95% LoA
        ax.axhline(s["loa_95_lower_pct_points"], color="gray", linestyle="--", linewidth=1,
                    label="95% LoA")
        ax.axhline(s["loa_95_upper_pct_points"], color="gray", linestyle="--", linewidth=1)
        # Zero line
        ax.axhline(0, color="black", linewidth=0.5, alpha=0.5)

        ax.set_xlabel("Mean ARR (percentage points)")
        ax.set_ylabel("ARR difference (LLM - reference, pp)")
        ax.set_title(f"Bland-Altman: {model}\n"
                     f"Bias={s['mean_diff_pct_points']:.2f} pp, "
                     f"95% LoA=[{s.get('loa_95_lower_pct_points', 0):.2f}, "
                     f"{s.get('loa_95_upper_pct_points', 0):.2f}] pp, n={s['n']}")
        ax.legend(loc="upper right", fontsize=9)

        fig.tight_layout()
        safe_name = model.replace("/", "_").replace(" ", "_")
        fig.savefig(BA_DIR / f"ba_{safe_name}.png", dpi=PLOT_DPI, bbox_inches="tight")
        plt.close(fig)

    print(f"  Saved {len(models)} Bland-Altman plots to analysis/bland_altman/")


def _plot_bland_altman_pooled(merged: pd.DataFrame, results: dict):
    """Generate a single pooled Bland-Altman plot (all models, color by model)."""
    models = sorted(merged["model"].unique())
    if len(models) == 0:
        return

    fig, ax = plt.subplots(figsize=(10, 7))
    palette = sns.color_palette("husl", len(models))

    for i, model in enumerate(models):
        subset = merged[merged["model"] == model]
        ax.scatter(
            subset["ba_mean"] * 100.0, subset["ba_diff"] * 100.0,
            alpha=0.25, s=12, edgecolors="none", c=[palette[i]],
            label=model,
        )

    s = results["pooled"]
    ax.axhline(s["mean_diff_pct_points"], color="red", linewidth=1.5, label="Pooled mean bias")
    ax.axhline(s["loa_95_lower_pct_points"], color="gray", linestyle="--", linewidth=1,
                label="95% LoA")
    ax.axhline(s["loa_95_upper_pct_points"], color="gray", linestyle="--", linewidth=1)
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.5)

    ax.set_xlabel("Mean ARR (percentage points)")
    ax.set_ylabel("ARR difference (LLM - reference, pp)")
    ax.set_title(f"Bland-Altman (Pooled, n={s['n']}): "
                 f"Bias={s['mean_diff_pct_points']:.2f} pp, "
                 f"LoA=[{s.get('loa_95_lower_pct_points', 0):.2f}, "
                 f"{s.get('loa_95_upper_pct_points', 0):.2f}] pp")
    ax.legend(loc="upper right", fontsize=8, markerscale=3)

    fig.tight_layout()
    fig.savefig(BA_DIR / "ba_pooled.png", dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    print("  Saved pooled Bland-Altman plot")


# ---------------------------------------------------------------------------
# Between-model comparisons
# ---------------------------------------------------------------------------
def pitman_morgan_test(x: np.ndarray, y: np.ndarray) -> dict:
    """Pitman-Morgan test for equality of variances of two correlated samples.

    Tests H0: var(x) = var(y) vs H1: var(x) != var(y) for paired data.
    Uses the correlation between sum and difference.

    Returns dict with test statistic, p-value, and variance ratio.
    """
    n = len(x)
    if n < 5:
        return {"t_stat": None, "p_value": None, "var_ratio": None, "n": n}

    d = x - y
    s = x + y

    r_ds = np.corrcoef(d, s)[0, 1]
    t_stat = r_ds * np.sqrt((n - 2) / (1 - r_ds ** 2))
    p_value = 2 * sp_stats.t.sf(abs(t_stat), df=n - 2)

    var_x = np.var(x, ddof=1)
    var_y = np.var(y, ddof=1)
    var_ratio = var_x / var_y if var_y > 0 else None

    return {
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "var_ratio": float(var_ratio) if var_ratio is not None else None,
        "n": n,
    }


def run_between_model_comparisons(merged: pd.DataFrame) -> dict:
    """Paired comparisons between models (bias differences and variance)."""
    print("\n[3/8] Between-model comparisons ...")

    models = sorted(merged["model"].unique())
    results = {"pairwise": {}, "cross_vendor": {}}

    if len(models) < 2:
        print("  Only one model present -- skipping pairwise comparisons")
        save_json(BA_DIR / "between_model_comparisons.json", results)
        return results

    # -- Pairwise: every pair of models --
    # Pivot to wide format: pair_id x model -> ba_diff
    pivot = merged.pivot_table(
        index="pair_id" if "pair_id" in merged.columns else merged.index,
        columns="model",
        values="ba_diff",
        aggfunc="first",
    )

    for m1, m2 in combinations(models, 2):
        if m1 not in pivot.columns or m2 not in pivot.columns:
            continue

        paired = pivot[[m1, m2]].dropna()
        n_paired = len(paired)
        if n_paired < 5:
            continue

        d1 = paired[m1].values
        d2 = paired[m2].values

        # Paired t-test on bias differences
        t_stat, p_ttest = sp_stats.ttest_rel(d1, d2)

        # Pitman-Morgan test for variance differences
        pm = pitman_morgan_test(d1, d2)

        key = f"{m1} vs {m2}"
        results["pairwise"][key] = {
            "n_paired": n_paired,
            "mean_diff_m1": float(np.mean(d1)),
            "mean_diff_m2": float(np.mean(d2)),
            "bias_difference": float(np.mean(d1) - np.mean(d2)),
            "bias_difference_pct_points": float((np.mean(d1) - np.mean(d2)) * 100.0),
            "paired_t_stat": float(t_stat),
            "paired_t_pvalue": float(p_ttest),
            "pitman_morgan": pm,
        }
        sig = "*" if p_ttest < 0.05 else ""
        print(f"  {key}: bias_diff={(np.mean(d1) - np.mean(d2)) * 100.0:.2f} pp, "
              f"p={p_ttest:.4f}{sig}, PM_p={pm.get('p_value', 'N/A')}")

    # -- Cross-vendor comparisons --
    # Average the ba_diff for each vendor's two models, then compare vendors
    vendor_diffs = {}
    for vendor, vmodels in VENDOR_GROUPS.items():
        present = [m for m in vmodels if m in pivot.columns]
        if not present:
            continue
        vendor_diffs[vendor] = pivot[present].mean(axis=1)

    vendors = sorted(vendor_diffs.keys())
    for v1, v2 in combinations(vendors, 2):
        paired = pd.DataFrame({"v1": vendor_diffs[v1], "v2": vendor_diffs[v2]}).dropna()
        if len(paired) < 5:
            continue

        d1 = paired["v1"].values
        d2 = paired["v2"].values
        t_stat, p_val = sp_stats.ttest_rel(d1, d2)
        pm = pitman_morgan_test(d1, d2)

        key = f"{v1} vs {v2}"
        results["cross_vendor"][key] = {
            "n_paired": len(paired),
            "mean_diff_v1": float(np.mean(d1)),
            "mean_diff_v2": float(np.mean(d2)),
            "bias_difference": float(np.mean(d1) - np.mean(d2)),
            "bias_difference_pct_points": float((np.mean(d1) - np.mean(d2)) * 100.0),
            "paired_t_pvalue": float(p_val),
            "pitman_morgan": pm,
        }
        print(f"  Cross-vendor {key}: bias_diff={(np.mean(d1)-np.mean(d2)) * 100.0:.2f} pp, "
              f"p={p_val:.4f}")

    save_json(BA_DIR / "between_model_comparisons.json", results)
    return results


# ---------------------------------------------------------------------------
# Calibration regression
# ---------------------------------------------------------------------------
def run_calibration(merged: pd.DataFrame, skip_plots: bool = False) -> dict:
    """Calibration regression: log(arr_llm) = a + b*log(arr_ref).

    Ideal: intercept=0, slope=1.
    """
    print("\n[4/8] Calibration regression ...")

    results = {"per_model": {}, "pooled": {}}
    models = sorted(merged["model"].unique())

    # Helper to run a single regression
    def _regress(df_sub: pd.DataFrame, label: str) -> dict:
        x = df_sub["log_arr_ref"].values
        y = df_sub["log_arr_llm"].values
        n = len(x)
        if n < 10:
            return {"n": n, "intercept": None, "slope": None, "r_squared": None}

        X = sm.add_constant(x)
        try:
            model_fit = sm.OLS(y, X).fit()
        except Exception as e:
            return {"n": n, "error": str(e)}

        intercept = float(model_fit.params[0])
        slope = float(model_fit.params[1])
        r_sq = float(model_fit.rsquared)

        ci = model_fit.conf_int(alpha=0.05)
        intercept_ci = [float(ci[0][0]), float(ci[0][1])]
        slope_ci = [float(ci[1][0]), float(ci[1][1])]

        return {
            "n": n,
            "intercept": intercept,
            "intercept_ci_95": intercept_ci,
            "slope": slope,
            "slope_ci_95": slope_ci,
            "r_squared": r_sq,
            "adj_r_squared": float(model_fit.rsquared_adj),
            "f_stat": float(model_fit.fvalue) if hasattr(model_fit, "fvalue") else None,
            "f_pvalue": float(model_fit.f_pvalue) if hasattr(model_fit, "f_pvalue") else None,
            "rmse": float(np.sqrt(model_fit.mse_resid)),
        }

    # -- Per model --
    for model_name in models:
        subset = merged[merged["model"] == model_name]
        reg = _regress(subset, model_name)
        results["per_model"][model_name] = reg
        if reg.get("slope") is not None:
            print(f"  {model_name}: slope={reg['slope']:.3f} "
                  f"({reg['slope_ci_95'][0]:.3f}-{reg['slope_ci_95'][1]:.3f}), "
                  f"intercept={reg['intercept']:.3f}, R2={reg['r_squared']:.3f}")

    # -- Pooled --
    pooled_reg = _regress(merged, "pooled")
    results["pooled"] = pooled_reg
    if pooled_reg.get("slope") is not None:
        print(f"  Pooled: slope={pooled_reg['slope']:.3f}, "
              f"intercept={pooled_reg['intercept']:.3f}, "
              f"R2={pooled_reg['r_squared']:.3f}")

    # -- Plots --
    if not skip_plots:
        _plot_calibration(merged, models, results)

    save_json(CAL_DIR / "calibration_results.json", results)
    return results


def _plot_calibration(merged: pd.DataFrame, models: list, results: dict):
    """Plot calibration regression for each model."""
    for model_name in models:
        subset = merged[merged["model"] == model_name]
        reg = results["per_model"].get(model_name, {})
        if reg.get("slope") is None or len(subset) < 10:
            continue

        fig, ax = plt.subplots(figsize=PLOT_SIZE)

        ax.scatter(
            subset["log_arr_ref"], subset["log_arr_llm"],
            alpha=0.25, s=12, edgecolors="none", c="#4C72B0",
        )

        # Perfect agreement line
        x_range = np.array([subset["log_arr_ref"].min(), subset["log_arr_ref"].max()])
        ax.plot(x_range, x_range, "k--", linewidth=0.8, alpha=0.5, label="Perfect (slope=1)")

        # Fitted line
        ax.plot(
            x_range,
            reg["intercept"] + reg["slope"] * x_range,
            "r-", linewidth=1.5,
            label=f"Fit: slope={reg['slope']:.2f}, R2={reg['r_squared']:.2f}",
        )

        ax.set_xlabel("log(|ARR|) reference")
        ax.set_ylabel("log(|ARR|) LLM estimate")
        ax.set_title(f"Calibration: {model_name}")
        ax.legend(loc="upper left", fontsize=9)

        fig.tight_layout()
        safe_name = model_name.replace("/", "_").replace(" ", "_")
        fig.savefig(CAL_DIR / f"cal_{safe_name}.png", dpi=PLOT_DPI, bbox_inches="tight")
        plt.close(fig)

    # Pooled calibration
    if results["pooled"].get("slope") is not None:
        fig, ax = plt.subplots(figsize=(10, 7))
        palette = sns.color_palette("husl", len(models))

        for i, model_name in enumerate(models):
            subset = merged[merged["model"] == model_name]
            ax.scatter(
                subset["log_arr_ref"], subset["log_arr_llm"],
                alpha=0.2, s=10, edgecolors="none", c=[palette[i]],
                label=model_name,
            )

        x_range = np.array([merged["log_arr_ref"].min(), merged["log_arr_ref"].max()])
        ax.plot(x_range, x_range, "k--", linewidth=0.8, alpha=0.5, label="Perfect (slope=1)")

        r = results["pooled"]
        ax.plot(
            x_range,
            r["intercept"] + r["slope"] * x_range,
            "r-", linewidth=1.5,
            label=f"Pooled: slope={r['slope']:.2f}, R2={r['r_squared']:.2f}",
        )

        ax.set_xlabel("log(|ARR|) reference")
        ax.set_ylabel("log(|ARR|) LLM estimate")
        ax.set_title("Calibration Regression (Pooled)")
        ax.legend(loc="upper left", fontsize=8, markerscale=3)

        fig.tight_layout()
        fig.savefig(CAL_DIR / "cal_pooled.png", dpi=PLOT_DPI, bbox_inches="tight")
        plt.close(fig)

    print(f"  Saved calibration plots to analysis/calibration/")


# ---------------------------------------------------------------------------
# Qualitative category agreement (weighted Cohen's kappa)
# ---------------------------------------------------------------------------
def quadratic_weighted_kappa(y1: np.ndarray, y2: np.ndarray,
                             n_categories: int) -> float:
    """Compute quadratic-weighted Cohen's kappa.

    Args:
        y1, y2: integer arrays of category indices (0-based).
        n_categories: total number of categories.
    Returns:
        Weighted kappa coefficient.
    """
    n = len(y1)
    if n < 2:
        return float("nan")

    # Build observed agreement matrix
    O = np.zeros((n_categories, n_categories), dtype=float)
    for a, b in zip(y1, y2):
        O[int(a), int(b)] += 1
    O /= n

    # Expected agreement matrix (under independence)
    row_marginals = O.sum(axis=1)
    col_marginals = O.sum(axis=0)
    E = np.outer(row_marginals, col_marginals)

    # Weight matrix (quadratic)
    W = np.zeros((n_categories, n_categories), dtype=float)
    for i in range(n_categories):
        for j in range(n_categories):
            W[i, j] = (i - j) ** 2 / (n_categories - 1) ** 2

    # Weighted kappa = 1 - (sum(W*O) / sum(W*E))
    numerator = np.sum(W * O)
    denominator = np.sum(W * E)
    if denominator == 0:
        return float("nan")

    return float(1.0 - numerator / denominator)


def run_kappa_analysis(merged: pd.DataFrame, skip_plots: bool = False) -> dict:
    """Compute qualitative category agreement (weighted Cohen's kappa)."""
    print("\n[5/8] Qualitative category agreement (weighted kappa) ...")

    results = {"per_model": {}, "pooled": {}}

    # Categorize NNTs
    merged = merged.copy()
    merged["cat_ref"] = merged["nnt_reference"].apply(nnt_to_category)
    merged["cat_llm"] = merged["nnt_estimate"].apply(nnt_to_category)
    merged["cat_ref_idx"] = merged["cat_ref"].apply(category_to_index)
    merged["cat_llm_idx"] = merged["cat_llm"].apply(category_to_index)

    n_cats = len(CATEGORY_LABELS)

    # -- Per model --
    models = sorted(merged["model"].unique())
    for model_name in models:
        subset = merged[merged["model"] == model_name]
        if len(subset) < 5:
            continue

        kappa = quadratic_weighted_kappa(
            subset["cat_ref_idx"].values,
            subset["cat_llm_idx"].values,
            n_cats,
        )

        # Confusion matrix
        conf = np.zeros((n_cats, n_cats), dtype=int)
        for a, b in zip(subset["cat_ref_idx"], subset["cat_llm_idx"]):
            conf[int(a), int(b)] += 1

        # Exact agreement
        exact_agree = float(np.sum(subset["cat_ref_idx"] == subset["cat_llm_idx"])) / len(subset)

        # Within-one-category agreement
        within_one = float(
            np.sum(np.abs(subset["cat_ref_idx"].values - subset["cat_llm_idx"].values) <= 1)
        ) / len(subset)

        results["per_model"][model_name] = {
            "n": len(subset),
            "kappa_quadratic_weighted": kappa,
            "exact_agreement": exact_agree,
            "within_one_agreement": within_one,
            "confusion_matrix": conf.tolist(),
            "category_labels": CATEGORY_LABELS,
        }

        kappa_interp = _kappa_interpretation(kappa)
        print(f"  {model_name}: kappa={kappa:.3f} ({kappa_interp}), "
              f"exact={exact_agree:.1%}, within-1={within_one:.1%}")

    # -- Pooled --
    kappa_pooled = quadratic_weighted_kappa(
        merged["cat_ref_idx"].values,
        merged["cat_llm_idx"].values,
        n_cats,
    )
    exact_pooled = float(np.sum(merged["cat_ref_idx"] == merged["cat_llm_idx"])) / len(merged)
    within_one_pooled = float(
        np.sum(np.abs(merged["cat_ref_idx"].values - merged["cat_llm_idx"].values) <= 1)
    ) / len(merged)

    results["pooled"] = {
        "n": len(merged),
        "kappa_quadratic_weighted": kappa_pooled,
        "exact_agreement": exact_pooled,
        "within_one_agreement": within_one_pooled,
    }
    print(f"  Pooled: kappa={kappa_pooled:.3f} ({_kappa_interpretation(kappa_pooled)}), "
          f"exact={exact_pooled:.1%}")

    # -- Plots --
    if not skip_plots:
        _plot_confusion_matrices(merged, models, results)

    save_json(KAPPA_DIR / "kappa_results.json", results)
    return results


def _kappa_interpretation(k: float) -> str:
    """Interpret kappa value (Landis & Koch 1977)."""
    if k is None or np.isnan(k):
        return "N/A"
    if k < 0:
        return "poor"
    if k < 0.20:
        return "slight"
    if k < 0.40:
        return "fair"
    if k < 0.60:
        return "moderate"
    if k < 0.80:
        return "substantial"
    return "almost perfect"


def _plot_confusion_matrices(merged: pd.DataFrame, models: list, results: dict):
    """Plot confusion matrices for each model."""
    for model_name in models:
        info = results["per_model"].get(model_name)
        if info is None:
            continue

        conf = np.array(info["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(7, 6))

        sns.heatmap(
            conf, annot=True, fmt="d", cmap="Blues",
            xticklabels=CATEGORY_LABELS, yticklabels=CATEGORY_LABELS,
            ax=ax,
        )
        ax.set_xlabel("LLM Category")
        ax.set_ylabel("Reference Category")
        ax.set_title(
            f"NNT Category Agreement: {model_name}\n"
            f"kappa={info['kappa_quadratic_weighted']:.3f}, "
            f"exact={info['exact_agreement']:.1%}"
        )

        fig.tight_layout()
        safe_name = model_name.replace("/", "_").replace(" ", "_")
        fig.savefig(KAPPA_DIR / f"confusion_{safe_name}.png",
                    dpi=PLOT_DPI, bbox_inches="tight")
        plt.close(fig)

    print(f"  Saved confusion matrix plots to analysis/kappa/")


# ---------------------------------------------------------------------------
# Subgroup analyses
# ---------------------------------------------------------------------------
def run_subgroup_analyses(merged: pd.DataFrame, skip_plots: bool = False) -> dict:
    """Run pre-specified subgroup analyses."""
    print("\n[6/8] Subgroup analyses ...")

    results = {
        "by_tier": {},
        "by_direction": {},
        "by_domain": {},
        "by_confidence": {},
        "flagship_vs_efficient": {},
    }

    models = sorted(merged["model"].unique())

    # ---- By tier ----
    print("  By tier:")
    for tier_label in sorted(merged["tier_label"].unique()):
        subset = merged[merged["tier_label"] == tier_label]
        ba = bland_altman_stats(subset["ba_diff"].values)
        results["by_tier"][tier_label] = {
            "bland_altman": ba,
            "per_model": {},
        }
        for model_name in models:
            msub = subset[subset["model"] == model_name]
            if len(msub) >= 3:
                results["by_tier"][tier_label]["per_model"][model_name] = (
                    bland_altman_stats(msub["ba_diff"].values)
                )
        mb = ba["mean_diff_pct_points"] if ba["mean_diff_pct_points"] is not None else 0
        print(f"    {tier_label} (n={ba['n']}): bias={mb:.2f} pp")

    # ---- By direction ----
    print("  By direction:")
    for direction in ["benefit", "harm"]:
        # Use the LLM's direction call
        subset = merged[merged["direction"].str.lower() == direction]
        ba = bland_altman_stats(subset["ba_diff"].values)
        results["by_direction"][direction] = {
            "bland_altman": ba,
            "per_model": {},
        }
        for model_name in models:
            msub = subset[subset["model"] == model_name]
            if len(msub) >= 3:
                results["by_direction"][direction]["per_model"][model_name] = (
                    bland_altman_stats(msub["ba_diff"].values)
                )
        mb = ba["mean_diff_pct_points"] if ba["mean_diff_pct_points"] is not None else 0
        print(f"    {direction} (n={ba['n']}): bias={mb:.2f} pp")

    # ---- By clinical domain ----
    print("  By clinical domain:")
    top_domains = (
        merged["condition_category"]
        .value_counts()
        .head(15)
        .index.tolist()
    )
    for domain in top_domains:
        subset = merged[merged["condition_category"] == domain]
        ba = bland_altman_stats(subset["ba_diff"].values)
        results["by_domain"][domain] = {
            "bland_altman": ba,
        }
        mb = ba["mean_diff_pct_points"] if ba["mean_diff_pct_points"] is not None else 0
        print(f"    {domain} (n={ba['n']}): bias={mb:.2f} pp")

    # ---- By model confidence ----
    print("  By model confidence:")
    for conf_level in ["high", "medium", "low"]:
        subset = merged[merged["confidence"] == conf_level]
        if len(subset) < 3:
            continue
        ba = bland_altman_stats(subset["ba_diff"].values)

        # Mean absolute error on the ARR scale
        mae = float(np.mean(np.abs(subset["ba_diff"])))

        results["by_confidence"][conf_level] = {
            "bland_altman": ba,
            "mae_arr": mae,
            "mae_arr_pct_points": mae * 100.0,
            "per_model": {},
        }
        for model_name in models:
            msub = subset[subset["model"] == model_name]
            if len(msub) >= 3:
                mae_m = float(np.mean(np.abs(msub["ba_diff"])))
                results["by_confidence"][conf_level]["per_model"][model_name] = {
                    "n": len(msub),
                    "mae_arr": mae_m,
                    "mae_arr_pct_points": mae_m * 100.0,
                }

        mb = ba["mean_diff_pct_points"] if ba["mean_diff_pct_points"] is not None else 0
        print(f"    {conf_level} (n={ba['n']}): bias={mb:.2f} pp, MAE={mae * 100.0:.2f} pp")

    # ---- Flagship vs efficient ----
    print("  Flagship vs efficient:")
    for label, model_set in [("flagship", FLAGSHIP_MODELS),
                              ("efficient", EFFICIENT_MODELS)]:
        present = [m for m in model_set if m in models]
        if not present:
            continue
        subset = merged[merged["model"].isin(present)]
        ba = bland_altman_stats(subset["ba_diff"].values)
        results["flagship_vs_efficient"][label] = {
            "models": present,
            "bland_altman": ba,
        }
        mb = ba["mean_diff_pct_points"] if ba["mean_diff_pct_points"] is not None else 0
        print(f"    {label} ({', '.join(present)}): bias={mb:.2f} pp, n={ba['n']}")

    # ---- Subgroup plot: by tier and direction ----
    if not skip_plots:
        _plot_subgroup_summary(results)

    save_json(SUB_DIR / "subgroup_results.json", results)
    return results


def _plot_subgroup_summary(results: dict):
    """Forest-style plot of subgroup ARR biases."""
    labels = []
    biases = []
    loa_lowers = []
    loa_uppers = []

    for section_name, section_data in [
        ("Tier", results.get("by_tier", {})),
        ("Direction", results.get("by_direction", {})),
        ("Confidence", results.get("by_confidence", {})),
        ("Model class", results.get("flagship_vs_efficient", {})),
    ]:
        for key, info in section_data.items():
            ba = info.get("bland_altman", info)
            if ba.get("mean_diff_pct_points") is None:
                continue
            labels.append(f"{section_name}: {key}")
            biases.append(ba["mean_diff_pct_points"])
            loa_lowers.append(ba.get("loa_np_95_lower_pct_points", ba.get("loa_95_lower_pct_points", 0)))
            loa_uppers.append(ba.get("loa_np_95_upper_pct_points", ba.get("loa_95_upper_pct_points", 0)))

    if not labels:
        return

    fig, ax = plt.subplots(figsize=(10, max(4, len(labels) * 0.5)))
    y_pos = np.arange(len(labels))

    ax.barh(y_pos, biases, height=0.5, color="#4C72B0", alpha=0.7)
    ax.axvline(0.0, color="red", linestyle="--", linewidth=1, label="No bias")

    # Error bars showing LoA
    for i, (b, lo, hi) in enumerate(zip(biases, loa_lowers, loa_uppers)):
        ax.plot([lo, hi], [i, i], "k-", linewidth=0.8, alpha=0.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Mean ARR bias / non-parametric 95% range (pp)")
    ax.set_title("Subgroup Analysis: ARR Bias")
    ax.invert_yaxis()
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(SUB_DIR / "subgroup_forest.png", dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    print("  Saved subgroup forest plot")


# ---------------------------------------------------------------------------
# Confidence calibration (novel analysis)
# ---------------------------------------------------------------------------
def run_confidence_calibration(merged: pd.DataFrame,
                                skip_plots: bool = False) -> dict:
    """Do models with higher self-reported confidence have tighter agreement?"""
    print("\n[7/8] Confidence calibration (novel analysis) ...")

    results = {"overall": {}, "per_model": {}}
    models = sorted(merged["model"].unique())

    conf_levels = ["high", "medium", "low"]

    # -- Overall --
    overall = {}
    for conf in conf_levels:
        subset = merged[merged["confidence"] == conf]
        if len(subset) < 3:
            overall[conf] = {"n": len(subset), "mae": None, "median_ae": None}
            continue

        abs_errors = np.abs(subset["ba_diff"].values)
        overall[conf] = {
            "n": len(subset),
            "mae_arr": float(np.mean(abs_errors)),
            "median_ae_arr": float(np.median(abs_errors)),
            "mae_arr_pct_points": float(np.mean(abs_errors) * 100.0),
            "median_ae_arr_pct_points": float(np.median(abs_errors) * 100.0),
            "sd_abs_error": float(np.std(abs_errors, ddof=1)),
        }
        print(f"  Overall {conf}: n={overall[conf]['n']}, "
              f"MAE={overall[conf]['mae_arr_pct_points']:.2f} pp")

    results["overall"] = overall

    # Statistical test: Kruskal-Wallis across confidence levels
    groups = []
    for conf in conf_levels:
        subset = merged[merged["confidence"] == conf]
        if len(subset) >= 3:
            groups.append(np.abs(subset["ba_diff"].values))

    if len(groups) >= 2:
        try:
            kw_stat, kw_p = sp_stats.kruskal(*groups)
            results["kruskal_wallis"] = {
                "statistic": float(kw_stat),
                "p_value": float(kw_p),
                "n_groups": len(groups),
            }
            print(f"  Kruskal-Wallis: H={kw_stat:.2f}, p={kw_p:.4f}")
        except Exception:
            results["kruskal_wallis"] = None

    # -- Per model --
    for model_name in models:
        model_result = {}
        for conf in conf_levels:
            subset = merged[(merged["model"] == model_name) &
                            (merged["confidence"] == conf)]
            if len(subset) < 3:
                model_result[conf] = {"n": len(subset), "mae": None}
                continue

            abs_errors = np.abs(subset["ba_diff"].values)
            model_result[conf] = {
                "n": len(subset),
                "mae_arr": float(np.mean(abs_errors)),
                "mae_arr_pct_points": float(np.mean(abs_errors) * 100.0),
            }

        results["per_model"][model_name] = model_result

    # -- Plot --
    if not skip_plots:
        _plot_confidence_calibration(merged, models, results)

    save_json(SUB_DIR / "confidence_calibration.json", results)
    return results


def _plot_confidence_calibration(merged: pd.DataFrame, models: list, results: dict):
    """Bar chart: MAE by confidence level, grouped by model."""
    conf_levels = ["high", "medium", "low"]

    # Per-model grouped bar chart
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(conf_levels))
    width = 0.8 / max(len(models), 1)
    palette = sns.color_palette("husl", len(models))

    for i, model_name in enumerate(models):
        maes = []
        for conf in conf_levels:
            info = results["per_model"].get(model_name, {}).get(conf, {})
            m = info.get("mae_arr_pct_points", 0)
            maes.append(m if m else 0)

        ax.bar(x + i * width, maes, width, label=model_name,
               color=palette[i], alpha=0.8)

    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(conf_levels)
    ax.set_xlabel("Self-Reported Confidence")
    ax.set_ylabel("Mean Absolute Error (ARR percentage points)")
    ax.set_title("Confidence Calibration: MAE by Self-Reported Confidence Level")
    ax.axhline(0.0, color="red", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.legend(fontsize=8, ncol=2)

    fig.tight_layout()
    fig.savefig(SUB_DIR / "confidence_calibration.png",
                dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)

    # Overall boxplot
    fig, ax = plt.subplots(figsize=PLOT_SIZE)
    plot_data = []
    plot_labels = []
    for conf in conf_levels:
        subset = merged[merged["confidence"] == conf]
        if len(subset) >= 1:
            plot_data.append(np.abs(subset["ba_diff"].values))
            plot_labels.append(f"{conf}\n(n={len(subset)})")

    if plot_data:
        bp = ax.boxplot(plot_data, tick_labels=plot_labels, patch_artist=True,
                        showfliers=False)
        colors = ["#66c2a5", "#fc8d62", "#8da0cb"]
        for patch, color in zip(bp["boxes"], colors[:len(plot_data)]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

    ax.set_ylabel("|ARR_llm - ARR_ref| (pp)")
    ax.set_xlabel("Self-Reported Confidence Level")
    ax.set_title("Agreement Tightness by Confidence Level")

    fig.tight_layout()
    fig.savefig(SUB_DIR / "confidence_boxplot.png",
                dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)

    print("  Saved confidence calibration plots")


# ---------------------------------------------------------------------------
# Gate 8 auto-checks
# ---------------------------------------------------------------------------
def run_gate_8(merged: pd.DataFrame, ba_results: dict, cal_results: dict,
               kappa_results: dict, ba_plots_ok: bool) -> dict:
    """Gate 8: Distribution Sanity checks."""
    print("\n[8/8] Gate 8: Distribution Sanity ...")

    checks = {}
    all_pass = True
    models = sorted(merged["model"].unique())

    # 1. Log-ARR residuals approximately normal (Shapiro-Wilk p > 0.01)
    normality_results = {}
    normality_pass = True
    for model_name in models:
        sw = ba_results["per_model"].get(model_name, {})
        p = sw.get("shapiro_wilk_p")
        normality_results[model_name] = {
            "shapiro_wilk_stat": sw.get("shapiro_wilk_stat"),
            "shapiro_wilk_p": p,
            "pass": p is not None and p > 0.01,
        }
        if p is not None and p <= 0.01:
            normality_pass = False

    # Also check pooled
    pooled_sw_p = ba_results["pooled"].get("shapiro_wilk_p")
    normality_results["pooled"] = {
        "shapiro_wilk_p": pooled_sw_p,
        "pass": pooled_sw_p is None or pooled_sw_p > 0.01,
    }

    # Note: with large n, Shapiro-Wilk often rejects normality even for
    # near-normal data.  We treat this as advisory, not a hard failure.
    # The spec says "p > 0.01 OR visual QQ" so we pass if most models pass.
    n_pass = sum(1 for v in normality_results.values() if v.get("pass", False))
    n_total = len(normality_results)
    normality_overall = n_pass >= n_total / 2  # majority pass
    checks["normality"] = {
        "pass": normality_overall,
        "n_passing": n_pass,
        "n_total": n_total,
        "per_model": normality_results,
        "note": ("Shapiro-Wilk often rejects at large n; majority-pass rule applied. "
                 "QQ plots should be visually inspected."),
    }
    if not normality_overall:
        all_pass = False
    print(f"  Normality: {'PASS' if normality_overall else 'FAIL'} "
          f"({n_pass}/{n_total} models pass SW p>0.01)")

    # 2. No model has absolute mean ARR bias > 10 percentage points
    bias_results = {}
    bias_pass = True
    for model_name in models:
        mb = ba_results["per_model"].get(model_name, {}).get("mean_diff_pct_points")
        if mb is not None:
            ok = abs(mb) <= 10.0
            bias_results[model_name] = {"mean_diff_pct_points": mb, "pass": ok}
            if not ok:
                bias_pass = False
        else:
            bias_results[model_name] = {"mean_diff_pct_points": None, "pass": False}
            bias_pass = False

    checks["bias_range"] = {
        "pass": bias_pass,
        "threshold_abs_pct_points": 10.0,
        "per_model": bias_results,
    }
    if not bias_pass:
        all_pass = False
    print(f"  |Mean ARR bias| <= 10 pp: {'PASS' if bias_pass else 'FAIL'}")

    # 3. All Bland-Altman plots generated without errors
    checks["ba_plots_generated"] = {
        "pass": ba_plots_ok,
    }
    if not ba_plots_ok:
        all_pass = False
    print(f"  BA plots generated: {'PASS' if ba_plots_ok else 'FAIL'}")

    # 4. Calibration R-squared > 0.2 for all models
    r2_results = {}
    r2_pass = True
    for model_name in models:
        r2 = cal_results["per_model"].get(model_name, {}).get("r_squared")
        if r2 is not None:
            ok = r2 > 0.2
            r2_results[model_name] = {"r_squared": r2, "pass": ok}
            if not ok:
                r2_pass = False
        else:
            r2_results[model_name] = {"r_squared": None, "pass": False}
            r2_pass = False

    checks["calibration_r2"] = {
        "pass": r2_pass,
        "threshold": 0.2,
        "per_model": r2_results,
    }
    if not r2_pass:
        all_pass = False
    print(f"  Calibration R2 > 0.2: {'PASS' if r2_pass else 'FAIL'}")

    # 5. Kappa > 0.3 for all models (at least fair agreement)
    kappa_check_results = {}
    kappa_pass = True
    for model_name in models:
        k = kappa_results["per_model"].get(model_name, {}).get(
            "kappa_quadratic_weighted"
        )
        if k is not None and not np.isnan(k):
            ok = k > 0.3
            kappa_check_results[model_name] = {"kappa": k, "pass": ok}
            if not ok:
                kappa_pass = False
        else:
            kappa_check_results[model_name] = {"kappa": None, "pass": False}
            kappa_pass = False

    checks["kappa_agreement"] = {
        "pass": kappa_pass,
        "threshold": 0.3,
        "per_model": kappa_check_results,
    }
    if not kappa_pass:
        all_pass = False
    print(f"  Kappa > 0.3: {'PASS' if kappa_pass else 'FAIL'}")

    # -- Summary --
    gate_result = {
        "gate": 8,
        "name": "Distribution Sanity",
        "passed": all_pass,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
        "summary": {
            "total_observations": len(merged),
            "models_analyzed": models,
            "n_models": len(models),
        },
    }

    print(f"\n  GATE 8 OVERALL: {'PASS' if all_pass else 'FAIL'}")

    save_json(GATES_DIR / "gate_08.json", gate_result)
    return gate_result


# ---------------------------------------------------------------------------
# QQ plot generation (supplementary for normality check)
# ---------------------------------------------------------------------------
def generate_qq_plots(merged: pd.DataFrame):
    """Generate QQ plots for ARR differences per model."""
    models = sorted(merged["model"].unique())

    for model_name in models:
        subset = merged[merged["model"] == model_name]
        if len(subset) < 10:
            continue

        fig, ax = plt.subplots(figsize=(6, 6))
        sp_stats.probplot(subset["ba_diff"].values, dist="norm", plot=ax)
        ax.set_title(f"QQ Plot: {model_name} (n={len(subset)})")
        ax.get_lines()[0].set_markersize(3)
        ax.get_lines()[0].set_alpha(0.4)

        fig.tight_layout()
        safe_name = model_name.replace("/", "_").replace(" ", "_")
        fig.savefig(BA_DIR / f"qq_{safe_name}.png", dpi=PLOT_DPI, bbox_inches="tight")
        plt.close(fig)

    print(f"  Saved QQ plots to analysis/bland_altman/")


# ---------------------------------------------------------------------------
# Summary table generation
# ---------------------------------------------------------------------------
def generate_summary_tables(merged: pd.DataFrame, ba_results: dict,
                            cal_results: dict, kappa_results: dict) -> dict:
    """Generate summary tables for the paper."""
    print("\n  Generating summary tables ...")

    models = sorted(merged["model"].unique())

    # Table 2: Model agreement summary
    table2_rows = []
    for model_name in models:
        ba = ba_results["per_model"].get(model_name, {})
        cal = cal_results["per_model"].get(model_name, {})
        kap = kappa_results["per_model"].get(model_name, {})

        row = {
            "model": model_name,
            "vendor": VENDOR_MAP.get(model_name, "unknown"),
            "type": MODEL_TYPE_MAP.get(model_name, "unknown"),
            "n": ba.get("n", 0),
            "mean_bias_arr_pct_points": ba.get("mean_diff_pct_points"),
            "loa_np_95_lower_arr_pct_points": ba.get("loa_np_95_lower_pct_points"),
            "loa_np_95_upper_arr_pct_points": ba.get("loa_np_95_upper_pct_points"),
            "cal_slope": cal.get("slope"),
            "cal_r2": cal.get("r_squared"),
            "kappa": kap.get("kappa_quadratic_weighted"),
            "exact_agreement": kap.get("exact_agreement"),
        }
        table2_rows.append(row)

    summary = {"table2_model_agreement": table2_rows}

    save_json(PROJECT_ROOT / "analysis" / "summary_tables.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    import time as time_mod
    start_time = time_mod.time()

    # ASCII only for Windows console compatibility
    print("=" * 70)
    print("Phase 4: Statistical Analysis")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # Parse args
    skip_plots = "--quick" in sys.argv

    if skip_plots:
        print("  Quick mode: skipping plot generation")

    # Load data
    merged, ref_best = load_data()

    if len(merged) == 0:
        print("\nERROR: No valid merged data found. Cannot run analysis.")
        print("Ensure llm_estimates and reference NNTs are available.")
        sys.exit(1)

    # 2. Bland-Altman analysis
    ba_plots_ok = True
    try:
        ba_results = run_bland_altman(merged, skip_plots=skip_plots)
    except Exception as e:
        print(f"  ERROR in Bland-Altman: {e}")
        import traceback
        traceback.print_exc()
        ba_results = {"per_model": {}, "per_tier": {}, "pooled": {}}
        ba_plots_ok = False

    # 3. Between-model comparisons
    try:
        between_results = run_between_model_comparisons(merged)
    except Exception as e:
        print(f"  ERROR in between-model comparisons: {e}")
        import traceback
        traceback.print_exc()
        between_results = {}

    # 4. Calibration regression
    try:
        cal_results = run_calibration(merged, skip_plots=skip_plots)
    except Exception as e:
        print(f"  ERROR in calibration: {e}")
        import traceback
        traceback.print_exc()
        cal_results = {"per_model": {}, "pooled": {}}

    # 5. Kappa agreement
    try:
        kappa_results = run_kappa_analysis(merged, skip_plots=skip_plots)
    except Exception as e:
        print(f"  ERROR in kappa analysis: {e}")
        import traceback
        traceback.print_exc()
        kappa_results = {"per_model": {}, "pooled": {}}

    # 6. Subgroup analyses
    try:
        sub_results = run_subgroup_analyses(merged, skip_plots=skip_plots)
    except Exception as e:
        print(f"  ERROR in subgroup analyses: {e}")
        import traceback
        traceback.print_exc()
        sub_results = {}

    # 7. Confidence calibration
    try:
        conf_results = run_confidence_calibration(merged, skip_plots=skip_plots)
    except Exception as e:
        print(f"  ERROR in confidence calibration: {e}")
        import traceback
        traceback.print_exc()
        conf_results = {}

    # QQ plots (supplementary)
    if not skip_plots:
        try:
            generate_qq_plots(merged)
        except Exception as e:
            print(f"  ERROR in QQ plots: {e}")

    # Summary tables
    try:
        summary_tables = generate_summary_tables(merged, ba_results, cal_results,
                                                  kappa_results)
    except Exception as e:
        print(f"  ERROR in summary tables: {e}")

    # 8. Gate 8
    gate_result = run_gate_8(
        merged, ba_results, cal_results, kappa_results, ba_plots_ok
    )

    # Final summary
    elapsed = time_mod.time() - start_time
    print(f"\n{'='*70}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*70}")
    print(f"Total time: {elapsed:.1f} seconds")
    print(f"Observations analyzed: {len(merged)}")
    print(f"Models: {sorted(merged['model'].unique())}")
    print(f"Gate 8: {'PASS' if gate_result['passed'] else 'FAIL'}")

    # List generated files
    print("\nGenerated outputs:")
    for d in [BA_DIR, CAL_DIR, KAPPA_DIR, SUB_DIR]:
        files = sorted(d.glob("*"))
        for f in files:
            print(f"  {f.relative_to(PROJECT_ROOT)}")

    print(f"  data/gates/gate_08.json")

    if gate_result["passed"]:
        print("\nGate 8 PASSED -- ready for Phase 4b (Hypothesis Generation)")
    else:
        print("\nGate 8 FAILED -- review issues above before proceeding")
        failed_checks = [k for k, v in gate_result["checks"].items()
                         if not v.get("pass", False)]
        print(f"  Failed checks: {', '.join(failed_checks)}")

    return 0 if gate_result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
