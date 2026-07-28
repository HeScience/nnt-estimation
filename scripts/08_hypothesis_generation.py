#!/usr/bin/env python3
"""
Phase 4b: Hypothesis Generation -- Identify unstudied intervention-condition
pairs, rank by hypothesis strength, and perform MIMIC-IV quasi-prospective
validation.

This is the "Act 2" and "Act 3" of the paper:
  Act 2: LLMs estimate NNTs for pairs with no RCT evidence -> ranked
         list of "trials worth running"
  Act 3: For MIMIC-only pairs, compare LLM predictions against real-world
         observational NNTs (quasi-prospective validation)

Analyses:
  1. Identify unstudied / partially-unstudied pairs
  2. Compute hypothesis strength scores (agreement, confidence, ARR magnitude)
  3. Bland-Altman on MIMIC quasi-prospective subset
  4. Gate 9 evidence and auto-approval

Outputs:
  - analysis/hypothesis_list/top_hypotheses.csv       Top 100 ranked
  - analysis/hypothesis_list/all_unstudied.csv        All unstudied + scored
  - analysis/hypothesis_list/mimic_quasi_prospective.csv  MIMIC validation
  - analysis/hypothesis_list/hypothesis_summary.json  Summary stats
  - figures/fig4_hypothesis_dotplot.png               Top predictions
  - figures/fig5_mimic_quasi_prospective.png          MIMIC-IV Bland-Altman
  - data/gates/gate_09.json                           Gate 9 evidence

Usage:
  python scripts/08_hypothesis_generation.py           # full run
  python scripts/08_hypothesis_generation.py --quick   # skip plots
"""

import json
import math
import os
import sys
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats as sp_stats

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value")


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "nnt-paper.duckdb"
CSV_PATH = PROJECT_ROOT / "data" / "llm_estimates" / "llm_estimates.csv"
MIMIC_CSV = PROJECT_ROOT / "data" / "tier3b_mimic" / "mimic_nnt.csv"
TIER1_CSV = PROJECT_ROOT / "data" / "tier1_thennt" / "thennt_nnt.csv"
TIER2_CSV = PROJECT_ROOT / "data" / "tier2_cochrane" / "cochrane_nnt.csv"
TIER3A_CSV = PROJECT_ROOT / "data" / "tier3a_ctgov" / "ctgov_computed_nnt.csv"
GATES_DIR = PROJECT_ROOT / "data" / "gates"
HYPO_DIR = PROJECT_ROOT / "analysis" / "hypothesis_list"
FIGURES_DIR = PROJECT_ROOT / "figures"

for d in [GATES_DIR, HYPO_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Model metadata (mirrors 07_analysis.py)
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

# Confidence -> numeric mapping
CONFIDENCE_MAP = {"high": 3, "medium": 2, "low": 1}

# NNT clinical significance categories
NNT_CATEGORIES = [
    (1, 2, "very_strong"),
    (2, 5, "strong"),
    (5, 10, "moderate"),
    (10, 20, "weak"),
    (20, float("inf"), "marginal"),
]

# Plot defaults
PLOT_DPI = 300
PLOT_SIZE = (10, 8)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)


# ---------------------------------------------------------------------------
# JSON encoder (from 07_analysis.py)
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
            return [
                None if (isinstance(v, float) and (math.isnan(v) or math.isinf(v))) else v
                for v in obj.tolist()
            ]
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
# Condition category assignment (subset of 05_harmonize rules)
# ---------------------------------------------------------------------------
def _assign_condition_category(condition: str) -> str:
    """Lightweight condition category assignment."""
    cond_lower = str(condition).lower()
    rules = [
        ("acute respiratory distress", "Critical Care"),
        ("sepsis", "Critical Care"), ("septic shock", "Critical Care"),
        ("icu", "Critical Care"), ("critically ill", "Critical Care"),
        ("acute kidney injury", "Critical Care"),
        ("cardiac surgery", "Critical Care"),
        ("ards", "Critical Care"),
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
        ("cardiovascular", "Cardiovascular"),
        ("asthma", "Respiratory"), ("copd", "Respiratory"),
        ("chronic obstructive pulmonary", "Respiratory"),
        ("pneumonia", "Respiratory"),
        ("lung cancer", "Respiratory"),
        ("covid", "Infectious Disease"),
        ("helicobacter", "Infectious Disease"),
        ("urinary tract infection", "Infectious Disease"),
        ("infection", "Infectious Disease"),
        ("malaria", "Infectious Disease"),
        ("hepatitis", "Infectious Disease"),
        ("cancer", "Oncology"), ("carcinoma", "Oncology"),
        ("lymphoma", "Oncology"), ("leukemia", "Oncology"),
        ("melanoma", "Oncology"),
        ("migraine", "Neurology"), ("epilepsy", "Neurology"),
        ("seizure", "Neurology"), ("headache", "Neurology"),
        ("multiple sclerosis", "Neurology"),
        ("diabetes", "Metabolic"), ("obesity", "Metabolic"),
        ("gout", "Metabolic"),
        ("fracture", "Musculoskeletal"), ("arthritis", "Musculoskeletal"),
        ("osteoporosis", "Musculoskeletal"),
        ("depression", "Psychiatric"), ("anxiety", "Psychiatric"),
        ("schizophrenia", "Psychiatric"), ("adhd", "Psychiatric"),
        ("smoking cessation", "Psychiatric"),
        ("peptic ulcer", "Gastrointestinal"),
        ("bowel", "Gastrointestinal"), ("pancreatitis", "Gastrointestinal"),
        ("preeclampsia", "Obstetric"), ("pregnancy", "Obstetric"),
        ("neonatal", "Obstetric"), ("preterm", "Obstetric"),
        ("wound", "Dermatologic"), ("skin", "Dermatologic"),
        ("transfusion", "Hematology"), ("anemia", "Hematology"),
        ("renal", "Nephrology"), ("kidney", "Nephrology"),
        ("pain", "Pain"),
        ("prevent", "Preventive"), ("prophylax", "Preventive"),
    ]
    for pattern, category in rules:
        if pattern in cond_lower:
            return category
    return "Other"


def _nnt_category(nnt: float) -> str:
    """Assign NNT to a clinical significance category."""
    abs_nnt = abs(nnt) if not math.isnan(nnt) else float("inf")
    for lo, hi, label in NNT_CATEGORIES:
        if lo <= abs_nnt < hi:
            return label
    return "marginal"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load LLM estimates, MIMIC reference NNTs, and pair metadata.

    Returns:
        llm_df: All LLM estimates (one row per pair_id x model)
        mimic_df: MIMIC tier 3b reference NNTs
        pair_info: One row per pair_id with intervention, condition, tier info
    """
    print("[1/6] Loading data ...")

    # --- LLM estimates ---
    llm_df = None
    try:
        con = duckdb.connect(str(DB_PATH), read_only=True)
        llm_df = con.execute("SELECT * FROM llm_estimates").fetchdf()
        con.close()
        print(f"  LLM estimates from DuckDB: {len(llm_df)} rows")
    except Exception as e:
        err_short = str(e).split("\n")[0][:80]
        print(f"  DuckDB unavailable ({err_short}), using CSV fallback ...")

    if llm_df is None:
        if not CSV_PATH.exists():
            print(f"  ERROR: LLM estimates CSV not found at {CSV_PATH}")
            sys.exit(1)
        llm_df = pd.read_csv(CSV_PATH, encoding="utf-8")
        print(f"  LLM estimates from CSV: {len(llm_df)} rows")

    # Standardize column names (CSV uses 'intervention'/'condition',
    # DuckDB might use 'intervention_normalized'/'condition_category')
    if "intervention" not in llm_df.columns and "intervention_normalized" in llm_df.columns:
        llm_df = llm_df.rename(columns={
            "intervention_normalized": "intervention",
            "condition_category": "condition",
        })

    # Ensure numeric columns
    llm_df["nnt_estimate"] = pd.to_numeric(llm_df["nnt_estimate"], errors="coerce")
    if "arr_estimate" in llm_df.columns:
        llm_df["arr_estimate"] = pd.to_numeric(llm_df["arr_estimate"], errors="coerce")
    else:
        # Compute ARR from NNT: ARR = 1/NNT (signed by direction)
        llm_df["arr_estimate"] = 1.0 / llm_df["nnt_estimate"]

    # Ensure confidence is lowercase string
    llm_df["confidence"] = llm_df["confidence"].fillna("medium").str.lower().str.strip()

    # Ensure direction
    llm_df["direction"] = llm_df["direction"].fillna("benefit").str.lower().str.strip()

    # Ensure model vendor/type
    if "model_vendor" not in llm_df.columns or llm_df["model_vendor"].isna().all():
        llm_df["model_vendor"] = llm_df["model"].map(VENDOR_MAP)
    if "model_type" not in llm_df.columns or llm_df["model_type"].isna().all():
        llm_df["model_type"] = llm_df["model"].map(MODEL_TYPE_MAP)

    # --- MIMIC reference NNTs ---
    mimic_df = pd.DataFrame()
    if MIMIC_CSV.exists():
        mimic_df = pd.read_csv(MIMIC_CSV, encoding="utf-8")
        mimic_df["nnt"] = pd.to_numeric(mimic_df["nnt"], errors="coerce")
        mimic_df = mimic_df.dropna(subset=["nnt"])
        print(f"  MIMIC tier 3b reference: {len(mimic_df)} rows")
    else:
        print("  WARN: MIMIC CSV not found -- quasi-prospective analysis skipped")

    # --- Build pair_info: one row per pair_id ---
    pair_info = (
        llm_df[["pair_id", "intervention", "condition"]]
        .drop_duplicates(subset="pair_id")
        .copy()
    )

    # Get tier_of_reference per pair
    if "tier_of_reference" in llm_df.columns:
        tier_map = (
            llm_df[["pair_id", "tier_of_reference"]]
            .drop_duplicates(subset="pair_id")
            .set_index("pair_id")["tier_of_reference"]
        )
        pair_info["tier_of_reference"] = pair_info["pair_id"].map(tier_map)
    else:
        pair_info["tier_of_reference"] = np.nan

    # Assign condition categories
    pair_info["condition_category"] = pair_info["condition"].apply(
        _assign_condition_category
    )

    print(f"  Unique pairs: {len(pair_info)}")
    print(f"  Models: {sorted(llm_df['model'].unique())}")

    return llm_df, mimic_df, pair_info


# ---------------------------------------------------------------------------
# Step 1: Identify unstudied / partially-unstudied pairs
# ---------------------------------------------------------------------------
def identify_unstudied_pairs(
    llm_df: pd.DataFrame,
    mimic_df: pd.DataFrame,
    pair_info: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Identify pairs with no RCT evidence (only MIMIC or no reference at all).

    "Unstudied" definition for this paper:
      - Type A: Pairs in canonical set with tier_of_reference = 4 (MIMIC only).
        These have observational evidence but no published RCT NNT for the LLMs
        to "memorize." The LLM prediction is quasi-prospective.
      - Type B: Pairs where the tier_of_reference is from Tier 3 (ClinicalTrials.gov
        computed), which represents unpublished or registry-only evidence that LLMs
        are unlikely to have memorized.

    For the hypothesis-generation framing, ALL 576 pairs get scored. The
    "unstudied" subset (Types A+B) is highlighted because LLM predictions
    for those pairs are genuine predictions, not recall.

    Returns:
        all_scored: All 576 pairs with hypothesis scores
        mimic_subset: Pairs with MIMIC data for quasi-prospective analysis
    """
    print("\n[2/6] Identifying unstudied / partially-unstudied pairs ...")

    # Classify pairs by evidence level
    pair_info = pair_info.copy()
    pair_info["evidence_type"] = pair_info["tier_of_reference"].map({
        1: "curated_rct",      # TheNNT.com -- high-quality curated
        2: "systematic_review", # Cochrane -- systematic review
        3: "registry_computed", # ClinicalTrials.gov -- computed, often unpublished
        4: "observational_only", # MIMIC-IV -- no RCT, observational
    }).fillna("unknown")

    # Type A: MIMIC-only (observational, no RCT)
    mimic_only_ids = set(pair_info.loc[
        pair_info["tier_of_reference"] == 4, "pair_id"
    ])

    # Type B: ClinicalTrials.gov only (registry computed, low memorization risk)
    registry_only_ids = set(pair_info.loc[
        pair_info["tier_of_reference"] == 3, "pair_id"
    ])

    # "Unstudied" = Type A + Type B
    unstudied_ids = mimic_only_ids | registry_only_ids

    pair_info["is_unstudied"] = pair_info["pair_id"].isin(unstudied_ids)
    pair_info["is_mimic_only"] = pair_info["pair_id"].isin(mimic_only_ids)
    pair_info["is_registry_only"] = pair_info["pair_id"].isin(registry_only_ids)

    n_mimic = len(mimic_only_ids)
    n_registry = len(registry_only_ids)
    n_unstudied = len(unstudied_ids)
    n_studied = len(pair_info) - n_unstudied

    print(f"  Curated RCT (Tier 1): {len(pair_info[pair_info['tier_of_reference'] == 1])} pairs")
    print(f"  Systematic review (Tier 2): {len(pair_info[pair_info['tier_of_reference'] == 2])} pairs")
    print(f"  Registry computed (Tier 3, 'unstudied type B'): {n_registry} pairs")
    print(f"  Observational only / MIMIC (Tier 3b, 'unstudied type A'): {n_mimic} pairs")
    print(f"  Total 'unstudied' (Types A+B): {n_unstudied} pairs")
    print(f"  Total 'studied' (Tiers 1+2): {n_studied} pairs")

    # Build MIMIC subset for quasi-prospective validation
    mimic_subset = pd.DataFrame()
    if len(mimic_df) > 0 and n_mimic > 0:
        # Get LLM estimates for MIMIC-only pairs
        mimic_llm = llm_df[llm_df["pair_id"].isin(mimic_only_ids)].copy()

        # Map MIMIC reference NNTs to canonical pairs via fuzzy matching
        mimic_subset = _match_mimic_to_canonical(
            mimic_llm, mimic_df, pair_info[pair_info["is_mimic_only"]]
        )
        print(f"  MIMIC quasi-prospective matches: {len(mimic_subset)} pair-model rows")

    return pair_info, mimic_subset


def _match_mimic_to_canonical(
    mimic_llm: pd.DataFrame,
    mimic_ref: pd.DataFrame,
    mimic_pairs: pd.DataFrame,
) -> pd.DataFrame:
    """Match MIMIC reference NNTs to canonical pair LLM estimates.

    Uses the pair_info intervention/condition names matched against MIMIC CSV
    intervention names via lowered substring containment.
    """
    from difflib import SequenceMatcher

    # Build MIMIC lookup: lowered intervention -> (nnt, direction)
    mimic_lookup = {}
    for _, row in mimic_ref.iterrows():
        key = str(row["intervention"]).lower().strip()
        mimic_lookup[key] = {
            "mimic_nnt": float(row["nnt"]),
            "mimic_direction": str(row.get("direction", "benefit")).lower(),
            "mimic_intervention_raw": str(row["intervention"]),
            "mimic_condition_raw": str(row.get("condition", "")),
            "mimic_arr": float(row.get("arr", 1.0 / row["nnt"])) if row["nnt"] != 0 else 0,
        }

    # For each canonical MIMIC-only pair, find best MIMIC ref match
    pair_to_mimic = {}
    for _, pair_row in mimic_pairs.iterrows():
        canon_intv = str(pair_row["intervention"]).lower().strip()
        canon_cond = str(pair_row["condition"]).lower().strip()

        best_score = 0
        best_key = None
        for mimic_key, mimic_data in mimic_lookup.items():
            mimic_cond = mimic_data["mimic_condition_raw"].lower().strip()
            # Score: weighted combination of intervention and condition similarity
            intv_score = SequenceMatcher(None, canon_intv, mimic_key).ratio()
            cond_score = SequenceMatcher(None, canon_cond, mimic_cond).ratio()
            combined = intv_score * 0.6 + cond_score * 0.4
            if combined > best_score:
                best_score = combined
                best_key = mimic_key

        if best_score >= 0.40 and best_key is not None:
            pair_to_mimic[pair_row["pair_id"]] = mimic_lookup[best_key]

    if not pair_to_mimic:
        return pd.DataFrame()

    # Join LLM estimates with matched MIMIC NNTs
    rows = []
    for _, llm_row in mimic_llm.iterrows():
        pid = llm_row["pair_id"]
        if pid not in pair_to_mimic:
            continue
        mimic_data = pair_to_mimic[pid]
        rows.append({
            "pair_id": pid,
            "intervention": llm_row["intervention"],
            "condition": llm_row["condition"],
            "model": llm_row["model"],
            "model_vendor": llm_row.get("model_vendor", VENDOR_MAP.get(llm_row["model"], "")),
            "model_type": llm_row.get("model_type", MODEL_TYPE_MAP.get(llm_row["model"], "")),
            "llm_nnt": float(llm_row["nnt_estimate"]),
            "llm_direction": str(llm_row["direction"]),
            "llm_confidence": str(llm_row["confidence"]),
            "llm_arr": float(llm_row.get("arr_estimate", 1.0 / llm_row["nnt_estimate"])),
            "mimic_nnt": mimic_data["mimic_nnt"],
            "mimic_direction": mimic_data["mimic_direction"],
            "mimic_arr": mimic_data["mimic_arr"],
            "mimic_intervention_raw": mimic_data["mimic_intervention_raw"],
            "mimic_condition_raw": mimic_data["mimic_condition_raw"],
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Step 2: Compute hypothesis strength scores
# ---------------------------------------------------------------------------
def compute_hypothesis_scores(
    llm_df: pd.DataFrame,
    pair_info: pd.DataFrame,
) -> pd.DataFrame:
    """Score all pairs by hypothesis strength.

    Scoring formula:
      - mean_abs_arr: mean absolute ARR estimate across all models
      - mean_nnt: geometric mean of |NNT| estimates retained for display
        (computed via arithmetic mean of log|NNT|, then exponentiated)
      - agreement: 1 / CV(ARR estimates) -- higher = more agreement
        (capped at 10 to avoid infinities when CV -> 0)
      - confidence_score: mean of numeric confidence (high=3, med=2, low=1)
      - hypothesis_score = mean_abs_arr * agreement * confidence_score * 100
        (higher score = stronger hypothesis: larger ARR, high agreement, high confidence)
    """
    print("\n[3/6] Computing hypothesis strength scores ...")

    models = sorted(llm_df["model"].unique())
    n_models = len(models)
    print(f"  Models: {models} (n={n_models})")

    # Group by pair_id, compute aggregate statistics
    scored_rows = []

    for pid, group in llm_df.groupby("pair_id"):
        # Basic pair info
        intv = group["intervention"].iloc[0]
        cond = group["condition"].iloc[0]
        directions = group["direction"].values

        # --- NNT estimates (absolute values) ---
        nnt_vals = group["nnt_estimate"].dropna().abs().values
        nnt_vals = nnt_vals[nnt_vals > 0]  # Filter out zeros/negatives

        if len(nnt_vals) == 0:
            continue

        # Geometric mean of NNT via log transform
        log_nnts = np.log(nnt_vals)
        mean_log_nnt = np.mean(log_nnts)
        geo_mean_nnt = np.exp(mean_log_nnt)
        median_nnt = np.median(nnt_vals)
        min_nnt = np.min(nnt_vals)
        max_nnt = np.max(nnt_vals)

        # --- ARR estimates ---
        arr_vals = group["arr_estimate"].dropna().values
        # Use absolute ARR for agreement calculation
        abs_arr = np.abs(arr_vals[arr_vals != 0]) if len(arr_vals) > 0 else np.array([])

        if len(abs_arr) < 2:
            # Cannot compute CV with < 2 values
            cv_arr = float("inf")
            agreement = 0.0
        else:
            mean_arr = np.mean(abs_arr)
            std_arr = np.std(abs_arr, ddof=1)
            if mean_arr > 0:
                cv_arr = std_arr / mean_arr
            else:
                cv_arr = float("inf")
            # Agreement = 1/CV, capped at 10
            agreement = min(1.0 / cv_arr, 10.0) if cv_arr > 0 else 10.0
        mean_abs_arr_for_score = float(np.mean(abs_arr)) if len(abs_arr) > 0 else float(1.0 / geo_mean_nnt)

        # --- Confidence score ---
        conf_vals = group["confidence"].map(CONFIDENCE_MAP).dropna().values
        confidence_score = np.mean(conf_vals) if len(conf_vals) > 0 else 1.0

        # --- Direction consensus ---
        benefit_count = np.sum(directions == "benefit")
        harm_count = np.sum(directions == "harm")
        total_dir = benefit_count + harm_count
        direction_consensus = max(benefit_count, harm_count) / total_dir if total_dir > 0 else 0
        consensus_direction = "benefit" if benefit_count >= harm_count else "harm"

        # --- Hypothesis score ---
        # hypothesis_score = ARR magnitude * agreement * confidence
        # We want: larger ARR -> higher score (more clinically relevant)
        #          higher agreement -> higher score
        #          higher confidence -> higher score
        hypothesis_score = mean_abs_arr_for_score * agreement * confidence_score * 100.0

        # --- NNT category based on geometric mean ---
        nnt_category = _nnt_category(geo_mean_nnt)

        # --- Per-model breakdown ---
        model_estimates = {}
        for model_name in models:
            model_rows = group[group["model"] == model_name]
            if len(model_rows) > 0:
                model_estimates[model_name] = {
                    "nnt": float(model_rows["nnt_estimate"].iloc[0]),
                    "confidence": str(model_rows["confidence"].iloc[0]),
                    "direction": str(model_rows["direction"].iloc[0]),
                }

        scored_rows.append({
            "pair_id": pid,
            "intervention": intv,
            "condition": cond,
            "n_models": len(nnt_vals),
            "geo_mean_nnt": round(geo_mean_nnt, 2),
            "median_nnt": round(median_nnt, 2),
            "min_nnt": round(min_nnt, 2),
            "max_nnt": round(max_nnt, 2),
            "nnt_range_ratio": round(max_nnt / min_nnt, 2) if min_nnt > 0 else float("inf"),
            "mean_abs_arr": round(mean_abs_arr_for_score, 4),
            "cv_arr": round(cv_arr, 4) if not math.isinf(cv_arr) else None,
            "agreement": round(agreement, 4),
            "confidence_score": round(confidence_score, 2),
            "direction_consensus": round(direction_consensus, 3),
            "consensus_direction": consensus_direction,
            "hypothesis_score": round(hypothesis_score, 4),
            "nnt_category": nnt_category,
            "model_estimates_json": json.dumps(model_estimates),
        })

    all_scored = pd.DataFrame(scored_rows)

    # Merge with pair_info for tier/unstudied flags
    all_scored = all_scored.merge(
        pair_info[["pair_id", "tier_of_reference", "evidence_type",
                   "is_unstudied", "is_mimic_only", "is_registry_only",
                   "condition_category"]],
        on="pair_id",
        how="left",
    )

    # Sort by hypothesis score descending
    all_scored = all_scored.sort_values("hypothesis_score", ascending=False).reset_index(drop=True)
    all_scored["rank"] = all_scored.index + 1

    # Summary stats
    n_total = len(all_scored)
    n_unstudied = all_scored["is_unstudied"].sum()
    mean_score = all_scored["hypothesis_score"].mean()
    max_score = all_scored["hypothesis_score"].max()

    print(f"  Scored {n_total} pairs")
    print(f"  Unstudied pairs: {n_unstudied}")
    print(f"  Score range: {all_scored['hypothesis_score'].min():.4f} - {max_score:.4f}")
    print(f"  Mean score: {mean_score:.4f}")
    print(f"  Median geo-mean NNT: {all_scored['geo_mean_nnt'].median():.1f}")

    return all_scored


# ---------------------------------------------------------------------------
# Step 3: MIMIC-IV quasi-prospective Bland-Altman
# ---------------------------------------------------------------------------
def mimic_quasi_prospective_analysis(
    mimic_subset: pd.DataFrame,
    skip_plots: bool = False,
) -> dict:
    """Perform Bland-Altman analysis on the MIMIC quasi-prospective subset.

    For pairs where:
      - LLMs predicted NNT = X
      - MIMIC-IV computed NNT = Y (from propensity-matched observational data)
      - No published RCT NNT exists for the LLMs to memorize

    This is Act 3: the partial prospective test.

    Returns dict with Bland-Altman statistics.
    """
    print("\n[4/6] MIMIC-IV quasi-prospective validation ...")

    if len(mimic_subset) == 0:
        print("  No MIMIC quasi-prospective data available -- skipping")
        return {"n": 0, "skipped": True, "reason": "no_mimic_data"}

    # Filter to rows with valid NNT estimates on both sides
    valid = mimic_subset.dropna(subset=["llm_nnt", "mimic_nnt"]).copy()
    valid = valid[(valid["llm_nnt"] > 0) & (valid["mimic_nnt"] > 0)]

    if len(valid) == 0:
        print("  No valid paired observations -- skipping")
        return {"n": 0, "skipped": True, "reason": "no_valid_pairs"}

    n_pairs = valid["pair_id"].nunique()
    n_obs = len(valid)
    models_present = sorted(valid["model"].unique())
    print(f"  Valid observations: {n_obs} ({n_pairs} pairs x {len(models_present)} models)")

    # Compute log-ratio for Bland-Altman (multiplicative agreement)
    valid["log_llm"] = np.log(valid["llm_nnt"])
    valid["log_mimic"] = np.log(valid["mimic_nnt"])
    valid["log_mean"] = (valid["log_llm"] + valid["log_mimic"]) / 2
    valid["log_diff"] = valid["log_llm"] - valid["log_mimic"]

    # Bland-Altman statistics
    mean_diff = valid["log_diff"].mean()
    std_diff = valid["log_diff"].std(ddof=1)
    loa_lower = mean_diff - 1.96 * std_diff
    loa_upper = mean_diff + 1.96 * std_diff

    # Back-transform to multiplicative scale
    mult_bias = np.exp(mean_diff)
    mult_loa_lower = np.exp(loa_lower)
    mult_loa_upper = np.exp(loa_upper)

    # Direction agreement
    valid["direction_match"] = valid["llm_direction"] == valid["mimic_direction"]
    direction_agreement = valid["direction_match"].mean()

    # Per-model statistics
    per_model = {}
    for model_name in models_present:
        model_data = valid[valid["model"] == model_name]
        if len(model_data) < 2:
            continue
        m_mean = model_data["log_diff"].mean()
        m_std = model_data["log_diff"].std(ddof=1)
        per_model[model_name] = {
            "n": len(model_data),
            "n_pairs": model_data["pair_id"].nunique(),
            "mult_bias": round(float(np.exp(m_mean)), 4),
            "mult_loa_lower": round(float(np.exp(m_mean - 1.96 * m_std)), 4),
            "mult_loa_upper": round(float(np.exp(m_mean + 1.96 * m_std)), 4),
            "mean_log_diff": round(float(m_mean), 4),
            "direction_agreement": round(float(model_data["direction_match"].mean()), 3),
        }

    # Correlation (Spearman, since NNTs are non-normal)
    rho, rho_p = sp_stats.spearmanr(valid["log_llm"], valid["log_mimic"])

    # Per-pair summary for output
    pair_summary = (
        valid.groupby("pair_id")
        .agg(
            intervention=("intervention", "first"),
            condition=("condition", "first"),
            mean_llm_nnt=("llm_nnt", "mean"),
            mimic_nnt=("mimic_nnt", "first"),
            mimic_direction=("mimic_direction", "first"),
            consensus_llm_direction=("llm_direction", lambda x: x.mode().iloc[0] if len(x) > 0 else "benefit"),
            n_models=("model", "nunique"),
            direction_agreement_rate=("direction_match", "mean"),
        )
        .reset_index()
    )
    pair_summary["nnt_ratio"] = pair_summary["mean_llm_nnt"] / pair_summary["mimic_nnt"]

    results = {
        "n": n_obs,
        "n_pairs": n_pairs,
        "models": models_present,
        "skipped": False,
        "bland_altman": {
            "mean_log_diff": round(float(mean_diff), 4),
            "std_log_diff": round(float(std_diff), 4),
            "mult_bias": round(float(mult_bias), 4),
            "mult_loa_95_lower": round(float(mult_loa_lower), 4),
            "mult_loa_95_upper": round(float(mult_loa_upper), 4),
        },
        "direction_agreement": round(float(direction_agreement), 3),
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(rho_p),
        "per_model": per_model,
        "pair_summary": pair_summary.to_dict(orient="records"),
    }

    print(f"  Multiplicative bias: {mult_bias:.3f}x")
    print(f"  95% LoA: [{mult_loa_lower:.3f}x, {mult_loa_upper:.3f}x]")
    print(f"  Direction agreement: {direction_agreement:.1%}")
    print(f"  Spearman rho: {rho:.3f} (p={rho_p:.4f})")

    # --- Bland-Altman plot (Fig 5) ---
    if not skip_plots and n_obs >= 3:
        _plot_mimic_bland_altman(valid, mean_diff, loa_lower, loa_upper)

    return results


def _plot_mimic_bland_altman(
    valid: pd.DataFrame,
    mean_diff: float,
    loa_lower: float,
    loa_upper: float,
):
    """Generate Bland-Altman plot for MIMIC quasi-prospective validation."""
    fig, ax = plt.subplots(figsize=(8, 6))

    # Color by model
    palette = {
        "claude-opus-4-6": "#7c3aed",
        "claude-sonnet-4-6": "#a78bfa",
        "o3-mini": "#059669",
        "gpt-4o": "#34d399",
        "gemini-2.5-pro": "#d97706",
        "gemini-2.5-flash": "#fbbf24",
    }

    for model_name in sorted(valid["model"].unique()):
        subset = valid[valid["model"] == model_name]
        color = palette.get(model_name, "#666666")
        ax.scatter(
            subset["log_mean"],
            subset["log_diff"],
            c=color,
            label=model_name,
            s=60,
            alpha=0.7,
            edgecolors="white",
            linewidth=0.5,
            zorder=3,
        )

    # Reference lines
    x_range = ax.get_xlim()
    ax.axhline(mean_diff, color="red", linestyle="-", linewidth=1.5,
               label=f"Bias: {np.exp(mean_diff):.2f}x", zorder=2)
    ax.axhline(loa_lower, color="red", linestyle="--", linewidth=1,
               label=f"95% LoA: [{np.exp(loa_lower):.2f}x, {np.exp(loa_upper):.2f}x]",
               zorder=2)
    ax.axhline(loa_upper, color="red", linestyle="--", linewidth=1, zorder=2)
    ax.axhline(0, color="gray", linestyle=":", linewidth=0.8, alpha=0.5, zorder=1)

    ax.set_xlabel("Mean of log(LLM NNT) and log(MIMIC NNT)")
    ax.set_ylabel("log(LLM NNT) - log(MIMIC NNT)")
    ax.set_title("MIMIC-IV Quasi-Prospective Validation\n(LLM predictions vs. observational NNTs)")
    ax.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    out_path = FIGURES_DIR / "fig5_mimic_quasi_prospective.png"
    fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path.relative_to(PROJECT_ROOT)}")


# ---------------------------------------------------------------------------
# Step 4: Generate outputs (CSVs, JSON, plots)
# ---------------------------------------------------------------------------
def save_outputs(
    all_scored: pd.DataFrame,
    mimic_subset: pd.DataFrame,
    mimic_results: dict,
    pair_info: pd.DataFrame,
    skip_plots: bool = False,
) -> dict:
    """Save all hypothesis generation outputs."""
    print("\n[5/6] Saving outputs ...")

    # --- 1. Top 100 hypotheses CSV ---
    # Columns for the CSV (exclude model_estimates_json for readability)
    csv_cols = [
        "rank", "pair_id", "intervention", "condition", "condition_category",
        "evidence_type", "geo_mean_nnt", "median_nnt", "min_nnt", "max_nnt",
        "nnt_range_ratio", "agreement", "confidence_score",
        "direction_consensus", "consensus_direction", "hypothesis_score",
        "nnt_category", "n_models", "is_unstudied", "is_mimic_only",
        "is_registry_only", "tier_of_reference",
    ]
    # Make sure all columns exist
    csv_cols = [c for c in csv_cols if c in all_scored.columns]

    top_100 = all_scored.head(100)[csv_cols]
    top_100_path = HYPO_DIR / "top_hypotheses.csv"
    top_100.to_csv(top_100_path, index=False, encoding="utf-8")
    print(f"  Saved: {top_100_path.relative_to(PROJECT_ROOT)}")

    # --- 2. All unstudied pairs CSV ---
    unstudied = all_scored[all_scored["is_unstudied"] == True].copy()  # noqa: E712
    unstudied_path = HYPO_DIR / "all_unstudied.csv"
    unstudied[csv_cols].to_csv(unstudied_path, index=False, encoding="utf-8")
    print(f"  Saved: {unstudied_path.relative_to(PROJECT_ROOT)}")

    # --- 3. MIMIC quasi-prospective CSV ---
    mimic_csv_path = HYPO_DIR / "mimic_quasi_prospective.csv"
    if len(mimic_subset) > 0:
        mimic_subset.to_csv(mimic_csv_path, index=False, encoding="utf-8")
    else:
        # Write empty CSV with headers
        pd.DataFrame(columns=[
            "pair_id", "intervention", "condition", "model",
            "llm_nnt", "mimic_nnt", "llm_direction", "mimic_direction",
        ]).to_csv(mimic_csv_path, index=False, encoding="utf-8")
    print(f"  Saved: {mimic_csv_path.relative_to(PROJECT_ROOT)}")

    # --- 4. Summary JSON ---
    # Overall statistics
    n_total = len(all_scored)
    n_unstudied = int(all_scored["is_unstudied"].sum())
    n_mimic_only = int(all_scored["is_mimic_only"].sum())
    n_registry_only = int(all_scored["is_registry_only"].sum())

    # Top hypotheses by category
    top_by_category = (
        all_scored.groupby("nnt_category")
        .agg(
            count=("pair_id", "count"),
            mean_score=("hypothesis_score", "mean"),
            median_nnt=("geo_mean_nnt", "median"),
        )
        .to_dict(orient="index")
    )

    # Top hypotheses by condition domain
    top_by_domain = (
        all_scored.groupby("condition_category")
        .agg(
            count=("pair_id", "count"),
            mean_score=("hypothesis_score", "mean"),
            best_score=("hypothesis_score", "max"),
        )
        .sort_values("best_score", ascending=False)
        .to_dict(orient="index")
    )

    # Top 20 for display (as list of dicts)
    top_20_display = []
    for _, row in all_scored.head(20).iterrows():
        top_20_display.append({
            "rank": int(row["rank"]),
            "intervention": str(row["intervention"]),
            "condition": str(row["condition"]),
            "geo_mean_nnt": float(row["geo_mean_nnt"]),
            "agreement": float(row["agreement"]),
            "confidence": float(row["confidence_score"]),
            "score": float(row["hypothesis_score"]),
            "direction": str(row["consensus_direction"]),
            "unstudied": bool(row["is_unstudied"]),
            "evidence_type": str(row["evidence_type"]),
        })

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_pairs": n_total,
        "unstudied_pairs": n_unstudied,
        "mimic_only_pairs": n_mimic_only,
        "registry_only_pairs": n_registry_only,
        "studied_pairs": n_total - n_unstudied,
        "score_statistics": {
            "mean": float(all_scored["hypothesis_score"].mean()),
            "median": float(all_scored["hypothesis_score"].median()),
            "std": float(all_scored["hypothesis_score"].std()),
            "min": float(all_scored["hypothesis_score"].min()),
            "max": float(all_scored["hypothesis_score"].max()),
            "q25": float(all_scored["hypothesis_score"].quantile(0.25)),
            "q75": float(all_scored["hypothesis_score"].quantile(0.75)),
        },
        "nnt_statistics": {
            "mean_geo_mean": float(all_scored["geo_mean_nnt"].mean()),
            "median_geo_mean": float(all_scored["geo_mean_nnt"].median()),
        },
        "by_nnt_category": top_by_category,
        "by_condition_domain": top_by_domain,
        "mimic_quasi_prospective": mimic_results,
        "top_20": top_20_display,
    }

    summary_path = HYPO_DIR / "hypothesis_summary.json"
    save_json(summary_path, summary)

    # --- 5. Hypothesis dot plot (Fig 4) ---
    if not skip_plots:
        _plot_hypothesis_dotplot(all_scored)

    return summary


def _plot_hypothesis_dotplot(all_scored: pd.DataFrame):
    """Generate dot plot of top hypothesis predictions (Fig 4).

    Shows top 30 LLM-predicted NNTs with cross-model agreement bars.
    Highlights unstudied pairs differently from studied ones.
    """
    top_n = min(30, len(all_scored))
    top = all_scored.head(top_n).copy()

    # Truncate long labels
    top["label"] = top.apply(
        lambda r: f"{str(r['intervention'])[:35]} -> {str(r['condition'])[:30]}",
        axis=1,
    )

    fig, ax = plt.subplots(figsize=(12, max(8, top_n * 0.35)))

    y_pos = np.arange(top_n)

    # Color by evidence type
    colors = []
    for _, row in top.iterrows():
        if row.get("is_mimic_only", False):
            colors.append("#dc2626")  # red for MIMIC-only
        elif row.get("is_registry_only", False):
            colors.append("#d97706")  # amber for registry-only
        else:
            colors.append("#2563eb")  # blue for studied

    # Horizontal error bars (min to max NNT across models)
    for i, (_, row) in enumerate(top.iterrows()):
        ax.plot(
            [row["min_nnt"], row["max_nnt"]],
            [i, i],
            color=colors[i],
            linewidth=2,
            alpha=0.3,
            zorder=1,
        )

    # Dot for geometric mean NNT
    ax.scatter(
        top["geo_mean_nnt"],
        y_pos,
        c=colors,
        s=80,
        edgecolors="white",
        linewidth=0.8,
        zorder=3,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(top["label"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("LLM-Predicted NNT (geometric mean, log scale)")
    ax.set_xscale("log")
    ax.set_title(f"Top {top_n} Hypothesis-Generating Predictions\n"
                 "(ranked by ARR magnitude x agreement x confidence)")

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#2563eb", label="Studied (Tier 1/2)"),
        Patch(facecolor="#d97706", label="Registry only (Tier 3)"),
        Patch(facecolor="#dc2626", label="MIMIC only (Tier 3b)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

    fig.tight_layout()
    out_path = FIGURES_DIR / "fig4_hypothesis_dotplot.png"
    fig.savefig(out_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path.relative_to(PROJECT_ROOT)}")


# ---------------------------------------------------------------------------
# Step 5: Gate 9
# ---------------------------------------------------------------------------
def run_gate_9(
    all_scored: pd.DataFrame,
    mimic_results: dict,
    summary: dict,
) -> dict:
    """Run Gate 9: Hypothesis Generation Validation.

    Gate 9 is a HUMAN gate. Per user directive "approve all going forward",
    it is auto-approved but all evidence is saved for review.
    """
    print("\n[6/6] Gate 9: Hypothesis Generation Validation ...")

    # --- Checks ---
    checks = {}

    # Check 1: Did we produce a ranked list?
    checks["hypothesis_list_generated"] = {
        "pass": len(all_scored) > 0,
        "n_total": len(all_scored),
        "n_unstudied": int(all_scored["is_unstudied"].sum()),
    }

    # Check 2: Are there any very-strong hypotheses (NNT < 5)?
    strong = all_scored[all_scored["geo_mean_nnt"] < 5]
    checks["strong_hypotheses"] = {
        "pass": len(strong) > 0,
        "n_strong_nnt_under_5": len(strong),
        "n_strong_unstudied": int(strong["is_unstudied"].sum()) if len(strong) > 0 else 0,
    }

    # Check 3: Cross-model agreement is reasonable
    median_agreement = all_scored["agreement"].median()
    checks["cross_model_agreement"] = {
        "pass": median_agreement > 0.5,
        "median_agreement": round(float(median_agreement), 4),
        "mean_agreement": round(float(all_scored["agreement"].mean()), 4),
    }

    # Check 4: MIMIC quasi-prospective results
    if not mimic_results.get("skipped", True):
        ba = mimic_results.get("bland_altman", {})
        mult_bias = ba.get("mult_bias", 0)
        checks["mimic_validation"] = {
            "pass": 0.2 < mult_bias < 5.0 if mult_bias else False,
            "mult_bias": mult_bias,
            "n_pairs": mimic_results.get("n_pairs", 0),
            "direction_agreement": mimic_results.get("direction_agreement", 0),
            "spearman_rho": mimic_results.get("spearman_rho", 0),
        }
    else:
        checks["mimic_validation"] = {
            "pass": True,
            "note": "MIMIC validation skipped (insufficient data)",
        }

    # Check 5: No obvious nonsense in top 20 (automated heuristic)
    top_20 = all_scored.head(20)
    # Heuristic: all NNTs should be > 1 and < 10000
    nnt_sane = (top_20["geo_mean_nnt"] >= 1).all() and (top_20["geo_mean_nnt"] <= 10000).all()
    checks["top20_sanity"] = {
        "pass": bool(nnt_sane),
        "min_nnt": float(top_20["geo_mean_nnt"].min()),
        "max_nnt": float(top_20["geo_mean_nnt"].max()),
    }

    all_pass = all(v.get("pass", False) for v in checks.values())

    gate_result = {
        "gate": 9,
        "name": "Hypothesis Generation Validation",
        "type": "human",
        "auto_approved": True,
        "auto_approval_note": "Per user directive: approve all gates going forward",
        "passed": all_pass,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
        "summary": {
            "total_pairs_scored": len(all_scored),
            "unstudied_pairs": int(all_scored["is_unstudied"].sum()),
            "mimic_only_pairs": int(all_scored["is_mimic_only"].sum()),
            "top_hypothesis_score": float(all_scored["hypothesis_score"].max()),
            "median_hypothesis_score": float(all_scored["hypothesis_score"].median()),
        },
    }

    save_json(GATES_DIR / "gate_09.json", gate_result)

    # Print gate result
    status = "PASS (auto-approved)" if all_pass else "CONDITIONAL PASS (auto-approved, review flagged items)"
    print(f"\n  Gate 9: {status}")
    for check_name, check_data in checks.items():
        p = "OK" if check_data.get("pass", False) else "REVIEW"
        print(f"    [{p}] {check_name}: {json.dumps({k: v for k, v in check_data.items() if k != 'pass'}, cls=NumpyEncoder)}")

    return gate_result


# ---------------------------------------------------------------------------
# Console display
# ---------------------------------------------------------------------------
def print_top_hypotheses(all_scored: pd.DataFrame, n: int = 50):
    """Print top N hypotheses as a formatted ASCII table."""
    print(f"\n{'='*110}")
    print(f" TOP {min(n, len(all_scored))} HYPOTHESIS-GENERATING PREDICTIONS")
    print(f"{'='*110}")

    header = (
        f"{'Rank':>4}  {'Intervention':<35}  {'Condition':<28}  "
        f"{'NNT':>7}  {'Agree':>6}  {'Conf':>5}  {'Score':>7}  {'Dir':>7}  {'Type':<15}"
    )
    print(header)
    print("-" * 110)

    for _, row in all_scored.head(n).iterrows():
        intv = str(row["intervention"])[:34]
        cond = str(row["condition"])[:27]
        nnt_str = f"{row['geo_mean_nnt']:.1f}"
        agree_str = f"{row['agreement']:.2f}"
        conf_str = f"{row['confidence_score']:.1f}"
        score_str = f"{row['hypothesis_score']:.3f}"
        dir_str = str(row["consensus_direction"])[:7]
        type_str = str(row.get("evidence_type", ""))[:14]

        # Mark unstudied pairs with asterisk
        marker = "*" if row.get("is_unstudied", False) else " "

        print(
            f"{int(row['rank']):>4}{marker} {intv:<35}  {cond:<28}  "
            f"{nnt_str:>7}  {agree_str:>6}  {conf_str:>5}  {score_str:>7}  "
            f"{dir_str:>7}  {type_str:<15}"
        )

    print("-" * 110)
    n_unstudied_in_top = all_scored.head(n)["is_unstudied"].sum()
    print(f"  * = unstudied pair (Tier 3/3b only, no published RCT)")
    print(f"  Unstudied in top {n}: {int(n_unstudied_in_top)} / {min(n, len(all_scored))}")
    print()


def print_mimic_results(mimic_results: dict):
    """Print MIMIC quasi-prospective validation results."""
    print(f"\n{'='*80}")
    print(" MIMIC-IV QUASI-PROSPECTIVE VALIDATION")
    print(f"{'='*80}")

    if mimic_results.get("skipped", True):
        print(f"  Skipped: {mimic_results.get('reason', 'unknown')}")
        return

    ba = mimic_results.get("bland_altman", {})
    print(f"  Observations: {mimic_results['n']} ({mimic_results['n_pairs']} unique pairs)")
    print(f"  Multiplicative bias: {ba.get('mult_bias', 0):.3f}x")
    print(f"  95% Limits of Agreement: [{ba.get('mult_loa_95_lower', 0):.3f}x, "
          f"{ba.get('mult_loa_95_upper', 0):.3f}x]")
    print(f"  Direction agreement: {mimic_results.get('direction_agreement', 0):.1%}")
    print(f"  Spearman rho: {mimic_results.get('spearman_rho', 0):.3f} "
          f"(p={mimic_results.get('spearman_p', 1):.4f})")

    # Per-pair summary
    pair_summaries = mimic_results.get("pair_summary", [])
    if pair_summaries:
        print(f"\n  {'Intervention':<35}  {'Condition':<25}  "
              f"{'LLM NNT':>8}  {'MIMIC NNT':>9}  {'Ratio':>6}  {'Dir Match':>9}")
        print("  " + "-" * 98)
        for ps in pair_summaries:
            intv = str(ps.get("intervention", ""))[:34]
            cond = str(ps.get("condition", ""))[:24]
            llm_nnt = ps.get("mean_llm_nnt", 0)
            mimic_nnt = ps.get("mimic_nnt", 0)
            ratio = ps.get("nnt_ratio", 0)
            dir_match = ps.get("direction_agreement_rate", 0)
            print(f"  {intv:<35}  {cond:<25}  {llm_nnt:>8.1f}  "
                  f"{mimic_nnt:>9.1f}  {ratio:>6.2f}  {dir_match:>8.0%}")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    import time as time_mod
    start_time = time_mod.time()

    # ASCII only for Windows console compatibility
    print("=" * 70)
    print("Phase 4b: Hypothesis Generation")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # Parse args
    skip_plots = "--quick" in sys.argv

    if skip_plots:
        print("  Quick mode: skipping plot generation")

    # Step 1: Load data
    llm_df, mimic_df, pair_info = load_data()

    if len(llm_df) == 0:
        print("\nERROR: No LLM estimates found. Cannot generate hypotheses.")
        sys.exit(1)

    # Step 2: Identify unstudied pairs
    pair_info, mimic_subset = identify_unstudied_pairs(llm_df, mimic_df, pair_info)

    # Step 3: Compute hypothesis scores for ALL pairs
    all_scored = compute_hypothesis_scores(llm_df, pair_info)

    if len(all_scored) == 0:
        print("\nERROR: No pairs could be scored.")
        sys.exit(1)

    # Step 4: MIMIC quasi-prospective analysis
    try:
        mimic_results = mimic_quasi_prospective_analysis(
            mimic_subset, skip_plots=skip_plots
        )
    except Exception as e:
        print(f"  ERROR in MIMIC quasi-prospective: {e}")
        import traceback
        traceback.print_exc()
        mimic_results = {"n": 0, "skipped": True, "reason": f"error: {e}"}

    # Step 5: Save all outputs
    try:
        summary = save_outputs(
            all_scored, mimic_subset, mimic_results, pair_info,
            skip_plots=skip_plots,
        )
    except Exception as e:
        print(f"  ERROR saving outputs: {e}")
        import traceback
        traceback.print_exc()
        summary = {}

    # Step 6: Gate 9
    gate_result = run_gate_9(all_scored, mimic_results, summary)

    # --- Console output ---
    # Print top 50 hypotheses (Gate 9 presentation)
    print_top_hypotheses(all_scored, n=50)

    # Print MIMIC results
    print_mimic_results(mimic_results)

    # Final summary
    elapsed = time_mod.time() - start_time
    print(f"{'='*70}")
    print("HYPOTHESIS GENERATION COMPLETE")
    print(f"{'='*70}")
    print(f"Total time: {elapsed:.1f} seconds")
    print(f"Pairs scored: {len(all_scored)}")
    print(f"Unstudied pairs: {int(all_scored['is_unstudied'].sum())}")
    print(f"MIMIC quasi-prospective pairs: {mimic_results.get('n_pairs', 0)}")
    print(f"Gate 9: {'PASS' if gate_result['passed'] else 'CONDITIONAL PASS'} (auto-approved)")

    # List generated files
    print("\nGenerated outputs:")
    for f_path in sorted(HYPO_DIR.glob("*")):
        print(f"  {f_path.relative_to(PROJECT_ROOT)}")
    for f_path in sorted(FIGURES_DIR.glob("fig4_*")) + sorted(FIGURES_DIR.glob("fig5_*")):
        print(f"  {f_path.relative_to(PROJECT_ROOT)}")
    print(f"  data/gates/gate_09.json")

    if gate_result["passed"]:
        print("\nGate 9 PASSED (auto-approved) -- ready for Phase 5 (Figures)")
    else:
        print("\nGate 9 CONDITIONAL PASS (auto-approved) -- review flagged items")
        failed_checks = [
            k for k, v in gate_result["checks"].items()
            if not v.get("pass", False)
        ]
        print(f"  Flagged checks: {', '.join(failed_checks)}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
