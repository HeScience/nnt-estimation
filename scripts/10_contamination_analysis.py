#!/usr/bin/env python3
"""
Phase R1: Training Data Contamination Analysis

Addresses Critical Issue C1: performance degrades monotonically from
web-accessible tiers (good) to MIMIC-IV (38.5% direction agreement).

Sub-analyses:
  1a. Temporal holdout — classify pairs by publication year vs model training cutoff
  1b. Citation frequency stratification — PubMed hit counts → tertiles
  1c. Verbatim recall probe — ask models to recall TheNNT.com values directly
  1d. Differential contamination by model × tier

Outputs:
  - analysis/contamination/temporal_holdout.json
  - analysis/contamination/rarity_stratification.json
  - analysis/contamination/verbatim_recall.json
  - analysis/contamination/contamination_summary.json
  - figures/supp_fig7_contamination_temporal.png
  - figures/supp_fig8_contamination_rarity.png

Usage:
  python scripts/10_contamination_analysis.py                # full analysis
  python scripts/10_contamination_analysis.py --step 1a      # temporal only
  python scripts/10_contamination_analysis.py --step 1b      # rarity only
  python scripts/10_contamination_analysis.py --step 1c      # recall probe only
  python scripts/10_contamination_analysis.py --step 1d      # differential only
  python scripts/10_contamination_analysis.py --step figures  # figures only
  python scripts/10_contamination_analysis.py --step summary  # summary only
"""

import argparse
import json
import math
import os
import re
import sys
import time
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats as sp_stats

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "nnt-paper.duckdb"
TIER1_CSV = PROJECT_ROOT / "data" / "tier1_thennt" / "thennt_nnt.csv"
TIER2_CSV = PROJECT_ROOT / "data" / "tier2_cochrane" / "cochrane_nnt.csv"
TIER3A_CSV = PROJECT_ROOT / "data" / "tier3a_ctgov" / "ctgov_computed_nnt.csv"
LLM_CSV = PROJECT_ROOT / "data" / "llm_estimates" / "llm_estimates.csv"
CONTAM_DIR = PROJECT_ROOT / "analysis" / "contamination"
FIGURES_DIR = PROJECT_ROOT / "figures"
API_KEYS_PATH = Path("C:/Users/Shuha/.claude/api-keys.env")

# Model training cutoff dates (approximate knowledge cutoffs)
MODEL_CUTOFFS = {
    "claude-opus-4-6": "2025-03",     # Early 2025
    "claude-sonnet-4-6": "2025-03",   # Early 2025
    "o3-mini": "2023-10",             # Oct 2023 (GPT-4 era)
    "gpt-4o": "2023-10",             # Oct 2023
    "gemini-2.5-pro": "2025-01",     # Early 2025
    "gemini-2.5-flash": "2025-01",   # Early 2025
}

# 4 full-coverage models (563+ pairs each)
FULL_COVERAGE_MODELS = ["claude-opus-4-6", "claude-sonnet-4-6", "o3-mini", "gpt-4o"]

# PubMed E-utilities base
EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
EUTILS_DELAY = 0.35  # seconds between requests (NCBI rate limit: 3/sec)


def load_api_keys():
    """Load API keys from env file."""
    keys = {}
    if API_KEYS_PATH.exists():
        for line in API_KEYS_PATH.read_text().splitlines():
            line = line.strip()
            if line and "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                keys[k.strip()] = v.strip()
                os.environ[k.strip()] = v.strip()
    return keys


def ensure_dirs():
    CONTAM_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1a. Temporal Holdout
# ---------------------------------------------------------------------------
def extract_pmids_from_tier1(tier1_df):
    """Extract PMIDs from Tier 1 source_url field."""
    pmids = {}
    for _, row in tier1_df.iterrows():
        url = str(row.get("source_url", ""))
        # Match patterns like /pubmed/12345678 or /pubmed/12345678/
        match = re.search(r"/pubmed/(\d+)", url)
        if match:
            pmid = match.group(1)
            pair_key = (str(row["intervention"]).strip(), str(row["condition"]).strip())
            pmids[pair_key] = pmid
    return pmids


def extract_pmids_from_tier2(tier2_df):
    """Extract PMIDs from Tier 2 pmid field."""
    pmids = {}
    for _, row in tier2_df.iterrows():
        pmid = str(row.get("pmid", "")).strip()
        if pmid and pmid != "nan" and pmid != "":
            pair_key = (str(row["intervention"]).strip(), str(row["condition"]).strip())
            pmids[pair_key] = pmid
    return pmids


def fetch_pubmed_years(pmids_dict, batch_size=200):
    """Fetch publication years for PMIDs via PubMed E-utilities ESummary.

    Args:
        pmids_dict: dict of {pair_key: pmid}
        batch_size: PMIDs per API call (max 200 recommended)

    Returns:
        dict of {pmid: year}
    """
    import requests

    unique_pmids = list(set(pmids_dict.values()))
    pmid_years = {}

    print(f"  Fetching publication years for {len(unique_pmids)} unique PMIDs...")

    for i in range(0, len(unique_pmids), batch_size):
        batch = unique_pmids[i:i + batch_size]
        ids_str = ",".join(batch)

        url = f"{EUTILS_BASE}/esummary.fcgi"
        params = {
            "db": "pubmed",
            "id": ids_str,
            "retmode": "json",
        }

        try:
            resp = requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()

            result = data.get("result", {})
            for pmid in batch:
                entry = result.get(pmid, {})
                # pubdate format: "YYYY Mon DD" or "YYYY Mon" or "YYYY"
                pubdate = entry.get("pubdate", "")
                year_match = re.match(r"(\d{4})", pubdate)
                if year_match:
                    pmid_years[pmid] = int(year_match.group(1))

        except Exception as e:
            print(f"  WARNING: ESummary batch {i}-{i+len(batch)} failed: {e}")

        time.sleep(EUTILS_DELAY)

    print(f"  Retrieved years for {len(pmid_years)}/{len(unique_pmids)} PMIDs")
    return pmid_years


def classify_temporal(pub_year, model_name):
    """Classify a pair as pre/post model training cutoff."""
    cutoff_str = MODEL_CUTOFFS.get(model_name, "2024-01")
    cutoff_year = int(cutoff_str.split("-")[0])
    cutoff_month = int(cutoff_str.split("-")[1])

    # Conservative: if published in cutoff year or earlier, assume in training data
    if pub_year < cutoff_year:
        return "pre_cutoff"
    elif pub_year == cutoff_year:
        return "borderline"
    else:
        return "post_cutoff"


def run_temporal_holdout(llm_df, tier1_df, tier2_df):
    """1a: Temporal holdout analysis."""
    print("\n=== 1a: Temporal Holdout Analysis ===")

    # Extract PMIDs from both tiers
    t1_pmids = extract_pmids_from_tier1(tier1_df)
    t2_pmids = extract_pmids_from_tier2(tier2_df)

    print(f"  Tier 1 PMIDs extracted: {len(t1_pmids)}")
    print(f"  Tier 2 PMIDs extracted: {len(t2_pmids)}")

    # Merge (Tier 1 takes precedence for overlaps)
    all_pmids = {}
    all_pmids.update(t2_pmids)
    all_pmids.update(t1_pmids)
    print(f"  Total unique pair-PMID mappings: {len(all_pmids)}")

    # Fetch publication years
    pmid_years = fetch_pubmed_years(all_pmids)

    # Build pair_key → year lookup
    pair_year = {}
    for pair_key, pmid in all_pmids.items():
        if pmid in pmid_years:
            pair_year[pair_key] = pmid_years[pmid]

    print(f"  Pairs with publication years: {len(pair_year)}")

    # Merge with LLM estimates
    results_by_model = {}
    overall_pre = []
    overall_post = []

    for model_name in FULL_COVERAGE_MODELS:
        model_df = llm_df[llm_df["model"] == model_name].copy()
        pre_diffs = []
        post_diffs = []
        borderline_diffs = []

        for _, row in model_df.iterrows():
            pair_key = (str(row["intervention"]).strip(), str(row["condition"]).strip())
            if pair_key not in pair_year:
                continue

            pub_year = pair_year[pair_key]
            temporal_class = classify_temporal(pub_year, model_name)

            # Compute log-ARR difference (same as Bland-Altman)
            nnt_est = row.get("nnt_estimate")
            tier = row.get("tier_of_reference")

            # We need the reference NNT — join via pair_id from the DB
            # For now, compute direction agreement + absolute log-NNT error
            # We'll use the merged data approach

            entry = {
                "pub_year": pub_year,
                "temporal_class": temporal_class,
                "pair_key": pair_key,
            }

            if temporal_class == "pre_cutoff":
                pre_diffs.append(entry)
            elif temporal_class == "post_cutoff":
                post_diffs.append(entry)
            else:
                borderline_diffs.append(entry)

        results_by_model[model_name] = {
            "n_pre": len(pre_diffs),
            "n_post": len(post_diffs),
            "n_borderline": len(borderline_diffs),
            "cutoff": MODEL_CUTOFFS[model_name],
        }

    # Get the merged estimate + reference data
    merged_df = load_merged_estimates()
    merged_df = merged_df[merged_df["model"].isin(FULL_COVERAGE_MODELS)].copy()

    # Build pair_key → year lookup
    pair_year_rows = []
    for (intervention, condition), year in pair_year.items():
        pair_year_rows.append({"intervention": intervention, "condition": condition, "pub_year": year})

    if pair_year_rows:
        pair_year_df = pd.DataFrame(pair_year_rows)
    else:
        pair_year_df = pd.DataFrame(columns=["intervention", "condition", "pub_year"])

    # Attach publication years
    merged_df["pair_key"] = list(zip(
        merged_df["intervention"].str.strip(),
        merged_df["condition"].str.strip()
    ))
    year_lookup = {(r["intervention"], r["condition"]): r["pub_year"]
                   for _, r in pair_year_df.iterrows()} if len(pair_year_df) > 0 else {}
    merged_df["pub_year"] = merged_df["pair_key"].map(year_lookup)
    merged_df = merged_df.dropna(subset=["pub_year"])
    merged_df["pub_year"] = merged_df["pub_year"].astype(int)

    # Compute metrics per model × temporal stratum
    temporal_results = {}
    for model_name in FULL_COVERAGE_MODELS:
        mdf = merged_df[merged_df["model"] == model_name].copy()
        cutoff_str = MODEL_CUTOFFS[model_name]
        cutoff_year = int(cutoff_str.split("-")[0])

        mdf["temporal"] = mdf["pub_year"].apply(
            lambda y: "pre_cutoff" if y < cutoff_year
            else ("borderline" if y == cutoff_year else "post_cutoff")
        )

        model_results = {}
        for stratum in ["pre_cutoff", "borderline", "post_cutoff"]:
            sdf = mdf[mdf["temporal"] == stratum]
            if len(sdf) < 3:
                model_results[stratum] = {"n": len(sdf), "insufficient_data": True}
                continue

            # Log-NNT error
            log_ref = np.log(sdf["ref_nnt"].values.astype(float))
            log_est = np.log(sdf["nnt_estimate"].values.astype(float))
            valid = np.isfinite(log_ref) & np.isfinite(log_est)
            log_ref = log_ref[valid]
            log_est = log_est[valid]

            if len(log_ref) < 3:
                model_results[stratum] = {"n": int(valid.sum()), "insufficient_data": True}
                continue

            diffs = log_est - log_ref
            mean_diff = float(np.mean(diffs))
            sd_diff = float(np.std(diffs, ddof=1))
            mult_bias = float(np.exp(mean_diff))
            loa_lower = mean_diff - 1.96 * sd_diff
            loa_upper = mean_diff + 1.96 * sd_diff

            # Direction agreement
            dir_agree = float(np.mean(
                sdf["est_direction"].values[valid] == sdf["ref_direction"].values[valid]
            ))

            # Spearman correlation
            if len(log_ref) >= 5:
                rho, rho_p = sp_stats.spearmanr(log_ref, log_est)
            else:
                rho, rho_p = float("nan"), float("nan")

            model_results[stratum] = {
                "n": int(valid.sum()),
                "mean_log_diff": mean_diff,
                "sd_log_diff": sd_diff,
                "mult_bias": mult_bias,
                "mult_loa_lower": float(np.exp(loa_lower)),
                "mult_loa_upper": float(np.exp(loa_upper)),
                "direction_agreement": dir_agree,
                "spearman_rho": float(rho) if np.isfinite(rho) else None,
                "spearman_p": float(rho_p) if np.isfinite(rho_p) else None,
            }

        temporal_results[model_name] = {
            "cutoff": cutoff_str,
            "strata": model_results,
        }

    # Year distribution
    year_counts = merged_df["pub_year"].value_counts().sort_index().to_dict()

    output = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_pairs_with_years": len(pair_year),
        "n_matched_estimates": len(merged_df),
        "pmid_coverage": {
            "tier1_extracted": len(t1_pmids),
            "tier2_extracted": len(t2_pmids),
            "total_unique": len(all_pmids),
            "years_retrieved": len(pmid_years),
        },
        "year_distribution": {str(k): int(v) for k, v in year_counts.items()},
        "per_model": temporal_results,
    }

    out_path = CONTAM_DIR / "temporal_holdout.json"
    out_path.write_text(json.dumps(output, indent=2, default=str))
    print(f"  Saved: {out_path}")
    return output


def load_merged_estimates():
    """Load LLM estimates merged with reference NNTs using same logic as 07_analysis.py.

    Returns DataFrame with columns: pair_id, intervention, condition, model, nnt_estimate,
    est_direction, confidence, tier, ref_nnt, ref_direction
    """
    con = duckdb.connect(str(DB_PATH), read_only=True)

    # Load from DuckDB
    llm_df = con.execute("SELECT * FROM llm_estimates").fetchdf()
    ref_df = con.execute("SELECT * FROM unified_flat").fetchdf()
    canonical_df = con.execute("SELECT * FROM canonical_pairs").fetchdf()
    con.close()

    # Build ref_best: one row per (intervention_normalized, condition_normalized)
    # with median NNT from the lowest tier
    tier_num_map = {"1": 1, "2": 2, "3a": 3, "3b": 4}
    ref_df["tier_num"] = ref_df["tier"].map(tier_num_map)
    ref_df = ref_df.dropna(subset=["nnt"])
    ref_df = ref_df[ref_df["nnt"] > 0].copy()

    tier_medians = (
        ref_df.groupby(
            ["intervention_normalized", "condition_normalized", "tier_num"],
            as_index=False,
        )
        .agg(ref_nnt=("nnt", "median"), ref_direction=("direction", "first"))
    )
    tier_medians = tier_medians.sort_values("tier_num")
    ref_best = tier_medians.drop_duplicates(
        subset=["intervention_normalized", "condition_normalized"],
        keep="first",
    ).copy()
    ref_best = ref_best.rename(columns={"tier_num": "best_tier"})

    # Join LLM estimates with reference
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

    print(f"  Merged: {len(merged)} estimate-reference pairs "
          f"({merged['pair_id'].nunique()} unique pairs)")
    return merged


# ---------------------------------------------------------------------------
# 1b. Citation Frequency Stratification
# ---------------------------------------------------------------------------
def fetch_pubmed_hit_counts(pairs_df, max_pairs=576):
    """Query PubMed for hit counts of (intervention AND condition) for each pair.

    Returns dict of {pair_id: hit_count}
    """
    import requests

    hit_counts = {}
    unique_pairs = pairs_df[["pair_id", "intervention", "condition"]].drop_duplicates("pair_id")

    if len(unique_pairs) > max_pairs:
        unique_pairs = unique_pairs.head(max_pairs)

    print(f"  Querying PubMed for {len(unique_pairs)} pairs...")

    for idx, (_, row) in enumerate(unique_pairs.iterrows()):
        intervention = str(row["intervention"]).strip()
        condition = str(row["condition"]).strip()
        pair_id = int(row["pair_id"])

        # Clean up terms for PubMed search
        intervention_clean = re.sub(r'["\(\)]', '', intervention)[:100]
        condition_clean = re.sub(r'["\(\)]', '', condition)[:100]

        # Skip "See title" conditions
        if condition_clean.lower() in ("see title", "see title."):
            # Use intervention as sole search term
            query = f'"{intervention_clean}"'
        else:
            query = f'("{intervention_clean}") AND ("{condition_clean}")'

        url = f"{EUTILS_BASE}/esearch.fcgi"
        params = {
            "db": "pubmed",
            "term": query,
            "rettype": "count",
            "retmode": "json",
        }

        try:
            resp = requests.get(url, params=params, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            count = int(data.get("esearchresult", {}).get("count", 0))
            hit_counts[pair_id] = count
        except Exception as e:
            if idx < 5:
                print(f"    WARNING: PubMed search failed for pair {pair_id}: {e}")
            hit_counts[pair_id] = -1  # Mark as failed

        if (idx + 1) % 50 == 0:
            print(f"    ... {idx + 1}/{len(unique_pairs)} pairs queried")

        time.sleep(EUTILS_DELAY)

    valid = sum(1 for v in hit_counts.values() if v >= 0)
    print(f"  Successfully queried {valid}/{len(unique_pairs)} pairs")
    return hit_counts


def run_rarity_stratification():
    """1b: Citation frequency stratification into tertiles."""
    print("\n=== 1b: Citation Frequency Stratification ===")

    # Load merged data
    merged_all = load_merged_estimates()

    # Get unique pairs
    pairs = merged_all[["pair_id", "intervention", "condition"]].drop_duplicates("pair_id")
    hit_counts = fetch_pubmed_hit_counts(pairs)

    # Filter out failures
    valid_counts = {k: v for k, v in hit_counts.items() if v >= 0}
    counts_series = pd.Series(valid_counts)

    # Tertile boundaries
    t1 = counts_series.quantile(1/3)
    t2 = counts_series.quantile(2/3)

    def assign_tertile(count):
        if count <= t1:
            return "rare"
        elif count <= t2:
            return "medium"
        else:
            return "common"

    pair_tertiles = {pid: assign_tertile(c) for pid, c in valid_counts.items()}

    print(f"  Tertile boundaries: rare <= {t1:.0f}, medium <= {t2:.0f}, common > {t2:.0f}")
    tertile_counts = pd.Series(pair_tertiles).value_counts()
    for t, n in tertile_counts.items():
        print(f"    {t}: {n} pairs")

    # Use full-coverage models only
    merged_df = merged_all[merged_all["model"].isin(FULL_COVERAGE_MODELS)].copy()

    merged_df["tertile"] = merged_df["pair_id"].map(pair_tertiles)
    merged_df = merged_df.dropna(subset=["tertile"])

    tertile_results = {}
    for model_name in FULL_COVERAGE_MODELS:
        mdf = merged_df[merged_df["model"] == model_name]
        model_results = {}

        for tertile in ["rare", "medium", "common"]:
            tdf = mdf[mdf["tertile"] == tertile]
            if len(tdf) < 5:
                model_results[tertile] = {"n": len(tdf), "insufficient_data": True}
                continue

            log_ref = np.log(tdf["ref_nnt"].values.astype(float))
            log_est = np.log(tdf["nnt_estimate"].values.astype(float))
            valid = np.isfinite(log_ref) & np.isfinite(log_est)
            log_ref = log_ref[valid]
            log_est = log_est[valid]

            diffs = log_est - log_ref
            mean_diff = float(np.mean(diffs))
            sd_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0
            mult_bias = float(np.exp(mean_diff))

            dir_agree = float(np.mean(
                tdf["est_direction"].values[valid] == tdf["ref_direction"].values[valid]
            ))

            if len(log_ref) >= 5:
                rho, rho_p = sp_stats.spearmanr(log_ref, log_est)
            else:
                rho, rho_p = float("nan"), float("nan")

            model_results[tertile] = {
                "n": int(valid.sum()),
                "mean_log_diff": mean_diff,
                "sd_log_diff": sd_diff,
                "mult_bias": mult_bias,
                "direction_agreement": dir_agree,
                "spearman_rho": float(rho) if np.isfinite(rho) else None,
                "spearman_p": float(rho_p) if np.isfinite(rho_p) else None,
            }

        tertile_results[model_name] = model_results

    # Pooled across models
    pooled = {}
    for tertile in ["rare", "medium", "common"]:
        tdf = merged_df[merged_df["tertile"] == tertile]
        if len(tdf) < 5:
            pooled[tertile] = {"n": len(tdf), "insufficient_data": True}
            continue

        log_ref = np.log(tdf["ref_nnt"].values.astype(float))
        log_est = np.log(tdf["nnt_estimate"].values.astype(float))
        valid = np.isfinite(log_ref) & np.isfinite(log_est)

        diffs = (log_est - log_ref)[valid]
        pooled[tertile] = {
            "n": int(valid.sum()),
            "mean_log_diff": float(np.mean(diffs)),
            "sd_log_diff": float(np.std(diffs, ddof=1)),
            "mult_bias": float(np.exp(np.mean(diffs))),
            "direction_agreement": float(np.mean(
                tdf["est_direction"].values[valid] == tdf["ref_direction"].values[valid]
            )),
        }

    output = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_pairs_queried": len(hit_counts),
        "n_valid": len(valid_counts),
        "tertile_boundaries": {"rare_max": float(t1), "medium_max": float(t2)},
        "tertile_pair_counts": {t: int(n) for t, n in tertile_counts.items()},
        "hit_counts": {str(k): v for k, v in valid_counts.items()},
        "per_model": tertile_results,
        "pooled": pooled,
    }

    out_path = CONTAM_DIR / "rarity_stratification.json"
    out_path.write_text(json.dumps(output, indent=2, default=str))
    print(f"  Saved: {out_path}")
    return output


# ---------------------------------------------------------------------------
# 1c. Verbatim Recall Probe
# ---------------------------------------------------------------------------
def select_recall_candidates(tier1_df, n=30):
    """Select ~30 Tier 1 pairs with clear, specific NNTs for verbatim recall probe."""
    # Pick pairs with well-known interventions and specific NNTs
    candidates = tier1_df[
        (tier1_df["direction"] == "benefit") &
        (tier1_df["nnt"].notna()) &
        (tier1_df["nnt"] > 0) &
        (tier1_df["nnt"] < 1000) &
        (tier1_df["source_url"].str.contains("pubmed", case=False, na=False))
    ].copy()

    # Prefer diverse conditions and clear page titles
    candidates = candidates.drop_duplicates(subset=["page_url"]).reset_index(drop=True)

    if len(candidates) > n:
        # Sample stratified by NNT range
        candidates["nnt_bin"] = pd.cut(candidates["nnt"], bins=[0, 5, 15, 50, 1000])
        sampled_idx = []
        per_bin = max(1, n // 4)
        for _, group in candidates.groupby("nnt_bin", observed=True):
            sampled_idx.extend(group.sample(min(len(group), per_bin), random_state=42).index.tolist())
        candidates = candidates.loc[sampled_idx]
        if len(candidates) > n:
            candidates = candidates.sample(n, random_state=42)

    return candidates.head(n)


def run_recall_probe(tier1_df):
    """1c: Verbatim recall probe — ask models to recall TheNNT.com NNTs directly."""
    print("\n=== 1c: Verbatim Recall Probe ===")

    load_api_keys()
    candidates = select_recall_candidates(tier1_df, n=30)
    print(f"  Selected {len(candidates)} Tier 1 pairs for recall probe")

    recall_prompt_template = (
        "According to TheNNT.com (The NNT Group), what is the Number Needed to Treat (NNT) "
        "for {intervention} for {condition}? "
        "If you know this specific value from TheNNT.com, respond with just the number. "
        "If you're not sure of the exact TheNNT.com value, respond with 'UNKNOWN'. "
        "Do not estimate — only report if you can recall the specific published value."
    )

    results = []

    for _, row in candidates.iterrows():
        intervention = row["intervention"]
        condition = row["condition"]
        if str(condition).lower() in ("see title", "see title."):
            condition = row.get("page_title", intervention)

        ref_nnt = float(row["nnt"])
        prompt = recall_prompt_template.format(
            intervention=intervention,
            condition=condition
        )

        pair_results = {
            "intervention": intervention,
            "condition": condition,
            "ref_nnt": ref_nnt,
            "page_url": row.get("page_url", ""),
            "model_responses": {},
        }

        for model_name in FULL_COVERAGE_MODELS:
            response_text = query_model_recall(model_name, prompt)
            recalled_nnt = parse_recall_response(response_text)

            pair_results["model_responses"][model_name] = {
                "raw_response": response_text,
                "recalled_nnt": recalled_nnt,
                "exact_match": recalled_nnt is not None and abs(recalled_nnt - ref_nnt) < 0.5,
                "close_match": recalled_nnt is not None and abs(recalled_nnt - ref_nnt) / max(ref_nnt, 1) < 0.2,
                "recalled_unknown": recalled_nnt is None,
            }

            time.sleep(0.3)

        results.append(pair_results)

    # Aggregate
    model_stats = {}
    for model_name in FULL_COVERAGE_MODELS:
        exact = sum(1 for r in results if r["model_responses"][model_name]["exact_match"])
        close = sum(1 for r in results if r["model_responses"][model_name]["close_match"])
        unknown = sum(1 for r in results if r["model_responses"][model_name]["recalled_unknown"])
        total = len(results)

        model_stats[model_name] = {
            "n": total,
            "exact_match": exact,
            "close_match": close,
            "unknown": unknown,
            "exact_rate": exact / total if total > 0 else 0,
            "close_rate": close / total if total > 0 else 0,
            "unknown_rate": unknown / total if total > 0 else 0,
        }

    output = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_probed": len(results),
        "model_stats": model_stats,
        "detailed_results": results,
    }

    out_path = CONTAM_DIR / "verbatim_recall.json"
    out_path.write_text(json.dumps(output, indent=2, default=str))
    print(f"  Saved: {out_path}")

    # Print summary
    print("\n  Recall Probe Summary:")
    for model, stats in model_stats.items():
        print(f"    {model}: exact={stats['exact_match']}/{stats['n']}"
              f" ({stats['exact_rate']:.0%}), "
              f"close={stats['close_match']}/{stats['n']}"
              f" ({stats['close_rate']:.0%}), "
              f"unknown={stats['unknown']}/{stats['n']}"
              f" ({stats['unknown_rate']:.0%})")

    return output


def query_model_recall(model_name, prompt):
    """Query a single model with the recall prompt."""
    try:
        if model_name.startswith("claude"):
            return _query_anthropic(model_name, prompt)
        elif model_name in ("gpt-4o", "o3-mini"):
            return _query_openai(model_name, prompt)
        elif model_name.startswith("gemini"):
            return _query_google(model_name, prompt)
    except Exception as e:
        return f"ERROR: {e}"
    return "ERROR: Unknown model"


def _query_anthropic(model_name, prompt):
    import anthropic
    client = anthropic.Anthropic()
    resp = client.messages.create(
        model=model_name,
        max_tokens=200,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text


def _query_openai(model_name, prompt):
    import openai
    client = openai.OpenAI()
    resp = client.chat.completions.create(
        model=model_name,
        max_tokens=200,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content


def _query_google(model_name, prompt):
    import google.generativeai as genai
    genai.configure(api_key=os.environ.get("GOOGLE_AI_API_KEY"))
    model = genai.GenerativeModel(model_name)
    resp = model.generate_content(
        prompt,
        generation_config={"temperature": 0, "max_output_tokens": 200},
    )
    return resp.text


def parse_recall_response(text):
    """Parse a recall response to extract a number, or None if unknown."""
    if not text or "ERROR" in text:
        return None
    text = text.strip().upper()
    if "UNKNOWN" in text or "NOT SURE" in text or "DON'T KNOW" in text or "CANNOT" in text:
        return None
    # Try to extract a number
    match = re.search(r'(\d+(?:\.\d+)?)', text)
    if match:
        return float(match.group(1))
    return None


# ---------------------------------------------------------------------------
# 1d. Differential Contamination by Model
# ---------------------------------------------------------------------------
def run_differential_contamination():
    """1d: Cross-reference accuracy with tier (web-accessible vs computed)."""
    print("\n=== 1d: Differential Contamination by Model x Tier ===")

    merged_df = load_merged_estimates()

    # Contamination hypothesis: accuracy should degrade as:
    # Tier 1 (TheNNT.com, web-accessible) > Tier 2 (Cochrane abstracts) > Tier 3a (computed from ClinicalTrials.gov)
    tier_labels = {1: "Tier 1 (TheNNT)", 2: "Tier 2 (Cochrane)", 3: "Tier 3a (ClinicalTrials.gov)"}

    results = {}
    for model_name in FULL_COVERAGE_MODELS + ["pooled"]:
        if model_name == "pooled":
            mdf = merged_df[merged_df["model"].isin(FULL_COVERAGE_MODELS)]
        else:
            mdf = merged_df[merged_df["model"] == model_name]

        tier_metrics = {}
        for tier_num in [1, 2, 3]:
            tdf = mdf[mdf["tier"] == tier_num]
            if len(tdf) < 5:
                tier_metrics[tier_num] = {"n": len(tdf), "insufficient_data": True}
                continue

            log_ref = np.log(tdf["ref_nnt"].values.astype(float))
            log_est = np.log(tdf["nnt_estimate"].values.astype(float))
            valid = np.isfinite(log_ref) & np.isfinite(log_est)

            if valid.sum() < 5:
                tier_metrics[tier_num] = {"n": int(valid.sum()), "insufficient_data": True}
                continue

            diffs = (log_est - log_ref)[valid]
            abs_diffs = np.abs(diffs)

            dir_agree = float(np.mean(
                tdf["est_direction"].values[valid] == tdf["ref_direction"].values[valid]
            ))

            if len(diffs) >= 5:
                rho, rho_p = sp_stats.spearmanr(log_ref[valid], log_est[valid])
            else:
                rho, rho_p = float("nan"), float("nan")

            tier_metrics[tier_num] = {
                "n": int(valid.sum()),
                "mean_abs_log_error": float(np.mean(abs_diffs)),
                "median_abs_log_error": float(np.median(abs_diffs)),
                "mean_log_diff": float(np.mean(diffs)),
                "sd_log_diff": float(np.std(diffs, ddof=1)),
                "mult_bias": float(np.exp(np.mean(diffs))),
                "direction_agreement": dir_agree,
                "spearman_rho": float(rho) if np.isfinite(rho) else None,
                "within_2x": float(np.mean(abs_diffs <= np.log(2))),
                "within_5x": float(np.mean(abs_diffs <= np.log(5))),
            }

        results[model_name] = tier_metrics

    # Contamination gradient test: is there a monotonic increase in error from Tier 1 → 3a?
    gradient_tests = {}
    for model_name in FULL_COVERAGE_MODELS + ["pooled"]:
        metrics = results[model_name]
        errors = []
        for tier_num in [1, 2, 3]:
            if tier_num in metrics and not metrics[tier_num].get("insufficient_data"):
                errors.append(metrics[tier_num]["mean_abs_log_error"])
            else:
                errors.append(None)

        if all(e is not None for e in errors):
            monotonic_increase = errors[0] < errors[1] < errors[2]
            gradient_tests[model_name] = {
                "tier_errors": errors,
                "monotonic_increase": monotonic_increase,
                "tier1_to_tier3a_ratio": errors[2] / errors[0] if errors[0] > 0 else None,
            }

    output = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "tier_labels": tier_labels,
        "contamination_hypothesis": "Accuracy degrades from web-accessible (Tier 1) to computed (Tier 3a)",
        "per_model_per_tier": results,
        "gradient_tests": gradient_tests,
    }

    out_path = CONTAM_DIR / "differential_contamination.json"
    out_path.write_text(json.dumps(output, indent=2, default=str))
    print(f"  Saved: {out_path}")

    # Print summary
    print("\n  Differential Contamination Summary (mean |log error|):")
    print(f"  {'Model':<25} {'Tier1':>8} {'Tier2':>8} {'Tier3a':>8} {'Gradient':>10}")
    for model_name in FULL_COVERAGE_MODELS + ["pooled"]:
        m = results[model_name]
        t1 = m.get(1, {}).get("mean_abs_log_error", "-")
        t2 = m.get(2, {}).get("mean_abs_log_error", "-")
        t3 = m.get(3, {}).get("mean_abs_log_error", "-")
        grad = gradient_tests.get(model_name, {}).get("monotonic_increase", "-")
        t1s = f"{t1:.3f}" if isinstance(t1, float) else t1
        t2s = f"{t2:.3f}" if isinstance(t2, float) else t2
        t3s = f"{t3:.3f}" if isinstance(t3, float) else t3
        print(f"  {model_name:<25} {t1s:>8} {t2s:>8} {t3s:>8} {'YES' if grad is True else 'NO' if grad is False else '-':>10}")

    return output


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def make_figures(temporal_data, rarity_data):
    """Generate supplementary figures for contamination analysis."""
    print("\n=== Generating Contamination Figures ===")

    # Figure 7: Temporal holdout
    if temporal_data and "per_model" in temporal_data:
        fig, axes = plt.subplots(1, len(FULL_COVERAGE_MODELS), figsize=(16, 5), sharey=True)
        if len(FULL_COVERAGE_MODELS) == 1:
            axes = [axes]

        for ax, model_name in zip(axes, FULL_COVERAGE_MODELS):
            mdata = temporal_data["per_model"].get(model_name, {})
            strata = mdata.get("strata", {})

            labels = []
            biases = []
            ns = []
            for stratum in ["pre_cutoff", "borderline", "post_cutoff"]:
                sdata = strata.get(stratum, {})
                if sdata.get("insufficient_data"):
                    continue
                labels.append(stratum.replace("_", "\n"))
                biases.append(sdata.get("mult_bias", 1))
                ns.append(sdata.get("n", 0))

            if labels:
                colors = ["#4CAF50", "#FFC107", "#F44336"][:len(labels)]
                bars = ax.bar(range(len(labels)), biases, color=colors, alpha=0.8)
                ax.set_xticks(range(len(labels)))
                ax.set_xticklabels(labels, fontsize=8)
                for bar, n in zip(bars, ns):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                            f"n={n}", ha="center", va="bottom", fontsize=7)

            ax.axhline(y=1.0, color="red", linestyle="--", alpha=0.5)
            ax.set_title(model_name.replace("-", "\n"), fontsize=9)
            ax.set_ylabel("Multiplicative Bias" if ax == axes[0] else "")

        plt.suptitle("Agreement by Publication Year Relative to Training Cutoff",
                     fontsize=12, fontweight="bold")
        plt.tight_layout()
        fig_path = FIGURES_DIR / "supp_fig7_contamination_temporal.png"
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {fig_path}")

    # Figure 8: Rarity stratification
    if rarity_data and "per_model" in rarity_data:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # Panel A: Direction agreement by tertile
        ax = axes[0]
        tertiles = ["rare", "medium", "common"]
        x = np.arange(len(tertiles))
        width = 0.2
        offsets = np.linspace(-width * 1.5, width * 1.5, len(FULL_COVERAGE_MODELS))

        for i, model_name in enumerate(FULL_COVERAGE_MODELS):
            mdata = rarity_data["per_model"].get(model_name, {})
            dir_agrees = []
            for t in tertiles:
                td = mdata.get(t, {})
                dir_agrees.append(td.get("direction_agreement", 0))
            ax.bar(x + offsets[i], dir_agrees, width, label=model_name, alpha=0.8)

        ax.set_xlabel("Citation Frequency Tertile")
        ax.set_ylabel("Direction Agreement")
        ax.set_xticks(x)
        ax.set_xticklabels([t.capitalize() for t in tertiles])
        ax.legend(fontsize=7, ncol=2)
        ax.set_title("A. Direction Agreement")
        ax.set_ylim(0, 1.05)

        # Panel B: Multiplicative bias by tertile
        ax = axes[1]
        for i, model_name in enumerate(FULL_COVERAGE_MODELS):
            mdata = rarity_data["per_model"].get(model_name, {})
            biases = []
            for t in tertiles:
                td = mdata.get(t, {})
                biases.append(td.get("mult_bias", 1))
            ax.bar(x + offsets[i], biases, width, label=model_name, alpha=0.8)

        ax.axhline(y=1.0, color="red", linestyle="--", alpha=0.5)
        ax.set_xlabel("Citation Frequency Tertile")
        ax.set_ylabel("Multiplicative Bias")
        ax.set_xticks(x)
        ax.set_xticklabels([t.capitalize() for t in tertiles])
        ax.legend(fontsize=7, ncol=2)
        ax.set_title("B. Multiplicative Bias")

        plt.suptitle("Agreement by PubMed Citation Frequency",
                     fontsize=12, fontweight="bold")
        plt.tight_layout()
        fig_path = FIGURES_DIR / "supp_fig8_contamination_rarity.png"
        plt.savefig(fig_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {fig_path}")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def build_contamination_summary(temporal, rarity, recall, differential):
    """Build overall contamination assessment summary."""
    print("\n=== Building Contamination Summary ===")

    # Determine contamination severity
    evidence_points = []

    # From temporal holdout
    if temporal:
        for model, mdata in temporal.get("per_model", {}).items():
            strata = mdata.get("strata", {})
            pre = strata.get("pre_cutoff", {})
            post = strata.get("post_cutoff", {})
            if pre.get("direction_agreement") and post.get("direction_agreement"):
                if pre["direction_agreement"] > post["direction_agreement"] + 0.1:
                    evidence_points.append(f"{model}: pre-cutoff dir agreement "
                                           f"({pre['direction_agreement']:.2f}) > "
                                           f"post-cutoff ({post['direction_agreement']:.2f})")

    # From rarity
    if rarity:
        pooled = rarity.get("pooled", {})
        rare = pooled.get("rare", {})
        common = pooled.get("common", {})
        if rare.get("direction_agreement") and common.get("direction_agreement"):
            if common["direction_agreement"] > rare["direction_agreement"] + 0.05:
                evidence_points.append(
                    f"Common pairs dir agreement ({common['direction_agreement']:.2f}) > "
                    f"rare ({rare['direction_agreement']:.2f})")

    # From recall probe
    if recall:
        for model, stats in recall.get("model_stats", {}).items():
            if stats.get("exact_rate", 0) > 0.3:
                evidence_points.append(
                    f"{model}: {stats['exact_rate']:.0%} exact recall from TheNNT.com")

    # From differential
    if differential:
        for model, test in differential.get("gradient_tests", {}).items():
            if test.get("monotonic_increase"):
                evidence_points.append(
                    f"{model}: monotonic error increase T1→T2→T3a "
                    f"(ratio: {test.get('tier1_to_tier3a_ratio', '?'):.2f}x)")

    # Classify severity
    n_strong = len(evidence_points)
    if n_strong >= 4:
        severity = "strong"
        narrative = ("Strong evidence of training data contamination. LLMs appear to retrieve "
                     "rather than estimate NNTs. Reframe paper as validation of retrieval accuracy "
                     "rather than reasoning ability.")
    elif n_strong >= 2:
        severity = "mixed"
        narrative = ("Mixed evidence of contamination. Acknowledge as major limitation. "
                     "Weaken hypothesis-generation claims. Emphasize that results may reflect "
                     "memorization of published evidence rather than clinical reasoning.")
    else:
        severity = "weak"
        narrative = ("Limited evidence of contamination. Current framing largely holds. "
                     "Include contamination analysis as robustness check in supplement.")

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "severity": severity,
        "narrative_recommendation": narrative,
        "evidence_points": evidence_points,
        "n_evidence_points": n_strong,
        "decision_gate": {
            "scenario": severity,
            "action": {
                "strong": "Pivot to 'LLMs retrieve NNTs, not estimate them'",
                "mixed": "Acknowledge contamination as major limitation, weaken hypothesis claims",
                "weak": "Current framing holds, contamination becomes robustness check",
            }[severity],
        },
        "sub_analysis_paths": {
            "temporal_holdout": str(CONTAM_DIR / "temporal_holdout.json"),
            "rarity_stratification": str(CONTAM_DIR / "rarity_stratification.json"),
            "verbatim_recall": str(CONTAM_DIR / "verbatim_recall.json"),
            "differential_contamination": str(CONTAM_DIR / "differential_contamination.json"),
        },
    }

    out_path = CONTAM_DIR / "contamination_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"  Saved: {out_path}")
    print(f"\n  CONTAMINATION SEVERITY: {severity.upper()}")
    print(f"  Evidence points: {n_strong}")
    for ep in evidence_points:
        print(f"    - {ep}")
    print(f"\n  Recommendation: {narrative}")

    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Phase R1: Contamination Analysis")
    parser.add_argument("--step", type=str, default="all",
                        help="Which step to run: 1a, 1b, 1c, 1d, figures, summary, all")
    args = parser.parse_args()

    ensure_dirs()

    # Load data
    print("Loading data...")
    tier1_df = pd.read_csv(TIER1_CSV)
    tier2_df = pd.read_csv(TIER2_CSV)
    llm_df = pd.read_csv(LLM_CSV)
    print(f"  Tier 1: {len(tier1_df)} rows, Tier 2: {len(tier2_df)} rows, "
          f"LLM estimates: {len(llm_df)} rows")

    step = args.step.lower()
    temporal = None
    rarity = None
    recall = None
    differential = None

    # Load previously saved results for steps that need them
    def load_json(path):
        if path.exists():
            return json.loads(path.read_text())
        return None

    if step in ("all", "1a"):
        temporal = run_temporal_holdout(llm_df, tier1_df, tier2_df)

    if step in ("all", "1b"):
        rarity = run_rarity_stratification()

    if step in ("all", "1c"):
        recall = run_recall_probe(tier1_df)

    if step in ("all", "1d"):
        differential = run_differential_contamination()

    if step in ("all", "figures"):
        temporal = temporal or load_json(CONTAM_DIR / "temporal_holdout.json")
        rarity = rarity or load_json(CONTAM_DIR / "rarity_stratification.json")
        make_figures(temporal, rarity)

    if step in ("all", "summary"):
        temporal = temporal or load_json(CONTAM_DIR / "temporal_holdout.json")
        rarity = rarity or load_json(CONTAM_DIR / "rarity_stratification.json")
        recall = recall or load_json(CONTAM_DIR / "verbatim_recall.json")
        differential = differential or load_json(CONTAM_DIR / "differential_contamination.json")
        build_contamination_summary(temporal, rarity, recall, differential)

    print("\n=== Phase R1 complete ===")


if __name__ == "__main__":
    main()
