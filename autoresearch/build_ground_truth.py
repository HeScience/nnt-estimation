#!/usr/bin/env python3
"""Build ground truth dataset for NNT AutoResearch.

Extracts canonical pairs with reference NNTs, Cochrane CIs, and
component ground truth (baseline event rate, pooled RR) from raw
abstracts.

Outputs:
  ground_truth/train_pairs.json  (~403 pairs, 70%)
  ground_truth/validation_pairs.json  (~173 pairs, 30%)
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
GT_DIR = Path(__file__).resolve().parent / "ground_truth"
API_KEYS_PATH = Path("C:/Users/Shuha/.claude/api-keys.env")

SEED = 42


def load_api_keys():
    """Load API keys from shared env file."""
    if not API_KEYS_PATH.exists():
        print(f"ERROR: API keys not found at {API_KEYS_PATH}")
        sys.exit(1)
    with open(API_KEYS_PATH) as f:
        for line in f:
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                key, val = line.split("=", 1)
                os.environ[key.strip()] = val.strip()


def load_canonical_pairs() -> pd.DataFrame:
    """Load canonical pairs from llm_estimates.csv (metadata only).

    Reference NNTs come from tier CSVs, not from this file.
    """
    csv_path = DATA_DIR / "llm_estimates" / "llm_estimates.csv"
    df = pd.read_csv(csv_path, encoding="utf-8")
    # Get unique pairs
    pairs = (
        df.groupby("pair_id")
        .first()
        .reset_index()[["pair_id", "intervention", "condition", "comparator"]]
    )
    print(f"Loaded {len(pairs)} canonical pairs from llm_estimates.csv")
    return pairs


def build_reference_from_tier_csvs() -> pd.DataFrame:
    """Build reference NNTs from tier CSV files (same approach as 07_analysis.py)."""
    tier_files = [
        (DATA_DIR / "tier1_thennt" / "thennt_nnt.csv", 1),
        (DATA_DIR / "tier2_cochrane" / "cochrane_nnt.csv", 2),
        (DATA_DIR / "tier3a_ctgov" / "ctgov_computed_nnt.csv", 3),
        (DATA_DIR / "tier3b_mimic" / "mimic_nnt.csv", 4),
    ]

    frames = []
    for path, tier_num in tier_files:
        if not path.exists():
            print(f"  WARN: Tier file not found: {path}")
            continue
        df = pd.read_csv(path, encoding="utf-8")
        df["tier_num"] = tier_num
        if "nnt" not in df.columns and "nnt_point" in df.columns:
            df = df.rename(columns={"nnt_point": "nnt"})
        keep = ["intervention", "condition", "nnt", "direction", "tier_num"]
        for c in keep:
            if c not in df.columns:
                df[c] = None
        # For Cochrane: also keep pmid, ci_low, ci_high
        if tier_num == 2:
            for extra in ["pmid", "ci_low", "ci_high"]:
                if extra in df.columns:
                    keep.append(extra)
        frames.append(df[[c for c in keep if c in df.columns]].copy())

    all_ref = pd.concat(frames, ignore_index=True)
    all_ref["nnt"] = pd.to_numeric(all_ref["nnt"], errors="coerce")
    all_ref = all_ref[all_ref["nnt"] > 0].dropna(subset=["nnt"])
    all_ref["direction"] = (
        all_ref["direction"].fillna("benefit").str.lower().str.strip()
    )
    print(f"Loaded {len(all_ref)} reference rows from tier CSVs")
    return all_ref


def fuzzy_match_to_canonical(
    ref_all: pd.DataFrame, pairs: pd.DataFrame
) -> pd.DataFrame:
    """Match tier CSV rows to canonical pair_ids via fuzzy matching."""
    from difflib import SequenceMatcher

    # Build lookup from canonical pairs
    pair_lookup = {}
    for _, row in pairs.iterrows():
        key = (
            str(row["intervention"]).lower().strip(),
            str(row["condition"]).lower().strip(),
        )
        pair_lookup[key] = int(row["pair_id"])

    matched = []
    for _, row in ref_all.iterrows():
        raw_intv = str(row.get("intervention", "")).lower().strip()
        raw_cond = str(row.get("condition", "")).lower().strip()

        # Exact match first
        key = (raw_intv, raw_cond)
        if key in pair_lookup:
            entry = row.to_dict()
            entry["pair_id"] = pair_lookup[key]
            matched.append(entry)
            continue

        # Fuzzy match
        best_score = 0
        best_pid = None
        for (norm_intv, norm_cond), pid in pair_lookup.items():
            intv_score = SequenceMatcher(None, raw_intv, norm_intv).ratio()
            cond_score = SequenceMatcher(None, raw_cond, norm_cond).ratio()
            combined = intv_score * 0.6 + cond_score * 0.4
            if combined > best_score:
                best_score = combined
                best_pid = pid

        if best_score >= 0.65 and best_pid is not None:
            entry = row.to_dict()
            entry["pair_id"] = best_pid
            matched.append(entry)

    df = pd.DataFrame(matched)
    if df.empty:
        return df

    # Per pair: median NNT, best tier, keep CI info
    result_rows = []
    for pid, group in df.groupby("pair_id"):
        best_tier = int(group["tier_num"].min())
        nnt_ref = float(group["nnt"].median())
        direction = group["direction"].mode().iloc[0] if len(group) > 0 else "benefit"
        tiers = sorted(group["tier_num"].unique().tolist())

        # CI data from Cochrane rows
        ci_low_arr = None
        ci_high_arr = None
        cochrane_rows = group[group["tier_num"] == 2]
        if not cochrane_rows.empty and "ci_low" in cochrane_rows.columns:
            ci_vals = cochrane_rows[["ci_low", "ci_high"]].dropna()
            if not ci_vals.empty:
                ci_low_nnt = float(ci_vals["ci_low"].iloc[0])
                ci_high_nnt = float(ci_vals["ci_high"].iloc[0])
                if ci_low_nnt > 0:
                    ci_high_arr = 1.0 / ci_low_nnt  # inverted
                if ci_high_nnt > 0:
                    ci_low_arr = 1.0 / ci_high_nnt

        # Signed ARR
        arr_ref = 1.0 / nnt_ref
        if direction == "harm":
            arr_ref = -arr_ref

        result_rows.append(
            {
                "pair_id": int(pid),
                "nnt_reference": round(nnt_ref, 2),
                "arr_reference": round(arr_ref, 6),
                "direction": direction,
                "tiers": tiers,
                "best_tier": best_tier,
                "ci_low_arr": round(ci_low_arr, 6) if ci_low_arr is not None else None,
                "ci_high_arr": round(ci_high_arr, 6) if ci_high_arr is not None else None,
            }
        )

    return pd.DataFrame(result_rows)


def fuzzy_match_cochrane_to_pairs(
    cochrane_csv: pd.DataFrame, pairs: pd.DataFrame
) -> dict[str, int]:
    """Fuzzy match Cochrane PMIDs to canonical pair_ids."""
    from difflib import SequenceMatcher

    pair_lookup = {}
    for _, row in pairs.iterrows():
        key = (
            str(row["intervention"]).lower().strip(),
            str(row["condition"]).lower().strip(),
        )
        pair_lookup[key] = int(row["pair_id"])

    pmid_to_pair: dict[str, int] = {}
    for _, row in cochrane_csv.iterrows():
        pmid = str(row.get("pmid", "")).strip()
        if not pmid or pmid == "nan":
            continue
        raw_intv = str(row.get("intervention", "")).lower().strip()
        raw_cond = str(row.get("condition", "")).lower().strip()

        # Exact match first
        key = (raw_intv, raw_cond)
        if key in pair_lookup:
            pmid_to_pair[pmid] = pair_lookup[key]
            continue

        # Fuzzy match
        best_score = 0
        best_pid = None
        for (norm_intv, norm_cond), pid in pair_lookup.items():
            intv_score = SequenceMatcher(None, raw_intv, norm_intv).ratio()
            cond_score = SequenceMatcher(None, raw_cond, norm_cond).ratio()
            combined = intv_score * 0.6 + cond_score * 0.4
            if combined > best_score:
                best_score = combined
                best_pid = pid
        if best_score >= 0.65 and best_pid is not None:
            pmid_to_pair[pmid] = best_pid

    return pmid_to_pair


def extract_cochrane_components_v2(
    pairs_with_tier2: list[int], pmid_to_pair: dict[str, int]
) -> dict[int, dict]:
    """Extract baseline event rate and pooled RR from Cochrane abstracts using Haiku."""
    import anthropic

    abstracts_path = DATA_DIR / "tier2_cochrane" / "raw_abstracts.json"
    if not abstracts_path.exists():
        print("  WARN: raw_abstracts.json not found, skipping component extraction")
        return {}

    with open(abstracts_path, encoding="utf-8") as f:
        abstracts = json.load(f)

    # Build PMID -> abstract lookup
    pmid_to_abstract = {}
    for entry in abstracts:
        pmid = str(entry.get("pmid", "")).strip()
        if pmid:
            pmid_to_abstract[pmid] = entry.get("abstract", "")

    # Filter to PMIDs that map to our target tier-2 pairs
    target_pmids = {
        pmid: pid
        for pmid, pid in pmid_to_pair.items()
        if pid in pairs_with_tier2
    }
    print(f"  Found {len(target_pmids)} PMIDs mapping to {len(set(target_pmids.values()))} tier-2 pairs")

    client = anthropic.Anthropic()
    components: dict[int, dict] = {}
    extracted = 0

    for pmid, pair_id in target_pmids.items():
        if pair_id in components:
            continue
        abstract = pmid_to_abstract.get(pmid, "")
        if not abstract or len(abstract) < 50:
            continue

        try:
            response = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=256,
                temperature=0.0,
                system="Extract clinical trial statistics from this Cochrane systematic review abstract.",
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"Abstract:\n{abstract[:3000]}\n\n"
                            "Extract these values if explicitly stated:\n"
                            "1. Control/placebo group event rate (decimal 0-1)\n"
                            "2. Pooled relative risk, odds ratio, or hazard ratio\n"
                            "3. I-squared heterogeneity (percentage 0-100)\n\n"
                            'Return ONLY JSON: {"control_event_rate": <float|null>, '
                            '"effect_measure": "RR"|"OR"|"HR"|null, '
                            '"pooled_effect": <float|null>, '
                            '"i_squared": <float|null>}'
                        ),
                    }
                ],
            )

            text = response.content[0].text.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1] if "\n" in text else text[3:]
                if text.endswith("```"):
                    text = text[:-3]
                text = text.strip()

            data = json.loads(text)
            cer = data.get("control_event_rate")
            pe = data.get("pooled_effect")
            isq = data.get("i_squared")

            if cer is not None or pe is not None:
                components[pair_id] = {
                    "cochrane_control_event_rate": (
                        round(float(cer), 4) if cer is not None else None
                    ),
                    "cochrane_pooled_rr": (
                        round(float(pe), 4) if pe is not None else None
                    ),
                    "cochrane_effect_measure": data.get("effect_measure"),
                    "cochrane_i_squared": (
                        round(float(isq), 1) if isq is not None else None
                    ),
                }
                extracted += 1

        except Exception as e:
            print(f"  WARN: Failed to extract PMID {pmid}: {e}")

        time.sleep(0.1)

    print(f"  Extracted components for {extracted} pairs")
    return components


def split_train_validation(
    pairs_data: list[dict], seed: int = SEED
) -> tuple[list[dict], list[dict]]:
    """Stratified 70/30 split by tier and ARR magnitude."""
    import random

    rng = random.Random(seed)

    # Stratify by best_tier and ARR magnitude bucket
    buckets: dict[str, list[dict]] = {}
    for p in pairs_data:
        arr_abs = abs(p["arr_reference"])
        if arr_abs >= 0.1:
            mag = "large"
        elif arr_abs >= 0.02:
            mag = "medium"
        else:
            mag = "small"
        key = f"tier{p['best_tier']}_{mag}"
        buckets.setdefault(key, []).append(p)

    train = []
    val = []
    for key in sorted(buckets.keys()):
        items = buckets[key]
        rng.shuffle(items)
        split_idx = max(1, int(len(items) * 0.7))
        train.extend(items[:split_idx])
        val.extend(items[split_idx:])

    # Shuffle final lists
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def main():
    print("=== NNT AutoResearch: Building Ground Truth ===\n")

    # Load API keys for Haiku extraction
    load_api_keys()

    # Step 1: Load canonical pairs (metadata)
    pairs = load_canonical_pairs()

    # Step 2: Load reference NNTs from tier CSVs
    ref_all = build_reference_from_tier_csvs()

    # Step 3: Fuzzy match to canonical pairs
    print("\nMatching reference NNTs to canonical pairs...")
    ref_matched = fuzzy_match_to_canonical(ref_all, pairs)
    print(f"Matched {len(ref_matched)} pairs with reference NNTs")

    # Merge pair metadata with reference data
    merged = pairs.merge(ref_matched, on="pair_id", how="inner")
    print(f"Final merged pairs: {len(merged)}")

    # Step 4: Identify tier-2 pairs for component extraction
    tier2_pairs = [
        int(row["pair_id"])
        for _, row in merged.iterrows()
        if 2 in row.get("tiers", [])
    ]
    print(f"\nPairs with Tier 2 (Cochrane) data: {len(tier2_pairs)}")

    # Step 5: Extract Cochrane components
    # Build PMID -> pair_id map using fuzzy matching on the Cochrane tier CSV
    cochrane_csv = pd.read_csv(
        DATA_DIR / "tier2_cochrane" / "cochrane_nnt.csv", encoding="utf-8"
    )
    # Fuzzy match Cochrane rows to canonical pairs
    cochrane_matched = fuzzy_match_cochrane_to_pairs(cochrane_csv, pairs)
    # cochrane_matched is {pmid: pair_id}
    print(f"\nMatched {len(cochrane_matched)} Cochrane PMIDs to canonical pairs")

    print("Extracting Cochrane components via Haiku...")
    components = extract_cochrane_components_v2(
        tier2_pairs, cochrane_matched
    )

    # Step 6: Assemble final pairs
    pairs_data = []
    for _, row in merged.iterrows():
        pid = int(row["pair_id"])
        comp = components.get(pid, {})
        pairs_data.append(
            {
                "pair_id": pid,
                "intervention": row["intervention"],
                "condition": row["condition"],
                "comparator": row.get("comparator", "Standard care / Placebo"),
                "nnt_reference": row["nnt_reference"],
                "arr_reference": row["arr_reference"],
                "direction": row["direction"],
                "tiers": row["tiers"],
                "best_tier": row["best_tier"],
                "ci_low_arr": row.get("ci_low_arr"),
                "ci_high_arr": row.get("ci_high_arr"),
                "cochrane_control_event_rate": comp.get(
                    "cochrane_control_event_rate"
                ),
                "cochrane_pooled_rr": comp.get("cochrane_pooled_rr"),
                "cochrane_effect_measure": comp.get("cochrane_effect_measure"),
                "cochrane_i_squared": comp.get("cochrane_i_squared"),
            }
        )

    # Step 7: Split
    print(f"\nSplitting {len(pairs_data)} pairs (70/30, seed={SEED})...")
    train, val = split_train_validation(pairs_data)
    print(f"Train: {len(train)}, Validation: {len(val)}")

    # Stats
    train_with_components = sum(
        1 for p in train if p["cochrane_pooled_rr"] is not None
    )
    train_with_ci = sum(1 for p in train if p["ci_low_arr"] is not None)
    print(f"Train pairs with Cochrane components: {train_with_components}")
    print(f"Train pairs with CIs: {train_with_ci}")

    # Step 8: Write
    GT_DIR.mkdir(parents=True, exist_ok=True)
    with open(GT_DIR / "train_pairs.json", "w", encoding="utf-8") as f:
        json.dump(train, f, indent=2, ensure_ascii=False)
    with open(GT_DIR / "validation_pairs.json", "w", encoding="utf-8") as f:
        json.dump(val, f, indent=2, ensure_ascii=False)

    print(f"\nWrote: {GT_DIR / 'train_pairs.json'}")
    print(f"Wrote: {GT_DIR / 'validation_pairs.json'}")
    print("\n=== Ground Truth Build Complete ===")


if __name__ == "__main__":
    main()
