#!/usr/bin/env python3
"""
Phase 1C: Compute NNTs from ClinicalTrials.gov trial results.

Fetches Phase 3+ interventional trials with posted results from CT.gov API v2,
extracts two-arm binary outcome data, and computes ARR/NNT.

Strategy: Use S-Index metadata to identify qualifying NCT IDs, then fetch
results from CT.gov API for each, extracting binary outcomes.

Outputs:
  - data/tier3a_ctgov/qualifying_nctids.json (filtered trial list)
  - data/tier3a_ctgov/raw_results.json (fetched results)
  - data/tier3a_ctgov/ctgov_computed_nnt.csv (computed NNTs)
  - data/nnt-paper.duckdb (ct_computed_nnt table)
  - data/gates/gate_03.json (gate evidence)
"""

import json
import csv
import re
import time
import math
import os
from pathlib import Path

import requests
import duckdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
TIER3A_DIR = DATA_DIR / "tier3a_ctgov"
DB_PATH = DATA_DIR / "nnt-paper.duckdb"

CTGOV_API = "https://clinicaltrials.gov/api/v2/studies"
SINDEX_METADATA = Path("C:/Users/Shuha/projects/s-index/data/clinicaltrials_bulk/ct_metadata.ndjson")
REQUEST_DELAY = 0.5  # seconds between CT.gov API calls


def get_qualifying_nctids() -> list[dict]:
    """Get NCT IDs of Phase 3+ interventional trials with results and enrollment >= 100."""
    qualifying = []
    with open(SINDEX_METADATA, "r") as f:
        for line in f:
            rec = json.loads(line)
            if not rec.get("has_results"):
                continue
            if rec.get("study_type") != "INTERVENTIONAL":
                continue
            phases = rec.get("phases", []) or []
            if not any(p in phases for p in ["PHASE3", "PHASE4"]):
                continue
            enrollment = rec.get("enrollment") or 0
            if enrollment < 100:
                continue

            qualifying.append({
                "nct_id": rec["nct_id"],
                "conditions": rec.get("conditions", []),
                "interventions": rec.get("interventions", []),
                "phases": phases,
                "enrollment": enrollment,
                "sponsor_class": rec.get("sponsor_class", ""),
                "completion_date": rec.get("completion_date", ""),
            })

    return qualifying


def fetch_trial_results(nct_id: str) -> dict | None:
    """Fetch a single trial's results from CT.gov API v2."""
    try:
        r = requests.get(f"{CTGOV_API}/{nct_id}", timeout=30)
        if r.status_code != 200:
            return None
        data = r.json()
        results = data.get("resultsSection")
        if not results:
            return None

        protocol = data.get("protocolSection", {})
        conditions = protocol.get("conditionsModule", {}).get("conditions", [])
        arms = protocol.get("armsInterventionsModule", {})

        return {
            "nct_id": nct_id,
            "conditions": conditions,
            "arms": arms,
            "results": results,
        }
    except Exception:
        return None


def _get_denoms_by_group(om: dict) -> dict:
    """Extract per-group denominators from the outcome measure's denoms array."""
    denoms = {}
    for denom_block in om.get("denoms", []):
        for count in denom_block.get("counts", []):
            gid = count.get("groupId", "")
            try:
                denoms[gid] = int(str(count.get("value", "")).replace(",", ""))
            except (ValueError, TypeError):
                pass
    return denoms


# Continuous param types — skip these entirely
_CONTINUOUS_PARAMS = {"MEAN", "LEAST_SQUARES_MEAN", "MEDIAN", "GEOMETRIC_MEAN",
                      "GEOMETRIC_LEAST_SQUARES_MEAN", "LOG_MEAN"}

# Units that indicate percentage-based binary outcomes
_PCT_KEYWORDS = ["percent", "proportion", "%"]


def extract_binary_outcomes(trial_data: dict) -> list[dict]:
    """Extract binary (count/total) outcomes from trial results and compute NNTs.

    Handles two CT.gov data patterns:
      1. COUNT_OF_PARTICIPANTS — values are raw event counts, denoms are in om.denoms
      2. NUMBER with percentage unit — values are percentages, denoms are in om.denoms
    """
    results = trial_data["results"]
    nct_id = trial_data["nct_id"]
    conditions = trial_data.get("conditions", [])
    computed = []

    outcome_measures = results.get("outcomeMeasuresModule", {}).get("outcomeMeasures", [])
    if not outcome_measures:
        return []

    for om in outcome_measures:
        om_title = om.get("title", "")
        param_type = om.get("paramType", "")
        unit = om.get("unitOfMeasure", "") or ""
        om_groups = om.get("groups", [])

        # Skip continuous measures
        if param_type in _CONTINUOUS_PARAMS:
            continue

        # Skip rate-per-time measures (e.g. "events per 100 person years")
        unit_lower = unit.lower()
        if "person year" in unit_lower or "patient year" in unit_lower:
            continue

        # Determine data mode
        if param_type == "COUNT_OF_PARTICIPANTS":
            mode = "count"
        elif param_type == "NUMBER" and any(kw in unit_lower for kw in _PCT_KEYWORDS):
            mode = "percentage"
        elif param_type == "NUMBER":
            # NUMBER without percentage unit — could be anything, skip
            continue
        else:
            continue

        # Need exactly 2 groups for NNT calculation
        if len(om_groups) != 2:
            continue

        # Get denominators from the outcome measure level
        denoms = _get_denoms_by_group(om)

        g1_id = om_groups[0].get("id", "")
        g2_id = om_groups[1].get("id", "")
        g1_title = om_groups[0].get("title", "")
        g2_title = om_groups[1].get("title", "")

        # Need valid denominators for both groups
        g1_n = denoms.get(g1_id)
        g2_n = denoms.get(g2_id)
        if not g1_n or not g2_n or g1_n < 10 or g2_n < 10:
            continue

        # Identify treatment vs control
        control_keywords = ["placebo", "control", "standard", "usual care", "sham",
                            "no treatment", "comparator", "observation", "waitlist",
                            "wait list", "no intervention"]
        g1_is_control = any(kw in g1_title.lower() for kw in control_keywords)
        g2_is_control = any(kw in g2_title.lower() for kw in control_keywords)

        if g1_is_control and not g2_is_control:
            treatment_id, control_id = g2_id, g1_id
            treatment_name, control_name = g2_title, g1_title
            treatment_n, control_n = g2_n, g1_n
        elif g2_is_control and not g1_is_control:
            treatment_id, control_id = g1_id, g2_id
            treatment_name, control_name = g1_title, g2_title
            treatment_n, control_n = g1_n, g2_n
        else:
            # Can't determine which is treatment/control, use first as treatment
            treatment_id, control_id = g1_id, g2_id
            treatment_name, control_name = g1_title, g2_title
            treatment_n, control_n = g1_n, g2_n

        # Extract measurements for each class/category
        for cls in om.get("classes", []):
            for cat in cls.get("categories", []):
                measurements = cat.get("measurements", [])

                # Get values for treatment and control groups
                t_raw = None
                c_raw = None

                for m in measurements:
                    gid = m.get("groupId", "")
                    value = m.get("value", "")
                    try:
                        val = float(str(value).replace(",", ""))
                    except (ValueError, TypeError):
                        continue

                    if gid == treatment_id:
                        t_raw = val
                    elif gid == control_id:
                        c_raw = val

                if t_raw is None or c_raw is None:
                    continue

                # Convert to event rates based on mode
                if mode == "count":
                    # Values are raw event counts
                    if t_raw < 0 or c_raw < 0:
                        continue
                    if t_raw > treatment_n or c_raw > control_n:
                        continue
                    t_events = int(t_raw)
                    c_events = int(c_raw)
                    t_rate = t_events / treatment_n
                    c_rate = c_events / control_n
                elif mode == "percentage":
                    # Values are percentages (0-100)
                    if t_raw < 0 or c_raw < 0 or t_raw > 100 or c_raw > 100:
                        continue
                    t_rate = t_raw / 100
                    c_rate = c_raw / 100
                    t_events = round(t_rate * treatment_n)
                    c_events = round(c_rate * control_n)
                else:
                    continue

                # Compute ARR and NNT
                arr = c_rate - t_rate  # positive = treatment reduces events
                if abs(arr) < 1e-10:
                    continue

                nnt = abs(1 / arr)
                if nnt > 10000 or nnt < 1:
                    continue

                direction = "benefit" if arr > 0 else "harm"

                # Compute 95% CI using Wald method
                se_arr = math.sqrt(
                    t_rate * (1 - t_rate) / treatment_n +
                    c_rate * (1 - c_rate) / control_n
                )
                if se_arr > 0:
                    arr_ci_low = arr - 1.96 * se_arr
                    arr_ci_high = arr + 1.96 * se_arr
                    if abs(arr_ci_low) > 1e-10 and abs(arr_ci_high) > 1e-10:
                        nnt_ci_vals = sorted([abs(1 / arr_ci_low), abs(1 / arr_ci_high)])
                        ci_low = nnt_ci_vals[0]
                        ci_high = nnt_ci_vals[1]
                    else:
                        ci_low = ci_high = None
                else:
                    ci_low = ci_high = None

                condition_str = "; ".join(conditions) if conditions else ""

                computed.append({
                    "nct_id": nct_id,
                    "condition": condition_str,
                    "intervention": treatment_name,
                    "comparator": control_name,
                    "outcome": om_title,
                    "treatment_events": t_events,
                    "treatment_n": treatment_n,
                    "control_events": c_events,
                    "control_n": control_n,
                    "arr": round(arr, 6),
                    "nnt": round(nnt, 1),
                    "direction": direction,
                    "ci_low": round(ci_low, 1) if ci_low else None,
                    "ci_high": round(ci_high, 1) if ci_high else None,
                })

    return computed


def load_into_duckdb(rows: list[dict]):
    """Create and populate ct_computed_nnt table."""
    con = duckdb.connect(str(DB_PATH))
    con.execute("DROP TABLE IF EXISTS ct_computed_nnt")
    con.execute("""
        CREATE TABLE ct_computed_nnt (
            id INTEGER PRIMARY KEY,
            nct_id TEXT NOT NULL,
            condition TEXT NOT NULL,
            intervention TEXT NOT NULL,
            comparator TEXT,
            outcome TEXT NOT NULL,
            treatment_events INTEGER,
            treatment_n INTEGER,
            control_events INTEGER,
            control_n INTEGER,
            arr FLOAT NOT NULL,
            nnt FLOAT NOT NULL,
            direction TEXT NOT NULL,
            ci_low FLOAT,
            ci_high FLOAT,
            tier INTEGER DEFAULT 3
        )
    """)

    for i, row in enumerate(rows, 1):
        con.execute(
            "INSERT INTO ct_computed_nnt VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [i, row["nct_id"], row["condition"], row["intervention"],
             row["comparator"], row["outcome"], row["treatment_events"],
             row["treatment_n"], row["control_events"], row["control_n"],
             row["arr"], row["nnt"], row["direction"],
             row["ci_low"], row["ci_high"], 3],
        )
    con.close()


def run_gate_3(rows: list[dict]) -> dict:
    """Run Gate 3 auto-checks."""
    gate = {"checks": {}, "passed": True}

    nnt_vals = [r["nnt"] for r in rows]
    arr_vals = [r["arr"] for r in rows]

    # CHECK 1: No NNTs < 1
    below_1 = sum(1 for v in nnt_vals if v < 1)
    gate["checks"]["no_nnt_below_1"] = {"passed": below_1 == 0, "count": below_1}

    # CHECK 2: No NNTs > 10,000
    above_10k = sum(1 for v in nnt_vals if v > 10000)
    gate["checks"]["no_nnt_above_10k"] = {"passed": above_10k == 0, "count": above_10k}

    # CHECK 3: Distribution is right-skewed
    below_50 = sum(1 for v in nnt_vals if v < 50)
    above_50 = sum(1 for v in nnt_vals if v >= 50)
    gate["checks"]["right_skewed"] = {
        "passed": below_50 > above_50,
        "below_50": below_50, "above_50": above_50,
    }

    # CHECK 4: Event rates between 0 and 1
    rates = []
    for r in rows:
        if r["treatment_n"] > 0:
            rates.append(r["treatment_events"] / r["treatment_n"])
        if r["control_n"] > 0:
            rates.append(r["control_events"] / r["control_n"])
    invalid_rates = sum(1 for rate in rates if rate < 0 or rate > 1)
    gate["checks"]["valid_event_rates"] = {"passed": invalid_rates == 0, "invalid": invalid_rates}

    # CHECK 5: Treatment N + Control N reasonable
    total_check = 0
    for r in rows:
        if r["treatment_n"] <= 0 or r["control_n"] <= 0:
            total_check += 1
    gate["checks"]["valid_sample_sizes"] = {"passed": total_check == 0, "invalid": total_check}

    # CHECK 6: At least 100 valid computed NNTs
    gate["checks"]["minimum_count"] = {"passed": len(rows) >= 100, "count": len(rows)}

    gate["passed"] = all(c["passed"] for c in gate["checks"].values())
    gate["summary"] = {
        "total_rows": len(rows),
        "benefit_rows": sum(1 for r in rows if r["direction"] == "benefit"),
        "harm_rows": sum(1 for r in rows if r["direction"] == "harm"),
        "unique_trials": len(set(r["nct_id"] for r in rows)),
        "mean_nnt": round(sum(nnt_vals) / max(len(nnt_vals), 1), 1) if nnt_vals else None,
        "median_nnt": round(sorted(nnt_vals)[len(nnt_vals) // 2], 1) if nnt_vals else None,
    }

    return gate


def main():
    TIER3A_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "gates").mkdir(parents=True, exist_ok=True)

    # Step 1: Get qualifying NCT IDs from S-Index metadata
    print("Finding qualifying trials from S-Index metadata...")
    qualifying = get_qualifying_nctids()
    print(f"Found {len(qualifying)} qualifying trials (Phase 3+, results, enrollment >= 100)")

    # Save qualifying list
    with open(TIER3A_DIR / "qualifying_nctids.json", "w") as f:
        json.dump(qualifying[:100], f)  # Save first 100 for reference

    # Step 2: Fetch results from CT.gov API
    # Process a manageable subset — 13,754 trials is too many for individual API calls
    # Strategy: sample 2,000 trials, expect ~200-500 to yield computable NNTs
    import random
    random.seed(42)
    sample = random.sample(qualifying, min(2000, len(qualifying)))
    print(f"Sampling {len(sample)} trials for API fetch...")

    all_computed = []
    fetched = 0
    errors = 0

    for i, trial in enumerate(sample):
        if i % 100 == 0:
            print(f"  [{i+1}/{len(sample)}] Fetching... ({len(all_computed)} NNTs so far, {errors} errors)")

        result = fetch_trial_results(trial["nct_id"])
        if result:
            fetched += 1
            nnt_rows = extract_binary_outcomes(result)
            all_computed.extend(nnt_rows)
        else:
            errors += 1

        time.sleep(REQUEST_DELAY)

        # Early stop if we have enough
        if len(all_computed) >= 500:
            print(f"  Reached 500 NNTs, stopping early at trial {i+1}")
            break

    print(f"\nFetched results from {fetched} trials ({errors} errors)")
    print(f"Computed {len(all_computed)} NNT values")

    # Save raw results
    with open(TIER3A_DIR / "raw_results.json", "w", encoding="utf-8") as f:
        json.dump(all_computed, f, indent=2, ensure_ascii=False)

    # Step 3: Save CSV
    if all_computed:
        csv_path = TIER3A_DIR / "ctgov_computed_nnt.csv"
        fieldnames = list(all_computed[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_computed)
        print(f"Saved CSV to {csv_path}")

    # Step 4: Load into DuckDB
    if all_computed:
        load_into_duckdb(all_computed)
        print(f"Loaded {len(all_computed)} rows into DuckDB")

    # Step 5: Run Gate 3
    print("\nRunning Gate 3 checks...")
    gate = run_gate_3(all_computed)
    gate_path = DATA_DIR / "gates" / "gate_03.json"
    with open(gate_path, "w") as f:
        json.dump(gate, f, indent=2, default=str)

    print(f"\nGate 3 Results:")
    for name, check in gate["checks"].items():
        print(f"  {name}: {'PASS' if check['passed'] else 'FAIL'} — {check}")
    print(f"\nGATE 3 OVERALL: {'PASS' if gate['passed'] else 'FAIL'}")
    print(f"Summary: {gate['summary']}")

    return gate


if __name__ == "__main__":
    main()
