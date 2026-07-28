#!/usr/bin/env python3
"""
Phase R2: Hypothesis Verification + MIMIC Decision

Addresses:
  C2 — Table 4 factual errors (3 of top 16 "unstudied" pairs are FDA-approved)
  C3 — MIMIC n=13 underpowered, remove "quasi-prospective" language

Sub-analyses:
  2a. Verify all 59 "unstudied" pairs via openFDA + PubMed
  2b. MIMIC-IV power analysis and reframing

Outputs:
  - analysis/hypothesis_list/verification/fda_check.json
  - analysis/hypothesis_list/verification/reclassified_pairs.csv
  - analysis/hypothesis_list/verification/corrected_table4.json
  - analysis/contamination/mimic_power_analysis.json

Usage:
  python scripts/11_hypothesis_verification.py            # full
  python scripts/11_hypothesis_verification.py --step 2a  # FDA verification only
  python scripts/11_hypothesis_verification.py --step 2b  # MIMIC power only
"""

import argparse
import json
import math
import os
import re
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "nnt-paper.duckdb"
HYPOTHESIS_DIR = PROJECT_ROOT / "analysis" / "hypothesis_list"
VERIFY_DIR = HYPOTHESIS_DIR / "verification"
CONTAM_DIR = PROJECT_ROOT / "analysis" / "contamination"
API_KEYS_PATH = Path("C:/Users/Shuha/.claude/api-keys.env")

EUTILS_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
OPENFDA_BASE = "https://api.fda.gov/drug"
EUTILS_DELAY = 0.35


def ensure_dirs():
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    CONTAM_DIR.mkdir(parents=True, exist_ok=True)


def load_unstudied_pairs():
    """Load the 59 unstudied pairs from the hypothesis analysis."""
    csv_path = HYPOTHESIS_DIR / "all_unstudied.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)

    # Fallback: load from DuckDB hypothesis_summary
    summary_path = HYPOTHESIS_DIR / "hypothesis_summary.json"
    if summary_path.exists():
        data = json.loads(summary_path.read_text())
        top20 = data.get("top_20", [])
        unstudied = [r for r in top20 if r.get("unstudied")]
        return pd.DataFrame(unstudied)

    print("  ERROR: Could not find unstudied pairs data")
    return pd.DataFrame()


# ---------------------------------------------------------------------------
# 2a. FDA + PubMed Verification
# ---------------------------------------------------------------------------
def check_openfda(intervention_name):
    """Check openFDA for approved drug products matching intervention name.

    Returns dict with approval status and details.
    """
    import requests

    results = {"fda_approved": False, "approval_details": None, "search_term": intervention_name}

    # Clean the intervention name
    clean = re.sub(r'\s*\(.*?\)\s*', ' ', intervention_name).strip()
    clean = re.sub(r'\s+', ' ', clean)

    # Search openFDA drug labels
    try:
        url = f"{OPENFDA_BASE}/label.json"
        params = {
            "search": f'openfda.brand_name:"{clean}" OR openfda.generic_name:"{clean}"',
            "limit": 3,
        }
        resp = requests.get(url, params=params, timeout=15)
        if resp.status_code == 200:
            data = resp.json()
            total = data.get("meta", {}).get("results", {}).get("total", 0)
            if total > 0:
                first = data["results"][0]
                openfda = first.get("openfda", {})
                brand = openfda.get("brand_name", [""])[0] if openfda.get("brand_name") else ""
                generic = openfda.get("generic_name", [""])[0] if openfda.get("generic_name") else ""
                results["fda_approved"] = True
                results["approval_details"] = {
                    "brand_name": brand,
                    "generic_name": generic,
                    "total_labels": total,
                }
    except Exception as e:
        results["error"] = str(e)

    time.sleep(0.3)
    return results


def check_pubmed_rct(intervention, condition, min_results=1):
    """Search PubMed for RCTs matching this intervention-condition pair.

    Returns dict with publication evidence.
    """
    import requests

    results = {"has_rct": False, "rct_count": 0, "top_pmids": []}

    # Clean terms
    intervention_clean = re.sub(r'["\(\)]', '', str(intervention))[:80]
    condition_clean = re.sub(r'["\(\)]', '', str(condition))[:80]

    if condition_clean.lower() in ("see title", "see title."):
        query = f'("{intervention_clean}") AND (randomized controlled trial[pt])'
    else:
        query = f'("{intervention_clean}") AND ("{condition_clean}") AND (randomized controlled trial[pt])'

    try:
        url = f"{EUTILS_BASE}/esearch.fcgi"
        params = {
            "db": "pubmed",
            "term": query,
            "rettype": "json",
            "retmode": "json",
            "retmax": 5,
        }
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        esearch = data.get("esearchresult", {})
        count = int(esearch.get("count", 0))
        idlist = esearch.get("idlist", [])

        results["rct_count"] = count
        results["has_rct"] = count >= min_results
        results["top_pmids"] = idlist[:5]
    except Exception as e:
        results["error"] = str(e)

    time.sleep(EUTILS_DELAY)
    return results


def verify_unstudied_pairs(pairs_df):
    """Verify all unstudied pairs against openFDA and PubMed."""
    print("\n=== 2a: Verifying Unstudied Pairs ===")

    verification_results = []

    for idx, row in pairs_df.iterrows():
        intervention = str(row.get("intervention", ""))
        condition = str(row.get("condition", ""))
        rank = row.get("rank", idx + 1)

        # Safe print for Windows cp1252
        safe_int = intervention.encode("ascii", errors="replace").decode("ascii")
        safe_cond = condition.encode("ascii", errors="replace").decode("ascii")
        print(f"  [{rank}] {safe_int} / {safe_cond}")

        # Check openFDA
        fda = check_openfda(intervention)

        # Check PubMed for published RCTs
        pubmed = check_pubmed_rct(intervention, condition)

        # Classify
        if fda["fda_approved"] and pubmed["rct_count"] > 0:
            new_class = "fda_approved_with_rct"
            reason = f"FDA-approved ({fda['approval_details'].get('brand_name', '')}), {pubmed['rct_count']} RCTs found"
        elif fda["fda_approved"]:
            new_class = "fda_approved_no_specific_rct"
            reason = f"FDA-approved but no RCT specifically for this condition found"
        elif pubmed["rct_count"] > 0:
            new_class = "published_rct_not_in_tiers"
            reason = f"{pubmed['rct_count']} published RCTs found but not in our curated tiers"
        else:
            new_class = "genuinely_unstudied"
            reason = "No FDA approval and no published RCTs found for this specific combination"

        verification_results.append({
            "rank": int(rank),
            "intervention": intervention,
            "condition": condition,
            "original_label": "unstudied",
            "new_classification": new_class,
            "reason": reason,
            "fda_check": fda,
            "pubmed_check": {
                "has_rct": pubmed["has_rct"],
                "rct_count": pubmed["rct_count"],
                "top_pmids": pubmed["top_pmids"],
            },
        })

        print(f"       -> {new_class}: {reason}")

    return verification_results


def run_fda_verification():
    """2a: Full FDA + PubMed verification of all unstudied pairs."""
    print("\n=== 2a: FDA + PubMed Verification ===")

    pairs_df = load_unstudied_pairs()
    if len(pairs_df) == 0:
        print("  No unstudied pairs found")
        return None

    print(f"  Loaded {len(pairs_df)} unstudied pairs")
    results = verify_unstudied_pairs(pairs_df)

    # Summary
    classifications = {}
    for r in results:
        c = r["new_classification"]
        classifications[c] = classifications.get(c, 0) + 1

    print(f"\n  Reclassification Summary:")
    for cls, count in sorted(classifications.items()):
        print(f"    {cls}: {count}")

    # Save detailed results
    output = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_verified": len(results),
        "classification_summary": classifications,
        "detailed_results": results,
        "terminology_note": "Renamed 'unstudied' to 'absent from curated evidence' in manuscript",
    }

    fda_path = VERIFY_DIR / "fda_check.json"
    fda_path.write_text(json.dumps(output, indent=2, default=str))
    print(f"  Saved: {fda_path}")

    # Save reclassified CSV
    reclass_df = pd.DataFrame([{
        "rank": r["rank"],
        "intervention": r["intervention"],
        "condition": r["condition"],
        "original_label": r["original_label"],
        "new_classification": r["new_classification"],
        "reason": r["reason"],
        "fda_approved": r["fda_check"]["fda_approved"],
        "rct_count": r["pubmed_check"]["rct_count"],
    } for r in results])

    csv_path = VERIFY_DIR / "reclassified_pairs.csv"
    reclass_df.to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path}")

    # Build corrected Table 4
    corrected_table4 = build_corrected_table4(results)

    return output


def build_corrected_table4(verification_results):
    """Build corrected Table 4 with accurate labels."""
    # Load the original top 20
    summary_path = HYPOTHESIS_DIR / "hypothesis_summary.json"
    data = json.loads(summary_path.read_text())
    top20 = data.get("top_20", [])

    # Map verification results by intervention + condition
    verify_map = {}
    for r in verification_results:
        key = (r["intervention"].lower().strip(), r["condition"].lower().strip())
        verify_map[key] = r

    corrected = []
    for entry in top20:
        c = dict(entry)
        key = (str(c["intervention"]).lower().strip(), str(c["condition"]).lower().strip())

        if key in verify_map:
            vr = verify_map[key]
            c["original_unstudied_label"] = c.get("unstudied", False)
            c["corrected_classification"] = vr["new_classification"]
            c["verification_reason"] = vr["reason"]
            c["genuinely_unstudied"] = vr["new_classification"] == "genuinely_unstudied"
        else:
            c["original_unstudied_label"] = c.get("unstudied", False)
            c["corrected_classification"] = "studied" if not c.get("unstudied") else "not_verified"
            c["genuinely_unstudied"] = False

        corrected.append(c)

    # Count genuinely unstudied in top 20
    n_genuine = sum(1 for c in corrected if c["genuinely_unstudied"])
    n_originally_unstudied = sum(1 for c in corrected if c.get("original_unstudied_label"))

    output = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "n_top20": len(corrected),
        "n_originally_labeled_unstudied": n_originally_unstudied,
        "n_genuinely_unstudied": n_genuine,
        "n_reclassified": n_originally_unstudied - n_genuine,
        "corrected_entries": corrected,
    }

    table4_path = VERIFY_DIR / "corrected_table4.json"
    table4_path.write_text(json.dumps(output, indent=2, default=str))
    print(f"  Saved: {table4_path}")
    return output


# ---------------------------------------------------------------------------
# 2b. MIMIC Power Analysis
# ---------------------------------------------------------------------------
def run_mimic_power_analysis():
    """2b: Power analysis for MIMIC-IV validation tier."""
    print("\n=== 2b: MIMIC-IV Power Analysis ===")

    # Load MIMIC results from hypothesis summary
    summary_path = HYPOTHESIS_DIR / "hypothesis_summary.json"
    data = json.loads(summary_path.read_text())
    mimic_data = data.get("mimic_quasi_prospective", {})

    n_pairs = mimic_data.get("n_pairs", 13)
    n_total = mimic_data.get("n", 53)
    observed_rho = mimic_data.get("spearman_rho", 0.126)
    observed_p = mimic_data.get("spearman_p", 0.367)
    direction_agreement = mimic_data.get("direction_agreement", 0.377)

    # Power analysis for correlation detection
    # For Spearman/Pearson rho, power depends on n and effect size
    # Using Fisher z-transform approach

    def power_for_correlation(n, rho_true, alpha=0.05):
        """Compute power to detect rho_true with n observations."""
        if rho_true == 0:
            return alpha  # Type I error only
        z_rho = 0.5 * np.log((1 + rho_true) / (1 - rho_true))  # Fisher z
        se = 1 / np.sqrt(n - 3)
        z_crit = sp_stats.norm.ppf(1 - alpha / 2)
        # Power = P(|Z| > z_crit) where Z ~ N(z_rho/se, 1)
        power = 1 - sp_stats.norm.cdf(z_crit - z_rho / se) + sp_stats.norm.cdf(-z_crit - z_rho / se)
        return float(power)

    def required_n_for_power(rho_true, target_power=0.80, alpha=0.05):
        """Find n required to achieve target power for detecting rho_true."""
        for n in range(4, 5000):
            if power_for_correlation(n, rho_true, alpha) >= target_power:
                return n
        return 5000

    # Power at current n=13 for various effect sizes
    power_at_n13 = {
        "rho_0.3": power_for_correlation(13, 0.3),
        "rho_0.5": power_for_correlation(13, 0.5),
        "rho_0.7": power_for_correlation(13, 0.7),
        "rho_observed": power_for_correlation(13, observed_rho),
    }

    # Required n for various effect sizes
    required_ns = {
        "rho_0.3_power80": required_n_for_power(0.3),
        "rho_0.5_power80": required_n_for_power(0.5),
        "rho_0.7_power80": required_n_for_power(0.7),
        "rho_0.3_power90": required_n_for_power(0.3, 0.90),
        "rho_0.5_power90": required_n_for_power(0.5, 0.90),
    }

    # Direction agreement: test against chance (50%) with binomial
    # n=53 model-pair comparisons, 20 agreed on direction (37.7%)
    n_agree = int(round(direction_agreement * n_total))
    binom_p = sp_stats.binom_test(n_agree, n_total, 0.5, alternative="two-sided") if hasattr(sp_stats, 'binom_test') else float('nan')
    # Use the modern API if available
    try:
        binom_result = sp_stats.binomtest(n_agree, n_total, 0.5, alternative="two-sided")
        binom_p = float(binom_result.pvalue)
    except AttributeError:
        pass

    output = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "current_sample": {
            "n_pairs": n_pairs,
            "n_total_comparisons": n_total,
            "observed_spearman_rho": observed_rho,
            "observed_p_value": observed_p,
            "direction_agreement": direction_agreement,
            "direction_agreement_vs_chance_p": binom_p,
        },
        "power_at_n13": power_at_n13,
        "required_sample_sizes": required_ns,
        "interpretation": {
            "power_statement": (
                f"With n={n_pairs} pairs, power to detect rho=0.5 is "
                f"{power_at_n13['rho_0.5']:.1%}, and power to detect rho=0.3 is "
                f"{power_at_n13['rho_0.3']:.1%}. This is severely underpowered."
            ),
            "required_for_adequate_power": (
                f"Need n>={required_ns['rho_0.5_power80']} pairs for 80% power to detect "
                f"rho=0.5, or n>={required_ns['rho_0.3_power80']} for rho=0.3."
            ),
            "direction_agreement_note": (
                f"Direction agreement ({direction_agreement:.1%}) is below chance (50%), "
                f"p={binom_p:.3f} vs null of 50%. "
                "This suggests LLM predictions and MIMIC observational estimates "
                "are not measuring the same construct."
            ),
            "recommendation": (
                "Downgrade MIMIC from 'validation tier' to 'underpowered feasibility pilot'. "
                "Move to supplement. Remove 'quasi-prospective' terminology. "
                "The poor MIMIC performance may reflect the fundamental difference between "
                "observational (propensity-matched) and experimental (RCT) treatment effects, "
                "not necessarily LLM failure."
            ),
        },
    }

    out_path = CONTAM_DIR / "mimic_power_analysis.json"
    out_path.write_text(json.dumps(output, indent=2, default=str))
    print(f"  Saved: {out_path}")

    print(f"\n  Power Analysis Summary:")
    print(f"    n={n_pairs} pairs, observed rho={observed_rho:.3f}")
    print(f"    Power to detect rho=0.5: {power_at_n13['rho_0.5']:.1%}")
    print(f"    Power to detect rho=0.3: {power_at_n13['rho_0.3']:.1%}")
    print(f"    Need n>={required_ns['rho_0.5_power80']} for 80% power (rho=0.5)")
    print(f"    Need n>={required_ns['rho_0.3_power80']} for 80% power (rho=0.3)")
    print(f"    Direction agreement: {direction_agreement:.1%} (p={binom_p:.3f} vs 50%)")

    return output


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Phase R2: Hypothesis Verification")
    parser.add_argument("--step", type=str, default="all",
                        help="Which step to run: 2a, 2b, all")
    args = parser.parse_args()

    ensure_dirs()

    step = args.step.lower()

    if step in ("all", "2a"):
        run_fda_verification()

    if step in ("all", "2b"):
        run_mimic_power_analysis()

    print("\n=== Phase R2 complete ===")


if __name__ == "__main__":
    main()
