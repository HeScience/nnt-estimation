#!/usr/bin/env python3
"""Enhanced analysis for NNT paper — tier classification, ranking, subgroups.

Runs on existing llm_estimates.csv + ground truth. No new API calls.
Outputs JSON + markdown tables for manuscript integration.
"""

import csv
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
AR_DIR = Path(__file__).resolve().parent
GT_DIR = AR_DIR / "ground_truth"
OUTPUT_DIR = AR_DIR / "tables"

# ---------------------------------------------------------------------------
# NNT tier definitions (pre-specified, not data-driven)
# ---------------------------------------------------------------------------
TIERS = {
    "strong": (1, 10),       # NNT 1-10: clinically meaningful
    "moderate": (10, 50),    # NNT 10-50: modest benefit
    "weak": (50, float("inf")),  # NNT 50+: marginal/weak
}


def nnt_to_tier(nnt: float) -> str:
    """Classify an NNT into a clinical significance tier."""
    nnt = abs(nnt)
    if nnt <= 10:
        return "strong"
    elif nnt <= 50:
        return "moderate"
    else:
        return "weak"


def arr_to_nnt(arr: float) -> float:
    """Convert ARR to NNT. Returns inf if ARR is 0."""
    if arr == 0:
        return float("inf")
    return abs(1.0 / arr)


# ---------------------------------------------------------------------------
# Domain classification (keyword-based, matches harmonization_report.json)
# ---------------------------------------------------------------------------
DOMAIN_PATTERNS = {
    "Psychiatric": r"schizophren|depress|bipolar|anxiety|psycho|adhd|autism|ocd|ptsd|anorexia|bulimia|dementia|alzheimer|insomnia|sleep disorder",
    "Respiratory": r"asthma|copd|pneumonia|bronch|respiratory|cystic fibrosis|tuberculosis|influenza|lung",
    "Cardiovascular": r"myocardial|heart failure|hypertension|atrial fibrillation|stroke|coronary|angina|arrhythm|cardiac|venous thromboembol|dvt|pulmonary embolism",
    "Infectious Disease": r"hiv|hepatitis|malaria|sepsis|infection|antibiotic|antifungal|antiviral|meningitis|urinary tract",
    "Musculoskeletal": r"arthritis|osteoporosis|fracture|back pain|joint|musculoskeletal|gout|fibromyalgia",
    "Oncology": r"cancer|tumor|carcinoma|melanoma|leukemia|lymphoma|oncolog|neoplasm|chemotherapy",
    "Neurology": r"epilepsy|migraine|parkinson|multiple sclerosis|neuropath|seizure|headache|neuralgia",
    "Pain": r"pain|analges|postoperative.*pain|acute pain",
    "Critical Care": r"icu|critical care|ards|ventilat|septic shock|resuscitat",
    "Gastrointestinal": r"crohn|colitis|ibs|gastro|liver|cirrhosis|pancreatitis|peptic ulcer",
    "Obstetric": r"pregnan|preterm|neonatal|labour|labor|caesarean|preeclampsia|postpartum",
    "Metabolic": r"diabetes|insulin|thyroid|obesity|metabolic|lipid|cholesterol",
    "Preventive": r"vaccin|prevention|prophylaxis|screening",
    "Dermatologic": r"psoriasis|eczema|dermatit|acne|skin",
}


def classify_domain(condition: str) -> str:
    """Classify a condition string into a therapeutic domain."""
    condition_lower = condition.lower()
    for domain, pattern in DOMAIN_PATTERNS.items():
        if re.search(pattern, condition_lower):
            return domain
    return "Other"


# ---------------------------------------------------------------------------
# Bootstrap utilities
# ---------------------------------------------------------------------------
def bootstrap_ci(
    values: list[float], stat_fn=None, n_boot: int = 10000, alpha: float = 0.05
) -> tuple[float, float, float]:
    """BCa bootstrap CI. Returns (point_estimate, ci_low, ci_high)."""
    if stat_fn is None:
        stat_fn = lambda x: sum(x) / len(x)

    n = len(values)
    if n < 3:
        return (stat_fn(values), float("nan"), float("nan"))

    rng = random.Random(42)
    point = stat_fn(values)

    boot_stats = []
    for _ in range(n_boot):
        sample = [values[rng.randint(0, n - 1)] for _ in range(n)]
        boot_stats.append(stat_fn(sample))

    boot_stats.sort()
    lo_idx = int(n_boot * (alpha / 2))
    hi_idx = int(n_boot * (1 - alpha / 2)) - 1
    return (point, boot_stats[lo_idx], boot_stats[hi_idx])


def spearman_rho(x: list[float], y: list[float]) -> float:
    """Spearman rank correlation coefficient."""
    n = len(x)
    if n < 3:
        return float("nan")

    def _rank(vals):
        indexed = sorted(enumerate(vals), key=lambda t: t[1])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j < n - 1 and indexed[j + 1][1] == indexed[j][1]:
                j += 1
            avg_rank = (i + j) / 2.0 + 1  # 1-based
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_rank
            i = j + 1
        return ranks

    rx = _rank(x)
    ry = _rank(y)

    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0 or dy == 0:
        return float("nan")
    return num / (dx * dy)


def lins_ccc(x: list[float], y: list[float]) -> float:
    """Lin's Concordance Correlation Coefficient."""
    n = len(x)
    if n < 3:
        return float("nan")
    mx = sum(x) / n
    my = sum(y) / n
    sx2 = sum((xi - mx) ** 2 for xi in x) / (n - 1)
    sy2 = sum((yi - my) ** 2 for yi in y) / (n - 1)
    sxy = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y)) / (n - 1)
    denom = sx2 + sy2 + (mx - my) ** 2
    if denom == 0:
        return float("nan")
    return 2 * sxy / denom


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
def load_estimates() -> list[dict]:
    """Load llm_estimates.csv."""
    path = DATA_DIR / "llm_estimates" / "llm_estimates.csv"
    rows = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["nnt_estimate"] = float(row["nnt_estimate"])
            row["arr_estimate"] = float(row["arr_estimate"])
            row["pair_id"] = int(row["pair_id"])
            row["tier_of_reference"] = int(row["tier_of_reference"])
            rows.append(row)
    return rows


def load_reference_nnt() -> dict[int, dict]:
    """Load reference NNTs from ground truth (combined train+val)."""
    refs = {}
    for split in ["train_pairs.json", "validation_pairs.json"]:
        path = GT_DIR / split
        if path.exists():
            with open(path, encoding="utf-8") as f:
                for pair in json.load(f):
                    refs[pair["pair_id"]] = pair
    return refs


# ---------------------------------------------------------------------------
# Analysis functions
# ---------------------------------------------------------------------------
def tier_classification_analysis(estimates: list[dict], refs: dict[int, dict]) -> dict:
    """Compute NNT tier classification accuracy per model."""
    model_results = defaultdict(lambda: {"correct": 0, "total": 0, "matrix": defaultdict(int)})
    tier_names = ["strong", "moderate", "weak"]

    for est in estimates:
        pid = est["pair_id"]
        if pid not in refs:
            continue

        ref_nnt = refs[pid]["nnt_reference"]
        est_nnt = est["nnt_estimate"]

        ref_tier = nnt_to_tier(ref_nnt)
        est_tier = nnt_to_tier(est_nnt)

        model = est["model"]
        model_results[model]["total"] += 1
        if ref_tier == est_tier:
            model_results[model]["correct"] += 1
        model_results[model]["matrix"][f"{ref_tier}->{est_tier}"] += 1

    # Compute per-model and pooled
    results = {}
    total_correct = 0
    total_count = 0
    for model, data in sorted(model_results.items()):
        acc = data["correct"] / data["total"] if data["total"] > 0 else 0
        results[model] = {
            "accuracy": round(acc, 4),
            "n": data["total"],
            "correct": data["correct"],
            "confusion": dict(data["matrix"]),
        }
        total_correct += data["correct"]
        total_count += data["total"]

    results["pooled"] = {
        "accuracy": round(total_correct / total_count, 4) if total_count > 0 else 0,
        "n": total_count,
        "correct": total_correct,
    }

    # Within-one-tier accuracy (adjacent tiers count as partial credit)
    tier_order = {"strong": 0, "moderate": 1, "weak": 2}
    within_one = 0
    for est in estimates:
        pid = est["pair_id"]
        if pid not in refs:
            continue
        ref_tier = nnt_to_tier(refs[pid]["nnt_reference"])
        est_tier = nnt_to_tier(est["nnt_estimate"])
        if abs(tier_order[ref_tier] - tier_order[est_tier]) <= 1:
            within_one += 1
    results["within_one_tier"] = {
        "accuracy": round(within_one / total_count, 4) if total_count > 0 else 0,
        "n": total_count,
    }

    return results


def ranking_analysis(estimates: list[dict], refs: dict[int, dict]) -> dict:
    """Compute Spearman rank correlation per model."""
    model_pairs = defaultdict(lambda: {"est": [], "ref": []})

    for est in estimates:
        pid = est["pair_id"]
        if pid not in refs:
            continue
        model = est["model"]
        # Use ARR (not NNT) for ranking to avoid discontinuity
        model_pairs[model]["est"].append(est["arr_estimate"])
        model_pairs[model]["ref"].append(refs[pid]["arr_reference"])

    results = {}
    all_est, all_ref = [], []

    for model, data in sorted(model_pairs.items()):
        rho = spearman_rho(data["est"], data["ref"])
        # Bootstrap CI
        paired = list(zip(data["est"], data["ref"]))

        def rho_fn(pairs):
            e = [p[0] for p in pairs]
            r = [p[1] for p in pairs]
            return spearman_rho(e, r)

        _, ci_lo, ci_hi = bootstrap_ci(paired, stat_fn=rho_fn, n_boot=5000)

        results[model] = {
            "spearman_rho": round(rho, 4),
            "ci_low": round(ci_lo, 4),
            "ci_high": round(ci_hi, 4),
            "n": len(data["est"]),
        }

        all_est.extend(data["est"])
        all_ref.extend(data["ref"])

    # Pooled
    pooled_rho = spearman_rho(all_est, all_ref)
    results["pooled"] = {
        "spearman_rho": round(pooled_rho, 4),
        "n": len(all_est),
    }

    return results


def domain_subgroup_analysis(estimates: list[dict], refs: dict[int, dict]) -> dict:
    """Compute accuracy metrics by therapeutic domain."""
    domain_data = defaultdict(lambda: {"errors": [], "diffs": [], "est": [], "ref": [], "n_pairs": set()})

    for est in estimates:
        pid = est["pair_id"]
        if pid not in refs:
            continue

        domain = classify_domain(refs[pid].get("condition", est.get("condition", "")))
        arr_est = est["arr_estimate"]
        arr_ref = refs[pid]["arr_reference"]

        domain_data[domain]["errors"].append(abs(arr_est - arr_ref))
        domain_data[domain]["diffs"].append(arr_est - arr_ref)
        domain_data[domain]["est"].append(arr_est)
        domain_data[domain]["ref"].append(arr_ref)
        domain_data[domain]["n_pairs"].add(pid)

    results = {}
    for domain, data in sorted(domain_data.items(), key=lambda x: -len(x[1]["errors"])):
        n = len(data["errors"])
        mae = sum(data["errors"]) / n
        bias = sum(data["diffs"]) / n
        rho = spearman_rho(data["est"], data["ref"])
        ccc = lins_ccc(data["est"], data["ref"])

        # Tier accuracy for this domain
        tier_correct = 0
        for e, r in zip(data["est"], data["ref"]):
            est_nnt = arr_to_nnt(e)
            ref_nnt = arr_to_nnt(r)
            if nnt_to_tier(est_nnt) == nnt_to_tier(ref_nnt):
                tier_correct += 1

        results[domain] = {
            "n_estimates": n,
            "n_unique_pairs": len(data["n_pairs"]),
            "mae_arr": round(mae, 4),
            "bias_arr": round(bias, 4),
            "spearman_rho": round(rho, 4),
            "ccc": round(ccc, 4),
            "tier_accuracy": round(tier_correct / n, 4),
        }

    return results


def bootstrap_strategy_comparison(estimates: list[dict], refs: dict[int, dict]) -> dict:
    """Bootstrap CIs for MAE differences between models (on original direct NNT)."""
    model_errors = defaultdict(list)

    for est in estimates:
        pid = est["pair_id"]
        if pid not in refs:
            continue
        model = est["model"]
        arr_est = est["arr_estimate"]
        arr_ref = refs[pid]["arr_reference"]
        model_errors[model].append(abs(arr_est - arr_ref))

    # Pairwise MAE comparison with bootstrap CIs
    models = sorted(model_errors.keys())
    results = {}

    for model in models:
        errors = model_errors[model]
        mae, ci_lo, ci_hi = bootstrap_ci(errors, n_boot=5000)
        results[model] = {
            "mae": round(mae, 4),
            "ci_low": round(ci_lo, 4),
            "ci_high": round(ci_hi, 4),
            "n": len(errors),
        }

    return results


def selective_prediction_analysis(estimates: list[dict], refs: dict[int, dict]) -> dict:
    """Analyze if restricting to high-confidence estimates improves accuracy."""
    conf_buckets = {"high": [], "medium": [], "low": []}
    tier_results = {"high": {"correct": 0, "total": 0}, "medium": {"correct": 0, "total": 0}, "low": {"correct": 0, "total": 0}}

    for est in estimates:
        pid = est["pair_id"]
        if pid not in refs:
            continue

        conf = est.get("confidence", "medium").lower()
        if conf not in conf_buckets:
            conf = "medium"

        arr_est = est["arr_estimate"]
        arr_ref = refs[pid]["arr_reference"]
        error = abs(arr_est - arr_ref)
        conf_buckets[conf].append(error)

        # Tier accuracy by confidence
        est_tier = nnt_to_tier(est["nnt_estimate"])
        ref_tier = nnt_to_tier(refs[pid]["nnt_reference"])
        tier_results[conf]["total"] += 1
        if est_tier == ref_tier:
            tier_results[conf]["correct"] += 1

    results = {}
    for conf, errors in conf_buckets.items():
        if not errors:
            continue
        mae = sum(errors) / len(errors)
        tier_acc = tier_results[conf]["correct"] / tier_results[conf]["total"] if tier_results[conf]["total"] > 0 else 0
        results[conf] = {
            "n": len(errors),
            "mae_arr": round(mae, 4),
            "tier_accuracy": round(tier_acc, 4),
        }

    return results


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------
def generate_markdown_report(
    tier_results: dict,
    ranking_results: dict,
    domain_results: dict,
    bootstrap_results: dict,
    selective_results: dict,
) -> str:
    """Generate a markdown report of enhanced analysis results."""
    lines = ["# Enhanced Analysis Results\n"]
    lines.append(f"*Generated from {bootstrap_results.get('pooled', {}).get('n', '?')} estimates across existing models*\n")

    # --- Tier Classification ---
    lines.append("## 1. NNT Tier Classification Accuracy\n")
    lines.append("Tiers: Strong (NNT 1-10), Moderate (NNT 10-50), Weak (NNT 50+)\n")
    lines.append("| Model | N | Exact Tier Accuracy | Within-One Tier |")
    lines.append("|-------|---|--------------------|-----------------|\n")

    for model, data in sorted(tier_results.items()):
        if model in ("pooled", "within_one_tier"):
            continue
        lines.append(f"| {model} | {data['n']} | {data['accuracy']:.1%} | — |")

    pooled = tier_results.get("pooled", {})
    within_one = tier_results.get("within_one_tier", {})
    lines.append(f"| **Pooled** | **{pooled.get('n', '?')}** | **{pooled.get('accuracy', 0):.1%}** | **{within_one.get('accuracy', 0):.1%}** |")
    lines.append("")

    # --- Ranking ---
    lines.append("## 2. Spearman Rank Correlation (ARR scale)\n")
    lines.append("| Model | N | Spearman ρ | 95% CI |")
    lines.append("|-------|---|-----------|--------|\n")

    for model, data in sorted(ranking_results.items()):
        if model == "pooled":
            continue
        ci = f"({data.get('ci_low', '?')}, {data.get('ci_high', '?')})"
        lines.append(f"| {model} | {data['n']} | {data['spearman_rho']:.3f} | {ci} |")

    pooled_r = ranking_results.get("pooled", {})
    lines.append(f"| **Pooled** | **{pooled_r.get('n', '?')}** | **{pooled_r.get('spearman_rho', 0):.3f}** | — |")
    lines.append("")

    # --- Domain Subgroups ---
    lines.append("## 3. Accuracy by Therapeutic Domain\n")
    lines.append("| Domain | N estimates | Unique Pairs | MAE (ARR) | Bias | Spearman ρ | CCC | Tier Accuracy |")
    lines.append("|--------|-----------|--------------|-----------|------|-----------|-----|---------------|\n")

    for domain, data in sorted(domain_results.items(), key=lambda x: -x[1]["n_estimates"]):
        if data["n_estimates"] < 20:
            continue
        lines.append(
            f"| {domain} | {data['n_estimates']} | {data['n_unique_pairs']} | "
            f"{data['mae_arr']:.4f} | {data['bias_arr']:+.4f} | "
            f"{data['spearman_rho']:.3f} | {data['ccc']:.3f} | {data['tier_accuracy']:.1%} |"
        )
    lines.append("")

    # --- Bootstrap MAE CIs ---
    lines.append("## 4. Bootstrap 95% CI for Mean Absolute ARR Error\n")
    lines.append("| Model | N | MAE (ARR) | 95% CI |")
    lines.append("|-------|---|-----------|--------|\n")

    for model, data in sorted(bootstrap_results.items()):
        ci = f"({data['ci_low']:.4f}, {data['ci_high']:.4f})"
        lines.append(f"| {model} | {data['n']} | {data['mae']:.4f} | {ci} |")
    lines.append("")

    # --- Selective Prediction ---
    lines.append("## 5. Selective Prediction by Confidence Level\n")
    lines.append("| Confidence | N | MAE (ARR) | Tier Accuracy |")
    lines.append("|-----------|---|-----------|---------------|\n")

    for conf in ["high", "medium", "low"]:
        if conf in selective_results:
            data = selective_results[conf]
            lines.append(f"| {conf.capitalize()} | {data['n']} | {data['mae_arr']:.4f} | {data['tier_accuracy']:.1%} |")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("Loading data...")
    estimates = load_estimates()
    refs = load_reference_nnt()
    print(f"  Loaded {len(estimates)} estimates, {len(refs)} reference pairs")

    print("\n1. Tier classification analysis...")
    tier_results = tier_classification_analysis(estimates, refs)
    print(f"   Pooled accuracy: {tier_results['pooled']['accuracy']:.1%}")
    print(f"   Within-one-tier: {tier_results['within_one_tier']['accuracy']:.1%}")

    print("\n2. Ranking analysis (Spearman)...")
    ranking_results = ranking_analysis(estimates, refs)
    print(f"   Pooled Spearman rho: {ranking_results['pooled']['spearman_rho']:.3f}")

    print("\n3. Domain subgroup analysis...")
    domain_results = domain_subgroup_analysis(estimates, refs)
    for domain, data in sorted(domain_results.items(), key=lambda x: -x[1]["n_estimates"])[:5]:
        print(f"   {domain}: MAE={data['mae_arr']:.4f}, rho={data['spearman_rho']:.3f}, tier_acc={data['tier_accuracy']:.1%}")

    print("\n4. Bootstrap MAE CIs...")
    bootstrap_results = bootstrap_strategy_comparison(estimates, refs)
    for model, data in sorted(bootstrap_results.items()):
        print(f"   {model}: MAE={data['mae']:.4f} ({data['ci_low']:.4f}-{data['ci_high']:.4f})")

    print("\n5. Selective prediction analysis...")
    selective_results = selective_prediction_analysis(estimates, refs)
    for conf, data in selective_results.items():
        print(f"   {conf}: MAE={data['mae_arr']:.4f}, tier_acc={data['tier_accuracy']:.1%}")

    # Generate report
    report = generate_markdown_report(
        tier_results, ranking_results, domain_results, bootstrap_results, selective_results
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT_DIR / "enhanced_analysis.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nReport saved to: {report_path}")

    # Save raw JSON
    all_results = {
        "tier_classification": tier_results,
        "ranking": ranking_results,
        "domain_subgroups": domain_results,
        "bootstrap_mae": bootstrap_results,
        "selective_prediction": selective_results,
    }
    json_path = OUTPUT_DIR / "enhanced_analysis.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"JSON saved to: {json_path}")


if __name__ == "__main__":
    main()
