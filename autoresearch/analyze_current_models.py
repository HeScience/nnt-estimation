#!/usr/bin/env python3
"""Analyze the locked current-generation NNT validation cohort."""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AR_DIR = Path(__file__).resolve().parent
UPDATE_DIR = AR_DIR / "current_model_update"
PREDICTION_DIR = UPDATE_DIR / "predictions"
ANALYSIS_DIR = UPDATE_DIR / "analysis"
VALIDATION_PATH = AR_DIR / "ground_truth" / "validation_pairs.json"
ATTRIBUTION_PATH = PROJECT_ROOT / "analysis" / "arr_decomposition" / "arr_decomposition_results.json"

CURRENT_RUNS = {
    "Claude Sonnet 5": "current-claude-sonnet-5",
    "GPT-5.5": "current-gpt-5-5",
    "Gemini 3.1 Pro": "current-gemini-3-1-pro",
}

HISTORICAL_RUNS = {
    "Claude Sonnet 4.6": "final-val",
    "GPT-5": "gpt5-val",
    "Gemini 2.5 Pro": "gemini25-val",
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def lins_ccc(estimates: np.ndarray, references: np.ndarray) -> float:
    if estimates.size < 3:
        return math.nan
    est_mean = estimates.mean()
    ref_mean = references.mean()
    est_var = estimates.var(ddof=1)
    ref_var = references.var(ddof=1)
    covariance = np.cov(estimates, references, ddof=1)[0, 1]
    denominator = est_var + ref_var + (est_mean - ref_mean) ** 2
    return float(2 * covariance / denominator) if denominator else math.nan


def bootstrap_mean_ci(
    values: list[float], *, seed: int, n_boot: int = 10_000
) -> list[float | None]:
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    sampled = rng.choice(data, size=(n_boot, data.size), replace=True)
    low, high = np.percentile(sampled.mean(axis=1), [2.5, 97.5])
    return [round(float(low), 6), round(float(high), 6)]


def bootstrap_ratio_improvement_ci(
    baseline_errors: list[float], target_errors: list[float], *, seed: int
) -> list[float | None]:
    baseline = np.asarray(baseline_errors, dtype=float)
    target = np.asarray(target_errors, dtype=float)
    if baseline.size == 0 or baseline.size != target.size:
        return [None, None]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, baseline.size, size=(10_000, baseline.size))
    baseline_means = baseline[indices].mean(axis=1)
    target_means = target[indices].mean(axis=1)
    improvements = np.divide(
        baseline_means - target_means,
        baseline_means,
        out=np.full_like(baseline_means, np.nan),
        where=baseline_means != 0,
    )
    low, high = np.nanpercentile(improvements, [2.5, 97.5])
    return [round(float(low), 6), round(float(high), 6)]


def bootstrap_paired_ratio_ci(
    numerators: list[float], denominators: list[float], *, seed: int
) -> list[float | None]:
    numerator = np.asarray(numerators, dtype=float)
    denominator = np.asarray(denominators, dtype=float)
    if numerator.size == 0 or numerator.size != denominator.size:
        return [None, None]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, numerator.size, size=(10_000, numerator.size))
    numerator_means = numerator[indices].mean(axis=1)
    denominator_means = denominator[indices].mean(axis=1)
    ratios = np.divide(
        numerator_means,
        denominator_means,
        out=np.full_like(numerator_means, np.nan),
        where=denominator_means != 0,
    )
    low, high = np.nanpercentile(ratios, [2.5, 97.5])
    return [round(float(low), 6), round(float(high), 6)]


def nnt_tier_from_arr(arr: float) -> int:
    magnitude = abs(arr)
    if magnitude >= 0.1:
        return 0  # strong, NNT <=10
    if magnitude >= 0.02:
        return 1  # moderate, NNT >10-50
    return 2  # weak, NNT >50


def summarize_strategy(
    strategy_records: list[dict], references: dict[int, dict], *, seed: int
) -> dict:
    valid = [record for record in strategy_records if record.get("parsed") is not None]
    estimates = np.asarray([record["parsed"]["arr"] for record in valid], dtype=float)
    refs = np.asarray(
        [references[record["pair_id"]]["arr_reference"] for record in valid],
        dtype=float,
    )
    errors = np.abs(estimates - refs)
    differences = estimates - refs
    summary = {
        "n_attempted": len(strategy_records),
        "n_valid": len(valid),
        "valid_rate": round(len(valid) / len(strategy_records), 4),
        "arr_mae": round(float(errors.mean()), 6),
        "arr_mae_ci": bootstrap_mean_ci(errors.tolist(), seed=seed),
        "arr_bias": round(float(differences.mean()), 6),
        "ccc": round(lins_ccc(estimates, refs), 4),
    }
    if strategy_records and strategy_records[0]["strategy"] == "direct_nnt":
        tier_correct = []
        tier_within_one = []
        for record in valid:
            est_tier = nnt_tier_from_arr(record["parsed"]["arr"])
            ref_tier = nnt_tier_from_arr(
                references[record["pair_id"]]["arr_reference"]
            )
            tier_correct.append(float(est_tier == ref_tier))
            tier_within_one.append(float(abs(est_tier - ref_tier) <= 1))
        summary.update(
            {
                "tier_accuracy": round(float(np.mean(tier_correct)), 4),
                "tier_accuracy_ci": bootstrap_mean_ci(tier_correct, seed=seed + 1),
                "tier_accuracy_all_attempts": round(
                    float(np.sum(tier_correct) / len(strategy_records)), 4
                ),
                "within_one_tier_accuracy": round(
                    float(np.mean(tier_within_one)), 4
                ),
            }
        )
    return summary


def component_summary(
    records: list[dict],
    references: dict[int, dict],
    attribution_weights: dict,
    *,
    seed: int,
) -> dict:
    eligible = []
    for record in records:
        parsed = record.get("parsed")
        reference = references[record["pair_id"]]
        if (
            parsed is not None
            and reference.get("cochrane_control_event_rate") is not None
            and reference.get("cochrane_pooled_rr") is not None
            and 0 < reference["cochrane_control_event_rate"] <= 1
            and 0 < reference["cochrane_pooled_rr"] < 5
        ):
            eligible.append((record, reference))
    ber_errors = []
    rr_errors = []
    ber_contributions = []
    rr_contributions = []
    for record, reference in eligible:
        parsed = record["parsed"]
        ber_error = abs(
            parsed["baseline_event_rate"] - reference["cochrane_control_event_rate"]
        )
        rr_error = abs(parsed["relative_risk"] - reference["cochrane_pooled_rr"])
        ber_errors.append(ber_error)
        rr_errors.append(rr_error)
        ber_contributions.append(
            ber_error * abs(1.0 - reference["cochrane_pooled_rr"])
        )
        rr_contributions.append(
            rr_error * reference["cochrane_control_event_rate"]
        )
    ber_mae = float(np.mean(ber_errors))
    rr_mae = float(np.mean(rr_errors))
    ber_contribution = float(np.mean(ber_contributions))
    rr_contribution = float(np.mean(rr_contributions))
    comparable_ber_contribution = ber_mae * attribution_weights["weight_for_ber"]
    comparable_rr_contribution = rr_mae * attribution_weights["weight_for_rr"]
    return {
        "n_component_pairs": len(eligible),
        "ber_mae": round(ber_mae, 6),
        "ber_mae_ci": bootstrap_mean_ci(ber_errors, seed=seed),
        "rr_mae": round(rr_mae, 6),
        "rr_mae_ci": bootstrap_mean_ci(rr_errors, seed=seed + 1),
        "rr_minus_ber_mae": round(rr_mae - ber_mae, 6),
        "rr_minus_ber_mae_ci": bootstrap_mean_ci(
            (np.asarray(rr_errors) - np.asarray(ber_errors)).tolist(), seed=seed + 2
        ),
        "native_scale_rr_to_ber_ratio": round(rr_mae / ber_mae, 3),
        "native_scale_rr_to_ber_ratio_ci": bootstrap_paired_ratio_ci(
            rr_errors, ber_errors, seed=seed + 3
        ),
        "ber_arr_scale_contribution": round(ber_contribution, 6),
        "rr_arr_scale_contribution": round(rr_contribution, 6),
        "arr_scale_rr_to_ber_ratio": round(rr_contribution / ber_contribution, 3),
        "comparable_181_pair_weights": {
            "ber_weight": attribution_weights["weight_for_ber"],
            "rr_weight": attribution_weights["weight_for_rr"],
            "ber_contribution": round(comparable_ber_contribution, 6),
            "rr_contribution": round(comparable_rr_contribution, 6),
            "rr_to_ber_ratio": round(
                comparable_rr_contribution / comparable_ber_contribution, 3
            ),
        },
    }


def historical_scorecard_compatible_component_summary(
    records: list[dict], references: dict[int, dict], *, seed: int
) -> dict:
    """Reproduce the original scorecard's separate BER/RR denominators."""
    ber_errors = []
    rr_errors = []
    for record in records:
        parsed = record.get("parsed")
        if parsed is None:
            continue
        reference = references[record["pair_id"]]
        if reference.get("cochrane_control_event_rate") is not None:
            ber_errors.append(
                abs(
                    parsed["baseline_event_rate"]
                    - reference["cochrane_control_event_rate"]
                )
            )
        if reference.get("cochrane_pooled_rr") is not None:
            rr_errors.append(
                abs(parsed["relative_risk"] - reference["cochrane_pooled_rr"])
            )
    return {
        "n_ber": len(ber_errors),
        "ber_mae": round(float(np.mean(ber_errors)), 6),
        "ber_mae_ci": bootstrap_mean_ci(ber_errors, seed=seed),
        "n_rr": len(rr_errors),
        "rr_mae": round(float(np.mean(rr_errors)), 6),
        "rr_mae_ci": bootstrap_mean_ci(rr_errors, seed=seed + 1),
    }


def paired_strategy_comparison(
    baseline_records: list[dict],
    target_records: list[dict],
    references: dict[int, dict],
    *,
    seed: int,
) -> dict:
    baseline = {
        record["pair_id"]: record["parsed"]["arr"]
        for record in baseline_records
        if record.get("parsed") is not None
    }
    target = {
        record["pair_id"]: record["parsed"]["arr"]
        for record in target_records
        if record.get("parsed") is not None
    }
    shared = sorted(set(baseline) & set(target))
    baseline_errors = [
        abs(baseline[pair_id] - references[pair_id]["arr_reference"])
        for pair_id in shared
    ]
    target_errors = [
        abs(target[pair_id] - references[pair_id]["arr_reference"])
        for pair_id in shared
    ]
    baseline_mae = float(np.mean(baseline_errors))
    target_mae = float(np.mean(target_errors))
    improvement = (baseline_mae - target_mae) / baseline_mae
    return {
        "n_shared": len(shared),
        "baseline_arr_mae": round(baseline_mae, 6),
        "target_arr_mae": round(target_mae, 6),
        "relative_improvement": round(improvement, 4),
        "relative_improvement_ci": bootstrap_ratio_improvement_ci(
            baseline_errors, target_errors, seed=seed
        ),
    }


def format_ci(point: float, interval: list[float | None], decimals: int = 3) -> str:
    return (
        f"{point:.{decimals}f} "
        f"({interval[0]:.{decimals}f}–{interval[1]:.{decimals}f})"
    )


def build_tables(results: dict) -> str:
    lines = [
        "# Current-Generation Temporal Replication",
        "",
        "All values are from the locked 165-pair validation cohort. Parentheses show pair-bootstrap 95% confidence intervals.",
        "",
        "## Strategy Performance",
        "",
        "| Model | Direct NNT valid | Tier accuracy | Direct NNT ARR MAE | Direct ARR MAE | Decomposed ARR MAE | Paired n | Decomposition vs direct NNT |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, model in results["models"].items():
        nnt = model["strategies"]["direct_nnt"]
        direct_arr = model["strategies"]["direct_arr"]
        decomposed = model["strategies"]["decomposed"]
        comparison = model["comparisons"]["decomposed_vs_direct_nnt"]
        improvement = comparison["relative_improvement"] * 100
        improvement_ci = [
            value * 100 for value in comparison["relative_improvement_ci"]
        ]
        lines.append(
            f"| {label} | {nnt['n_valid']}/{nnt['n_attempted']} | "
            f"{format_ci(nnt['tier_accuracy'], nnt['tier_accuracy_ci'], 3)} | "
            f"{format_ci(nnt['arr_mae'], nnt['arr_mae_ci'], 3)} | "
            f"{format_ci(direct_arr['arr_mae'], direct_arr['arr_mae_ci'], 3)} | "
            f"{format_ci(decomposed['arr_mae'], decomposed['arr_mae_ci'], 3)} | "
            f"{comparison['n_shared']} | "
            f"{improvement:+.1f}% ({improvement_ci[0]:+.1f}% to {improvement_ci[1]:+.1f}%) |"
        )
    lines.extend(
        [
            "",
            "## Component Accuracy",
            "",
            "| Model | Component N | BER MAE | RR MAE | RR:BER native-scale ratio | RR:BER ARR-scale contribution ratio |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for label, model in results["models"].items():
        component = model["components"]
        ratio_ci = component["native_scale_rr_to_ber_ratio_ci"]
        lines.append(
            f"| {label} | {component['n_component_pairs']} | "
            f"{format_ci(component['ber_mae'], component['ber_mae_ci'], 3)} | "
            f"{format_ci(component['rr_mae'], component['rr_mae_ci'], 3)} | "
            f"{component['native_scale_rr_to_ber_ratio']:.2f}× "
            f"({ratio_ci[0]:.2f}–{ratio_ci[1]:.2f}) | "
            f"{component['comparable_181_pair_weights']['rr_to_ber_ratio']:.2f}× |"
        )
    lines.extend(
        [
            "",
            "The paired component analysis is limited to validation pairs with both Cochrane control-event-rate and pooled-relative-risk references that pass the frozen reference checks (0 < BER <= 1; 0 < RR < 5). For direct comparison with the historical cohort, ARR-scale ratios apply the original 181-pair reference weights (0.4908 for BER error and 0.3297 for RR error). Pair-level validation-subset contributions and original-scorecard-compatible unpaired BER/RR summaries are retained in the JSON output as sensitivity analyses.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    references_list = json.loads(VALIDATION_PATH.read_text(encoding="utf-8"))
    references = {pair["pair_id"]: pair for pair in references_list}
    attribution_weights = json.loads(
        ATTRIBUTION_PATH.read_text(encoding="utf-8")
    )["weights"]
    output = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "validation_n": len(references),
        "bootstrap_replicates": 10_000,
        "bootstrap_seed": 42,
        "models": {},
    }
    for model_index, (label, run_id) in enumerate(CURRENT_RUNS.items()):
        path = PREDICTION_DIR / f"{run_id}.jsonl"
        if not path.exists():
            if args.allow_incomplete:
                continue
            raise FileNotFoundError(path)
        records = read_jsonl(path)
        expected = len(references) * 3
        if len(records) != expected and not args.allow_incomplete:
            raise ValueError(f"{run_id}: expected {expected} records, found {len(records)}")
        keys = [(record["strategy"], int(record["pair_id"])) for record in records]
        if len(keys) != len(set(keys)):
            raise ValueError(f"{run_id}: duplicate strategy/pair prediction records")
        unexpected_pairs = {pair_id for _, pair_id in keys} - set(references)
        if unexpected_pairs:
            raise ValueError(
                f"{run_id}: predictions contain unknown pair IDs "
                f"{sorted(unexpected_pairs)[:5]}"
            )
        by_strategy = {
            strategy: [record for record in records if record["strategy"] == strategy]
            for strategy in ("direct_nnt", "direct_arr", "decomposed")
        }
        seed = 42 + model_index * 100
        output["models"][label] = {
            "run_id": run_id,
            "requested_model": records[0]["requested_model"],
            "strategies": {
                strategy: summarize_strategy(
                    strategy_records, references, seed=seed + strategy_index * 10
                )
                for strategy_index, (strategy, strategy_records) in enumerate(
                    by_strategy.items()
                )
            },
            "components": component_summary(
                by_strategy["decomposed"],
                references,
                attribution_weights,
                seed=seed + 50,
            ),
            "historical_scorecard_compatible_components": historical_scorecard_compatible_component_summary(
                by_strategy["decomposed"], references, seed=seed + 55
            ),
            "comparisons": {
                "decomposed_vs_direct_nnt": paired_strategy_comparison(
                    by_strategy["direct_nnt"],
                    by_strategy["decomposed"],
                    references,
                    seed=seed + 60,
                ),
                "decomposed_vs_direct_arr": paired_strategy_comparison(
                    by_strategy["direct_arr"],
                    by_strategy["decomposed"],
                    references,
                    seed=seed + 70,
                ),
            },
        }

    historical = {}
    for label, run_id in HISTORICAL_RUNS.items():
        path = AR_DIR / "results" / f"{run_id}.json"
        historical[label] = json.loads(path.read_text(encoding="utf-8"))
    output["historical_scorecards"] = historical

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    (ANALYSIS_DIR / "current_model_results.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    table_text = build_tables(output)
    (ANALYSIS_DIR / "current_model_results.md").write_text(
        table_text, encoding="utf-8"
    )
    with (ANALYSIS_DIR / "current_model_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "model",
                "direct_nnt_valid_n",
                "tier_accuracy",
                "direct_nnt_arr_mae",
                "direct_arr_arr_mae",
                "decomposed_arr_mae",
                "decomposed_vs_direct_nnt",
                "component_n",
                "ber_mae",
                "rr_mae",
                "native_scale_rr_to_ber_ratio",
                "arr_scale_rr_to_ber_ratio",
                "historical_compatible_ber_n",
                "historical_compatible_ber_mae",
                "historical_compatible_rr_n",
                "historical_compatible_rr_mae",
            ],
        )
        writer.writeheader()
        for label, model in output["models"].items():
            writer.writerow(
                {
                    "model": label,
                    "direct_nnt_valid_n": model["strategies"]["direct_nnt"]["n_valid"],
                    "tier_accuracy": model["strategies"]["direct_nnt"]["tier_accuracy"],
                    "direct_nnt_arr_mae": model["strategies"]["direct_nnt"]["arr_mae"],
                    "direct_arr_arr_mae": model["strategies"]["direct_arr"]["arr_mae"],
                    "decomposed_arr_mae": model["strategies"]["decomposed"]["arr_mae"],
                    "decomposed_vs_direct_nnt": model["comparisons"]["decomposed_vs_direct_nnt"]["relative_improvement"],
                    "component_n": model["components"]["n_component_pairs"],
                    "ber_mae": model["components"]["ber_mae"],
                    "rr_mae": model["components"]["rr_mae"],
                    "native_scale_rr_to_ber_ratio": model["components"]["native_scale_rr_to_ber_ratio"],
                    "arr_scale_rr_to_ber_ratio": model["components"]["comparable_181_pair_weights"]["rr_to_ber_ratio"],
                    "historical_compatible_ber_n": model["historical_scorecard_compatible_components"]["n_ber"],
                    "historical_compatible_ber_mae": model["historical_scorecard_compatible_components"]["ber_mae"],
                    "historical_compatible_rr_n": model["historical_scorecard_compatible_components"]["n_rr"],
                    "historical_compatible_rr_mae": model["historical_scorecard_compatible_components"]["rr_mae"],
                }
            )
    print(table_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
