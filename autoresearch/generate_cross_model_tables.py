#!/usr/bin/env python3
"""Generate cross-model comparison tables for the NEJM AI paper.

Reads scorecard JSONs from multiple model runs and produces:
1. Cross-model strategy comparison (validation set)
2. Cross-model decomposed component accuracy
3. Decomposition advantage consistency check
4. Optimization loop summary (Claude only)

Usage:
  python autoresearch/generate_cross_model_tables.py
"""

import json
from pathlib import Path

AR_DIR = Path(__file__).resolve().parent
RESULTS_DIR = AR_DIR / "results"
TABLES_DIR = AR_DIR / "tables"

# Model run IDs — validation set results
VALIDATION_RUNS = {
    "Claude Sonnet 4.6": "final-val",
    "GPT-4o": "gpt4o-val",
    "GPT-5": "gpt5-val",
    "Gemini 2.5 Pro": "gemini25-val",
}

# Training set results (for supplementary)
TRAIN_RUNS = {
    "Claude Sonnet 4.6 (exp-6)": "exp-6",
    "GPT-4o": "gpt4o-train",
    "GPT-5": "gpt5-train",
    "Gemini 2.5 Pro": "gemini25-train",
}


def load_scorecard(run_id: str) -> dict | None:
    path = RESULTS_DIR / f"{run_id}.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fmt(val, decimals=4):
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:.{decimals}f}"
    return str(val)


def generate_cross_model_validation() -> str:
    """Table: Cross-model comparison on validation set."""
    lines = []
    lines.append("# Cross-Model Comparison — Validation Set (165 pairs)\n")

    # Header
    models_available = []
    scorecards = {}
    for model_name, run_id in VALIDATION_RUNS.items():
        sc = load_scorecard(run_id)
        if sc:
            models_available.append(model_name)
            scorecards[model_name] = sc

    if not models_available:
        return "No validation results found."

    header = "| Metric | " + " | ".join(models_available) + " |"
    sep = "|--------|" + "|".join(["--------"] * len(models_available)) + "|"
    lines.append(header)
    lines.append(sep)

    metrics = [
        ("Direct NNT MAE", "direct_nnt_mean_arr_error", 4),
        ("Direct NNT bias", "direct_nnt_arr_bias", 4),
        ("Direct NNT CCC", "direct_nnt_ccc", 3),
        ("Direct ARR MAE", "direct_arr_mean_arr_error", 4),
        ("Direct ARR bias", "direct_arr_arr_bias", 4),
        ("Direct ARR CCC", "direct_arr_ccc", 3),
        ("Decomposed MAE", "decomposed_mean_arr_error", 4),
        ("Decomposed bias", "decomposed_arr_bias", 4),
        ("Decomposed CCC", "decomposed_ccc", 3),
        ("Coherence gap", "coherence_gap", 4),
        ("Decomposed improvement", "decomposed_improvement", 3),
        ("Cost (USD)", "cost_usd", 2),
    ]

    for label, key, dec in metrics:
        row = [label]
        for model in models_available:
            val = scorecards[model].get(key)
            row.append(fmt(val, dec))
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def generate_component_comparison() -> str:
    """Table: Decomposed component accuracy across models."""
    lines = []
    lines.append("# Decomposed Component Accuracy — Validation Set\n")

    models_available = []
    scorecards = {}
    for model_name, run_id in VALIDATION_RUNS.items():
        sc = load_scorecard(run_id)
        if sc:
            models_available.append(model_name)
            scorecards[model_name] = sc

    if not models_available:
        return "No validation results found."

    header = "| Component | " + " | ".join(models_available) + " |"
    sep = "|-----------|" + "|".join(["--------"] * len(models_available)) + "|"
    lines.append(header)
    lines.append(sep)

    components = [
        ("BER mean error", "decomposed_mean_ber_error", 4),
        ("BER bias", "decomposed_ber_bias", 4),
        ("RR mean error", "decomposed_mean_rr_error", 4),
        ("ARR mean error", "decomposed_mean_arr_error", 4),
        ("ARR bias", "decomposed_arr_bias", 4),
        ("Valid rate", "decomposed_valid_rate", 2),
    ]

    for label, key, dec in components:
        row = [label]
        for model in models_available:
            val = scorecards[model].get(key)
            row.append(fmt(val, dec))
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)


def generate_decomposition_advantage() -> str:
    """Table: Does every model show decomposed > direct NNT?"""
    lines = []
    lines.append("# Decomposition Advantage — Does it Replicate Across Models?\n")
    lines.append("Key question: decomposed MAE < direct NNT MAE?\n")

    header = "| Model | Direct NNT MAE | Decomposed MAE | Advantage | RR bottleneck? |"
    lines.append(header)
    lines.append("|-------|---------------|----------------|-----------|---------------|")

    for model_name, run_id in VALIDATION_RUNS.items():
        sc = load_scorecard(run_id)
        if not sc:
            continue
        nnt_mae = sc.get("direct_nnt_mean_arr_error")
        dec_mae = sc.get("decomposed_mean_arr_error")
        rr_err = sc.get("decomposed_mean_rr_error")
        ber_err = sc.get("decomposed_mean_ber_error")

        if nnt_mae and dec_mae:
            advantage = "YES" if dec_mae < nnt_mae else "NO"
            delta = f"({(nnt_mae - dec_mae) / nnt_mae * 100:.1f}%)"
        else:
            advantage = "—"
            delta = ""

        rr_bottleneck = "—"
        if rr_err is not None and ber_err is not None:
            rr_bottleneck = "YES" if rr_err > ber_err else "NO"

        lines.append(
            f"| {model_name} | {fmt(nnt_mae, 4)} | {fmt(dec_mae, 4)} "
            f"| {advantage} {delta} | {rr_bottleneck} |"
        )

    return "\n".join(lines)


def generate_optimization_summary() -> str:
    """Table: Optimization loop summary (Claude Sonnet only)."""
    lines = []
    lines.append("# Optimization Loop Summary — Claude Sonnet 4.6\n")
    lines.append("10 experiments on 75 training pairs, best config frozen at exp-6.\n")

    header = "| Experiment | Decomposed MAE | Improvement | Status |"
    lines.append(header)
    lines.append("|------------|---------------|-------------|--------|")

    for i in range(10):
        run_id = f"exp-{i}"
        sc = load_scorecard(run_id)
        if not sc:
            continue
        mae = sc.get("decomposed_mean_arr_error", 0)
        imp = sc.get("decomposed_improvement", 0)
        status = "KEEP" if imp and imp > 0 else "REVERT"
        if i == 6:
            status = "BEST"
        lines.append(f"| {run_id} | {fmt(mae, 4)} | {fmt(imp, 3)} | {status} |")

    return "\n".join(lines)


def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    tables = [
        ("cross_model_validation", generate_cross_model_validation),
        ("cross_model_components", generate_component_comparison),
        ("decomposition_advantage", generate_decomposition_advantage),
        ("optimization_summary", generate_optimization_summary),
    ]

    combined = []
    for name, generator in tables:
        content = generator()
        print(content)
        print()
        combined.append(content)
        with open(TABLES_DIR / f"{name}.md", "w", encoding="utf-8") as f:
            f.write(content)

    # Save combined
    with open(TABLES_DIR / "all_cross_model.md", "w", encoding="utf-8") as f:
        f.write("\n\n---\n\n".join(combined))

    print(f"\nTables saved to {TABLES_DIR}/")


if __name__ == "__main__":
    main()
