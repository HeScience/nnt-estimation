#!/usr/bin/env python3
"""Generate publication-ready comparison tables from AutoResearch results.

Reads the scorecard JSON from a specified experiment and produces:
1. Strategy comparison table (CSV + console markdown)
2. Decomposed component accuracy table
3. Internal coherence table
4. Within-CI agreement table

Usage:
  python autoresearch/generate_tables.py --run-id final-val
  python autoresearch/generate_tables.py --run-id exp-0  # for quick check
"""

import argparse
import json
import sys
from pathlib import Path

AR_DIR = Path(__file__).resolve().parent
RESULTS_DIR = AR_DIR / "results"
TABLES_DIR = AR_DIR / "tables"


def load_scorecard(run_id: str) -> dict:
    """Load scorecard JSON for a given run."""
    path = RESULTS_DIR / f"{run_id}.json"
    if not path.exists():
        print(f"ERROR: Scorecard not found: {path}")
        sys.exit(1)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fmt(val, decimals=4):
    """Format a value for display."""
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:.{decimals}f}"
    return str(val)


def generate_strategy_comparison(sc: dict) -> str:
    """Table 1: Strategy Comparison."""
    strategies = ["direct_nnt", "direct_arr", "decomposed"]
    metrics = [
        ("N valid", "n_valid", 0),
        ("Valid rate", "valid_rate", 2),
        ("Mean ARR error", "mean_arr_error", 4),
        ("ARR bias", "arr_bias", 4),
        ("ARR SD", "arr_sd", 4),
        ("LoA width", "loa_width", 4),
        ("CCC", "ccc", 3),
        ("Within-CI rate", "within_ci_rate", 3),
    ]

    lines = ["| Metric | Direct NNT | Direct ARR | Decomposed |"]
    lines.append("|--------|-----------|-----------|------------|")
    for label, key, dec in metrics:
        row = [label]
        for s in strategies:
            val = sc.get(f"{s}_{key}")
            row.append(fmt(val, dec))
        lines.append("| " + " | ".join(row) + " |")

    # Add coherence gap and strategy improvement
    lines.append(f"| Coherence gap | — | — | {fmt(sc.get('coherence_gap'), 4)} |")
    for s in ["direct_arr", "decomposed"]:
        imp = sc.get(f"{s}_improvement")
        lines.append(
            f"| Improvement vs NNT ({s.replace('_', ' ')}) | — | "
            + (fmt(imp, 3) if s == "direct_arr" else "— | " + fmt(imp, 3))
            + " |"
        )

    return "\n".join(lines)


def generate_component_accuracy(sc: dict) -> str:
    """Table 2: Decomposed Component Accuracy (Cochrane subset)."""
    lines = ["| Component | Mean error | Bias |"]
    lines.append("|-----------|-----------|------|")

    ber_err = sc.get("decomposed_mean_ber_error")
    ber_bias = sc.get("decomposed_ber_bias")
    rr_err = sc.get("decomposed_mean_rr_error")

    lines.append(f"| Baseline event rate | {fmt(ber_err)} | {fmt(ber_bias)} |")
    lines.append(f"| Relative risk | {fmt(rr_err)} | — |")
    lines.append(
        f"| Computed ARR (from components) | {fmt(sc.get('decomposed_mean_arr_error'))} | {fmt(sc.get('decomposed_arr_bias'))} |"
    )
    lines.append(
        f"| Direct ARR (same pairs) | {fmt(sc.get('direct_arr_mean_arr_error'))} | {fmt(sc.get('direct_arr_arr_bias'))} |"
    )

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    sc = load_scorecard(args.run_id)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Tables for {args.run_id} ===\n")

    # Table 1
    t1 = generate_strategy_comparison(sc)
    print("### Strategy Comparison\n")
    print(t1)
    with open(TABLES_DIR / f"{args.run_id}_strategy_comparison.md", "w") as f:
        f.write(t1)

    print()

    # Table 2
    t2 = generate_component_accuracy(sc)
    print("### Decomposed Component Accuracy\n")
    print(t2)
    with open(TABLES_DIR / f"{args.run_id}_component_accuracy.md", "w") as f:
        f.write(t2)

    # Save combined JSON for easy consumption
    with open(TABLES_DIR / f"{args.run_id}_all.json", "w") as f:
        json.dump(sc, f, indent=2)

    print(f"\nTables saved to {TABLES_DIR}/")


if __name__ == "__main__":
    main()
