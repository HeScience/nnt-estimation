#!/usr/bin/env python3
"""ARR-scale error decomposition — Brian Locke's 1st-order attribution.

Decomposes ARR estimation error into contributions from BER errors and RR errors,
weighted by their respective contributions on the ARR scale:

    ARR_error = (1-RR_real)*BER_error - BER_real*RR_error - RR_error*BER_error

First-order approximation (ignoring cross-term):
    Contribution of BER errors = mean(|1-RR_ref| * |BER_error|)
    Contribution of RR errors  = mean(|BER_ref| * |RR_error|)

Since per-pair estimates from the historical cohort were not saved to disk, we
use the same independence approximation for cross-generation comparability:
    Contribution_BER ~ mean(|1-RR_ref|) * mean_BER_MAE
    Contribution_RR  ~ mean(BER_ref) * mean_RR_MAE

(BER_ref is always in (0,1], so |BER_ref| = BER_ref.)
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GT_DIR = PROJECT_ROOT / "autoresearch" / "ground_truth"
FIGURES_DIR = PROJECT_ROOT / "figures"
TABLES_DIR = PROJECT_ROOT / "manuscript" / "tables"
ANALYSIS_DIR = PROJECT_ROOT / "analysis" / "arr_decomposition"
CURRENT_RESULTS_PATH = (
    PROJECT_ROOT
    / "autoresearch"
    / "current_model_update"
    / "analysis"
    / "current_model_results.json"
)

RR_MAX = 5.0  # exclude RR > 5 as likely extraction errors

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

# BER MAE and RR MAE per model — from autoresearch/results/*.json
# Gemini uses training set because validation had 58% decomposed valid rate.
MODEL_COMPONENT_DATA = {
    "Claude Sonnet 4.6": {
        "split": "validation",
        "ber_mae": 0.243,
        "rr_mae": 0.482,
    },
    "GPT-4o": {
        "split": "validation",
        "ber_mae": 0.232,
        "rr_mae": 0.483,
    },
    "GPT-5": {
        "split": "validation",
        "ber_mae": 0.244,
        "rr_mae": 0.438,
    },
    "Gemini 2.5 Pro": {
        "split": "training",
        "ber_mae": 0.242,
        "rr_mae": 0.776,
    },
}


def add_current_generation_results() -> None:
    """Append the locked current-generation validation cohort when available."""
    if not CURRENT_RESULTS_PATH.exists():
        return
    with open(CURRENT_RESULTS_PATH, encoding="utf-8") as f:
        current = json.load(f)
    for model, result in current["models"].items():
        # Figures 3/4 extend the original scorecard, whose BER and RR errors used
        # separate available-case denominators. Preserve that estimand here; the
        # paired, reference-QC current analysis is reported separately.
        component = result["historical_scorecard_compatible_components"]
        MODEL_COMPONENT_DATA[model] = {
            "split": "current validation",
            "ber_mae": component["ber_mae"],
            "rr_mae": component["rr_mae"],
        }


def load_pairs(split: str) -> list[dict]:
    path = GT_DIR / f"{split}_pairs.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def derive_missing_components(pairs: list[dict]) -> list[dict]:
    """For pairs with only one of BER/RR, derive the other from ARR = BER*(1-RR).

    Skips harm-direction pairs (negative ARR) when deriving BER, since
    BER must be a positive probability.
    """
    out = []
    for p in pairs:
        p = dict(p)  # avoid mutating original
        ber = p.get("cochrane_control_event_rate")
        rr = p.get("cochrane_pooled_rr")
        arr = p.get("arr_reference")
        if arr is None:
            out.append(p)
            continue
        if rr is not None and ber is None and (1 - rr) != 0:
            derived_ber = arr / (1 - rr)
            if 0 < derived_ber <= 1:
                p["cochrane_control_event_rate"] = derived_ber
        elif ber is not None and rr is None and ber > 0:
            p["cochrane_pooled_rr"] = 1 - (arr / ber)
        out.append(p)
    return out


def get_component_pairs(pairs: list[dict]) -> list[dict]:
    """Filter to pairs with both BER and RR reference values.

    Excludes physiologically implausible values:
    - BER outside (0, 1]
    - RR outside (0, RR_MAX) — extreme values suggest extraction error
    """
    return [
        p for p in pairs
        if (ber := p.get("cochrane_control_event_rate")) is not None
        and (rr := p.get("cochrane_pooled_rr")) is not None
        and 0 < ber <= 1
        and 0 < rr < RR_MAX
    ]


def compute_reference_weights(bers: np.ndarray, rrs: np.ndarray) -> dict:
    """Compute mean weights from reference BER and RR distributions."""
    abs_1_minus_rr = np.abs(1 - rrs)
    n = len(bers)

    return {
        "n_pairs": n,
        "ber_mean": float(np.mean(bers)),
        "ber_median": float(np.median(bers)),
        "ber_sd": float(np.std(bers, ddof=1)),
        "ber_range": (float(bers.min()), float(bers.max())),
        "ber_iqr": (float(np.percentile(bers, 25)), float(np.percentile(bers, 75))),
        "rr_mean": float(np.mean(rrs)),
        "rr_median": float(np.median(rrs)),
        "rr_sd": float(np.std(rrs, ddof=1)),
        "rr_range": (float(rrs.min()), float(rrs.max())),
        "rr_iqr": (float(np.percentile(rrs, 25)), float(np.percentile(rrs, 75))),
        # weight_for_ber: scales BER error into ARR error
        "weight_for_ber": float(np.mean(abs_1_minus_rr)),
        # weight_for_rr: scales RR error into ARR error
        "weight_for_rr": float(np.mean(bers)),
    }


def compute_arr_attribution(model_data: dict, weights: dict) -> dict:
    """Compute 1st-order ARR-scale attribution for one model.

    Contribution_BER = mean(|1-RR_ref|) * BER_MAE
    Contribution_RR  = mean(BER_ref) * RR_MAE
    """
    contrib_ber = weights["weight_for_ber"] * model_data["ber_mae"]
    contrib_rr = weights["weight_for_rr"] * model_data["rr_mae"]
    total = contrib_ber + contrib_rr

    return {
        "contrib_ber_arr": contrib_ber,
        "contrib_rr_arr": contrib_rr,
        "total_1st_order": total,
        "pct_ber": contrib_ber / total * 100 if total > 0 else 0,
        "pct_rr": contrib_rr / total * 100 if total > 0 else 0,
        "ratio_rr_to_ber": contrib_rr / contrib_ber if contrib_ber > 0 else float("inf"),
        "raw_rr_ber_ratio": model_data["rr_mae"] / model_data["ber_mae"],
    }


def plot_reference_distributions(
    bers: np.ndarray, rrs: np.ndarray, output_path: Path
):
    """Figure: raw distributions of reference BER and RR values."""
    ber_median = float(np.median(bers))
    rr_median = float(np.median(rrs))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    ax = axes[0]
    ax.hist(bers, bins=30, color="#4C72B0", alpha=0.8, edgecolor="white")
    ax.set_xlabel("Baseline Event Rate (BER)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("Reference BER Distribution", fontsize=12, fontweight="bold")
    ax.axvline(ber_median, color="#C44E52", ls="--", lw=1.5,
               label=f"Median = {ber_median:.2f}")
    ax.legend(fontsize=9)
    ax.set_xlim(0, 1)

    ax = axes[1]
    ax.hist(rrs, bins=30, color="#DD8452", alpha=0.8, edgecolor="white")
    ax.set_xlabel("Relative Risk (RR)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("Reference RR Distribution", fontsize=12, fontweight="bold")
    ax.axvline(rr_median, color="#C44E52", ls="--", lw=1.5,
               label=f"Median = {rr_median:.2f}")
    ax.axvline(1.0, color="gray", ls=":", lw=1, label="RR = 1 (no effect)")
    ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def plot_native_scale_error(output_path: Path):
    """Main Fig 3: native-scale BER vs RR mean absolute error by model.

    Shows the core decomposition finding — BER (prognosis) is estimated more
    accurately than RR (treatment effect) on each component's native scale.
    Gemini values are exploratory training-set results (flagged).
    """
    models = list(MODEL_COMPONENT_DATA.keys())
    ber = [MODEL_COMPONENT_DATA[m]["ber_mae"] for m in models]
    rr = [MODEL_COMPONENT_DATA[m]["rr_mae"] for m in models]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(8, len(models) * 1.35), 5.5))
    ax.bar(x - width/2, ber, width, label="BER error (prognosis)",
           color="#4C72B0", alpha=0.85)
    ax.bar(x + width/2, rr, width, label="RR error (treatment effect)",
           color="#DD8452", alpha=0.85)

    ax.set_ylabel("Mean Absolute Error (native scale)", fontsize=11)
    ax.set_title("Native-Scale Component Error by Model", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    labels = [m + ("\n(exploratory)" if MODEL_COMPONENT_DATA[m]["split"] == "training" else "")
              for m in models]
    ax.set_xticklabels(labels, fontsize=8.5, rotation=18, ha="right")
    ax.legend(fontsize=10)

    for i, m in enumerate(models):
        ratio = MODEL_COMPONENT_DATA[m]["rr_mae"] / MODEL_COMPONENT_DATA[m]["ber_mae"]
        ax.annotate(f"{ratio:.1f}x",
                    xy=(x[i], max(ber[i], rr[i]) + 0.02),
                    ha="center", fontsize=9, fontweight="bold", color="#555")

    ax.set_ylim(0, max(rr) + 0.12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def plot_arr_attribution(attributions: dict, output_path: Path):
    """Bar chart: ARR-scale contributions of BER vs RR errors per model."""
    models = list(attributions.keys())
    ber_contribs = [attributions[m]["contrib_ber_arr"] for m in models]
    rr_contribs = [attributions[m]["contrib_rr_arr"] for m in models]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(8, len(models) * 1.35), 5.5))
    ax.bar(x - width/2, ber_contribs, width, label="BER contribution",
           color="#4C72B0", alpha=0.85)
    ax.bar(x + width/2, rr_contribs, width, label="RR contribution",
           color="#DD8452", alpha=0.85)

    ax.set_ylabel("Contribution to ARR Error", fontsize=11)
    ax.set_title("First-Order ARR Error Attribution", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.5, rotation=18, ha="right")
    ax.legend(fontsize=10)

    for i, m in enumerate(models):
        ratio = attributions[m]["ratio_rr_to_ber"]
        ax.annotate(f"{ratio:.1f}x",
                    xy=(x[i], max(ber_contribs[i], rr_contribs[i]) + 0.005),
                    ha="center", fontsize=9, fontweight="bold", color="#555")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def format_attribution_table(attributions: dict, weights: dict) -> str:
    """Markdown table for manuscript."""
    lines = [
        "### ARR-Scale Error Attribution (First-Order Decomposition)",
        "",
        f"Reference weighting factors (n={weights['n_pairs']} pairs with component ground truth):",
        f"- BER weight = mean(|1 - RR_ref|) = {weights['weight_for_ber']:.3f}",
        f"- RR weight = mean(BER_ref) = {weights['weight_for_rr']:.3f}",
        "",
        "| Model | BER MAE | RR MAE | Raw Ratio | BER->ARR | RR->ARR | ARR Ratio | % BER | % RR |",
        "|-------|---------|--------|-----------|----------|--------|-----------|-------|------|",
    ]

    for model, attr in attributions.items():
        mdata = MODEL_COMPONENT_DATA[model]
        lines.append(
            f"| {model} "
            f"| {mdata['ber_mae']:.3f} "
            f"| {mdata['rr_mae']:.3f} "
            f"| {attr['raw_rr_ber_ratio']:.1f}x "
            f"| {attr['contrib_ber_arr']:.3f} "
            f"| {attr['contrib_rr_arr']:.3f} "
            f"| {attr['ratio_rr_to_ber']:.1f}x "
            f"| {attr['pct_ber']:.0f}% "
            f"| {attr['pct_rr']:.0f}% |"
        )

    lines.append("")
    lines.append("BER->ARR = mean(|1-RR_ref|) x BER MAE; RR->ARR = mean(BER_ref) x RR MAE.")
    lines.append("ARR Ratio = RR->ARR / BER->ARR. Cross-term ignored (first-order approximation).")
    return "\n".join(lines)


def main():
    print("=== ARR-Scale Error Decomposition ===\n")

    add_current_generation_results()

    train = load_pairs("train")
    val = load_pairs("validation")
    all_pairs = derive_missing_components(train + val)
    component_pairs = get_component_pairs(all_pairs)

    print(f"Total pairs: {len(all_pairs)}")
    print(f"Pairs with both BER and RR: {len(component_pairs)}")

    # Extract arrays once for reuse in weights and plotting
    bers = np.array([p["cochrane_control_event_rate"] for p in component_pairs])
    rrs = np.array([p["cochrane_pooled_rr"] for p in component_pairs])

    weights = compute_reference_weights(bers, rrs)
    print(f"\nReference distributions (n={weights['n_pairs']}):")
    print(f"  BER: mean={weights['ber_mean']:.3f}, median={weights['ber_median']:.3f}, "
          f"range=[{weights['ber_range'][0]:.3f}, {weights['ber_range'][1]:.3f}]")
    print(f"  RR:  mean={weights['rr_mean']:.3f}, median={weights['rr_median']:.3f}, "
          f"range=[{weights['rr_range'][0]:.3f}, {weights['rr_range'][1]:.3f}]")
    print(f"\nWeighting factors:")
    print(f"  BER weight (mean |1-RR|): {weights['weight_for_ber']:.3f}")
    print(f"  RR weight (mean BER):     {weights['weight_for_rr']:.3f}")

    attributions = {}
    print(f"\n--- ARR-Scale Attribution ---")
    for model, mdata in MODEL_COMPONENT_DATA.items():
        attr = compute_arr_attribution(mdata, weights)
        attributions[model] = attr
        print(f"\n{model}:")
        print(f"  Raw BER MAE: {mdata['ber_mae']:.3f}, Raw RR MAE: {mdata['rr_mae']:.3f}")
        print(f"  Raw ratio (RR/BER): {attr['raw_rr_ber_ratio']:.1f}x")
        print(f"  BER->ARR contribution: {attr['contrib_ber_arr']:.4f}")
        print(f"  RR->ARR contribution:  {attr['contrib_rr_arr']:.4f}")
        print(f"  ARR-scale ratio (RR/BER): {attr['ratio_rr_to_ber']:.1f}x")
        print(f"  Split: {attr['pct_ber']:.0f}% BER / {attr['pct_rr']:.0f}% RR")

    print("\n--- Generating Figures ---")
    plot_reference_distributions(bers, rrs, FIGURES_DIR / "supp_fig_ber_rr_distributions.png")
    plot_native_scale_error(FIGURES_DIR / "fig_native_scale_error.png")
    plot_arr_attribution(attributions, FIGURES_DIR / "fig_arr_error_attribution.png")

    table_md = format_attribution_table(attributions, weights)
    table_path = TABLES_DIR / "table_arr_attribution.md"
    with open(table_path, "w", encoding="utf-8") as f:
        f.write(table_md)
    print(f"Saved: {table_path}")

    results = {
        "weights": {
            k: v if not isinstance(v, tuple) else list(v)
            for k, v in weights.items()
        },
        "attributions": attributions,
    }
    results_path = ANALYSIS_DIR / "arr_decomposition_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved: {results_path}")

    print("\n=== Done ===")


if __name__ == "__main__":
    main()
