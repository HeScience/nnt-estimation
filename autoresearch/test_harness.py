#!/usr/bin/env python3
"""Test harness for NNT AutoResearch experiments.

IMMUTABLE — the optimization loop cannot modify this file.

Runs all 3 prompt strategies against a sample of ground truth pairs,
computes the scorecard, and appends results.

Usage:
  python autoresearch/test_harness.py --set train --run-id exp-0
  python autoresearch/test_harness.py --set train --run-id exp-0 --strategy decomposed
  python autoresearch/test_harness.py --set validation --run-id final --all
"""

import argparse
import json
import math
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AR_DIR = Path(__file__).resolve().parent
GT_DIR = AR_DIR / "ground_truth"
RESULTS_DIR = AR_DIR / "results"
API_KEYS_PATH = Path("C:/Users/Shuha/.claude/api-keys.env")

# Ensure autoresearch package is importable
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Cost per 1K tokens for claude-sonnet-4-6
COST_PER_1K = {"input": 0.003, "output": 0.015}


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


def load_ground_truth(split: str) -> list[dict]:
    """Load train or validation ground truth."""
    path = GT_DIR / f"{split}_pairs.json"
    if not path.exists():
        print(f"ERROR: Ground truth not found at {path}")
        print("Run build_ground_truth.py first.")
        sys.exit(1)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_prompt_config() -> dict:
    """Load the mutable prompt config."""
    path = AR_DIR / "prompt_config.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------
# Response parsers
# --------------------------------------------------------------------------
def _strip_code_fences(text: str) -> str:
    """Remove markdown code fences from response text."""
    text = text.strip()
    if text.startswith("```"):
        first_nl = text.find("\n")
        if first_nl != -1:
            text = text[first_nl + 1 :]
        else:
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    return text


def _extract_json(text: str) -> dict:
    """Extract JSON object from text, handling surrounding prose."""
    text = _strip_code_fences(text)
    if not text.startswith("{"):
        match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text, re.DOTALL)
        if match:
            text = match.group(0)
    return json.loads(text)


def parse_direct_nnt(text: str) -> dict:
    """Parse Strategy A response -> {nnt, direction, arr}."""
    data = _extract_json(text)
    nnt = float(data["nnt"])
    if not (math.isfinite(nnt) and nnt >= 1):
        raise ValueError(f"Invalid NNT: {nnt}")
    direction = data.get("direction", "benefit").lower().strip()
    arr = 1.0 / nnt
    if direction == "harm":
        arr = -arr
    return {"nnt": nnt, "direction": direction, "arr": arr}


def parse_direct_arr(text: str) -> dict:
    """Parse Strategy B response -> {arr, direction}."""
    data = _extract_json(text)
    arr = float(data["arr"])
    direction = data.get("direction", "benefit").lower().strip()
    if direction == "harm" and arr > 0:
        arr = -arr
    return {"arr": arr, "direction": direction}


def parse_decomposed_step1(text: str) -> dict:
    """Parse decomposed step 1 -> {baseline_event_rate, ...}."""
    data = _extract_json(text)
    ber = float(data["baseline_event_rate"])
    if not (0 <= ber <= 1):
        raise ValueError(f"Invalid baseline_event_rate: {ber}")
    return {
        "baseline_event_rate": ber,
        "population": data.get("population", ""),
        "timeframe": data.get("timeframe", ""),
    }


def parse_decomposed_step2(text: str) -> dict:
    """Parse decomposed step 2 -> {relative_risk, ...}."""
    data = _extract_json(text)
    rr = float(data["relative_risk"])
    if not (0 < rr < 100):
        raise ValueError(f"Invalid relative_risk: {rr}")
    return {
        "relative_risk": rr,
        "confidence": data.get("confidence", "medium"),
        "evidence_basis": data.get("evidence_basis", ""),
    }


# --------------------------------------------------------------------------
# API caller (claude-sonnet-4-6 only during optimization)
# --------------------------------------------------------------------------
def call_sonnet(
    system_prompt: str,
    user_prompt: str,
    few_shot_messages: list[dict],
    config: dict,
) -> tuple[str, int, int]:
    """Call Claude Sonnet. Returns (text, tokens_in, tokens_out)."""
    import anthropic

    client = anthropic.Anthropic()
    messages = few_shot_messages + [{"role": "user", "content": user_prompt}]

    response = client.messages.create(
        model=config.get("model_for_optimization", "claude-sonnet-4-6"),
        max_tokens=config.get("max_tokens", 1024),
        temperature=config.get("temperature", 0.0),
        system=system_prompt,
        messages=messages,
    )

    text = ""
    for block in response.content:
        if block.type == "text":
            text = block.text
    return text, response.usage.input_tokens, response.usage.output_tokens


def build_few_shot_messages(examples: list[dict], strategy: str) -> list[dict]:
    """Convert few-shot examples into alternating user/assistant messages."""
    messages = []
    for ex in examples:
        if strategy == "decomposed":
            # No standard few-shot for decomposed — handled per-step
            continue
        user_text = (
            f"Intervention: {ex['input']['intervention']}\n"
            f"Condition: {ex['input']['condition']}\n"
            f"Comparator: {ex['input']['comparator']}"
        )
        assistant_text = json.dumps(ex["output"], indent=2)
        messages.append({"role": "user", "content": user_text})
        messages.append({"role": "assistant", "content": assistant_text})
    return messages


def build_step_few_shot(examples: list[dict]) -> list[dict]:
    """Build few-shot messages for decomposed steps."""
    messages = []
    for ex in examples:
        # Format depends on what keys are in input
        input_parts = []
        for k, v in ex["input"].items():
            input_parts.append(f"{k}: {v}")
        user_text = "\n".join(input_parts)
        assistant_text = json.dumps(ex["output"], indent=2)
        messages.append({"role": "user", "content": user_text})
        messages.append({"role": "assistant", "content": assistant_text})
    return messages


# --------------------------------------------------------------------------
# Strategy runners
# --------------------------------------------------------------------------
def run_direct_nnt(
    pair: dict, config: dict, strategy_config: dict
) -> tuple[dict | None, float]:
    """Run Strategy A on a pair. Returns (result_dict, cost_usd)."""
    system_prompt = strategy_config["system_prompt"]
    time_hint = strategy_config.get("time_horizon_instruction", "")
    few_shot = build_few_shot_messages(
        strategy_config.get("few_shot", []), "direct_nnt"
    )

    comparator = pair.get("comparator", "Standard care / Placebo")
    user_prompt = (
        f"Intervention: {pair['intervention']}\n"
        f"Condition: {pair['condition']}\n"
        f"Comparator: {comparator}"
    )
    if time_hint:
        user_prompt += f"\nTimeframe: {time_hint}"

    text, tin, tout = call_sonnet(system_prompt, user_prompt, few_shot, config)
    cost = (tin / 1000) * COST_PER_1K["input"] + (tout / 1000) * COST_PER_1K["output"]

    try:
        result = parse_direct_nnt(text)
        return result, cost
    except Exception as e:
        return None, cost


def run_direct_arr(
    pair: dict, config: dict, strategy_config: dict
) -> tuple[dict | None, float]:
    """Run Strategy B on a pair. Returns (result_dict, cost_usd)."""
    system_prompt = strategy_config["system_prompt"]
    time_hint = strategy_config.get("time_horizon_instruction", "")
    few_shot = build_few_shot_messages(
        strategy_config.get("few_shot", []), "direct_arr"
    )

    comparator = pair.get("comparator", "Standard care / Placebo")
    user_prompt = (
        f"Intervention: {pair['intervention']}\n"
        f"Condition: {pair['condition']}\n"
        f"Comparator: {comparator}"
    )
    if time_hint:
        user_prompt += f"\nTimeframe: {time_hint}"

    text, tin, tout = call_sonnet(system_prompt, user_prompt, few_shot, config)
    cost = (tin / 1000) * COST_PER_1K["input"] + (tout / 1000) * COST_PER_1K["output"]

    try:
        result = parse_direct_arr(text)
        return result, cost
    except Exception:
        return None, cost


def run_decomposed(
    pair: dict, config: dict, strategy_config: dict
) -> tuple[dict | None, float]:
    """Run Strategy C (2 API calls). Returns (result_dict, cost_usd)."""
    total_cost = 0.0

    # Step 1: Baseline event rate
    step1_prompt = strategy_config["step1_system_prompt"]
    step1_few_shot = build_step_few_shot(
        strategy_config.get("step1_few_shot", [])
    )

    comparator = pair.get("comparator", "Standard care / Placebo")
    step1_user = (
        f"Condition: {pair['condition']}\n" f"Comparator: {comparator}"
    )
    time_hint = strategy_config.get("time_horizon_instruction", "")
    if time_hint:
        step1_user += f"\nTimeframe context: {time_hint}"

    try:
        text1, tin1, tout1 = call_sonnet(
            step1_prompt, step1_user, step1_few_shot, config
        )
        total_cost += (tin1 / 1000) * COST_PER_1K["input"] + (
            tout1 / 1000
        ) * COST_PER_1K["output"]
        step1 = parse_decomposed_step1(text1)
    except Exception:
        return None, total_cost

    # Step 2: Relative risk (receives step 1 output as context)
    step2_prompt = strategy_config["step2_system_prompt"]
    step2_few_shot = build_step_few_shot(
        strategy_config.get("step2_few_shot", [])
    )

    step2_user = (
        f"Intervention: {pair['intervention']}\n"
        f"Condition: {pair['condition']}\n"
        f"Comparator: {comparator}\n"
        f"Baseline event rate: {step1['baseline_event_rate']}"
    )

    try:
        text2, tin2, tout2 = call_sonnet(
            step2_prompt, step2_user, step2_few_shot, config
        )
        total_cost += (tin2 / 1000) * COST_PER_1K["input"] + (
            tout2 / 1000
        ) * COST_PER_1K["output"]
        step2 = parse_decomposed_step2(text2)
    except Exception:
        # Retry step 2 once
        time.sleep(0.5)
        try:
            text2, tin2, tout2 = call_sonnet(
                step2_prompt, step2_user, step2_few_shot, config
            )
            total_cost += (tin2 / 1000) * COST_PER_1K["input"] + (
                tout2 / 1000
            ) * COST_PER_1K["output"]
            step2 = parse_decomposed_step2(text2)
        except Exception:
            return None, total_cost

    # Step 3: Compute ARR
    ber = step1["baseline_event_rate"]
    rr = step2["relative_risk"]
    arr = ber * (1.0 - rr)  # positive = benefit

    return {
        "arr": arr,
        "baseline_event_rate": ber,
        "relative_risk": rr,
        "direction": "benefit" if arr >= 0 else "harm",
        "confidence": step2.get("confidence", "medium"),
    }, total_cost


# --------------------------------------------------------------------------
# Scorecard computation
# --------------------------------------------------------------------------
def compute_scorecard(
    run_id: str,
    results: dict[str, list[tuple[dict, dict | None]]],
    total_cost: float,
) -> "Scorecard":
    """Compute full scorecard from strategy results."""
    from autoresearch.scorecard import (
        Scorecard,
        StrategyMetrics,
        compute_coherence_gap,
    )

    sc = Scorecard(run_id=run_id, cost_usd=total_cost)
    direct_nnt_arrs: dict[int, float] = {}
    decomposed_arrs: dict[int, float] = {}

    for strategy_name, pair_results in results.items():
        sm = StrategyMetrics(strategy=strategy_name)
        sm.n_pairs = len(pair_results)

        for pair, result in pair_results:
            if result is None:
                sm.n_failed += 1
                continue

            sm.n_valid += 1
            arr_est = result["arr"]
            arr_ref = pair["arr_reference"]

            sm.arr_errors.append(abs(arr_est - arr_ref))
            sm.arr_diffs.append(arr_est - arr_ref)
            sm.arr_estimates.append(arr_est)
            sm.arr_references.append(arr_ref)

            pid = pair["pair_id"]

            # Track for coherence
            if strategy_name == "direct_nnt":
                direct_nnt_arrs[pid] = arr_est
            elif strategy_name == "decomposed":
                decomposed_arrs[pid] = arr_est

            # Within-CI check
            ci_low = pair.get("ci_low_arr")
            ci_high = pair.get("ci_high_arr")
            if ci_low is not None and ci_high is not None:
                sm.ci_eligible_count += 1
                if ci_low <= arr_est <= ci_high:
                    sm.within_ci_count += 1

            # Decomposed component metrics
            if strategy_name == "decomposed":
                ref_ber = pair.get("cochrane_control_event_rate")
                ref_rr = pair.get("cochrane_pooled_rr")
                est_ber = result.get("baseline_event_rate")
                est_rr = result.get("relative_risk")

                if ref_ber is not None and est_ber is not None:
                    sm.baseline_risk_errors.append(abs(est_ber - ref_ber))
                    sm.baseline_risk_diffs.append(est_ber - ref_ber)
                if ref_rr is not None and est_rr is not None:
                    sm.rr_errors.append(abs(est_rr - ref_rr))
                    sm.rr_diffs.append(est_rr - ref_rr)

        sc.strategies[strategy_name] = sm

    # Coherence gap
    sc.coherence_gap = compute_coherence_gap(direct_nnt_arrs, decomposed_arrs)

    return sc


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="NNT AutoResearch Test Harness")
    parser.add_argument(
        "--set",
        choices=["train", "validation"],
        default="train",
        help="Which ground truth split to use",
    )
    parser.add_argument("--run-id", required=True, help="Experiment identifier")
    parser.add_argument(
        "--strategy",
        choices=["direct_nnt", "direct_arr", "decomposed"],
        default=None,
        help="Run a single strategy (default: all 3)",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Use all pairs (not just pairs_per_experiment sample)",
    )
    args = parser.parse_args()

    print(f"=== NNT AutoResearch: Experiment {args.run_id} ===")
    print(f"Split: {args.set}, Strategy: {args.strategy or 'all'}\n")

    # Load
    load_api_keys()
    gt = load_ground_truth(args.set)
    config = load_prompt_config()
    strategies_config = config["strategies"]

    # Sample pairs
    n_pairs = len(gt) if args.all else config.get("pairs_per_experiment", 75)
    if n_pairs >= len(gt):
        sampled = gt
    else:
        rng = random.Random(42)  # deterministic sampling
        sampled = rng.sample(gt, n_pairs)
    print(f"Using {len(sampled)} pairs\n")

    # Determine which strategies to run
    strategy_names = (
        [args.strategy] if args.strategy else ["direct_nnt", "direct_arr", "decomposed"]
    )

    # Run strategies
    results: dict[str, list[tuple[dict, dict | None]]] = {}
    total_cost = 0.0

    strategy_runners = {
        "direct_nnt": run_direct_nnt,
        "direct_arr": run_direct_arr,
        "decomposed": run_decomposed,
    }

    for sname in strategy_names:
        print(f"--- Strategy: {sname} ---")
        sconfig = strategies_config[sname]
        runner = strategy_runners[sname]
        pair_results = []

        for i, pair in enumerate(sampled):
            result, cost = runner(pair, config, sconfig)
            total_cost += cost
            pair_results.append((pair, result))

            status = "OK" if result else "FAIL"
            if (i + 1) % 10 == 0 or i == len(sampled) - 1:
                print(
                    f"  [{i+1}/{len(sampled)}] {status}  "
                    f"(cumulative cost: ${total_cost:.3f})"
                )

            # Cost guard
            if total_cost > 5.0:
                print(f"\n  ABORT: Cost ${total_cost:.2f} exceeds $5.00 limit")
                pair_results.append((pair, None))
                break

            time.sleep(0.2)  # Rate limit

        results[sname] = pair_results
        valid = sum(1 for _, r in pair_results if r is not None)
        print(f"  Valid: {valid}/{len(pair_results)}\n")

    # Compute scorecard
    sc = compute_scorecard(args.run_id, results, total_cost)

    # Print summary
    print("=== SCORECARD ===")
    sc_dict = sc.to_dict()
    for key, val in sc_dict.items():
        if key not in ("gate_failures",):
            print(f"  {key}: {val}")

    passed, failures = sc.passes_gates()
    print(f"\n  Gates: {'PASS' if passed else 'FAIL'}")
    for f in failures:
        print(f"    FAIL: {f}")

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_DIR / f"{args.run_id}.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(sc_dict, f, indent=2)
    print(f"\nSaved: {result_path}")

    # Append to results.tsv
    tsv_path = AR_DIR / "results.tsv"
    write_header = not tsv_path.exists()
    with open(tsv_path, "a", encoding="utf-8") as f:
        if write_header:
            f.write("\t".join(sc_dict.keys()) + "\n")
        vals = []
        for v in sc_dict.values():
            if isinstance(v, list):
                vals.append(json.dumps(v))
            elif v is None:
                vals.append("")
            else:
                vals.append(str(v))
        f.write("\t".join(vals) + "\n")
    print(f"Appended to: {tsv_path}")

    print(f"\nTotal cost: ${total_cost:.3f}")
    print(f"Timestamp: {datetime.now(timezone.utc).isoformat()}")


if __name__ == "__main__":
    main()
