#!/usr/bin/env python3
"""Multi-model wrapper for NNT AutoResearch test harness.

Extends the frozen test_harness.py to support GPT-5, GPT-4o, and Gemini 2.5 Pro
by replacing the call_sonnet() caller with a model-routing dispatcher.

Usage:
  python autoresearch/multi_model.py --model gpt-5 --set train --pairs 10 --run-id smoke-gpt5
  python autoresearch/multi_model.py --model gpt-4o --set validation --run-id gpt4o-val
  python autoresearch/multi_model.py --model gemini-2.5-pro --set train --run-id gemini25-train
"""

import argparse
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AR_DIR = Path(__file__).resolve().parent
API_KEYS_PATH = Path("C:/Users/Shuha/.claude/api-keys.env")

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import shared functions from test_harness (parsers, scorecard, ground truth)
from autoresearch.test_harness import (
    load_api_keys,
    load_ground_truth,
    load_prompt_config,
    parse_direct_nnt,
    parse_direct_arr,
    parse_decomposed_step1,
    parse_decomposed_step2,
    build_few_shot_messages,
    build_step_few_shot,
    compute_scorecard,
    RESULTS_DIR,
)

# --------------------------------------------------------------------------
# Model registry — cost per 1K tokens
# --------------------------------------------------------------------------
MODEL_REGISTRY = {
    "claude-sonnet-4-6": {
        "vendor": "anthropic",
        "model_type": "standard",
        "cost_per_1k": {"input": 0.003, "output": 0.015},
    },
    "gpt-5": {
        "vendor": "openai",
        "model_type": "reasoning",
        "cost_per_1k": {"input": 0.003, "output": 0.015},  # estimated
    },
    "gpt-4o": {
        "vendor": "openai",
        "model_type": "standard",
        "cost_per_1k": {"input": 0.0025, "output": 0.01},
    },
    "gemini-2.5-pro": {
        "vendor": "google",
        "model_type": "reasoning",
        "cost_per_1k": {"input": 0.00125, "output": 0.01},
    },
}

# --------------------------------------------------------------------------
# API callers (adapted from scripts/06_llm_estimate.py)
# --------------------------------------------------------------------------
def call_anthropic(
    model: str, system_prompt: str, user_prompt: str, few_shot_messages: list[dict]
) -> tuple[str, int, int]:
    """Call Anthropic API. Returns (text, tokens_in, tokens_out)."""
    import anthropic

    client = anthropic.Anthropic()
    messages = few_shot_messages + [{"role": "user", "content": user_prompt}]
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        temperature=0.0,
        system=system_prompt,
        messages=messages,
    )
    text = ""
    for block in response.content:
        if block.type == "text":
            text = block.text
    return text, response.usage.input_tokens, response.usage.output_tokens


def call_openai(
    model: str,
    system_prompt: str,
    user_prompt: str,
    few_shot_messages: list[dict],
    model_type: str,
) -> tuple[str, int, int]:
    """Call OpenAI API. Returns (text, tokens_in, tokens_out)."""
    from openai import OpenAI

    client = OpenAI(timeout=120.0)

    if model_type == "reasoning":
        messages = [{"role": "developer", "content": system_prompt}]
        messages.extend(few_shot_messages)
        messages.append({"role": "user", "content": user_prompt})
        try:
            response = client.chat.completions.create(
                model=model, messages=messages, reasoning_effort="medium"
            )
        except Exception as e:
            if "reasoning_effort" in str(e).lower() or "parameter" in str(e).lower():
                response = client.chat.completions.create(
                    model=model, messages=messages, max_completion_tokens=1024
                )
            else:
                raise
    else:
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(few_shot_messages)
        messages.append({"role": "user", "content": user_prompt})
        response = client.chat.completions.create(
            model=model, messages=messages, temperature=0.0, max_tokens=1024
        )

    text = response.choices[0].message.content or ""
    tokens_in = response.usage.prompt_tokens if response.usage else 0
    tokens_out = response.usage.completion_tokens if response.usage else 0
    return text, tokens_in, tokens_out


def call_google(
    model: str, system_prompt: str, user_prompt: str, few_shot_messages: list[dict]
) -> tuple[str, int, int]:
    """Call Google Gemini API via google-genai SDK. Returns (text, tokens_in, tokens_out)."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GOOGLE_AI_API_KEY"])

    # Build contents: few-shot history + user prompt
    contents = []
    for msg in few_shot_messages:
        role = "model" if msg["role"] == "assistant" else "user"
        contents.append(types.Content(role=role, parts=[types.Part(text=msg["content"])]))
    contents.append(types.Content(role="user", parts=[types.Part(text=user_prompt)]))

    # Gemini 2.5 Pro is a reasoning model — thinking tokens consume max_output_tokens,
    # so we need a larger budget. Also skip response_mime_type for reasoning models
    # as it can conflict with the thinking output format.
    is_reasoning = MODEL_REGISTRY.get(model, {}).get("model_type") == "reasoning"
    config_kwargs = {
        "system_instruction": system_prompt,
        "max_output_tokens": 8192 if is_reasoning else 1024,
    }
    if not is_reasoning:
        config_kwargs["temperature"] = 0.0
        config_kwargs["response_mime_type"] = "application/json"

    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(**config_kwargs),
    )

    text = response.text or ""

    tokens_in = 0
    tokens_out = 0
    if hasattr(response, "usage_metadata") and response.usage_metadata:
        tokens_in = getattr(response.usage_metadata, "prompt_token_count", 0) or 0
        tokens_out = (
            getattr(response.usage_metadata, "candidates_token_count", 0) or 0
        )
    if tokens_in == 0:
        total_text = (
            system_prompt
            + " ".join(m["content"] for m in few_shot_messages)
            + user_prompt
        )
        tokens_in = int(len(total_text.split()) * 1.3)
    if tokens_out == 0:
        tokens_out = int(len(text.split()) * 1.3)

    return text, tokens_in, tokens_out


# --------------------------------------------------------------------------
# Unified caller
# --------------------------------------------------------------------------
def call_model(
    model_name: str, system_prompt: str, user_prompt: str, few_shot_messages: list[dict]
) -> tuple[str, int, int]:
    """Route to the correct vendor API."""
    info = MODEL_REGISTRY[model_name]
    vendor = info["vendor"]
    model_type = info["model_type"]

    if vendor == "anthropic":
        return call_anthropic(model_name, system_prompt, user_prompt, few_shot_messages)
    elif vendor == "openai":
        return call_openai(
            model_name, system_prompt, user_prompt, few_shot_messages, model_type
        )
    elif vendor == "google":
        return call_google(model_name, system_prompt, user_prompt, few_shot_messages)
    else:
        raise ValueError(f"Unknown vendor: {vendor}")


def compute_cost(tokens_in: int, tokens_out: int, model_name: str) -> float:
    """Compute cost in USD from token counts."""
    rates = MODEL_REGISTRY[model_name]["cost_per_1k"]
    return (tokens_in / 1000) * rates["input"] + (tokens_out / 1000) * rates["output"]


# --------------------------------------------------------------------------
# Strategy runners (mirror test_harness but use call_model)
# --------------------------------------------------------------------------
def run_direct_nnt(
    pair: dict, config: dict, strategy_config: dict, model_name: str
) -> tuple[dict | None, float]:
    system_prompt = strategy_config["system_prompt"]
    time_hint = strategy_config.get("time_horizon_instruction", "")
    few_shot = build_few_shot_messages(strategy_config.get("few_shot", []), "direct_nnt")

    comparator = pair.get("comparator", "Standard care / Placebo")
    user_prompt = (
        f"Intervention: {pair['intervention']}\n"
        f"Condition: {pair['condition']}\n"
        f"Comparator: {comparator}"
    )
    if time_hint:
        user_prompt += f"\nTimeframe: {time_hint}"

    text, tin, tout = call_model(model_name, system_prompt, user_prompt, few_shot)
    cost = compute_cost(tin, tout, model_name)

    try:
        return parse_direct_nnt(text), cost
    except Exception:
        return None, cost


def run_direct_arr(
    pair: dict, config: dict, strategy_config: dict, model_name: str
) -> tuple[dict | None, float]:
    system_prompt = strategy_config["system_prompt"]
    time_hint = strategy_config.get("time_horizon_instruction", "")
    few_shot = build_few_shot_messages(strategy_config.get("few_shot", []), "direct_arr")

    comparator = pair.get("comparator", "Standard care / Placebo")
    user_prompt = (
        f"Intervention: {pair['intervention']}\n"
        f"Condition: {pair['condition']}\n"
        f"Comparator: {comparator}"
    )
    if time_hint:
        user_prompt += f"\nTimeframe: {time_hint}"

    text, tin, tout = call_model(model_name, system_prompt, user_prompt, few_shot)
    cost = compute_cost(tin, tout, model_name)

    try:
        return parse_direct_arr(text), cost
    except Exception:
        return None, cost


def run_decomposed(
    pair: dict, config: dict, strategy_config: dict, model_name: str
) -> tuple[dict | None, float]:
    total_cost = 0.0

    # Step 1: Baseline event rate
    step1_prompt = strategy_config["step1_system_prompt"]
    step1_few_shot = build_step_few_shot(strategy_config.get("step1_few_shot", []))
    comparator = pair.get("comparator", "Standard care / Placebo")
    step1_user = f"Condition: {pair['condition']}\nComparator: {comparator}"
    time_hint = strategy_config.get("time_horizon_instruction", "")
    if time_hint:
        step1_user += f"\nTimeframe context: {time_hint}"

    try:
        text1, tin1, tout1 = call_model(
            model_name, step1_prompt, step1_user, step1_few_shot
        )
        total_cost += compute_cost(tin1, tout1, model_name)
        step1 = parse_decomposed_step1(text1)
    except Exception:
        return None, total_cost

    # Step 2: Relative risk
    step2_prompt = strategy_config["step2_system_prompt"]
    step2_few_shot = build_step_few_shot(strategy_config.get("step2_few_shot", []))
    step2_user = (
        f"Intervention: {pair['intervention']}\n"
        f"Condition: {pair['condition']}\n"
        f"Comparator: {comparator}\n"
        f"Baseline event rate: {step1['baseline_event_rate']}"
    )

    try:
        text2, tin2, tout2 = call_model(
            model_name, step2_prompt, step2_user, step2_few_shot
        )
        total_cost += compute_cost(tin2, tout2, model_name)
        step2 = parse_decomposed_step2(text2)
    except Exception:
        # Retry once
        time.sleep(0.5)
        try:
            text2, tin2, tout2 = call_model(
                model_name, step2_prompt, step2_user, step2_few_shot
            )
            total_cost += compute_cost(tin2, tout2, model_name)
            step2 = parse_decomposed_step2(text2)
        except Exception:
            return None, total_cost

    # Step 3: Compute ARR
    ber = step1["baseline_event_rate"]
    rr = step2["relative_risk"]
    arr = ber * (1.0 - rr)

    return {
        "arr": arr,
        "baseline_event_rate": ber,
        "relative_risk": rr,
        "direction": "benefit" if arr >= 0 else "harm",
        "confidence": step2.get("confidence", "medium"),
    }, total_cost


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Multi-model NNT AutoResearch")
    parser.add_argument(
        "--model",
        required=True,
        choices=list(MODEL_REGISTRY.keys()),
        help="Model to use",
    )
    parser.add_argument(
        "--set", choices=["train", "validation"], default="train", help="Data split"
    )
    parser.add_argument("--run-id", required=True, help="Experiment identifier")
    parser.add_argument(
        "--pairs", type=int, default=None, help="Number of pairs (default: all)"
    )
    parser.add_argument(
        "--strategy",
        choices=["direct_nnt", "direct_arr", "decomposed"],
        default=None,
        help="Single strategy (default: all 3)",
    )
    args = parser.parse_args()

    print(f"=== Multi-Model NNT: {args.run_id} ===")
    print(f"Model: {args.model}, Split: {args.set}, Strategy: {args.strategy or 'all'}\n")

    load_api_keys()
    gt = load_ground_truth(args.set)
    config = load_prompt_config()
    strategies_config = config["strategies"]

    # Sample pairs
    if args.pairs and args.pairs < len(gt):
        rng = random.Random(42)
        sampled = rng.sample(gt, args.pairs)
    else:
        sampled = gt
    print(f"Using {len(sampled)} pairs\n")

    strategy_names = (
        [args.strategy] if args.strategy else ["direct_nnt", "direct_arr", "decomposed"]
    )

    runners = {
        "direct_nnt": run_direct_nnt,
        "direct_arr": run_direct_arr,
        "decomposed": run_decomposed,
    }

    results: dict[str, list[tuple[dict, dict | None]]] = {}
    total_cost = 0.0

    for sname in strategy_names:
        print(f"--- Strategy: {sname} ---")
        sconfig = strategies_config[sname]
        runner = runners[sname]
        pair_results = []

        for i, pair in enumerate(sampled):
            result, cost = runner(pair, config, sconfig, args.model)
            total_cost += cost
            pair_results.append((pair, result))

            status = "OK" if result else "FAIL"
            if (i + 1) % 10 == 0 or i == len(sampled) - 1:
                print(
                    f"  [{i+1}/{len(sampled)}] {status}  "
                    f"(cumulative cost: ${total_cost:.3f})"
                )

            # Cost guard (higher for multi-model — full runs are expensive)
            if total_cost > 25.0:
                print(f"\n  ABORT: Cost ${total_cost:.2f} exceeds $25.00 limit")
                break

            time.sleep(0.2)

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

    # Append to results.tsv (include model name in run_id)
    tsv_path = AR_DIR / "results.tsv"
    with open(tsv_path, "a", encoding="utf-8") as f:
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
    print(f"Model: {args.model}")
    print(f"Timestamp: {datetime.now(timezone.utc).isoformat()}")


if __name__ == "__main__":
    main()
