#!/usr/bin/env python3
"""Run the locked current-generation NNT validation cohort.

This runner leaves the historical optimization and multi-model harnesses unchanged.
It writes one durable prediction record per pair and retains raw API responses,
request metadata, returned model identifiers, token counts, failures, and retries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AR_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = AR_DIR / "current_model_update"
RAW_DIR = OUTPUT_DIR / "raw"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
RUN_DIR = OUTPUT_DIR / "runs"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from autoresearch.test_harness import (
    _extract_json,
    build_few_shot_messages,
    build_step_few_shot,
    compute_scorecard,
    load_ground_truth,
    load_prompt_config,
    parse_decomposed_step1,
    parse_direct_arr,
    parse_direct_nnt,
)

API_KEYS_PATH = Path("C:/Users/Shuha/.claude/api-keys.env")


MODEL_REGISTRY = {
    "claude-sonnet-5": {
        "vendor": "anthropic",
        "model_type": "standard",
        "input_usd_per_million": 2.0,
        "output_usd_per_million": 10.0,
    },
    "gpt-5.5-2026-04-23": {
        "vendor": "openai",
        "model_type": "reasoning",
        "input_usd_per_million": 5.0,
        "output_usd_per_million": 30.0,
    },
    "gemini-3.1-pro-preview": {
        "vendor": "google",
        "model_type": "reasoning",
        "input_usd_per_million": 2.0,
        "output_usd_per_million": 12.0,
    },
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_api_keys() -> None:
    """Load shared API keys without relying on the Windows locale encoding."""
    if not API_KEYS_PATH.exists():
        raise FileNotFoundError(f"API keys not found at {API_KEYS_PATH}")
    with API_KEYS_PATH.open(encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if "=" not in line or line.startswith("#"):
                continue
            key, value = line.split("=", 1)
            os.environ[key.strip()] = value.strip().strip('"').strip("'")


def json_default(value: Any) -> str:
    return str(value)


def estimated_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    info = MODEL_REGISTRY[model]
    return (
        tokens_in / 1_000_000 * info["input_usd_per_million"]
        + tokens_out / 1_000_000 * info["output_usd_per_million"]
    )


def call_anthropic(
    model: str,
    system_prompt: str,
    user_prompt: str,
    few_shot_messages: list[dict],
) -> dict:
    import anthropic

    client = anthropic.Anthropic()
    messages = few_shot_messages + [{"role": "user", "content": user_prompt}]
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=system_prompt,
        messages=messages,
    )
    text = "".join(
        block.text for block in response.content if getattr(block, "type", None) == "text"
    )
    return {
        "text": text,
        "tokens_in": response.usage.input_tokens,
        "tokens_out": response.usage.output_tokens,
        "returned_model": getattr(response, "model", None),
        "response_id": getattr(response, "id", None),
    }


def call_openai(
    model: str,
    system_prompt: str,
    user_prompt: str,
    few_shot_messages: list[dict],
) -> dict:
    from openai import OpenAI

    client = OpenAI(timeout=180.0)
    messages = [{"role": "developer", "content": system_prompt}]
    messages.extend(few_shot_messages)
    messages.append({"role": "user", "content": user_prompt})
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        reasoning_effort="medium",
        max_completion_tokens=4096,
    )
    text = response.choices[0].message.content or ""
    usage = response.usage
    return {
        "text": text,
        "tokens_in": usage.prompt_tokens if usage else 0,
        "tokens_out": usage.completion_tokens if usage else 0,
        "returned_model": getattr(response, "model", None),
        "response_id": getattr(response, "id", None),
    }


def call_google(
    model: str,
    system_prompt: str,
    user_prompt: str,
    few_shot_messages: list[dict],
) -> dict:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GOOGLE_AI_API_KEY"])
    contents = []
    for message in few_shot_messages:
        role = "model" if message["role"] == "assistant" else "user"
        contents.append(
            types.Content(role=role, parts=[types.Part(text=message["content"])])
        )
    contents.append(types.Content(role="user", parts=[types.Part(text=user_prompt)]))
    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=8192,
        ),
    )
    usage = getattr(response, "usage_metadata", None)
    return {
        "text": response.text or "",
        "tokens_in": getattr(usage, "prompt_token_count", 0) or 0,
        "tokens_out": getattr(usage, "candidates_token_count", 0) or 0,
        "returned_model": getattr(response, "model_version", None),
        "response_id": getattr(response, "response_id", None),
    }


def call_model(
    model: str,
    system_prompt: str,
    user_prompt: str,
    few_shot_messages: list[dict],
) -> dict:
    vendor = MODEL_REGISTRY[model]["vendor"]
    if vendor == "anthropic":
        return call_anthropic(model, system_prompt, user_prompt, few_shot_messages)
    if vendor == "openai":
        return call_openai(model, system_prompt, user_prompt, few_shot_messages)
    if vendor == "google":
        return call_google(model, system_prompt, user_prompt, few_shot_messages)
    raise ValueError(f"Unsupported vendor: {vendor}")


def execute_call(
    *,
    model: str,
    pair_id: int,
    strategy: str,
    stage: str,
    attempt: int,
    system_prompt: str,
    user_prompt: str,
    few_shot_messages: list[dict],
) -> dict:
    started_at = utc_now()
    started = time.monotonic()
    base = {
        "pair_id": pair_id,
        "strategy": strategy,
        "stage": stage,
        "attempt": attempt,
        "requested_model": model,
        "vendor": MODEL_REGISTRY[model]["vendor"],
        "system_prompt_sha256": sha256_text(system_prompt),
        "user_prompt": user_prompt,
        "started_at": started_at,
    }
    try:
        response = call_model(model, system_prompt, user_prompt, few_shot_messages)
        tokens_in = int(response.get("tokens_in", 0) or 0)
        tokens_out = int(response.get("tokens_out", 0) or 0)
        return {
            **base,
            "completed_at": utc_now(),
            "latency_ms": round((time.monotonic() - started) * 1000),
            "status": "ok",
            "returned_model": response.get("returned_model"),
            "response_id": response.get("response_id"),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "estimated_cost_usd": round(estimated_cost(model, tokens_in, tokens_out), 8),
            "raw_text": response.get("text", ""),
            "error_type": None,
            "error": None,
        }
    except Exception as exc:
        return {
            **base,
            "completed_at": utc_now(),
            "latency_ms": round((time.monotonic() - started) * 1000),
            "status": "error",
            "returned_model": None,
            "response_id": None,
            "tokens_in": 0,
            "tokens_out": 0,
            "estimated_cost_usd": 0.0,
            "raw_text": "",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def parse_call(call: dict, parser) -> tuple[dict | None, str | None]:
    if call["status"] != "ok":
        return None, call["error"]
    try:
        return parser(call["raw_text"]), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def parse_current_decomposed_step2(text: str) -> dict:
    """Parse RR while allowing the scientifically valid boundary value RR=0."""
    data = _extract_json(text)
    rr = float(data["relative_risk"])
    if not (0 <= rr < 100):
        raise ValueError(f"Invalid relative_risk: {rr}")
    return {
        "relative_risk": rr,
        "confidence": data.get("confidence", "medium"),
        "evidence_basis": data.get("evidence_basis", ""),
    }


def run_direct(
    pair: dict,
    strategy: str,
    strategy_config: dict,
    model: str,
) -> tuple[dict | None, list[dict], str | None]:
    comparator = pair.get("comparator", "Standard care / Placebo")
    user_prompt = (
        f"Intervention: {pair['intervention']}\n"
        f"Condition: {pair['condition']}\n"
        f"Comparator: {comparator}"
    )
    time_hint = strategy_config.get("time_horizon_instruction", "")
    if time_hint:
        user_prompt += f"\nTimeframe: {time_hint}"
    few_shot = build_few_shot_messages(
        strategy_config.get("few_shot", []), strategy
    )
    call = execute_call(
        model=model,
        pair_id=pair["pair_id"],
        strategy=strategy,
        stage="single",
        attempt=1,
        system_prompt=strategy_config["system_prompt"],
        user_prompt=user_prompt,
        few_shot_messages=few_shot,
    )
    parser = parse_direct_nnt if strategy == "direct_nnt" else parse_direct_arr
    result, error = parse_call(call, parser)
    call["parse_error"] = error
    return result, [call], error


def run_decomposed(
    pair: dict,
    strategy_config: dict,
    model: str,
) -> tuple[dict | None, list[dict], str | None]:
    calls = []
    comparator = pair.get("comparator", "Standard care / Placebo")
    time_hint = strategy_config.get("time_horizon_instruction", "")
    step1_user = f"Condition: {pair['condition']}\nComparator: {comparator}"
    if time_hint:
        step1_user += f"\nTimeframe context: {time_hint}"
    step1_call = execute_call(
        model=model,
        pair_id=pair["pair_id"],
        strategy="decomposed",
        stage="baseline_event_rate",
        attempt=1,
        system_prompt=strategy_config["step1_system_prompt"],
        user_prompt=step1_user,
        few_shot_messages=build_step_few_shot(
            strategy_config.get("step1_few_shot", [])
        ),
    )
    calls.append(step1_call)
    step1, error = parse_call(step1_call, parse_decomposed_step1)
    step1_call["parse_error"] = error
    if step1 is None:
        return None, calls, f"step1: {error}"

    step2_user = (
        f"Intervention: {pair['intervention']}\n"
        f"Condition: {pair['condition']}\n"
        f"Comparator: {comparator}\n"
        f"Baseline event rate: {step1['baseline_event_rate']}"
    )
    step2_few_shot = build_step_few_shot(
        strategy_config.get("step2_few_shot", [])
    )
    step2 = None
    step2_error = None
    for attempt in (1, 2):
        step2_call = execute_call(
            model=model,
            pair_id=pair["pair_id"],
            strategy="decomposed",
            stage="relative_risk",
            attempt=attempt,
            system_prompt=strategy_config["step2_system_prompt"],
            user_prompt=step2_user,
            few_shot_messages=step2_few_shot,
        )
        calls.append(step2_call)
        step2, step2_error = parse_call(step2_call, parse_current_decomposed_step2)
        step2_call["parse_error"] = step2_error
        if step2 is not None:
            break
        if attempt == 1:
            time.sleep(0.5)
    if step2 is None:
        return None, calls, f"step2: {step2_error}"

    ber = step1["baseline_event_rate"]
    rr = step2["relative_risk"]
    arr = ber * (1.0 - rr)
    return {
        "arr": arr,
        "baseline_event_rate": ber,
        "relative_risk": rr,
        "direction": "benefit" if arr >= 0 else "harm",
        "confidence": step2.get("confidence", "medium"),
    }, calls, None


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=json_default) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_resume_state(
    *, raw_path: Path, prediction_path: Path, run_id: str, model: str
) -> tuple[dict[tuple[str, int], dict], float, set[str], str]:
    raw_records = load_jsonl(raw_path)
    predictions = load_jsonl(prediction_path)
    expected_calls = sum(int(record.get("call_count", 0)) for record in predictions)
    if expected_calls != len(raw_records):
        raise ValueError(
            f"Resume audit failed: predictions account for {expected_calls} calls "
            f"but raw output contains {len(raw_records)} calls"
        )
    completed: dict[tuple[str, int], dict] = {}
    for record in predictions:
        if record.get("run_id") != run_id:
            raise ValueError(
                f"Resume audit failed: prediction run_id={record.get('run_id')} "
                f"does not match {run_id}"
            )
        if record.get("requested_model") != model:
            raise ValueError(
                "Resume audit failed: prediction model "
                f"{record.get('requested_model')} does not match {model}"
            )
        key = (record["strategy"], int(record["pair_id"]))
        if key in completed:
            raise ValueError(f"Resume audit failed: duplicate prediction {key}")
        completed[key] = record
    total_cost = sum(float(record.get("estimated_cost_usd", 0.0)) for record in raw_records)
    returned_models = {
        record["returned_model"]
        for record in raw_records
        if record.get("returned_model")
    }
    started_at = min(
        (record["started_at"] for record in raw_records if record.get("started_at")),
        default=utc_now(),
    )
    return completed, total_cost, returned_models, started_at


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(MODEL_REGISTRY))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--pairs", type=int, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue an interrupted run after auditing existing JSONL outputs",
    )
    parser.add_argument(
        "--max-estimated-cost", type=float, default=100.0, help="Technical cost guard"
    )
    args = parser.parse_args()

    raw_path = RAW_DIR / f"{args.run_id}.jsonl"
    prediction_path = PREDICTION_DIR / f"{args.run_id}.jsonl"
    run_path = RUN_DIR / f"{args.run_id}.json"
    scorecard_path = OUTPUT_DIR / f"{args.run_id}-scorecard.json"
    existing = [
        path
        for path in (raw_path, prediction_path, run_path, scorecard_path)
        if path.exists()
    ]
    if existing and not args.resume:
        print("ERROR: run ID already has outputs; use a new run ID:")
        for path in existing:
            print(f"  {path}")
        return 2

    if args.resume and (run_path.exists() or scorecard_path.exists()):
        print("ERROR: completed run artifacts already exist; refusing to resume")
        return 2

    completed: dict[tuple[str, int], dict] = {}
    total_cost = 0.0
    returned_models: set[str] = set()
    started_at = utc_now()
    if args.resume:
        if not raw_path.exists() or not prediction_path.exists():
            print("ERROR: --resume requires both raw and prediction JSONL files")
            return 2
        completed, total_cost, returned_models, started_at = load_resume_state(
            raw_path=raw_path,
            prediction_path=prediction_path,
            run_id=args.run_id,
            model=args.model,
        )
        print(
            f"Resume audit passed: {len(completed)} predictions, "
            f"estimated prior cost=${total_cost:.2f}"
        )

    load_api_keys()
    pairs = load_ground_truth("validation")
    if args.pairs is not None and args.pairs < len(pairs):
        pairs = random.Random(42).sample(pairs, args.pairs)
    prompt_config = load_prompt_config()
    strategies_config = prompt_config["strategies"]
    strategies = ("direct_nnt", "direct_arr", "decomposed")
    allowed_keys = {
        (strategy, int(pair["pair_id"]))
        for strategy in strategies
        for pair in pairs
    }
    unexpected_keys = set(completed) - allowed_keys
    if unexpected_keys:
        preview = ", ".join(map(str, sorted(unexpected_keys)[:5]))
        raise ValueError(
            "Resume audit failed: saved predictions do not belong to the "
            f"selected cohort/strategies: {preview}"
        )
    results: dict[str, list[tuple[dict, dict | None]]] = {name: [] for name in strategies}

    print(f"Run: {args.run_id}")
    print(f"Requested model: {args.model}")
    print(f"Pairs: {len(pairs)}; strategies: {', '.join(strategies)}")

    for strategy in strategies:
        print(f"\n--- {strategy} ---")
        for index, pair in enumerate(pairs, start=1):
            key = (strategy, int(pair["pair_id"]))
            if key in completed:
                results[strategy].append((pair, completed[key].get("parsed")))
                continue
            if strategy == "decomposed":
                parsed, calls, parse_error = run_decomposed(
                    pair, strategies_config[strategy], args.model
                )
            else:
                parsed, calls, parse_error = run_direct(
                    pair, strategy, strategies_config[strategy], args.model
                )
            for call in calls:
                append_jsonl(raw_path, call)
                total_cost += call["estimated_cost_usd"]
                if call.get("returned_model"):
                    returned_models.add(call["returned_model"])
            prediction_record = {
                "run_id": args.run_id,
                "requested_model": args.model,
                "pair_id": pair["pair_id"],
                "strategy": strategy,
                "parsed": parsed,
                "parse_error": parse_error,
                "call_count": len(calls),
                "estimated_cost_usd": round(
                    sum(call["estimated_cost_usd"] for call in calls), 8
                ),
            }
            append_jsonl(prediction_path, prediction_record)
            results[strategy].append((pair, parsed))
            if index % 10 == 0 or index == len(pairs):
                valid = sum(1 for _, value in results[strategy] if value is not None)
                print(
                    f"[{index}/{len(pairs)}] valid={valid}; "
                    f"estimated cost=${total_cost:.2f}"
                )
            if total_cost > args.max_estimated_cost:
                raise RuntimeError(
                    f"Estimated cost ${total_cost:.2f} exceeded guard "
                    f"${args.max_estimated_cost:.2f}"
                )
            time.sleep(0.1)

    scorecard = compute_scorecard(args.run_id, results, total_cost).to_dict()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    scorecard_path.write_text(
        json.dumps(scorecard, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    run_record = {
        "run_id": args.run_id,
        "requested_model": args.model,
        "returned_models": sorted(returned_models),
        "vendor": MODEL_REGISTRY[args.model]["vendor"],
        "model_type": MODEL_REGISTRY[args.model]["model_type"],
        "split": "validation",
        "n_pairs": len(pairs),
        "pair_ids": [pair["pair_id"] for pair in pairs],
        "started_at": started_at,
        "completed_at": utc_now(),
        "raw_path": raw_path.relative_to(PROJECT_ROOT).as_posix(),
        "predictions_path": prediction_path.relative_to(PROJECT_ROOT).as_posix(),
        "scorecard_path": scorecard_path.relative_to(PROJECT_ROOT).as_posix(),
        "estimated_cost_usd": round(total_cost, 6),
        "scorecard_gates_passed": scorecard["gates_passed"],
        "scorecard_gate_failures": scorecard["gate_failures"],
        "resumed": args.resume,
        "resumed_from_predictions": len(completed),
    }
    run_path.parent.mkdir(parents=True, exist_ok=True)
    run_path.write_text(
        json.dumps(run_record, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nCompleted")
    print(json.dumps(run_record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
