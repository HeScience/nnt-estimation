#!/usr/bin/env python3
"""
Phase 3: LLM NNT Estimation — prompt 6 models to estimate NNTs for all
576 canonical intervention-condition pairs.

Models:
  1. claude-opus-4-6      (Anthropic, reasoning, 2 few-shot)
  2. claude-sonnet-4-6    (Anthropic, standard,  6 few-shot)
  3. gpt-5 / o3-mini      (OpenAI,    reasoning, 2 few-shot)
  4. gpt-4o               (OpenAI,    standard,  6 few-shot)
  5. gemini-2.5-pro       (Google,    reasoning, 2 few-shot)
  6. gemini-2.5-flash     (Google,    standard,  6 few-shot)

Outputs:
  - data/nnt-paper.duckdb  → llm_estimates table
  - data/llm_estimates/model_summaries.json
  - data/gates/gate_07.json
"""

import json
import os
import re
import sys
import time
import math
import traceback
from pathlib import Path
from datetime import datetime, timezone

import duckdb


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_ROOT / "data" / "nnt-paper.duckdb"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
ESTIMATES_DIR = PROJECT_ROOT / "data" / "llm_estimates"
GATES_DIR = PROJECT_ROOT / "data" / "gates"
API_KEYS_PATH = Path("C:/Users/Shuha/.claude/api-keys.env")

PROMPT_VERSION = "v1.0"


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------
MODELS = [
    {
        "name": "claude-opus-4-6",
        "vendor": "anthropic",
        "type": "reasoning",
        "few_shot": 2,
        "rate_limit_sleep": 0.5,
    },
    {
        "name": "claude-sonnet-4-6",
        "vendor": "anthropic",
        "type": "standard",
        "few_shot": 6,
        "rate_limit_sleep": 0.5,
    },
    {
        "name": "gpt-5",
        "vendor": "openai",
        "type": "reasoning",
        "few_shot": 2,
        "rate_limit_sleep": 0.5,
        "fallback": "o3-mini",
    },
    {
        "name": "gpt-4o",
        "vendor": "openai",
        "type": "standard",
        "few_shot": 6,
        "rate_limit_sleep": 0.5,
    },
    {
        "name": "gemini-2.5-pro",
        "vendor": "google",
        "type": "reasoning",
        "few_shot": 2,
        "rate_limit_sleep": 1.0,
    },
    {
        "name": "gemini-2.5-flash",
        "vendor": "google",
        "type": "standard",
        "few_shot": 6,
        "rate_limit_sleep": 1.0,
    },
]

# Approximate cost per 1K tokens (USD) — used for cost tracking only
COST_PER_1K = {
    "claude-opus-4-6":    {"input": 0.015,  "output": 0.075},
    "claude-sonnet-4-6":  {"input": 0.003,  "output": 0.015},
    "gpt-5":              {"input": 0.010,  "output": 0.030},
    "o3-mini":            {"input": 0.0011, "output": 0.0044},
    "gpt-4o":             {"input": 0.0025, "output": 0.010},
    "gemini-2.5-pro":     {"input": 0.00125,"output": 0.010},
    "gemini-2.5-flash":   {"input": 0.0001, "output": 0.0004},
}


# ---------------------------------------------------------------------------
# API key loading
# ---------------------------------------------------------------------------
def load_api_keys():
    """Load API keys from the shared env file."""
    if not API_KEYS_PATH.exists():
        print(f"ERROR: API keys file not found at {API_KEYS_PATH}")
        sys.exit(1)
    with open(API_KEYS_PATH) as f:
        for line in f:
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                key, val = line.split("=", 1)
                os.environ[key.strip()] = val.strip()
    # Verify critical keys
    for key in ["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_AI_API_KEY"]:
        if key not in os.environ:
            print(f"ERROR: {key} not found in {API_KEYS_PATH}")
            sys.exit(1)
    print("API keys loaded successfully.")


# ---------------------------------------------------------------------------
# Prompt loading
# ---------------------------------------------------------------------------
def load_system_prompt() -> str:
    """Load system prompt from file."""
    path = PROMPTS_DIR / "system_prompt.txt"
    return path.read_text(encoding="utf-8").strip()


def load_few_shot_examples(n_examples: int) -> list[dict]:
    """Load few-shot examples — 2 for reasoning, 6 for standard."""
    if n_examples <= 2:
        path = PROMPTS_DIR / "few_shot_reasoning.json"
    else:
        path = PROMPTS_DIR / "few_shot_standard.json"
    with open(path) as f:
        examples = json.load(f)
    return examples[:n_examples]


def build_few_shot_messages(examples: list[dict]) -> list[dict]:
    """Convert few-shot examples into alternating user/assistant messages."""
    messages = []
    for ex in examples:
        user_text = (
            f"Intervention: {ex['input']['intervention']}\n"
            f"Condition: {ex['input']['condition']}\n"
            f"Comparator: {ex['input']['comparator']}\n"
            f"Timeframe: {ex['input']['timeframe']}"
        )
        assistant_text = json.dumps(ex["output"], indent=2)
        messages.append({"role": "user", "content": user_text})
        messages.append({"role": "assistant", "content": assistant_text})
    return messages


def build_user_prompt(pair: dict) -> str:
    """Build user prompt from a canonical pair row."""
    comparator = pair.get("comparator") or "Standard care / Placebo"
    timeframe = "1 year"  # default — consistent across all queries
    return (
        f"Intervention: {pair['intervention_normalized']}\n"
        f"Condition: {pair['condition_normalized']} ({pair['condition_category']})\n"
        f"Comparator: {comparator}\n"
        f"Timeframe: {timeframe}"
    )


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------
def parse_response(text: str) -> dict:
    """Parse JSON response, handling markdown code blocks and edge cases."""
    text = text.strip()

    # Strip markdown code fences (```json ... ``` or ``` ... ```)
    if text.startswith("```"):
        # Remove first line (```json or ```)
        first_newline = text.find("\n")
        if first_newline != -1:
            text = text[first_newline + 1:]
        else:
            text = text[3:]
        # Remove trailing ```
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

    # Try to extract JSON object if there's surrounding text
    if not text.startswith("{"):
        match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text, re.DOTALL)
        if match:
            text = match.group(0)

    data = json.loads(text)

    # Validate required fields
    nnt = data.get("nnt")
    if nnt is None:
        raise ValueError("Missing 'nnt' field")
    nnt = float(nnt)
    if not (math.isfinite(nnt) and nnt >= 1):
        raise ValueError(f"Invalid NNT value: {nnt} (must be finite and >= 1)")
    data["nnt"] = nnt

    direction = data.get("direction", "").lower().strip()
    if direction not in ("benefit", "harm"):
        raise ValueError(f"Invalid direction: '{direction}' (must be 'benefit' or 'harm')")
    data["direction"] = direction

    confidence = data.get("confidence", "").lower().strip()
    if confidence not in ("high", "medium", "low"):
        # Tolerate missing confidence — default to "medium"
        data["confidence"] = "medium"
    else:
        data["confidence"] = confidence

    # Ensure string fields
    data.setdefault("primary_outcome", "")
    data.setdefault("reasoning", "")

    return data


# ---------------------------------------------------------------------------
# API callers
# ---------------------------------------------------------------------------
def call_anthropic(
    model: str,
    system_prompt: str,
    user_prompt: str,
    few_shot_messages: list[dict],
    model_type: str,
) -> tuple[str, int, int]:
    """Call Anthropic API. Returns (text, tokens_in, tokens_out)."""
    import anthropic

    client = anthropic.Anthropic()
    messages = few_shot_messages + [{"role": "user", "content": user_prompt}]

    if model_type == "reasoning":
        # Extended thinking for Opus — cannot set temperature with thinking
        response = client.messages.create(
            model=model,
            max_tokens=8000,
            thinking={"type": "enabled", "budget_tokens": 2000},
            system=system_prompt,
            messages=messages,
        )
    else:
        response = client.messages.create(
            model=model,
            max_tokens=1000,
            temperature=0.2,
            system=system_prompt,
            messages=messages,
        )

    # Extract text content (skip thinking blocks)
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
        # Reasoning models (o3-mini / gpt-5): use developer message instead of
        # system, and reasoning_effort parameter. No temperature.
        messages = [{"role": "developer", "content": system_prompt}]
        messages.extend(few_shot_messages)
        messages.append({"role": "user", "content": user_prompt})
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                reasoning_effort="medium",
            )
        except Exception as e:
            err_str = str(e).lower()
            # If model not found / not available, will be caught by outer retry.
            # If it's a parameter issue, try without reasoning_effort.
            if "reasoning_effort" in err_str or "parameter" in err_str:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_completion_tokens=1000,
                )
            else:
                raise
    else:
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(few_shot_messages)
        messages.append({"role": "user", "content": user_prompt})
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
            max_tokens=1000,
        )

    text = response.choices[0].message.content or ""
    tokens_in = response.usage.prompt_tokens if response.usage else 0
    tokens_out = response.usage.completion_tokens if response.usage else 0
    return text, tokens_in, tokens_out


def call_google(
    model: str,
    system_prompt: str,
    user_prompt: str,
    few_shot_messages: list[dict],
    model_type: str,
) -> tuple[str, int, int]:
    """Call Google Gemini API. Returns (text, tokens_in, tokens_out)."""
    import google.generativeai as genai

    genai.configure(api_key=os.environ["GOOGLE_AI_API_KEY"])

    gmodel = genai.GenerativeModel(
        model_name=model,
        system_instruction=system_prompt,
        generation_config=genai.GenerationConfig(
            temperature=0.2,
            max_output_tokens=1000,
            response_mime_type="application/json",
        ),
    )

    # Build chat history from few-shot messages
    history = []
    for msg in few_shot_messages:
        role = "model" if msg["role"] == "assistant" else msg["role"]
        history.append({"role": role, "parts": [msg["content"]]})

    chat = gmodel.start_chat(history=history)
    response = chat.send_message(user_prompt)

    text = response.text

    # Try to get token counts from usage_metadata
    tokens_in = 0
    tokens_out = 0
    if hasattr(response, "usage_metadata") and response.usage_metadata:
        tokens_in = getattr(response.usage_metadata, "prompt_token_count", 0) or 0
        tokens_out = getattr(response.usage_metadata, "candidates_token_count", 0) or 0

    # Fallback: estimate from word counts if API doesn't report
    if tokens_in == 0:
        total_text = system_prompt + " ".join(m["content"] for m in few_shot_messages) + user_prompt
        tokens_in = int(len(total_text.split()) * 1.3)  # rough estimate
    if tokens_out == 0:
        tokens_out = int(len(text.split()) * 1.3)

    return text, tokens_in, tokens_out


# Dispatcher
VENDOR_CALLERS = {
    "anthropic": call_anthropic,
    "openai": call_openai,
    "google": call_google,
}


# ---------------------------------------------------------------------------
# DuckDB helpers
# ---------------------------------------------------------------------------
def create_table(con: duckdb.DuckDBPyConnection):
    """Create llm_estimates table if it doesn't exist."""
    con.execute("""
        CREATE TABLE IF NOT EXISTS llm_estimates (
            id INTEGER PRIMARY KEY,
            pair_id INTEGER,
            intervention TEXT NOT NULL,
            condition TEXT NOT NULL,
            comparator TEXT,
            timeframe TEXT,
            model TEXT NOT NULL,
            model_vendor TEXT NOT NULL,
            model_type TEXT NOT NULL,
            nnt_estimate FLOAT NOT NULL,
            arr_estimate FLOAT,
            direction TEXT NOT NULL,
            confidence TEXT,
            primary_outcome TEXT,
            reasoning TEXT,
            prompt_version TEXT,
            tokens_in INTEGER,
            tokens_out INTEGER,
            latency_ms INTEGER,
            retry_count INTEGER DEFAULT 0,
            timestamp TEXT,
            tier_of_reference INTEGER
        )
    """)


def get_next_id(con: duckdb.DuckDBPyConnection) -> int:
    """Get next available ID for llm_estimates."""
    result = con.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM llm_estimates").fetchone()
    return result[0]


def get_completed_pairs(con: duckdb.DuckDBPyConnection, model_name: str) -> set[int]:
    """Get set of pair_ids already completed for a given model."""
    try:
        rows = con.execute(
            "SELECT DISTINCT pair_id FROM llm_estimates WHERE model = ?",
            [model_name],
        ).fetchall()
        return {r[0] for r in rows}
    except Exception:
        return set()


def insert_estimate(con: duckdb.DuckDBPyConnection, record: dict):
    """Insert a single estimate record."""
    con.execute(
        """
        INSERT INTO llm_estimates (
            id, pair_id, intervention, condition, comparator, timeframe,
            model, model_vendor, model_type,
            nnt_estimate, arr_estimate, direction, confidence,
            primary_outcome, reasoning, prompt_version,
            tokens_in, tokens_out, latency_ms, retry_count,
            timestamp, tier_of_reference
        ) VALUES (
            ?, ?, ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?
        )
        """,
        [
            record["id"],
            record["pair_id"],
            record["intervention"],
            record["condition"],
            record["comparator"],
            record["timeframe"],
            record["model"],
            record["model_vendor"],
            record["model_type"],
            record["nnt_estimate"],
            record["arr_estimate"],
            record["direction"],
            record["confidence"],
            record["primary_outcome"],
            record["reasoning"],
            record["prompt_version"],
            record["tokens_in"],
            record["tokens_out"],
            record["latency_ms"],
            record["retry_count"],
            record["timestamp"],
            record["tier_of_reference"],
        ],
    )


def load_canonical_pairs(con: duckdb.DuckDBPyConnection) -> list[dict]:
    """Load all canonical pairs as list of dicts."""
    df = con.execute("SELECT * FROM canonical_pairs ORDER BY pair_id").fetchdf()
    return df.to_dict("records")


# ---------------------------------------------------------------------------
# Tier-of-reference helper
# ---------------------------------------------------------------------------
def get_tier_of_reference(pair: dict) -> int | None:
    """Determine the highest-quality tier that has a reference NNT.
    Tier 1 (curated) > Tier 2 (Cochrane) > Tier 3a (CT.gov) > Tier 3b (MIMIC).
    Returns None if no tier has data (unstudied pair).
    """
    if pair.get("has_tier1"):
        return 1
    if pair.get("has_tier2"):
        return 2
    if pair.get("has_tier3a"):
        return 3
    if pair.get("has_tier3b"):
        return 4
    return None


# ---------------------------------------------------------------------------
# Cost estimation
# ---------------------------------------------------------------------------
def estimate_cost(model_name: str, tokens_in: int, tokens_out: int) -> float:
    """Estimate cost in USD for a single call."""
    rates = COST_PER_1K.get(model_name, {"input": 0.005, "output": 0.015})
    return (tokens_in / 1000) * rates["input"] + (tokens_out / 1000) * rates["output"]


# ---------------------------------------------------------------------------
# Main estimation loop
# ---------------------------------------------------------------------------
def run_estimation_for_model(
    model_config: dict,
    pairs: list[dict],
    system_prompt: str,
    con: duckdb.DuckDBPyConnection,
) -> dict:
    """Run NNT estimation for all pairs on a single model.

    Returns a summary dict with stats for this model.
    """
    model_name = model_config["name"]
    vendor = model_config["vendor"]
    model_type = model_config["type"]
    n_few_shot = model_config["few_shot"]
    sleep_sec = model_config["rate_limit_sleep"]
    fallback_model = model_config.get("fallback")

    print(f"\n{'='*70}")
    print(f"MODEL: {model_name} ({vendor}, {model_type})")
    print(f"{'='*70}")

    # Check for fallback needed (gpt-5 -> o3-mini)
    actual_model = model_name
    if fallback_model:
        # Test if primary model works with a simple call (with timeout)
        try:
            from openai import OpenAI
            client = OpenAI(timeout=15.0)
            test_resp = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": "Say hello"}],
                max_tokens=5,
            )
            print(f"  Primary model {model_name} is available.")
        except Exception as e:
            err_str = str(e).lower()
            if any(kw in err_str for kw in ("not found", "does not exist", "invalid",
                                              "timeout", "timed out", "connect")):
                print(f"  WARNING: {model_name} not available, falling back to {fallback_model}")
                actual_model = fallback_model
            else:
                # Might be rate limit or transient — still try primary
                print(f"  WARNING: Test call failed ({e}), will try {model_name} anyway")

    # Load few-shot examples and build messages
    examples = load_few_shot_examples(n_few_shot)
    few_shot_msgs = build_few_shot_messages(examples)

    # Check which pairs are already done (resume support)
    completed = get_completed_pairs(con, actual_model)
    pending = [p for p in pairs if p["pair_id"] not in completed]

    total = len(pairs)
    already_done = len(completed)
    to_process = len(pending)

    print(f"  Total pairs: {total}")
    print(f"  Already completed: {already_done}")
    print(f"  To process: {to_process}")

    if to_process == 0:
        print("  All pairs already done — skipping.")
        return {
            "model": actual_model,
            "vendor": vendor,
            "type": model_type,
            "total_pairs": total,
            "completed": already_done,
            "new_this_run": 0,
            "errors": 0,
            "retries": 0,
            "total_tokens_in": 0,
            "total_tokens_out": 0,
            "total_cost_usd": 0.0,
            "avg_latency_ms": 0,
        }

    caller = VENDOR_CALLERS[vendor]

    # Stats tracking
    stats = {
        "new_completions": 0,
        "errors": 0,
        "retries": 0,
        "total_tokens_in": 0,
        "total_tokens_out": 0,
        "total_cost": 0.0,
        "latencies": [],
    }

    next_id = get_next_id(con)

    for i, pair in enumerate(pending, 1):
        pair_id = pair["pair_id"]
        user_prompt = build_user_prompt(pair)
        comparator = pair.get("comparator") or "Standard care / Placebo"
        timeframe = "1 year"

        # Progress reporting every 50 pairs (or first/last)
        if i == 1 or i % 50 == 0 or i == to_process:
            pct = (i / to_process) * 100
            cost_so_far = stats["total_cost"]
            print(f"  [{i}/{to_process}] ({pct:.1f}%) | pair_id={pair_id} | "
                  f"cost=${cost_so_far:.4f} | errors={stats['errors']}")

        # Retry loop
        max_retries = 3
        retry_count = 0
        success = False

        for attempt in range(max_retries + 1):
            try:
                t0 = time.time()
                text, tokens_in, tokens_out = caller(
                    actual_model, system_prompt, user_prompt,
                    few_shot_msgs, model_type,
                )
                latency_ms = int((time.time() - t0) * 1000)

                # Parse response
                data = parse_response(text)

                # Compute derived fields
                nnt_est = data["nnt"]
                arr_est = 1.0 / nnt_est if nnt_est > 0 else None
                if data["direction"] == "harm" and arr_est is not None:
                    arr_est = -arr_est

                tier_ref = get_tier_of_reference(pair)

                record = {
                    "id": next_id,
                    "pair_id": pair_id,
                    "intervention": pair["intervention_normalized"],
                    "condition": pair["condition_normalized"],
                    "comparator": comparator,
                    "timeframe": timeframe,
                    "model": actual_model,
                    "model_vendor": vendor,
                    "model_type": model_type,
                    "nnt_estimate": nnt_est,
                    "arr_estimate": arr_est,
                    "direction": data["direction"],
                    "confidence": data["confidence"],
                    "primary_outcome": data.get("primary_outcome", ""),
                    "reasoning": data.get("reasoning", ""),
                    "prompt_version": PROMPT_VERSION,
                    "tokens_in": tokens_in,
                    "tokens_out": tokens_out,
                    "latency_ms": latency_ms,
                    "retry_count": retry_count,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "tier_of_reference": tier_ref,
                }

                insert_estimate(con, record)
                next_id += 1

                # Update stats
                stats["new_completions"] += 1
                stats["total_tokens_in"] += tokens_in
                stats["total_tokens_out"] += tokens_out
                stats["total_cost"] += estimate_cost(actual_model, tokens_in, tokens_out)
                stats["latencies"].append(latency_ms)

                success = True
                break

            except json.JSONDecodeError as e:
                retry_count += 1
                stats["retries"] += 1
                wait = 2 ** (attempt + 1)  # 2s, 4s, 8s
                if attempt < max_retries:
                    print(f"    WARN: JSON parse error on pair_id={pair_id}, "
                          f"attempt {attempt+1}/{max_retries+1}: {e}")
                    raw_preview = text[:200] if 'text' in dir() else 'N/A'
                    print(f"    Raw response preview: {raw_preview}")
                    time.sleep(wait)
                else:
                    print(f"    ERROR: JSON parse failed after {max_retries+1} attempts "
                          f"for pair_id={pair_id}: {e}")

            except ValueError as e:
                retry_count += 1
                stats["retries"] += 1
                wait = 2 ** (attempt + 1)
                if attempt < max_retries:
                    print(f"    WARN: Validation error on pair_id={pair_id}, "
                          f"attempt {attempt+1}/{max_retries+1}: {e}")
                    time.sleep(wait)
                else:
                    print(f"    ERROR: Validation failed after {max_retries+1} attempts "
                          f"for pair_id={pair_id}: {e}")

            except Exception as e:
                retry_count += 1
                stats["retries"] += 1
                wait = 2 ** (attempt + 1)
                if attempt < max_retries:
                    print(f"    WARN: API error on pair_id={pair_id}, "
                          f"attempt {attempt+1}/{max_retries+1}: {type(e).__name__}: {e}")
                    time.sleep(wait)
                else:
                    print(f"    ERROR: API call failed after {max_retries+1} attempts "
                          f"for pair_id={pair_id}: {type(e).__name__}: {e}")
                    traceback.print_exc()

        if not success:
            stats["errors"] += 1

        # Rate limiting between calls
        time.sleep(sleep_sec)

    # Compute summary
    avg_latency = (
        sum(stats["latencies"]) / len(stats["latencies"])
        if stats["latencies"]
        else 0
    )

    summary = {
        "model": actual_model,
        "vendor": vendor,
        "type": model_type,
        "total_pairs": total,
        "completed": already_done + stats["new_completions"],
        "new_this_run": stats["new_completions"],
        "errors": stats["errors"],
        "retries": stats["retries"],
        "total_tokens_in": stats["total_tokens_in"],
        "total_tokens_out": stats["total_tokens_out"],
        "total_cost_usd": round(stats["total_cost"], 4),
        "avg_latency_ms": int(avg_latency),
    }

    print(f"\n  --- Model Summary: {actual_model} ---")
    print(f"  Completed: {summary['completed']}/{total}")
    print(f"  Errors: {summary['errors']}")
    print(f"  Retries: {summary['retries']}")
    print(f"  Tokens: {summary['total_tokens_in']} in / {summary['total_tokens_out']} out")
    print(f"  Estimated cost: ${summary['total_cost_usd']:.4f}")
    print(f"  Avg latency: {summary['avg_latency_ms']}ms")

    return summary


# ---------------------------------------------------------------------------
# Gate 7: Completeness checks
# ---------------------------------------------------------------------------
def run_gate_7(con: duckdb.DuckDBPyConnection, model_summaries: list[dict]) -> dict:
    """Run Gate 7 auto-checks: completeness, retry rate, invalid rate."""
    print(f"\n{'='*70}")
    print("GATE 7: Full Estimation Completeness")
    print(f"{'='*70}")

    checks = {}
    all_pass = True

    # 1. All pairs x all models = complete
    total_pairs = con.execute("SELECT COUNT(*) FROM canonical_pairs").fetchone()[0]
    models_in_db = con.execute(
        "SELECT DISTINCT model FROM llm_estimates"
    ).fetchall()
    model_names = [r[0] for r in models_in_db]
    n_models = len(model_names)

    expected_total = total_pairs * n_models
    actual_total = con.execute("SELECT COUNT(*) FROM llm_estimates").fetchone()[0]

    # Check per-model completeness
    per_model = con.execute("""
        SELECT model, COUNT(*) as n
        FROM llm_estimates
        GROUP BY model
        ORDER BY model
    """).fetchdf()

    missing_combos = []
    for mname in model_names:
        completed = con.execute(
            "SELECT COUNT(*) FROM llm_estimates WHERE model = ?", [mname]
        ).fetchone()[0]
        if completed < total_pairs:
            missing = total_pairs - completed
            missing_combos.append({"model": mname, "missing": missing})

    completeness_pass = len(missing_combos) == 0 and n_models >= 6
    checks["completeness"] = {
        "pass": completeness_pass,
        "expected_models": 6,
        "actual_models": n_models,
        "model_names": model_names,
        "expected_total": expected_total,
        "actual_total": actual_total,
        "missing_combinations": missing_combos,
        "per_model": per_model.to_dict("records"),
    }
    if not completeness_pass:
        all_pass = False
    print(f"  Completeness: {'PASS' if completeness_pass else 'FAIL'} "
          f"({actual_total}/{expected_total} estimates, {n_models}/6 models)")

    # 2. Retry rate < 5%
    total_retries = sum(s.get("retries", 0) for s in model_summaries)
    total_queries = sum(s.get("new_this_run", 0) for s in model_summaries)
    retry_rate = total_retries / max(total_queries, 1)
    retry_pass = retry_rate < 0.05
    checks["retry_rate"] = {
        "pass": retry_pass,
        "total_retries": total_retries,
        "total_queries": total_queries,
        "retry_rate": round(retry_rate, 4),
        "threshold": 0.05,
    }
    if not retry_pass:
        all_pass = False
    print(f"  Retry rate: {'PASS' if retry_pass else 'FAIL'} "
          f"({retry_rate:.2%}, threshold < 5%)")

    # 3. No model has > 10% invalid responses (errors)
    invalid_models = []
    for s in model_summaries:
        if s["total_pairs"] > 0:
            error_rate = s["errors"] / s["total_pairs"]
            if error_rate > 0.10:
                invalid_models.append({
                    "model": s["model"],
                    "errors": s["errors"],
                    "total": s["total_pairs"],
                    "error_rate": round(error_rate, 4),
                })
    invalid_pass = len(invalid_models) == 0
    checks["invalid_responses"] = {
        "pass": invalid_pass,
        "threshold": 0.10,
        "models_exceeding": invalid_models,
    }
    if not invalid_pass:
        all_pass = False
    print(f"  Invalid response rate: {'PASS' if invalid_pass else 'FAIL'} "
          f"({len(invalid_models)} models exceed 10% threshold)")

    # 4. All responses have valid JSON with required fields
    # Check for any NULL or invalid fields in stored data
    bad_records = con.execute("""
        SELECT COUNT(*) FROM llm_estimates
        WHERE nnt_estimate IS NULL
           OR nnt_estimate < 1
           OR direction IS NULL
           OR direction NOT IN ('benefit', 'harm')
    """).fetchone()[0]
    json_pass = bad_records == 0
    checks["valid_json"] = {
        "pass": json_pass,
        "invalid_records": bad_records,
    }
    if not json_pass:
        all_pass = False
    print(f"  Valid JSON/fields: {'PASS' if json_pass else 'FAIL'} "
          f"({bad_records} invalid records)")

    # 5. Token usage and cost logged
    token_stats = con.execute("""
        SELECT
            model,
            SUM(tokens_in) as total_tokens_in,
            SUM(tokens_out) as total_tokens_out,
            COUNT(*) as n_estimates
        FROM llm_estimates
        GROUP BY model
    """).fetchdf()
    has_tokens = all(
        row["total_tokens_in"] > 0 and row["total_tokens_out"] > 0
        for _, row in token_stats.iterrows()
    )
    cost_summary = {}
    for _, row in token_stats.iterrows():
        model = row["model"]
        cost = estimate_cost(model, int(row["total_tokens_in"]), int(row["total_tokens_out"]))
        cost_summary[model] = {
            "tokens_in": int(row["total_tokens_in"]),
            "tokens_out": int(row["total_tokens_out"]),
            "estimated_cost_usd": round(cost, 4),
        }
    total_cost = sum(v["estimated_cost_usd"] for v in cost_summary.values())

    checks["token_usage"] = {
        "pass": has_tokens,
        "per_model": cost_summary,
        "total_estimated_cost_usd": round(total_cost, 4),
    }
    if not has_tokens:
        all_pass = False
    print(f"  Token usage logged: {'PASS' if has_tokens else 'FAIL'} "
          f"(total est. cost: ${total_cost:.4f})")

    # Overall
    gate_result = {
        "gate": 7,
        "name": "Full Estimation Completeness",
        "passed": all_pass,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
    }

    print(f"\n  GATE 7 OVERALL: {'PASS' if all_pass else 'FAIL'}")
    return gate_result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    start_time = time.time()
    print("=" * 70)
    print("Phase 3: LLM NNT Estimation")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # Parse CLI args: optionally run a single model
    single_model = None
    if len(sys.argv) > 1:
        single_model = sys.argv[1]
        print(f"\nSingle-model mode: running only '{single_model}'")

    # Setup
    load_api_keys()
    system_prompt = load_system_prompt()

    # Ensure output directories exist
    ESTIMATES_DIR.mkdir(parents=True, exist_ok=True)
    GATES_DIR.mkdir(parents=True, exist_ok=True)

    # Connect to DuckDB
    con = duckdb.connect(str(DB_PATH))
    create_table(con)

    # Load canonical pairs
    pairs = load_canonical_pairs(con)
    print(f"\nLoaded {len(pairs)} canonical pairs.")

    # Filter models if single-model mode
    models_to_run = MODELS
    if single_model:
        models_to_run = [m for m in MODELS if m["name"] == single_model]
        if not models_to_run:
            # Also check fallback names
            models_to_run = [m for m in MODELS if m.get("fallback") == single_model]
        if not models_to_run:
            print(f"ERROR: Model '{single_model}' not found. Available: "
                  f"{', '.join(m['name'] for m in MODELS)}")
            sys.exit(1)

    # Run estimation for each model
    model_summaries = []
    for model_config in models_to_run:
        try:
            summary = run_estimation_for_model(
                model_config, pairs, system_prompt, con
            )
            model_summaries.append(summary)
        except KeyboardInterrupt:
            print(f"\n\nInterrupted during {model_config['name']}. "
                  "Progress saved — run again to resume.")
            break
        except Exception as e:
            print(f"\nFATAL ERROR for {model_config['name']}: {e}")
            traceback.print_exc()
            model_summaries.append({
                "model": model_config["name"],
                "vendor": model_config["vendor"],
                "type": model_config["type"],
                "total_pairs": len(pairs),
                "completed": 0,
                "new_this_run": 0,
                "errors": len(pairs),
                "retries": 0,
                "total_tokens_in": 0,
                "total_tokens_out": 0,
                "total_cost_usd": 0.0,
                "avg_latency_ms": 0,
                "fatal_error": str(e),
            })

    # Save model summaries
    summaries_path = ESTIMATES_DIR / "model_summaries.json"
    with open(summaries_path, "w") as f:
        json.dump(
            {
                "run_timestamp": datetime.now(timezone.utc).isoformat(),
                "prompt_version": PROMPT_VERSION,
                "total_pairs": len(pairs),
                "models": model_summaries,
            },
            f,
            indent=2,
        )
    print(f"\nModel summaries saved to {summaries_path}")

    # Export estimates to CSV for git tracking (DuckDB is gitignored)
    csv_path = ESTIMATES_DIR / "llm_estimates.csv"
    try:
        con.execute(f"""
            COPY (SELECT * FROM llm_estimates ORDER BY model, pair_id)
            TO '{csv_path.as_posix()}' (HEADER, DELIMITER ',')
        """)
        print(f"Estimates exported to {csv_path}")
    except Exception as e:
        print(f"WARNING: CSV export failed: {e}")

    # Run Gate 7
    gate_result = run_gate_7(con, model_summaries)

    gate_path = GATES_DIR / "gate_07.json"
    with open(gate_path, "w") as f:
        json.dump(gate_result, f, indent=2)
    print(f"Gate 7 results saved to {gate_path}")

    # Final summary
    elapsed = time.time() - start_time
    print(f"\n{'='*70}")
    print("ESTIMATION COMPLETE")
    print(f"{'='*70}")
    print(f"Total time: {elapsed/60:.1f} minutes")
    print(f"Total estimates in DB: "
          f"{con.execute('SELECT COUNT(*) FROM llm_estimates').fetchone()[0]}")

    total_cost = sum(s.get("total_cost_usd", 0) for s in model_summaries)
    print(f"Estimated total cost: ${total_cost:.4f}")

    if gate_result["passed"]:
        print("\nGate 7 PASSED — ready for Phase 4 (Statistical Analysis)")
    else:
        print("\nGate 7 FAILED — review issues above before proceeding")

    con.close()
    return 0 if gate_result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
