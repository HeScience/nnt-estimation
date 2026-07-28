#!/usr/bin/env python3
"""Recompute current-cohort cost metadata from retained token counts."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPDATE_DIR = Path(__file__).resolve().parent / "current_model_update"

RUNS = {
    "current-claude-sonnet-5": "claude-sonnet-5",
    "current-gpt-5-5": "gpt-5.5-2026-04-23",
    "current-gemini-3-1-pro": "gemini-3.1-pro-preview",
}
SCORECARD_COST_GATE_USD = 5.0


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, records: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False) + "\n" for record in records
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def reprice(run_id: str, model: str, prices: dict) -> float:
    raw_path = UPDATE_DIR / "raw" / f"{run_id}.jsonl"
    prediction_path = UPDATE_DIR / "predictions" / f"{run_id}.jsonl"
    raw_records = read_jsonl(raw_path)
    predictions = read_jsonl(prediction_path)
    input_rate = float(prices[model]["input"])
    output_rate = float(prices[model]["output"])
    costs_by_key: dict[tuple[str, int], float] = defaultdict(float)
    calls_by_key: dict[tuple[str, int], int] = defaultdict(int)
    total_cost = 0.0
    for record in raw_records:
        if record.get("requested_model") != model:
            raise ValueError(f"{run_id}: raw record has an unexpected model")
        cost = (
            int(record.get("tokens_in", 0)) * input_rate
            + int(record.get("tokens_out", 0)) * output_rate
        ) / 1_000_000
        record["estimated_cost_usd"] = round(cost, 8)
        key = (record["strategy"], int(record["pair_id"]))
        costs_by_key[key] += cost
        calls_by_key[key] += 1
        total_cost += cost
    for record in predictions:
        if record.get("run_id") != run_id or record.get("requested_model") != model:
            raise ValueError(f"{run_id}: prediction identity audit failed")
        key = (record["strategy"], int(record["pair_id"]))
        if calls_by_key[key] != int(record.get("call_count", 0)):
            raise ValueError(f"{run_id}: call-count audit failed for {key}")
        record["estimated_cost_usd"] = round(costs_by_key[key], 8)
    if sum(int(record["call_count"]) for record in predictions) != len(raw_records):
        raise ValueError(f"{run_id}: aggregate call-count audit failed")
    write_jsonl(raw_path, raw_records)
    write_jsonl(prediction_path, predictions)
    for path in (
        UPDATE_DIR / "runs" / f"{run_id}.json",
        UPDATE_DIR / f"{run_id}-scorecard.json",
    ):
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            if path.name.endswith("-scorecard.json"):
                record["cost_usd"] = round(total_cost, 4)
            else:
                record["estimated_cost_usd"] = round(total_cost, 6)
            for key in ("gate_failures", "scorecard_gate_failures"):
                if key in record:
                    record[key] = [
                        (
                            f"cost ${total_cost:.2f} > "
                            f"${SCORECARD_COST_GATE_USD:.2f}"
                            if failure.startswith("cost $")
                            else failure
                        )
                        for failure in record[key]
                    ]
            record["pricing_recomputed_on"] = date.today().isoformat()
            path.write_text(
                json.dumps(record, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
    return total_cost


def main() -> int:
    manifest = json.loads(
        (UPDATE_DIR / "manifest.json").read_text(encoding="utf-8")
    )
    prices = manifest["cost_accounting"]
    for run_id, model in RUNS.items():
        total = reprice(run_id, model, prices)
        print(f"{run_id}: ${total:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
