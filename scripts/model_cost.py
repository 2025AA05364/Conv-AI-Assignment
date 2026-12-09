"""Task 5 — model usage & cost, computed FROM THE LOG (not guesses).

Reads logs/run.log, aggregates per model: #LLM calls, prompt/completion tokens,
mean latency. Projects a monthly cost from an assumed, stated workload and a
price per 1M tokens (set per model; free-tier/local models default to 0).

To compare two models, run the scenarios under each backend first, e.g.:
  SERVICEMATE_LLM=gemini GEMINI_MODEL=gemini-1.5-flash      python scripts/run_scenarios.py
  SERVICEMATE_LLM=gemini GEMINI_MODEL=gemini-1.5-flash-8b   python scripts/run_scenarios.py
(each appends to the same log with its model name), then:
  python scripts/model_cost.py --conversations-per-day 500 --turns-per-conversation 6 \\
      --price gemini-1.5-flash=0.075 --price gemini-1.5-flash-8b=0.0375

Gemini pay-as-you-go prices (USD/1M tokens, as of Dec 2025, <=128K context):
  gemini-1.5-flash      input $0.075   output $0.30
  gemini-1.5-flash-8b   input $0.0375  output $0.15
  gemini-1.5-pro        input $1.25    output $5.00
Free tier (default): 0 cost — report latency/quality instead.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs" / "run.log"


def aggregate(log_path: Path):
    per_model = defaultdict(lambda: {"calls": 0, "prompt": 0, "completion": 0, "latency": 0.0})
    model_turns = defaultdict(set)
    turns = set()
    for ln in log_path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if r.get("kind") != "llm_call":
            continue
        m = per_model[r["model"]]
        m["calls"] += 1
        m["prompt"] += r.get("prompt_tokens", 0)
        m["completion"] += r.get("completion_tokens", 0)
        m["latency"] += r.get("latency_ms", 0.0)
        turn = (r.get("session_id"), r.get("turn"))
        model_turns[r["model"]].add(turn)
        turns.add(turn)
    for model, metrics in per_model.items():
        metrics["turns"] = len(model_turns[model])
    return per_model, len(turns)


def parse_prices(items: list[str]) -> dict[str, float]:
    prices = {}
    for it in items or []:
        if "=" in it:
            k, v = it.split("=", 1)
            prices[k.strip()] = float(v)
    return prices


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--log", default=str(LOG))
    p.add_argument("--conversations-per-day", type=int, default=500)
    p.add_argument("--turns-per-conversation", type=int, default=6)
    p.add_argument("--price", action="append", default=[],
                   help="MODEL=USD_per_1M_tokens, repeatable (default 0 = local)")
    args = p.parse_args(argv)

    log_path = Path(args.log)
    if not log_path.exists():
        print(f"No log at {log_path}. Run scripts/run_scenarios.py first.")
        return 1
    per_model, measured_turns = aggregate(log_path)
    if not per_model:
        print("No llm_call records in the log yet.")
        return 1
    prices = parse_prices(args.price)

    daily_turns = args.conversations_per_day * args.turns_per_conversation
    print(f"Measured turns in log: {measured_turns}")
    print(f"Assumed workload: {args.conversations_per_day} conversations/day x "
          f"{args.turns_per_conversation} turns = {daily_turns} turns/day\n")
    print(f"{'model':20s} {'calls':>6s} {'tok/turn':>9s} {'avg ms':>8s} {'$/1M':>7s} {'$/month':>10s}")
    for model, m in sorted(per_model.items()):
        total_tok = m["prompt"] + m["completion"]
        calls = m["calls"]
        # tokens per *conversation turn* (a turn may make several llm calls)
        tok_per_turn = total_tok / m["turns"]
        avg_ms = m["latency"] / calls if calls else 0
        price = prices.get(model, 0.0)
        monthly_tokens = tok_per_turn * daily_turns * 30
        monthly_cost = monthly_tokens / 1_000_000 * price
        print(f"{model:20s} {calls:6d} {tok_per_turn:9.1f} {avg_ms:8.1f} {price:7.2f} {monthly_cost:10.2f}")
    print("\nNotes: tokens/turn is measured from the log; monthly cost = tokens/turn x "
          "assumed turns/day x 30 x price/1M. Local models have price 0 (cost is compute/latency).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
