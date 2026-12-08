"""extract_lifecycle.py — Task 1(d) evidence.

Reads logs/run.log and prints one representative booking turn's full lifecycle
trace with per-step token counts, latency, and observations.

Usage:
    python scripts/extract_lifecycle.py               # first booking turn
    python scripts/extract_lifecycle.py --session T-S3 --turn 1
    python scripts/extract_lifecycle.py --all         # aggregate per-purpose totals
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

LOG = Path(__file__).parent.parent / "logs" / "run.log"


def _load(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def _find_booking_turn(rows: list[dict]) -> tuple[str, int] | None:
    """Return (session_id, turn) for the first turn that contains a book_room call."""
    for r in rows:
        if r.get("kind") == "tool_call" and r.get("tool") == "book_room" and r.get("ok"):
            return r.get("session_id"), r.get("turn")
    return None


def print_turn(rows: list[dict], session_id: str, turn: int) -> None:
    turn_rows = [r for r in rows
                 if r.get("session_id") == session_id and r.get("turn") == turn]
    if not turn_rows:
        print(f"No rows found for session={session_id} turn={turn}")
        return

    print(f"\n{'='*70}")
    print(f"Lifecycle trace — session {session_id!r}  turn {turn}")
    print(f"{'='*70}")

    total_prompt = total_completion = total_ms = 0
    llm_calls = 0

    for r in turn_rows:
        kind = r.get("kind")

        if kind == "lifecycle":
            step = r.get("step", "?")
            extras = {k: v for k, v in r.items()
                      if k not in {"ts", "kind", "session_id", "turn", "step", "len"}}
            if extras:
                print(f"  [lifecycle] {step:<30s}  {extras}")
            else:
                print(f"  [lifecycle] {step}")

        elif kind == "llm_call":
            purpose = r.get("purpose", "?")
            pt = r.get("prompt_tokens", 0)
            ct = r.get("completion_tokens", 0)
            tt = r.get("total_tokens", 0)
            ms = r.get("latency_ms", 0)
            ok = r.get("ok", True)
            total_prompt += pt
            total_completion += ct
            total_ms += ms
            llm_calls += 1
            print(f"  [llm_call]  purpose={purpose:<6s}  "
                  f"prompt={pt:4d}  completion={ct:3d}  total={tt:4d}  "
                  f"latency={ms:.0f}ms  ok={ok}")

        elif kind == "tool_call":
            tool = r.get("tool", "?")
            ok = r.get("ok")
            result = r.get("result", "")
            if isinstance(result, dict):
                result = json.dumps(result)[:80]
            print(f"  [tool_call] {tool:<30s}  ok={ok}  result={str(result)[:60]!r}")

        elif kind == "confirm":
            print(f"  [confirm]   action={r.get('action_type','?')}  "
                  f"confirmed={r.get('confirmed')}")

    print(f"\n  --- Turn totals: {llm_calls} LLM calls, "
          f"{total_prompt} prompt tok, {total_completion} completion tok, "
          f"{total_prompt+total_completion} total, {total_ms:.0f}ms ---")


def print_aggregates(rows: list[dict]) -> None:
    from collections import defaultdict
    by_purpose: dict[str, dict] = defaultdict(lambda: {"calls": 0, "prompt": 0,
                                                        "completion": 0, "total": 0,
                                                        "ms": 0.0})
    tool_counts: dict[str, int] = defaultdict(int)
    tool_ok: dict[str, int] = defaultdict(int)

    for r in rows:
        if r.get("kind") == "llm_call":
            p = r.get("purpose", "other")
            by_purpose[p]["calls"] += 1
            by_purpose[p]["prompt"] += r.get("prompt_tokens", 0)
            by_purpose[p]["completion"] += r.get("completion_tokens", 0)
            by_purpose[p]["total"] += r.get("total_tokens", 0)
            by_purpose[p]["ms"] += r.get("latency_ms", 0)
        elif r.get("kind") == "tool_call":
            t = r.get("tool", "?")
            tool_counts[t] += 1
            if r.get("ok"):
                tool_ok[t] += 1

    print(f"\n{'='*70}")
    print("Aggregate per-purpose LLM usage (full run)")
    print(f"{'='*70}")
    print(f"  {'purpose':<10s}  {'calls':>6s}  {'prompt':>8s}  "
          f"{'completion':>10s}  {'total':>7s}  {'avg_ms':>7s}")
    for pur, d in sorted(by_purpose.items()):
        avg_ms = d["ms"] / d["calls"] if d["calls"] else 0
        print(f"  {pur:<10s}  {d['calls']:>6d}  {d['prompt']:>8d}  "
              f"{d['completion']:>10d}  {d['total']:>7d}  {avg_ms:>6.1f}")

    if tool_counts:
        print(f"\nTool-call outcomes:")
        for t in sorted(tool_counts):
            ok = tool_ok[t]
            total = tool_counts[t]
            print(f"  {t:<30s}  {ok}/{total} ok")


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract lifecycle trace from run.log")
    ap.add_argument("--log", default=str(LOG))
    ap.add_argument("--session", default=None)
    ap.add_argument("--turn", type=int, default=None)
    ap.add_argument("--all", action="store_true", help="show aggregate per-purpose totals")
    args = ap.parse_args()

    path = Path(args.log)
    if not path.exists():
        print(f"ERROR: log not found at {path}. Run scenarios first:\n"
              "  python scripts/run_scenarios.py", file=sys.stderr)
        return 1

    rows = _load(path)
    if not rows:
        print("ERROR: log is empty.", file=sys.stderr)
        return 1

    if args.all:
        print_aggregates(rows)
        return 0

    session_id = args.session
    turn = args.turn

    if session_id is None or turn is None:
        result = _find_booking_turn(rows)
        if result is None:
            # fall back to first turn
            first = rows[0]
            session_id = session_id or first.get("session_id", "?")
            turn = turn or first.get("turn", 1)
            print("(No booking turn found — showing first turn instead.)")
        else:
            session_id = session_id or result[0]
            turn = turn or result[1]

    print_turn(rows, session_id, turn)
    print_aggregates(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
