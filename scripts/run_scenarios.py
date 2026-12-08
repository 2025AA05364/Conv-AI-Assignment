"""Replay the test scenarios through ServiceMate end-to-end.

Resets the DB, runs every session in order (sharing one DB so returning
customers and privacy across members are exercised), prints a transcript, and
checks each turn's `expect_contains`. Every LLM/tool call is written to the log
(logs/run.log) so report numbers trace back to it (Section 6).

Usage:
  python scripts/run_scenarios.py                 # mock backend (default)
  SERVICEMATE_LLM=ollama python scripts/run_scenarios.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from servicemate.app import start_session                     # noqa: E402
from servicemate.db.database import get_conn, reset_db, seed  # noqa: E402

SCENARIOS = ROOT / "tests" / "test_data" / "scenarios.json"


def main() -> int:
    data = json.loads(SCENARIOS.read_text())
    conn = get_conn()
    reset_db(conn)
    seed(conn)

    total = passed = failed = 0
    tags: Counter = Counter()
    failures: list[str] = []

    for sess in data["sessions"]:
        print(f"\n=== {sess['session_id']} | member {sess['member']} | {sess['date']} ===")
        print(f"    ({sess.get('note','')})")
        agent = start_session(member_id=sess["member"], session_date=sess["date"],
                              session_id=sess["session_id"], conn=conn)
        for turn in sess["turns"]:
            u = turn["user"]
            reply = agent.handle_turn(u)
            print(f"  you> {u}")
            print(f"  bot> {reply}")
            tags[turn.get("tag", "untagged")] += 1
            total += 1
            exp = turn.get("expect_contains")
            if exp is not None:
                if exp.lower() in reply.lower():
                    passed += 1
                else:
                    failed += 1
                    failures.append(f"{sess['session_id']} :: {u!r} expected {exp!r}")

    print("\n" + "=" * 60)
    print(f"Turns run: {total} | assertions passed: {passed} | failed: {failed}")
    print("Coverage by tag:")
    for tag, n in sorted(tags.items()):
        print(f"  {tag:24s} {n}")
    if failures:
        print("\nFailed assertions:")
        for f in failures:
            print("  -", f)
    conn.close()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
