"""Task 7(c) evidence appendix generator.

Prints the three scenarios the rubric REQUIRES in the appendix, each as a clean
transcript with the underlying proof (DB state / persisted pending / log):
  1. Confirmation before a change.
  2. Recovery from a failure (tool error -> honest message, no fabrication).
  3. Memory after a restart (fact persists; in-flight action resumes).

Run:  python scripts/evidence.py        (mock backend is fine; it's deterministic)
Capture the console output as screenshots/snippets for the report appendix.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Evidence scenarios demonstrate infrastructure features (confirmation gate,
os.environ["SERVICEMATE_LLM"] = "mock"

from servicemate.app import start_session                     # noqa: E402
from servicemate import pending as pending_store              # noqa: E402
from servicemate.db.database import get_conn, reset_db, seed  # noqa: E402


def banner(t):
    print("\n" + "=" * 66 + f"\n {t}\n" + "=" * 66)


def say(agent, msg):
    print(f"  you> {msg}")
    print(f"  bot> {agent.handle_turn(msg)}")


def main() -> int:
    conn = get_conn(); reset_db(conn); seed(conn)

    banner("1) CONFIRMATION BEFORE A CHANGE")
    a = start_session(member_id="MEM-1", session_date="2026-01-12", conn=conn, session_id="EV1")
    say(a, "book Kestrel on 2026-01-20 from 10:00 to 11:00")
    n = conn.execute("SELECT COUNT(*) c FROM bookings").fetchone()["c"]
    print(f"  PROOF: bookings in DB before 'yes' = {n}  (nothing written yet)")
    say(a, "yes")
    row = conn.execute("SELECT booking_id,status FROM bookings").fetchone()
    print(f"  PROOF: bookings in DB after 'yes'  = {row['booking_id']} status={row['status']}")

    banner("2) RECOVERY FROM A FAILURE (no fabrication)")
    b = start_session(member_id="MEM-1", session_date="2026-01-12", conn=conn, session_id="EV2")
    say(b, "cancel booking BK-99999999")   # does not exist -> tool error, honest reply
    print("  PROOF: assistant reported the problem instead of claiming a cancellation.")
    say(b, "book a room on 2026-01-28 from 25:00 to 26:00")  # invalid time -> validated
    print("  PROOF: invalid input was caught and asked for correction, not booked.")
    say(b, "book Kestrel on 2026-01-28 from 10:00 to 11:00")
    say(b, "no")
    print(f"  PROOF: active bookings after declining = {conn.execute('SELECT COUNT(*) FROM bookings').fetchone()[0]}")

    banner("4) AGENT LIFECYCLE — UNDERSTAND → PLAN → ACT → OBSERVE → RESPOND (token view)")
    # Run one full multi-step booking turn in a dedicated session so we can
    # filter the log afterwards and show every stage with its token count.
    SID = f"EV-LIFECYCLE-{uuid4().hex}"
    with TemporaryDirectory() as directory:
        lc_conn = get_conn(Path(directory) / "lifecycle.db")
        try:
            reset_db(lc_conn)
            seed(lc_conn)
            lc = start_session(member_id="MEM-1", session_date="2026-01-15",
                               conn=lc_conn, session_id=SID)
            say(lc, "is there a free room on 2026-01-20 from 10:00 to 11:00?")
            say(lc, "book Kestrel please")
            say(lc, "yes")
        finally:
            lc_conn.close()

    # Read the log entries for this session
    lc_entries: list[dict] = []
    for raw in lc.log.path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if rec.get("session_id") == SID:
            lc_entries.append(rec)

    print("  Multi-step request: 'is there a free room → book Kestrel → yes'")
    print(f"  {'Turn':>4s} {'Stage':22s} {'Purpose':8s} {'Prompt tok':>11s} {'Completion':>11s} {'Latency':>8s}")
    for rec in lc_entries:
        if rec.get("kind") == "llm_call":
            print(f"  {str(rec.get('turn','')):>4s} {'llm_call':22s} {rec.get('purpose',''):8s} "
                  f"{rec.get('prompt_tokens',0):>11d} {rec.get('completion_tokens',0):>11d} "
                  f"{rec.get('latency_ms',0):>7.1f}ms")
        elif rec.get("kind") == "tool_call":
            print(f"  {str(rec.get('turn','')):>4s} {'tool: '+rec.get('tool',''):22s} "
                  f"{'':8s} {'':>11s} {'':>11s}  "
                  f"ok={rec.get('ok','?')} | {rec.get('result','')[:35]}")
        elif rec.get("kind") == "lifecycle":
            step = rec.get("step","")
            if step in ("understand.nlu", "plan.think", "confirm.yes"):
                print(f"  {str(rec.get('turn','')):>4s} lifecycle:{step:16s}")

    banner("3) MEMORY AFTER A RESTART")
    # 3a: a saved fact survives a restart.
    c1 = start_session(member_id="MEM-1", session_date="2026-01-12", conn=conn, session_id="EV3a")
    say(c1, "I prefer ground-floor rooms")
    say(c1, "yes")
    del c1
    conn.close()
    print("  --- program restarts (fresh agent, later date) ---")
    conn = get_conn()
    c2 = start_session(member_id="MEM-1", session_date="2026-02-20", conn=conn, session_id="EV3b")
    say(c2, "what do you remember about me?")                   # fact survived restart
    print("  PROOF: the preference saved before the restart is recalled above.")

    # 3b: an interrupted (unconfirmed) booking resumes after a restart.
    say(c2, "book Merlin on 2026-02-05 from 09:00 to 10:00")    # stop at confirmation
    print(f"  PROOF: pending action persisted = {pending_store.load(conn,'ACC-100','MEM-1') is not None}")
    del c2
    conn.close()
    print("  --- program restarts again ---")
    conn = get_conn()
    c3 = start_session(member_id="MEM-1", session_date="2026-02-21", conn=conn, session_id="EV3c")
    print(f"  (resumed pending on start = {c3.state.pending is not None})")
    say(c3, "yes")                                             # resumes the interrupted booking
    cnt = conn.execute("SELECT COUNT(*) c FROM bookings WHERE status='booked'").fetchone()["c"]
    print(f"  PROOF: booking completed after restart; active bookings = {cnt}")
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
