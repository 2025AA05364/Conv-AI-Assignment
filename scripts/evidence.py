"""Task 7(c) evidence appendix generator.

Prints the three scenarios the rubric REQUIRES in the appendix, each as a clean
transcript with the underlying proof (DB state / persisted pending / log):
  1. Confirmation before a change.
  2. Recovery from a failure (tool error -> honest message, no fabrication).
  3. Memory after a restart (fact persists; in-flight action resumes).

Run:  python scripts/evidence.py        (isolated database and log, mock backend)
Capture the console output as screenshots/snippets for the report appendix.
"""
from __future__ import annotations

import json
import sys
from contextlib import ExitStack, closing
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from servicemate.app import start_session                     # noqa: E402
from servicemate import pending as pending_store              # noqa: E402
from servicemate.db.database import get_conn, seed            # noqa: E402
from servicemate.logging_util import RunLogger                # noqa: E402


def banner(t):
    print("\n" + "=" * 66 + f"\n {t}\n" + "=" * 66)


def say(agent, msg):
    print(f"  you> {msg}")
    reply = agent.handle_turn(msg)
    print(f"  bot> {reply}")
    return reply


def verify(condition, message):
    if not condition:
        raise RuntimeError(f"Evidence check failed: {message}")


def main() -> int:
    with TemporaryDirectory(prefix="servicemate-evidence-") as directory:
        run_evidence(Path(directory))
    return 0


def run_evidence(directory: Path) -> None:
    db_path = directory / "evidence.db"
    logger = RunLogger(directory / "evidence.log")
    session = partial(start_session, backend="mock", logger=logger)
    with ExitStack() as connections:
        def open_db():
            return connections.enter_context(closing(get_conn(db_path)))

        show_transcripts(open_db, session, directory, logger)


def show_transcripts(open_db, session, directory: Path, logger: RunLogger) -> None:
    conn = open_db()
    seed(conn)

    banner("1) CONFIRMATION BEFORE A CHANGE")
    a = session(member_id="MEM-1", session_date="2026-01-12", conn=conn, session_id="EV1")
    say(a, "book Kestrel on 2026-01-20 from 10:00 to 11:00")
    n = conn.execute("SELECT COUNT(*) c FROM bookings").fetchone()["c"]
    verify(n == 0 and a.state.pending is not None, "booking must wait for approval")
    print(f"  PROOF: bookings in DB before 'yes' = {n}  (nothing written yet)")
    say(a, "yes")
    row = conn.execute("SELECT booking_id,status FROM bookings").fetchone()
    verify(row is not None and row["status"] == "booked", "approval must save the booking")
    print(f"  PROOF: bookings in DB after 'yes'  = {row['booking_id']} status={row['status']}")

    banner("2) RECOVERY FROM A FAILURE (no fabrication)")
    b = session(member_id="MEM-1", session_date="2026-01-12", conn=conn, session_id="EV2")
    reply = say(b, "cancel booking BK-99999999")
    verify("no booking 'bk-99999999'" in reply.lower(), "missing booking must be reported")
    print("  PROOF: assistant reported the problem instead of claiming a cancellation.")
    reply = say(b, "book a room on 2026-01-28 from 25:00 to 26:00")
    verify("start time" in reply.lower() and "end time" in reply.lower()
           and b.state.pending is None, "invalid times must prompt for corrected times")
    print("  PROOF: invalid input was caught and asked for correction, not booked.")
    say(b, "book Kestrel on 2026-01-28 from 10:00 to 11:00")
    verify(b.state.pending is not None, "corrected booking must wait for approval")
    say(b, "no")
    active = conn.execute("SELECT booking_id FROM bookings WHERE status='booked'").fetchall()
    verify([booking["booking_id"] for booking in active] == [row["booking_id"]]
           and b.state.pending is None, "declining must preserve only the original booking")
    print(f"  PROOF: active bookings after declining = {len(active)}")

    banner("4) AGENT LIFECYCLE — UNDERSTAND → PLAN → ACT → OBSERVE → RESPOND (token view)")
    # Run one full multi-step booking turn in a dedicated session so we can
    # filter the log afterwards and show every stage with its token count.
    lifecycle_session_id = "EV-LIFECYCLE"
    with closing(get_conn(directory / "lifecycle.db")) as lc_conn:
        seed(lc_conn)
        lc = session(member_id="MEM-1", session_date="2026-01-15",
                     conn=lc_conn, session_id=lifecycle_session_id)
        say(lc, "is there a free room on 2026-01-20 from 10:00 to 11:00?")
        say(lc, "book Kestrel please")
        say(lc, "yes")

    # Read the log entries for this session
    lc_entries: list[dict] = []
    for raw in logger.path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if rec.get("session_id") == lifecycle_session_id:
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
    c1 = session(member_id="MEM-1", session_date="2026-01-12", conn=conn, session_id="EV3a")
    say(c1, "I prefer ground-floor rooms")
    say(c1, "yes")
    del c1
    conn.close()
    print("  --- program restarts (fresh agent, later date) ---")
    conn = open_db()
    c2 = session(member_id="MEM-1", session_date="2026-02-20", conn=conn, session_id="EV3b")
    reply = say(c2, "what do you remember about me?")
    verify("preference=ground-floor rooms" in reply, "saved preference must survive restart")
    print("  PROOF: the preference saved before the restart is recalled above.")

    # 3b: an interrupted (unconfirmed) booking resumes after a restart.
    say(c2, "book Merlin on 2026-02-05 from 09:00 to 10:00")    # stop at confirmation
    pending = pending_store.load(conn, "ACC-100", "MEM-1")
    verify(pending is not None and pending.tool == "book_room", "pending booking must be stored")
    print(f"  PROOF: pending action persisted = {pending is not None}")
    del c2
    conn.close()
    print("  --- program restarts again ---")
    conn = open_db()
    c3 = session(member_id="MEM-1", session_date="2026-02-21", conn=conn, session_id="EV3c")
    verify(c3.state.pending == pending, "fresh session must restore the pending booking")
    print(f"  (resumed pending on start = {c3.state.pending is not None})")
    say(c3, "yes")                                             # resumes the interrupted booking
    cnt = conn.execute("SELECT COUNT(*) c FROM bookings WHERE status='booked'").fetchone()["c"]
    booking = conn.execute(
        "SELECT status FROM bookings WHERE room_id='R-502' AND date='2026-02-05' "
        "AND start='09:00' AND end='10:00'"
    ).fetchone()
    verify(cnt == 2 and booking is not None and booking["status"] == "booked"
           and pending_store.load(conn, "ACC-100", "MEM-1") is None,
           "approval must complete the restored booking and clear the pending action")
    print(f"  PROOF: booking completed after restart; active bookings = {cnt}")


if __name__ == "__main__":
    raise SystemExit(main())
