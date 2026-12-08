"""Task 3d: an interrupted confirmation resumes from saved state after restart,
and ServiceMate never claims success that did not happen."""
from servicemate.app import start_session
from servicemate import pending as pending_store


def test_pending_action_survives_restart(conn):
    # Session A: ask to book, stop at confirmation, then "crash" (drop agent).
    a = start_session(member_id="MEM-1", session_date="2026-01-12", backend="mock",
                      conn=conn, session_id="R1")
    r = a.handle_turn("book Kestrel on 2026-01-20 from 10:00 to 11:00")
    assert "go ahead" in r.lower()
    assert conn.execute("SELECT COUNT(*) c FROM bookings").fetchone()["c"] == 0
    # pending is persisted
    assert pending_store.load(conn, "ACC-100", "MEM-1") is not None
    del a

    # Session B: fresh agent (restart), same member -> resumes and user confirms.
    b = start_session(member_id="MEM-1", session_date="2026-01-21", backend="mock",
                      conn=conn, session_id="R2")
    assert b.state.pending is not None            # resumed from DB
    reply = b.handle_turn("yes")
    assert "booked" in reply.lower()
    assert conn.execute("SELECT COUNT(*) c FROM bookings WHERE status='booked'").fetchone()["c"] == 1
    assert pending_store.load(conn, "ACC-100", "MEM-1") is None   # cleared after commit


def test_declining_after_restart_writes_nothing(conn):
    a = start_session(member_id="MEM-1", session_date="2026-01-12", backend="mock",
                      conn=conn, session_id="R3")
    a.handle_turn("book Merlin on 2026-01-20 from 09:00 to 10:00")
    del a
    b = start_session(member_id="MEM-1", session_date="2026-01-21", backend="mock",
                      conn=conn, session_id="R4")
    b.handle_turn("no")
    assert conn.execute("SELECT COUNT(*) c FROM bookings").fetchone()["c"] == 0
    assert pending_store.load(conn, "ACC-100", "MEM-1") is None
