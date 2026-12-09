"""Task 3d: an interrupted confirmation resumes from saved state after restart,
and ServiceMate never claims success that did not happen."""
from contextlib import closing

import pytest

from servicemate.app import start_session
from servicemate import pending as pending_store
from servicemate.db.database import get_conn, reset_db, seed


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


@pytest.mark.parametrize("write_completed", [False, True])
def test_interrupted_ticket_confirmation_can_be_retried(tmp_path, monkeypatch, write_completed):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    db = tmp_path / "restart.db"
    with closing(get_conn(db)) as conn:
        reset_db(conn)
        seed(conn)
        agent = start_session(member_id="MEM-1", session_date="2026-01-12", backend="mock", conn=conn)
        assert "go ahead" in agent.handle_turn("The projector in Kestrel is broken").lower()
        with monkeypatch.context() as patch:
            if write_completed:
                patch.setattr(pending_store, "clear", interrupt)
            else:
                patch.setattr(agent, "_run_tool", interrupt)
            with pytest.raises(KeyboardInterrupt):
                agent.handle_turn("yes")
        assert conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == int(write_completed)

    with closing(get_conn(db)) as conn:
        resumed = start_session(member_id="MEM-1", session_date="2026-01-13", backend="mock", conn=conn)
        assert resumed.state.pending is not None
        assert "ticket" in resumed.handle_turn("yes").lower()
        assert conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM memory_events WHERE kind='ticket'").fetchone()[0] == 1
        assert pending_store.load(conn, "ACC-100", "MEM-1") is None
