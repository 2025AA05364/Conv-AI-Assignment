"""Task 3 evidence: tool validation, confirmation, idempotency, ownership."""
import pytest

from servicemate.tools.base import ToolContext, ToolError
from servicemate.tools.facilities import (_book_room, _cancel_booking,
                                           _check_availability, _raise_ticket)


def ctx(conn, member="MEM-1"):
    return ToolContext(conn=conn, account_id="ACC-100", member_id=member,
                       session_date="2026-01-12", session_id="T")


def test_availability_returns_free_rooms(conn):
    r = _check_availability(ctx(conn), {"date": "2026-01-12", "start": "10:00", "end": "11:00", "capacity": 4})
    assert r.ok and len(r.data) >= 1


def test_book_requires_confirmation_first(conn):
    args = {"room": "Kestrel", "date": "2026-01-12", "start": "10:00", "end": "11:00"}
    r = _book_room(ctx(conn), args)
    assert r.needs_confirmation is True
    # nothing written yet
    assert conn.execute("SELECT COUNT(*) c FROM bookings").fetchone()["c"] == 0


def test_book_is_idempotent(conn):
    args = {"room": "Kestrel", "date": "2026-01-12", "start": "10:00", "end": "11:00", "confirm": True}
    r1 = _book_room(ctx(conn), args)
    r2 = _book_room(ctx(conn), args)  # identical confirmed repeat
    assert r1.ok and r2.ok
    assert r2.data.get("duplicate") is True
    assert conn.execute("SELECT COUNT(*) c FROM bookings").fetchone()["c"] == 1


def test_cancelled_slot_can_be_booked_again(conn):
    context = ctx(conn)
    args = {"room": "Kestrel", "date": "2026-01-12", "start": "10:00", "end": "11:00", "confirm": True}
    original = _book_room(context, args).data["booking_id"]
    assert _cancel_booking(context, {"booking_id": original, "confirm": True}).ok

    replacement = _book_room(context, args).data["booking_id"]
    assert replacement != original
    assert _book_room(context, args).data == {"booking_id": replacement, "duplicate": True}
    rows = conn.execute("SELECT booking_id, status FROM bookings").fetchall()
    assert {row["booking_id"]: row["status"] for row in rows} == {
        original: "cancelled", replacement: "booked",
    }


def test_double_booking_same_slot_rejected(conn):
    _book_room(ctx(conn), {"room": "Kestrel", "date": "2026-01-12", "start": "10:00", "end": "11:00", "confirm": True})
    r = _book_room(ctx(conn), {"room": "Kestrel", "date": "2026-01-12", "start": "10:30", "end": "11:30", "confirm": True})
    assert r.ok is False and "no longer free" in r.message


def test_cancel_ownership_enforced(conn):
    r = _book_room(ctx(conn, "MEM-1"), {"room": "Merlin", "date": "2026-01-12", "start": "09:00", "end": "10:00", "confirm": True})
    bid = r.data["booking_id"]
    # MEM-2 may not cancel MEM-1's booking
    denied = _cancel_booking(ctx(conn, "MEM-2"), {"booking_id": bid, "confirm": True})
    assert denied.ok is False and "not yours" in denied.message
    assert conn.execute("SELECT status FROM bookings WHERE booking_id=?", (bid,)).fetchone()["status"] == "booked"


def test_invalid_date_is_caught(conn):
    # raw tool raises a validation error; the agent converts this to ok=False.
    with pytest.raises(ToolError):
        _check_availability(ctx(conn), {"date": "13/01/2026", "start": "10:00", "end": "11:00"})


def test_ticket_idempotent(conn):
    a = {"location": "Kestrel", "description": "projector dead", "confirm": True}
    t1 = _raise_ticket(ctx(conn), a)
    t2 = _raise_ticket(ctx(conn), a)
    assert t1.ok and t2.data.get("duplicate") is True
    assert conn.execute("SELECT COUNT(*) c FROM tickets").fetchone()["c"] == 1
