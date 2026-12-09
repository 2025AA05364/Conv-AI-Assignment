"""Office-facilities-desk tools (V03 domain).

Reads:  check_room_availability, list_my_bookings, get_room_info
Writes: book_room, cancel_booking, raise_maintenance_ticket
"""
from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime

from .base import Tool, ToolContext, ToolError, ToolResult, idem_key, register, require

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME_RE = re.compile(r"^\d{2}:\d{2}$")


def _validate_date(d: str) -> str:
    require(bool(_DATE_RE.match(d or "")), f"date must be YYYY-MM-DD, got {d!r}")
    try:
        datetime.strptime(d, "%Y-%m-%d")
    except ValueError:
        raise ToolError(f"{d!r} is not a real date")
    return d


def _validate_time(t: str, label: str) -> str:
    require(bool(_TIME_RE.match(t or "")), f"{label} must be HH:MM (24h), got {t!r}")
    hh, mm = int(t[:2]), int(t[3:])
    require(0 <= hh < 24 and 0 <= mm < 60, f"{label} is not a valid time: {t!r}")
    return t


def _overlaps(conn, room_id, date, start, end) -> bool:
    row = conn.execute(
        """SELECT COUNT(*) AS c FROM bookings
           WHERE room_id=? AND date=? AND status='booked'
             AND NOT (end <= ? OR start >= ?)""",
        (room_id, date, start, end),
    ).fetchone()
    return row["c"] > 0


# -- READ tools -------------------------------------------------------------

def _check_availability(ctx: ToolContext, args: dict) -> ToolResult:
    date = _validate_date(args.get("date"))
    start = _validate_time(args.get("start"), "start")
    end = _validate_time(args.get("end"), "end")
    require(start < end, "start must be before end")
    capacity = int(args.get("capacity") or 1)
    floor = args.get("floor")
    needs_vc = bool(args.get("needs_vc", False))

    q = "SELECT * FROM rooms WHERE capacity >= ?"
    params: list = [capacity]
    if floor:
        q += " AND floor = ?"
        params.append(str(floor))
    if needs_vc:
        q += " AND has_vc = 1"
    rooms = ctx.conn.execute(q, params).fetchall()
    free = [dict(r) for r in rooms if not _overlaps(ctx.conn, r["room_id"], date, start, end)]
    if not free:
        return ToolResult(ok=True, message=f"No rooms free on {date} {start}-{end} for your criteria.", data=[])
    names = ", ".join(f"{r['name']} (cap {r['capacity']}, fl {r['floor']})" for r in free)
    return ToolResult(ok=True, message=f"{len(free)} room(s) free: {names}", data=free)


def _list_my_bookings(ctx: ToolContext, args: dict) -> ToolResult:
    rows = ctx.conn.execute(
        """SELECT b.*, r.name AS room_name FROM bookings b JOIN rooms r ON r.room_id=b.room_id
           WHERE b.member_id=? AND b.status='booked' ORDER BY b.date, b.start""",
        (ctx.member_id,),
    ).fetchall()
    data = [dict(r) for r in rows]
    if not data:
        return ToolResult(ok=True, message="You have no active bookings.", data=[])
    desc = "; ".join(f"{r['booking_id']}: {r['room_name']} {r['date']} {r['start']}-{r['end']}" for r in data)
    return ToolResult(ok=True, message=f"Your bookings: {desc}", data=data)


def _get_room_info(ctx: ToolContext, args: dict) -> ToolResult:
    name = (args.get("room") or "").strip()
    require(bool(name), "room name required")
    row = ctx.conn.execute("SELECT * FROM rooms WHERE lower(name)=lower(?)", (name,)).fetchone()
    if not row:
        return ToolResult(ok=False, message=f"No room named {name!r}.")
    r = dict(row)
    return ToolResult(ok=True, message=f"{r['name']}: floor {r['floor']}, capacity {r['capacity']}, VC={'yes' if r['has_vc'] else 'no'}", data=r)


# -- WRITE tools ------------------------------------------------------------

def _book_room(ctx: ToolContext, args: dict) -> ToolResult:
    room_name = (args.get("room") or "").strip()
    date = _validate_date(args.get("date"))
    start = _validate_time(args.get("start"), "start")
    end = _validate_time(args.get("end"), "end")
    require(start < end, "start must be before end")
    require(bool(room_name), "room name required")

    room = ctx.conn.execute("SELECT * FROM rooms WHERE lower(name)=lower(?)", (room_name,)).fetchone()
    require(room is not None, f"no room named {room_name!r}")

    preview = f"Book {room['name']} on {date} {start}-{end} for you."
    if not args.get("confirm"):
        return ToolResult(ok=True, message="Please confirm this booking.",
                          needs_confirmation=True, confirmation_preview=preview)

    # Idempotency first: an identical confirmed repeat returns the existing
    # booking rather than being mistaken for a clash with itself.
    key = idem_key(ctx.member_id, "book", room["room_id"], date, start, end)
    with ctx.conn:
        if not ctx.conn.in_transaction:
            ctx.conn.execute("BEGIN IMMEDIATE")
        existing = ctx.conn.execute(
            "SELECT booking_id, status FROM bookings WHERE idem_key=?", (key,)
        ).fetchone()
        if existing and existing["status"] == "booked":
            return ToolResult(ok=True, message=f"Already booked (booking {existing['booking_id']}).",
                              data={"booking_id": existing["booking_id"], "duplicate": True})

        if _overlaps(ctx.conn, room["room_id"], date, start, end):
            return ToolResult(ok=False, message=f"{room['name']} is no longer free for {date} {start}-{end}.")

        if existing:
            ctx.conn.execute("UPDATE bookings SET idem_key=NULL WHERE booking_id=?", (existing["booking_id"],))
        bid = "BK-" + uuid.uuid4().hex[:8]
        ctx.conn.execute(
            "INSERT INTO bookings VALUES (?,?,?,?,?,?,?,?,?,?)",
            (bid, ctx.account_id, ctx.member_id, room["room_id"], date, start, end,
             "booked", datetime.now(UTC).isoformat(timespec="seconds"), key),
        )
        ctx.conn.execute(
            "INSERT INTO memory_events (account_id, member_id, date, kind, summary) VALUES (?,?,?,?,?)",
            (ctx.account_id, ctx.member_id, date, "booking", f"Booked {room['name']} {start}-{end}"),
        )
    return ToolResult(ok=True, message=f"Booked {room['name']} on {date} {start}-{end}. Ref {bid}.",
                      data={"booking_id": bid, "room": room["name"], "date": date, "start": start, "end": end})


def _cancel_booking(ctx: ToolContext, args: dict) -> ToolResult:
    bid = (args.get("booking_id") or "").strip()
    require(bool(bid), "booking_id required")
    row = ctx.conn.execute(
        "SELECT * FROM bookings WHERE booking_id=? COLLATE NOCASE", (bid,)
    ).fetchone()
    require(row is not None, f"no booking {bid!r}")
    bid = row["booking_id"]  # use canonical stored form
    # Ownership: private record — must belong to the acting member.
    if row["member_id"] != ctx.member_id:
        return ToolResult(ok=False, message=f"Booking {bid} is not yours; you can only cancel your own bookings.")
    if row["status"] != "booked":
        return ToolResult(ok=True, message=f"Booking {bid} is already {row['status']}.", data={"already": True})

    preview = f"Cancel booking {bid}."
    if not args.get("confirm"):
        return ToolResult(ok=True, message="Please confirm this cancellation.",
                          needs_confirmation=True, confirmation_preview=preview)

    ctx.conn.execute("UPDATE bookings SET status='cancelled' WHERE booking_id=?", (bid,))
    ctx.conn.commit()
    return ToolResult(ok=True, message=f"Cancelled booking {bid}.", data={"booking_id": bid})


def _raise_ticket(ctx: ToolContext, args: dict) -> ToolResult:
    location = (args.get("location") or "").strip()
    description = (args.get("description") or "").strip()
    require(bool(location), "location required (room or area)")
    require(len(description) >= 3, "please describe the issue")

    preview = f"Raise a maintenance ticket for {location}: {description!r}."
    if not args.get("confirm"):
        return ToolResult(ok=True, message="Please confirm raising this ticket.",
                          needs_confirmation=True, confirmation_preview=preview)

    key = idem_key(ctx.member_id, "ticket", location, description, ctx.session_date)
    existing = ctx.conn.execute("SELECT ticket_id FROM tickets WHERE idem_key=?", (key,)).fetchone()
    if existing:
        return ToolResult(ok=True, message=f"Ticket already open ({existing['ticket_id']}).",
                          data={"ticket_id": existing["ticket_id"], "duplicate": True})

    tid = "TK-" + uuid.uuid4().hex[:8]
    ctx.conn.execute(
        "INSERT INTO tickets VALUES (?,?,?,?,?,?,?,?)",
        (tid, ctx.account_id, ctx.member_id, location, description, "open",
         datetime.now(UTC).isoformat(timespec="seconds"), key),
    )
    ctx.conn.execute(
        "INSERT INTO memory_events (account_id, member_id, date, kind, summary) VALUES (?,?,?,?,?)",
        (ctx.account_id, ctx.member_id, ctx.session_date, "ticket", f"Raised ticket for {location}"),
    )
    ctx.conn.commit()
    return ToolResult(ok=True, message=f"Raised maintenance ticket {tid} for {location}.", data={"ticket_id": tid})


def register_all() -> None:
    register(Tool("check_room_availability",
                  "Find meeting rooms free in a time window.",
                  {"date": "str YYYY-MM-DD", "start": "str HH:MM", "end": "str HH:MM",
                   "capacity": "int (optional)", "floor": "str (optional)", "needs_vc": "bool (optional)"},
                  _check_availability))
    register(Tool("list_my_bookings", "List the current member's active bookings.", {}, _list_my_bookings))
    register(Tool("get_room_info", "Get details of a named room.", {"room": "str"}, _get_room_info))
    register(Tool("book_room", "Book a room for the current member.",
                  {"room": "str", "date": "str YYYY-MM-DD", "start": "str HH:MM", "end": "str HH:MM",
                   "confirm": "bool"}, _book_room, is_write=True))
    register(Tool("cancel_booking", "Cancel one of the current member's bookings.",
                  {"booking_id": "str", "confirm": "bool"}, _cancel_booking, is_write=True))
    register(Tool("raise_maintenance_ticket", "Raise a maintenance ticket.",
                  {"location": "str", "description": "str", "confirm": "bool"},
                  _raise_ticket, is_write=True))


register_all()
