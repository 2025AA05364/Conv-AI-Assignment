"""Deterministic rule-based 'LLM' used by MockLLM.

It is NOT a language model — it is a transparent, reproducible stand-in so the
agent's full code path (prompting, structured parsing, ReAct loop, logging,
memory) runs offline and tests are deterministic. The real path is Gemini.

Conventions shared with agent.py:
  * purpose="nlu":   the last user message is the raw utterance; a line
    "SESSION_DATE: yyyy-mm-dd" appears in the system message for date math.
  * purpose="react": the last user message is a JSON string of the current
    structured state {nlu, slots, scratchpad, free_rooms}. We return a Step.

Limitations (documented for the report): entity extraction is regex-based and
the five seed room names are recognised by name. Use SERVICEMATE_LLM=gemini
for genuine language understanding.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta

from .structured import parse_json

_ROOMS = ("kestrel", "merlin", "harrier", "osprey", "kite")
_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


# -- helpers ----------------------------------------------------------------

def _session_date(messages: list[dict]) -> str:
    for m in messages:
        mm = re.search(r"SESSION_DATE:\s*(\d{4}-\d{2}-\d{2})", m.get("content", ""))
        if mm:
            return mm.group(1)
    return datetime.utcnow().strftime("%Y-%m-%d")


def _last_user(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            return m.get("content", "")
    return ""


def _resolve_date(text: str, session_date: str) -> str | None:
    base = datetime.strptime(session_date, "%Y-%m-%d")
    t = text.lower()
    m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", t)
    if m:
        return m.group(1)
    if "day after tomorrow" in t:
        return (base + timedelta(days=2)).strftime("%Y-%m-%d")
    if "tomorrow" in t:
        return (base + timedelta(days=1)).strftime("%Y-%m-%d")
    if "today" in t:
        return base.strftime("%Y-%m-%d")
    for i, wd in enumerate(_WEEKDAYS):
        if wd in t:
            delta = (i - base.weekday()) % 7
            delta = delta or 7  # "monday" = next monday, not today
            return (base + timedelta(days=delta)).strftime("%Y-%m-%d")
    return None


def _to_24h(hour: int, ampm: str | None, minute: int = 0) -> str:
    if ampm == "pm" and hour != 12:
        hour += 12
    if ampm == "am" and hour == 12:
        hour = 0
    return f"{hour:02d}:{minute:02d}"


def _parse_times(text: str) -> tuple[str | None, str | None]:
    t = text.lower()
    times: list[str] = []
    for m in re.finditer(r"(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", t):
        if m.group(3) is None and m.group(2) is None:
            # bare number — only treat as time if near time words
            span = t[max(0, m.start() - 6):m.end() + 6]
            if not re.search(r"\b(at|from|to|pm|am|:|o'clock)\b", span):
                continue
        hour = int(m.group(1))
        if hour > 23:
            continue
        minute = int(m.group(2) or 0)
        times.append(_to_24h(hour, m.group(3), minute))
    start = times[0] if times else None
    end = times[1] if len(times) > 1 else None
    if start and not end:
        dur = re.search(r"for\s+(\d+)\s*(hour|hr|min)", t)
        hh, mm = int(start[:2]), int(start[3:])
        add_min = 60
        if dur:
            n = int(dur.group(1))
            add_min = n * (60 if dur.group(2).startswith(("hour", "hr")) else 1)
        total = hh * 60 + mm + add_min
        end = f"{(total // 60) % 24:02d}:{total % 60:02d}"
    return start, end


def _extract_entities(text: str, session_date: str) -> dict:
    t = text.lower()
    ent: dict = {}
    d = _resolve_date(text, session_date)
    if d:
        ent["date"] = d
    # Strip any ISO date so its digits can't be misread as a time (e.g. the
    # "20" in 2026-01-20 next to "from" becoming 20:00).
    t_times = re.sub(r"\d{4}-\d{2}-\d{2}", " ", t)
    start, end = _parse_times(t_times)
    if start:
        ent["start"] = start
    if end:
        ent["end"] = end
    cap = re.search(r"(\d+)\s*(people|persons?|seats?|pax)", t) or re.search(r"\bfor\s+(\d+)\b", t)
    if cap:
        ent["capacity"] = int(cap.group(1))
    fl = re.search(r"floor\s*(\d+)", t) or re.search(r"(\d+)(?:st|nd|rd|th)\s*floor", t)
    if fl:
        ent["floor"] = fl.group(1)
    if re.search(r"\bvc\b|video\s*conf|video call", t):
        ent["needs_vc"] = True
    for r in _ROOMS:
        if r in t:
            ent["room"] = r.capitalize()
            break
    bk = re.search(r"\b(bk-[0-9a-f]{8})\b", t)
    if bk:
        ent["booking_id"] = "BK-" + bk.group(1)[3:]  # keep hex lowercase to match DB
    return ent


def _detect_intent(text: str) -> str:
    t = text.lower()
    if re.search(r"what do you (remember|know) about me|what do you remember", t):
        return "recall_memory"
    if re.search(r"\bforget\b|don't remember|stop remembering", t):
        return "forget_memory"
    if re.search(r"\bi prefer\b|remember that|please remember|note that i", t):
        return "save_preference"
    if re.search(r"\bcancel\b", t):
        return "cancel_booking"
    if re.search(r"maintenance|broken|not working|leak|flicker|ticket|ac is|projector", t):
        return "raise_ticket"
    # book_room before list_bookings: if both "book" and "my bookings" appear,
    # the write intent (booking) takes priority so we don't silently drop it.
    if re.search(r"\bbook\b|reserve", t):
        return "book_room"
    if re.search(r"my bookings|what have i booked|list.*booking", t):
        return "list_bookings"
    if re.search(r"available|availability|free room|any room|rooms free|is .* free|\bfree\b", t):
        return "check_availability"
    if re.search(r"details of|info on|capacity of|which floor", t):
        return "room_info"
    if re.search(r"\b(hi|hello|hey|thanks|thank you|bye)\b", t):
        return "smalltalk"
    if re.search(r"weather|stock|joke|football|salary|hr policy|leave balance", t):
        return "out_of_scope"
    return "unknown"


# -- NLU --------------------------------------------------------------------

def _nlu(messages: list[dict]) -> str:
    utter = _last_user(messages)
    session_date = _session_date(messages)
    intent = _detect_intent(utter)
    entities = _extract_entities(utter, session_date)
    missing: list[str] = []
    if intent == "check_availability":
        for f in ("date", "start", "end"):
            if f not in entities:
                missing.append(f)
    elif intent == "book_room":
        for f in ("date", "start", "end"):
            if f not in entities:
                missing.append(f)
    elif intent == "cancel_booking":
        if "booking_id" not in entities:
            missing.append("booking_id")
    elif intent == "raise_ticket":
        pass  # location/description handled conversationally
    out = {
        "intent": intent,
        "entities": entities,
        "missing": missing,
        "out_of_scope": intent == "out_of_scope",
        "requires_confirmation": intent in ("book_room", "cancel_booking", "raise_ticket"),
    }
    return json.dumps(out)


# -- ReAct ------------------------------------------------------------------

def _did_tool(scratchpad: list[dict], tool: str) -> dict | None:
    for s in scratchpad:
        if s.get("tool") == tool:
            return s
    return None


def _react(messages: list[dict]) -> str:
    try:
        state = parse_json(_last_user(messages))
    except Exception:
        return json.dumps({"thought": "no state", "final": "Could you rephrase that?"})
    nlu = state.get("nlu", {})
    slots = state.get("slots", {})
    scratch = state.get("scratchpad", [])
    intent = nlu.get("intent", "unknown")

    if nlu.get("out_of_scope"):
        return json.dumps({"thought": "out of scope",
                           "final": "Sorry, that's outside what the facilities desk can help with. "
                                    "I can check room availability, book or cancel rooms, and raise maintenance tickets."})
    if intent == "smalltalk":
        return json.dumps({"thought": "greeting",
                           "final": "Hi! I can check room availability, book or cancel a room, or raise a maintenance ticket. What do you need?"})
    if intent == "recall_memory":
        return json.dumps({"thought": "recall", "tool": "__recall__", "args": {}})
    if intent == "forget_memory":
        return json.dumps({"thought": "forget", "tool": "__forget__", "args": {"key": slots.get("forget_key", "preference")}})
    if intent == "save_preference":
        return json.dumps({"thought": "save pref", "tool": "__save_pref__",
                           "args": {"value": slots.get("pref_value", _last_user_pref(state))}})

    if intent == "list_bookings":
        if not _did_tool(scratch, "list_my_bookings"):
            return json.dumps({"thought": "list bookings", "tool": "list_my_bookings", "args": {}})
        obs = _did_tool(scratch, "list_my_bookings")
        return json.dumps({"thought": "done", "final": obs.get("message", "Here are your bookings.")})

    if intent == "room_info":
        if not slots.get("room"):
            return json.dumps({"ask_user": "Which room would you like details on?"})
        if not _did_tool(scratch, "get_room_info"):
            return json.dumps({"thought": "room info", "tool": "get_room_info", "args": {"room": slots["room"]}})
        return json.dumps({"thought": "done", "final": _did_tool(scratch, "get_room_info").get("message", "")})

    if intent in ("check_availability", "book_room"):
        missing = [f for f in ("date", "start", "end") if not slots.get(f)]
        if missing:
            return json.dumps({"ask_user": _ask_for(missing)})

        avail = _did_tool(scratch, "check_room_availability")
        if not avail:
            args = {k: slots[k] for k in ("date", "start", "end") if k in slots}
            for k in ("capacity", "floor", "needs_vc"):
                if slots.get(k) is not None:
                    args[k] = slots[k]
            return json.dumps({"thought": "check availability first", "tool": "check_room_availability", "args": args})

        free = avail.get("data") or []
        if intent == "check_availability":
            return json.dumps({"thought": "report availability", "final": avail.get("message", "")})

        # book_room: need a specific room — use the named one or the first free.
        if not free:
            return json.dumps({"thought": "none free", "final": avail.get("message", "No rooms are free then.")})
        room = slots.get("room") or free[0]["name"]
        booked = _did_tool(scratch, "book_room")
        if not booked:
            return json.dumps({"thought": f"book {room}", "tool": "book_room",
                               "args": {"room": room, "date": slots["date"], "start": slots["start"], "end": slots["end"]}})
        return json.dumps({"thought": "done", "final": booked.get("message", "Done.")})

    if intent == "cancel_booking":
        if not slots.get("booking_id"):
            return json.dumps({"ask_user": "Which booking should I cancel? Please give the booking reference (e.g. BK-xxxxxxxx)."})
        done = _did_tool(scratch, "cancel_booking")
        if not done:
            return json.dumps({"thought": "cancel", "tool": "cancel_booking", "args": {"booking_id": slots["booking_id"]}})
        return json.dumps({"thought": "done", "final": done.get("message", "Cancelled.")})

    if intent == "raise_ticket":
        loc = slots.get("location")
        desc = slots.get("description")
        if not loc:
            return json.dumps({"ask_user": "Which room or area is the issue in?"})
        if not desc:
            return json.dumps({"ask_user": "Please describe the problem so I can log it."})
        done = _did_tool(scratch, "raise_maintenance_ticket")
        if not done:
            return json.dumps({"thought": "raise ticket", "tool": "raise_maintenance_ticket",
                               "args": {"location": loc, "description": desc}})
        return json.dumps({"thought": "done", "final": done.get("message", "Ticket raised.")})

    return json.dumps({"thought": "unknown", "final": "I'm not sure I can help with that. "
                       "I can check availability, book or cancel rooms, and raise maintenance tickets."})


def _ask_for(missing: list[str]) -> str:
    labels = {"date": "which date", "start": "what start time", "end": "what end time"}
    parts = [labels.get(m, m) for m in missing]
    return "Could you tell me " + ", ".join(parts) + "?"


def _last_user_pref(state: dict) -> str:
    return state.get("raw_user", "a preference")


def respond(messages: list[dict], purpose: str = "chat") -> str:
    if purpose == "nlu":
        return _nlu(messages)
    if purpose == "react":
        return _react(messages)
    return json.dumps({"final": "ServiceMate is ready."})
