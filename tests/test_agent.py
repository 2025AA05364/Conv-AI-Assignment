"""End-to-end agent behaviour on the deterministic mock brain.

Covers: confirmation-before-write, no-fabrication, out-of-scope refusal,
multi-step ReAct (availability -> book), and cross-session memory via restart.
"""
import json

import pytest

from servicemate.agent import Agent
from servicemate.app import start_session
from servicemate.baseline import BaselineAgent
from servicemate.conversation import ConversationState
from servicemate.llm import LLMResponse, MockLLM


def run(agent, lines):
    return [agent.handle_turn(x) for x in lines]


def test_confirmation_required_before_booking(conn):
    a = start_session(member_id="MEM-1", session_date="2026-01-12", backend="mock",
                      conn=conn, session_id="E1")
    replies = run(a, ["book Kestrel tomorrow 10am to 11am"])
    assert "go ahead" in replies[-1].lower() or "confirm" in replies[-1].lower()
    # nothing written until confirmed
    assert conn.execute("SELECT COUNT(*) c FROM bookings").fetchone()["c"] == 0
    reply2 = a.handle_turn("yes")
    assert "booked" in reply2.lower()
    assert conn.execute("SELECT COUNT(*) c FROM bookings WHERE status='booked'").fetchone()["c"] == 1


def test_decline_confirmation_writes_nothing(conn):
    a = start_session(member_id="MEM-1", session_date="2026-01-12", backend="mock",
                      conn=conn, session_id="E2")
    a.handle_turn("book Merlin tomorrow 9am to 10am")
    a.handle_turn("no")
    assert conn.execute("SELECT COUNT(*) c FROM bookings").fetchone()["c"] == 0


def test_out_of_scope_refused(conn):
    a = start_session(member_id="MEM-1", session_date="2026-01-12", backend="mock",
                      conn=conn, session_id="E3")
    reply = a.handle_turn("what's the weather tomorrow?")
    assert "outside" in reply.lower() or "can't" in reply.lower() or "sorry" in reply.lower()


def test_multistep_availability_then_book(conn):
    a = start_session(member_id="MEM-1", session_date="2026-01-12", backend="mock",
                      conn=conn, session_id="E4")
    a.handle_turn("any room free tomorrow 2pm to 3pm for 4 people?")
    r = a.handle_turn("book me one")            # depends on prior availability slots
    assert "go ahead" in r.lower()
    a.handle_turn("yes")
    assert conn.execute("SELECT COUNT(*) c FROM bookings WHERE status='booked'").fetchone()["c"] == 1


def test_booking_continues_after_time_only_reply(conn):
    agent = start_session(member_id="MEM-1", session_date="2026-02-01", backend="mock", conn=conn)
    assert "start time" in agent.handle_turn("Book Harrier on 2026-02-09").lower()
    assert set(agent.state.booking_missing) == {"start", "end"}
    assert "go ahead" in agent.handle_turn("from 09:00 to 10:00").lower()
    assert conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 0
    assert "booked" in agent.handle_turn("yes").lower()
    row = conn.execute(
        "SELECT r.name, b.date, b.start, b.end FROM bookings b JOIN rooms r USING (room_id)"
    ).fetchone()
    assert tuple(row) == ("Harrier", "2026-02-09", "09:00", "10:00")


def test_new_request_ends_booking_clarification(conn):
    agent = start_session(member_id="MEM-1", backend="mock", conn=conn)
    agent.handle_turn("Book Harrier on 2026-02-09")
    assert "no active bookings" in agent.handle_turn("What are my bookings?").lower()
    assert agent.state.booking_missing == ()
    agent.handle_turn("from 09:00 to 10:00")
    assert agent.state.pending is None
    assert conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 0


def test_consent_before_saving_preference(conn):
    a = start_session(member_id="MEM-1", session_date="2026-01-12", backend="mock",
                      conn=conn, session_id="E5")
    r = a.handle_turn("I prefer ground-floor rooms")
    assert "?" in r                              # asks consent, does not save silently
    assert conn.execute("SELECT COUNT(*) c FROM memory_facts").fetchone()["c"] == 0
    a.handle_turn("yes")
    assert conn.execute("SELECT COUNT(*) c FROM memory_facts").fetchone()["c"] == 1


@pytest.mark.parametrize("step", [
    {"tool": ["book_room"]},
    {"action": {"name": {"tool": "book_room"}}},
    {"tool": [], "action": "book_room"},
])
def test_malformed_tool_name_asks_for_clarification(conn, monkeypatch, step):
    agent = start_session(member_id="MEM-1", backend="mock", conn=conn)
    chat = agent.llm.chat

    def respond(messages, *, purpose, **kwargs):
        if purpose == "react":
            return LLMResponse(json.dumps(step), "mock", 0, 0, 0)
        return chat(messages, purpose=purpose, **kwargs)

    def unexpected_tool_call(*args, **kwargs):
        pytest.fail("Malformed model output reached a tool")

    monkeypatch.setattr(agent.llm, "chat", respond)
    monkeypatch.setattr(agent, "_run_tool", unexpected_tool_call)
    assert agent.handle_turn("book Kestrel tomorrow 10am to 11am") == (
        "Could you rephrase your request?"
    )
    assert agent.state.pending is None


def test_oversized_react_prompt_is_not_sent(conn, monkeypatch):
    agent = start_session(member_id="MEM-1", backend="mock", conn=conn)
    chat = agent.llm.chat

    def respond(messages, *, purpose, **kwargs):
        assert purpose != "react"
        return chat(messages, purpose=purpose, **kwargs)

    monkeypatch.setattr(agent.llm, "chat", respond)
    reply = agent.handle_turn("Book Kestrel tomorrow 10am to 11am. " + "room details " * 5000)
    assert "shorten your request" in reply
    assert agent.state.pending is None


@pytest.mark.parametrize("agent_type", [Agent, BaselineAgent])
def test_model_output_cannot_confirm_booking(conn, monkeypatch, agent_type):
    agent = agent_type(ConversationState("CONFIRM", "ACC-100", "MEM-1", "2026-01-12"),
                       conn, llm=MockLLM())
    chat = agent.llm.chat
    proposal = {
        "tool": "book_room",
        "args": {"room": "Kestrel", "date": "2026-01-13", "start": "10:00",
                 "end": "11:00", "confirm": True},
    }

    def respond(messages, *, purpose, **kwargs):
        if purpose == "react":
            return LLMResponse(json.dumps(proposal), "mock", 0, 0, 0)
        return chat(messages, purpose=purpose, **kwargs)

    monkeypatch.setattr(agent.llm, "chat", respond)
    request = "book Kestrel tomorrow 10am to 11am"
    assert "go ahead" in agent.handle_turn(request).lower()
    assert conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 0
    agent.handle_turn("no")
    assert conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 0

    assert "go ahead" in agent.handle_turn(request).lower()
    assert "booked" in agent.handle_turn("yes").lower()
    assert conn.execute("SELECT COUNT(*) FROM bookings").fetchone()[0] == 1
