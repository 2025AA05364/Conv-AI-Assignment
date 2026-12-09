import json

from servicemate.agent import Agent
from servicemate.conversation import ConversationState
from servicemate.llm import MockLLM
from servicemate.logging_util import RunLogger


def test_ticket_location_stays_out_of_log(conn, tmp_path):
    log = tmp_path / "ticket.jsonl"
    state = ConversationState("LOG", "ACC-100", "MEM-1", "2026-01-12")
    agent = Agent(state, conn, llm=MockLLM(), logger=RunLogger(log))

    request = "The projector in Vault is broken"
    assert "Vault" in agent.handle_turn(request)
    assert "Vault" in agent.handle_turn("yes")

    text = log.read_text(encoding="utf-8")
    assert "Vault" not in text
    assert request not in text
    rows = [json.loads(line) for line in text.splitlines()]
    tickets = [row for row in rows if row.get("tool") == "raise_maintenance_ticket"
               and row["kind"] == "tool_call"]
    assert [row["result"] for row in tickets] == ["confirmation_required", "ok"]
    assert all(row["args"]["location"].startswith("<redacted:") for row in tickets)
    assert all(row["latency_ms"] >= 0 for row in tickets)
