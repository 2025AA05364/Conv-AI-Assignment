"""Conversation state — kept OUTSIDE the LLM (Task 4a).

The LLM is stateless between calls; this object is the single place that
tracks what the assistant knows within a session: accumulated slots, any write
awaiting confirmation, and the within-session short-term memory. It is a plain
dataclass so it can be snapshotted/logged to show how it changes across turns.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .memory.short_term import ShortTermMemory, make_short_term


@dataclass
class PendingAction:
    kind: str                 # "tool" | "save_pref"
    description: str          # human preview shown to the user
    tool: str | None = None
    args: dict = field(default_factory=dict)
    payload: dict = field(default_factory=dict)


@dataclass
class ConversationState:
    session_id: str
    account_id: str
    member_id: str
    session_date: str
    turn: int = 0
    slots: dict = field(default_factory=dict)
    pending: PendingAction | None = None
    short_term: ShortTermMemory = field(default_factory=lambda: make_short_term("window", window=6))
    booking_missing: tuple[str, ...] = ()

    def merge_slots(self, entities: dict) -> None:
        for k, v in entities.items():
            if v is not None and v != "":
                self.slots[k] = v

    def clear_task_slots(self) -> None:
        """Drop per-task slots once a task completes, keep nothing sticky that
        could leak into the next unrelated request."""
        self.slots = {}
        self.booking_missing = ()

    def snapshot(self) -> dict:
        return {
            "turn": self.turn,
            "slots": dict(self.slots),
            "booking_missing": list(self.booking_missing),
            "pending": self.pending.description if self.pending else None,
            "short_term_turns": len(self.short_term.render()),
            "short_term_tokens": self.short_term.token_cost(),
        }
