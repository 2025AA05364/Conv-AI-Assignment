"""Short-term (within-session) memory strategies for Task 4b.

Two interchangeable strategies, compared in the report:
  * WindowMemory  — keep only the last N turns verbatim (cheap, forgets early
    context).
  * SummaryBufferMemory — keep the last N turns verbatim plus a running
    one-line summary of everything older (more tokens saved context, small
    extra LLM/compute cost to summarise).

Both expose the same interface so the agent can swap them and the report can
measure token use and what each forgets.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

from ..tokens import count_tokens


@dataclass
class Turn:
    role: str      # "user" | "assistant"
    content: str


class ShortTermMemory:
    def add(self, role: str, content: str) -> None: ...
    def render(self) -> list[dict]: ...
    def token_cost(self) -> int:
        return sum(count_tokens(m["content"]) for m in self.render())
    def forgotten_count(self) -> int:
        return 0


@dataclass
class WindowMemory(ShortTermMemory):
    window: int = 6           # number of most-recent turns to keep
    turns: list[Turn] = field(default_factory=list)
    _dropped: int = 0

    def add(self, role, content):
        self.turns.append(Turn(role, content))
        if len(self.turns) > self.window:
            self._dropped += len(self.turns) - self.window
            self.turns = self.turns[-self.window:]

    def render(self):
        return [{"role": t.role, "content": t.content} for t in self.turns]

    def forgotten_count(self):
        return self._dropped


@dataclass
class SummaryBufferMemory(ShortTermMemory):
    MAX_SUMMARY_CHARS: ClassVar[int] = 240
    window: int = 4
    turns: list[Turn] = field(default_factory=list)
    summary: str = ""
    _dropped: int = 0

    def add(self, role, content):
        self.turns.append(Turn(role, content))
        if len(self.turns) > self.window:
            overflow = self.turns[:-self.window]
            self.turns = self.turns[-self.window:]
            self._dropped += len(overflow)
            self._fold(overflow)

    def _fold(self, overflow: list[Turn]) -> None:
        # Cheap extractive summary (no LLM call): keep it deterministic for tests.
        pieces = [f"{t.role}:{t.content}" for t in overflow]
        joined = " | ".join(pieces)
        if len(joined) > self.MAX_SUMMARY_CHARS:
            joined = joined[:self.MAX_SUMMARY_CHARS - 3] + "..."
        self.summary = (self.summary + " || " + joined).strip(" |") if self.summary else joined
        if len(self.summary) > self.MAX_SUMMARY_CHARS:
            self.summary = "..." + self.summary[-(self.MAX_SUMMARY_CHARS - 3):]

    def render(self):
        out = []
        if self.summary:
            out.append({"role": "system", "content": f"[earlier summary] {self.summary}"})
        out += [{"role": t.role, "content": t.content} for t in self.turns]
        return out

    def forgotten_count(self):
        return self._dropped


def make_short_term(strategy: str = "window", **kw) -> ShortTermMemory:
    if strategy == "window":
        return WindowMemory(**kw)
    if strategy == "summary":
        return SummaryBufferMemory(**kw)
    raise ValueError(f"unknown short-term strategy {strategy!r}")
