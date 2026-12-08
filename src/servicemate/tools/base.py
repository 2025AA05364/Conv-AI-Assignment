"""Tool framework: result type, context, registry, validation helpers.

Design decisions mapped to Task 3a:
  * Every write tool declares `is_write=True`; the agent must obtain explicit
    user confirmation before a write runs (the tool refuses otherwise).
  * Idempotency: write tools derive an `idem_key`; a repeated identical
    confirmed request hits the UNIQUE constraint and returns the existing
    record instead of creating a duplicate.
  * Ownership: write/read tools that touch a specific record check it belongs
    to the acting member's account (and member, for private records).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ToolContext:
    conn: Any                      # sqlite3.Connection
    account_id: str
    member_id: str
    session_date: str              # ISO date this session "runs" on
    session_id: str = "sess"


@dataclass
class ToolResult:
    ok: bool
    message: str                   # human-readable, safe to show the user
    data: Any = None
    needs_confirmation: bool = False
    confirmation_preview: str | None = None

    def summary(self) -> str:
        tag = "OK" if self.ok else "ERR"
        if self.needs_confirmation:
            tag = "CONFIRM"
        return f"[{tag}] {self.message}"


class ToolError(Exception):
    """Raised for input/validation failures; caught and turned into a
    ToolResult(ok=False) so the ReAct loop can adapt."""


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict               # {arg: "type — description"}
    func: Callable[[ToolContext, dict], ToolResult]
    is_write: bool = False

    def schema_line(self) -> str:
        args = ", ".join(f"{k}: {v}" for k, v in self.parameters.items())
        kind = "WRITE" if self.is_write else "READ"
        return f"- {self.name}({args}) [{kind}] — {self.description}"


_REGISTRY: dict[str, Tool] = {}


def register(tool: Tool) -> Tool:
    _REGISTRY[tool.name] = tool
    return tool


def get_tool(name: str) -> Tool | None:
    return _REGISTRY.get(name)


def all_tools() -> list[Tool]:
    return list(_REGISTRY.values())


def tool_catalog() -> str:
    return "\n".join(t.schema_line() for t in _REGISTRY.values())


def idem_key(*parts: Any) -> str:
    raw = "|".join(str(p) for p in parts)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ToolError(msg)
