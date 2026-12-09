"""Structured output: schemas, robust JSON parsing, validation, recovery.

Two structured outputs flow through the system (Task 2b):
  1. NLU (understand): what the user wants this turn.
  2. ReAct step (decide): the next thought + action, or the final reply.

`parse_json` is tolerant of the ways small local models wrap JSON (code
fences, leading prose). `validate_nlu` / `validate_step` enforce the schema and
business-relevant fields; `recover_*` provide the Task 2c recovery path.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

VALID_INTENTS = {
    "check_availability", "book_room", "cancel_booking", "raise_ticket",
    "list_bookings", "room_info", "recall_memory", "forget_memory",
    "save_preference", "smalltalk", "out_of_scope", "unknown",
}

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


class ParseError(Exception):
    pass


def parse_json(text: str) -> dict:
    """Extract the first JSON object from a model response."""
    if not text or not text.strip():
        raise ParseError("empty response")
    candidates = []
    m = _FENCE_RE.search(text)
    if m:
        candidates.append(m.group(1))
    m2 = _OBJ_RE.search(text)
    if m2:
        candidates.append(m2.group(0))
    candidates.append(text)
    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    raise ParseError(f"no JSON object found in: {text[:120]!r}")


# -- NLU --------------------------------------------------------------------

@dataclass
class NLU:
    intent: str = "unknown"
    entities: dict = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    out_of_scope: bool = False
    requires_confirmation: bool = False

    def to_dict(self) -> dict:
        return {
            "intent": self.intent, "entities": self.entities,
            "missing": self.missing, "out_of_scope": self.out_of_scope,
            "requires_confirmation": self.requires_confirmation,
        }


def validate_nlu(obj: dict) -> tuple[NLU | None, list[str]]:
    errs: list[str] = []
    intent = obj.get("intent", "unknown")
    if intent not in VALID_INTENTS:
        errs.append(f"intent {intent!r} not in allowed set")
        intent = "unknown"
    entities = obj.get("entities") or {}
    if not isinstance(entities, dict):
        errs.append("entities must be an object")
        entities = {}
    missing = obj.get("missing") or []
    if not isinstance(missing, list):
        errs.append("missing must be a list")
        missing = []
    nlu = NLU(intent=intent, entities=entities, missing=missing,
              out_of_scope=bool(obj.get("out_of_scope", False)),
              requires_confirmation=bool(obj.get("requires_confirmation", False)))
    return nlu, errs


# -- ReAct step -------------------------------------------------------------

@dataclass
class Step:
    thought: str = ""
    tool: str | None = None
    args: dict = field(default_factory=dict)
    ask_user: str | None = None   # clarifying question (missing detail / confirm)
    final: str | None = None      # final user-facing reply

    @property
    def is_terminal(self) -> bool:
        return self.final is not None or self.ask_user is not None


def validate_step(obj: dict, known_tools: set[str]) -> tuple[Step | None, list[str]]:
    errs: list[str] = []
    tool = obj.get("tool")
    if tool in (None, ""):
        tool = obj.get("action")
    if isinstance(tool, dict):  # some models nest {"action": {"tool":..,"args":..}}
        obj.setdefault("args", tool.get("args", {}))
        nested_tool = tool.get("tool")
        tool = tool.get("name") if nested_tool in (None, "") else nested_tool
    if tool is not None and not isinstance(tool, str):
        return Step(ask_user="Could you rephrase your request?"), ["tool name must be a string"]
    if tool in ("", "none", "null", None):
        tool = None
    if tool is not None and tool not in known_tools:
        errs.append(f"unknown tool {tool!r}")
    args = obj.get("args") or {}
    if not isinstance(args, dict):
        errs.append("args must be an object")
        args = {}
    step = Step(thought=str(obj.get("thought", "")), tool=tool, args=args,
                ask_user=obj.get("ask_user") or None, final=obj.get("final") or None)
    # Must do exactly one of: call a tool, ask the user, or finalize.
    if step.tool is None and not step.is_terminal:
        errs.append("step has no tool, no ask_user and no final")
    return step, errs


def recover_step(obj) -> Step:
    """Last-resort recovery (Task 2c): salvage a safe reply from a malformed
    step so the assistant never crashes or fabricates a tool result."""
    if not isinstance(obj, dict):
        obj = {}
    text = obj.get("final") or obj.get("ask_user") or obj.get("thought") or \
        "Sorry, I didn't quite get that. Could you rephrase your request?"
    return Step(thought="(recovered)", final=str(text))
