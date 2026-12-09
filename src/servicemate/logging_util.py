"""Structured, append-only logger.

Every LLM call and every tool call is written as one JSON object per line
(JSONL) to logs/run.log. This is the single source of truth: every number in
the report (tokens, latency, retries, cost) must be derivable from this file
(assignment Section 6 "Keep a log").

Privacy (Task 4d): personal free-text and identifying fields are redacted
before they reach the log. We log a stable *pseudonymous* member id (a short
hash), never names, and never raw memory contents.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

from .config import CONFIG

_LOCK = threading.Lock()

# Fields whose values must never appear in the log in clear text.
_SENSITIVE_KEYS = {"name", "member_name", "address", "email", "phone", "note", "description",
                   "location", "value", "text", "preference"}
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE_RE = re.compile(r"\b\d{10}\b|\+\d{6,}")


def member_ref(member_id: str | None) -> str | None:
    """Stable pseudonym for a member id, safe to log."""
    if not member_id:
        return None
    return "m_" + hashlib.sha256(member_id.encode()).hexdigest()[:8]


def _redact_text(text: str) -> str:
    text = _EMAIL_RE.sub("<email>", text)
    text = _PHONE_RE.sub("<phone>", text)
    return text


def redact(obj: Any) -> Any:
    """Recursively redact sensitive values for safe logging."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in {"member_id", "actor_id", "other_member_id"} and isinstance(v, str):
                out[k] = member_ref(v)
            elif k in _SENSITIVE_KEYS and isinstance(v, str):
                out[k] = f"<redacted:{len(v)}chars>"
            else:
                out[k] = redact(v)
        return out
    if isinstance(obj, list):
        return [redact(x) for x in obj]
    if isinstance(obj, str):
        return _redact_text(obj)
    return obj


class RunLogger:
    def __init__(self, path: Path | None = None):
        self.path = path or CONFIG.abs_log()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _write(self, record: dict) -> None:
        record = {"ts": round(time.time(), 3), **record}
        line = json.dumps(record, ensure_ascii=False)
        with _LOCK:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    @staticmethod
    def _merge(reserved: dict, extra: dict | None) -> dict:
        """Spread caller-supplied fields first so reserved keys always win and
        can never be clobbered by a detail/extra field of the same name."""
        out = dict(redact(extra) if extra else {})
        out.update(reserved)
        return out

    # -- event kinds ---------------------------------------------------------
    def llm_call(self, *, session_id: str, turn: int, model: str, purpose: str,
                 prompt_tokens: int, completion_tokens: int, latency_ms: float,
                 temperature: float, ok: bool = True, extra: dict | None = None) -> None:
        self._write(self._merge({
            "kind": "llm_call", "session_id": session_id, "turn": turn,
            "model": model, "purpose": purpose,
            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "latency_ms": round(latency_ms, 1), "temperature": temperature,
            "ok": ok,
        }, extra))

    def tool_call(self, *, session_id: str, turn: int, tool: str, args: dict,
                  ok: bool, latency_ms: float, needs_confirmation: bool = False,
                  attempt: int = 1, extra: dict | None = None) -> None:
        self._write(self._merge({
            "kind": "tool_call", "session_id": session_id, "turn": turn,
            "tool": tool, "args": redact(args), "ok": ok,
            "result": "confirmation_required" if needs_confirmation else ("ok" if ok else "error"),
            "latency_ms": round(latency_ms, 1),
            "attempt": attempt,
        }, extra))

    def lifecycle(self, *, session_id: str, turn: int, step: str, detail: dict) -> None:
        self._write(self._merge({
            "kind": "lifecycle", "session_id": session_id, "turn": turn, "step": step,
        }, detail))

    def event(self, kind: str, **fields: Any) -> None:
        self._write(self._merge({"kind": kind}, fields))
