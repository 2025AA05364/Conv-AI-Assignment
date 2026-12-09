"""LLM client abstraction.

Two backends, selected by config:
  * GeminiLLM — Google Gemini REST API (stdlib urllib; free tier works).
                Set GEMINI_API_KEY in .env. Never commit the key.
  * MockLLM   — deterministic, rule-based "model" (see mock_brain.py).
                No download needed; used for reproducible tests and offline demos.

Both return an LLMResponse carrying text + token accounting + latency so the
agent can log every call and compute cost (Task 5).
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

from .config import CONFIG
from .tokens import count_tokens


@dataclass
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    ok: bool = True
    raw: dict = field(default_factory=dict)


def _messages_to_text(messages: list[dict]) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages)


class BaseLLM:
    name = "base"

    def chat(self, messages: list[dict], *, temperature: float | None = None,
             max_tokens: int | None = None, purpose: str = "chat") -> LLMResponse:
        raise NotImplementedError


class GeminiLLM(BaseLLM):
    """Google Gemini via REST API (no SDK — stdlib urllib only).

    Free tier: gemini-1.5-flash = 15 req/min, 1 M tokens/min, 1500 req/day.
    Set GEMINI_API_KEY in .env. Never commit the key to the repository.
    """

    _BASE = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, model: str | None = None, api_key: str | None = None):
        self.name = model or CONFIG.gemini_model
        raw = api_key or os.environ.get("GEMINI_API_KEY") or CONFIG.gemini_api_key
        # Strip whitespace/control chars that break URL construction (copy-paste artefact)
        self._key = "".join(c for c in (raw or "") if c.isprintable()).strip()
        if not self._key:
            raise ValueError("GEMINI_API_KEY is not set. Add it to your .env file.")

    def chat(self, messages, *, temperature=None, max_tokens=None, purpose="chat"):
        temperature = CONFIG.temperature if temperature is None else temperature
        max_tokens  = CONFIG.max_tokens  if max_tokens  is None else max_tokens

        # Convert OpenAI-style messages to Gemini format
        system_parts: list[str] = []
        contents: list[dict] = []
        for m in messages:
            role = m["role"]
            text = m.get("content") or ""
            if role == "system":
                system_parts.append(text)
            elif role in {"user", "assistant"}:
                g_role = "model" if role == "assistant" else "user"
                contents.append({"role": g_role, "parts": [{"text": text}]})

        payload: dict = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_parts:
            payload["system_instruction"] = {
                "parts": [{"text": "\n".join(system_parts)}]
            }
        if purpose in {"nlu", "react"}:
            payload["generationConfig"]["responseMimeType"] = "application/json"

        url = f"{self._BASE}/{self.name}:generateContent?key={urllib.parse.quote(self._key, safe='')}"
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}
        )
        t0 = time.perf_counter()
        last_err: LLMResponse | None = None
        for attempt in range(3):
            if attempt:
                time.sleep(2 ** attempt)  # 2s, 4s backoff
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    body = json.loads(resp.read().decode())
                last_err = None
                break
            except urllib.error.HTTPError as e:
                err_body = e.read().decode(errors="replace")
                latency = (time.perf_counter() - t0) * 1000
                last_err = LLMResponse(
                    text="", model=self.name,
                    prompt_tokens=count_tokens(_messages_to_text(messages)),
                    completion_tokens=0, latency_ms=latency, ok=False,
                    raw={"error": f"HTTP {e.code}", "detail": err_body},
                )
                if e.code not in (429, 503):
                    break  # don't retry 404s, auth errors, etc.
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                latency = (time.perf_counter() - t0) * 1000
                last_err = LLMResponse(
                    text="", model=self.name,
                    prompt_tokens=count_tokens(_messages_to_text(messages)),
                    completion_tokens=0, latency_ms=latency, ok=False,
                    raw={"error": str(e)},
                )
        if last_err is not None:
            return last_err

        latency = (time.perf_counter() - t0) * 1000
        try:
            parts = body["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts if "thoughtSignature" not in p or p.get("text"))
            # fall back to first part if the above yields nothing
            if not text:
                text = parts[0].get("text", "")
        except (KeyError, IndexError):
            text = ""
        usage = body.get("usageMetadata", {})
        prompt_tokens     = usage.get("promptTokenCount")     or count_tokens(_messages_to_text(messages))
        completion_tokens = usage.get("candidatesTokenCount") or count_tokens(text)
        return LLMResponse(
            text=text, model=self.name,
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            latency_ms=latency, raw=body,
        )


class MockLLM(BaseLLM):
    """Deterministic stand-in. Delegates the actual reasoning to mock_brain so
    the agent code path (prompting, parsing, ReAct loop, logging) is identical
    to the real-LLM path."""

    def __init__(self, model: str = "mock-rules-v1"):
        self.name = model

    def chat(self, messages, *, temperature=None, max_tokens=None, purpose="chat"):
        from . import mock_brain

        t0 = time.perf_counter()
        text = mock_brain.respond(messages, purpose=purpose)
        latency = (time.perf_counter() - t0) * 1000
        return LLMResponse(
            text=text, model=self.name,
            prompt_tokens=count_tokens(_messages_to_text(messages)),
            completion_tokens=count_tokens(text), latency_ms=latency,
        )


class GroqLLM(BaseLLM):
    """Groq inference via OpenAI-compatible REST API (stdlib urllib only).

    Free tier: very high rate limits, fast (LPU hardware).
    Set GROQ_API_KEY in .env or via the Streamlit sidebar.
    """

    _BASE = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, model: str | None = None, api_key: str | None = None):
        self.name = model or os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b")
        raw = api_key or os.environ.get("GROQ_API_KEY", "")
        self._key = "".join(c for c in (raw or "") if c.isprintable()).strip()
        if not self._key:
            raise ValueError("GROQ_API_KEY is not set.")

    def chat(self, messages, *, temperature=None, max_tokens=None, purpose="chat"):
        temperature = CONFIG.temperature if temperature is None else temperature
        max_tokens  = CONFIG.max_tokens  if max_tokens  is None else max_tokens

        payload: dict = {
            "model": self.name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        # don't use strict json_object mode for Groq — let parse_json handle extraction
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            self._BASE, data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._key}",
                "User-Agent": "servicemate/1.0",
            },
        )
        t0 = time.perf_counter()
        last_err: LLMResponse | None = None
        for attempt in range(3):
            if attempt:
                time.sleep(2 ** attempt)
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    body = json.loads(resp.read().decode())
                last_err = None
                break
            except urllib.error.HTTPError as e:
                err_body = e.read().decode(errors="replace")
                latency = (time.perf_counter() - t0) * 1000
                last_err = LLMResponse(
                    text="", model=self.name,
                    prompt_tokens=count_tokens(_messages_to_text(messages)),
                    completion_tokens=0, latency_ms=latency, ok=False,
                    raw={"error": f"HTTP {e.code}", "detail": err_body},
                )
                if e.code not in (429, 503):
                    break
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                latency = (time.perf_counter() - t0) * 1000
                last_err = LLMResponse(
                    text="", model=self.name,
                    prompt_tokens=count_tokens(_messages_to_text(messages)),
                    completion_tokens=0, latency_ms=latency, ok=False,
                    raw={"error": str(e)},
                )
        if last_err is not None:
            return last_err

        latency = (time.perf_counter() - t0) * 1000
        try:
            text = body["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError):
            text = ""
        usage = body.get("usage", {})
        prompt_tokens     = usage.get("prompt_tokens")     or count_tokens(_messages_to_text(messages))
        completion_tokens = usage.get("completion_tokens") or count_tokens(text)
        return LLMResponse(
            text=text, model=self.name,
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            latency_ms=latency, raw=body,
        )


def get_llm(backend: str | None = None, model: str | None = None) -> BaseLLM:
    backend = (backend or CONFIG.llm_backend).lower()
    if backend == "gemini":
        return GeminiLLM(model=model)
    if backend == "groq":
        return GroqLLM(model=model)
    if backend == "mock":
        return MockLLM(model=model or "mock-rules-v1")
    raise ValueError(f"Unknown LLM backend: {backend!r}. Use 'gemini', 'groq', or 'mock'.")
