"""LLM client abstraction.

Three backends, selected by config:
  * GeminiLLM  — Google Gemini REST API (stdlib urllib; free tier works).
  * OllamaLLM  — talks to a local Ollama server over HTTP (stdlib urllib only).
  * MockLLM    — deterministic, rule-based "model" (see mock_brain.py). No
                 download needed; used for reproducible tests and offline demos.

Both return an `LLMResponse` carrying text + token accounting + latency so the
agent can log every call (Section 6) and compute cost (Task 5).
"""
from __future__ import annotations

import json
import time
import urllib.error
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


class OllamaLLM(BaseLLM):
    def __init__(self, model: str | None = None, host: str | None = None):
        self.name = model or CONFIG.ollama_model
        self.host = host or CONFIG.ollama_host

    def chat(self, messages, *, temperature=None, max_tokens=None, purpose="chat"):
        temperature = CONFIG.temperature if temperature is None else temperature
        max_tokens = CONFIG.max_tokens if max_tokens is None else max_tokens
        payload = {
            "model": self.name,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        # Ask for JSON-formatted output for structured purposes.
        if purpose in {"nlu", "react"}:
            payload["format"] = "json"
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            f"{self.host}/api/chat", data=data,
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode())
        except (urllib.error.URLError, TimeoutError) as e:
            latency = (time.perf_counter() - t0) * 1000
            return LLMResponse(
                text="", model=self.name, prompt_tokens=count_tokens(_messages_to_text(messages)),
                completion_tokens=0, latency_ms=latency, ok=False, raw={"error": str(e)},
            )
        latency = (time.perf_counter() - t0) * 1000
        text = body.get("message", {}).get("content", "")
        # Prefer server-reported token counts; fall back to estimate.
        prompt_tokens = body.get("prompt_eval_count") or count_tokens(_messages_to_text(messages))
        completion_tokens = body.get("eval_count") or count_tokens(text)
        return LLMResponse(text=text, model=self.name, prompt_tokens=prompt_tokens,
                           completion_tokens=completion_tokens, latency_ms=latency, raw=body)


class GeminiLLM(BaseLLM):
    """Google Gemini via REST API (no SDK — stdlib urllib only).

    Free tier: gemini-1.5-flash = 15 req/min, 1 M tokens/min, 1500 req/day.
    Set GEMINI_API_KEY in .env. Never commit the key to the repository.
    """

    _BASE = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, model: str | None = None, api_key: str | None = None):
        self.name = model or CONFIG.gemini_model
        self._key = api_key or CONFIG.gemini_api_key
        if not self._key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Add it to your .env file."
            )

    def chat(self, messages, *, temperature=None, max_tokens=None, purpose="chat"):
        temperature = CONFIG.temperature if temperature is None else temperature
        max_tokens  = CONFIG.max_tokens  if max_tokens  is None else max_tokens

        # --- convert OpenAI-style messages to Gemini format -----------------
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

        url = f"{self._BASE}/{self.name}:generateContent?key={self._key}"
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            err_body = e.read().decode(errors="replace")
            latency = (time.perf_counter() - t0) * 1000
            return LLMResponse(
                text="", model=self.name,
                prompt_tokens=count_tokens(_messages_to_text(messages)),
                completion_tokens=0, latency_ms=latency, ok=False,
                raw={"error": f"HTTP {e.code}", "detail": err_body},
            )
        except (urllib.error.URLError, TimeoutError) as e:
            latency = (time.perf_counter() - t0) * 1000
            return LLMResponse(
                text="", model=self.name,
                prompt_tokens=count_tokens(_messages_to_text(messages)),
                completion_tokens=0, latency_ms=latency, ok=False,
                raw={"error": str(e)},
            )

        latency = (time.perf_counter() - t0) * 1000
        try:
            text = body["candidates"][0]["content"]["parts"][0]["text"]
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



    """Deterministic stand-in. Delegates the actual reasoning to mock_brain so
    the agent code path (prompting, parsing, ReAct loop, logging) is identical
    to the real-LLM path."""

    def __init__(self, model: str = "mock-rules-v1"):
        self.name = model

    def chat(self, messages, *, temperature=None, max_tokens=None, purpose="chat"):
        from . import mock_brain

        temperature = CONFIG.temperature if temperature is None else temperature
        t0 = time.perf_counter()
        text = mock_brain.respond(messages, purpose=purpose)
        latency = (time.perf_counter() - t0) * 1000
        return LLMResponse(
            text=text, model=self.name,
            prompt_tokens=count_tokens(_messages_to_text(messages)),
            completion_tokens=count_tokens(text), latency_ms=latency,
        )


def get_llm(backend: str | None = None, model: str | None = None) -> BaseLLM:
    backend = (backend or CONFIG.llm_backend).lower()
    if backend == "gemini":
        return GeminiLLM(model=model)
    if backend == "ollama":
        return OllamaLLM(model=model)
    if backend == "mock":
        return MockLLM(model=model or "mock-rules-v1")
    raise ValueError(f"Unknown LLM backend: {backend!r}")
