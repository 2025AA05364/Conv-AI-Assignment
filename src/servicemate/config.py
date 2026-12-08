"""Central configuration. Reads a .env file (simple parser, no dependency) and
the process environment. Environment variables win over .env values."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Project root = directory that contains this file's parent's parent (src/..).
ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader: KEY=VALUE lines, # comments, no interpolation.
    Does not overwrite variables already set in the real environment."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip()
        # strip inline comments and surrounding quotes
        val = val.split(" #", 1)[0].strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


_load_dotenv(ROOT / ".env")


def _get(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Config:
    llm_backend: str = _get("SERVICEMATE_LLM", "mock")
    ollama_host: str = _get("OLLAMA_HOST", "http://localhost:11434")
    ollama_model: str = _get("OLLAMA_MODEL", "llama3.1:8b")
    ollama_model_alt: str = _get("OLLAMA_MODEL_ALT", "qwen2.5:7b")
    gemini_api_key: str = _get("GEMINI_API_KEY", "")
    gemini_model: str = _get("GEMINI_MODEL", "gemini-1.5-flash")
    gemini_model_alt: str = _get("GEMINI_MODEL_ALT", "gemini-1.5-flash-8b")
    temperature: float = float(_get("LLM_TEMPERATURE", "0.1"))
    max_tokens: int = int(_get("LLM_MAX_TOKENS", "400"))
    context_budget_tokens: int = int(_get("CONTEXT_BUDGET_TOKENS", "4000"))
    reply_reserve_tokens: int = int(_get("REPLY_RESERVE_TOKENS", "400"))
    db_path: str = _get("SERVICEMATE_DB", "data/servicemate.db")
    log_path: str = _get("SERVICEMATE_LOG", "logs/run.log")

    def abs_db(self) -> Path:
        p = Path(self.db_path)
        return p if p.is_absolute() else ROOT / p

    def abs_log(self) -> Path:
        p = Path(self.log_path)
        return p if p.is_absolute() else ROOT / p


CONFIG = Config()
