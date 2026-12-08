"""Token counting. Uses tiktoken if installed (exact-ish), else a heuristic.

The heuristic (≈ len/4 chars, with a small-word correction) is deliberately
simple and documented so the report can state how token numbers are produced
and so results are reproducible without any model download."""
from __future__ import annotations

_ENCODER = None
_TRIED = False


def _encoder():
    global _ENCODER, _TRIED
    if _TRIED:
        return _ENCODER
    _TRIED = True
    try:  # pragma: no cover - optional dependency
        import tiktoken

        _ENCODER = tiktoken.get_encoding("cl100k_base")
    except Exception:
        _ENCODER = None
    return _ENCODER


def count_tokens(text: str) -> int:
    """Return an estimated token count for `text`.

    Method is recorded by `method()` so the report can cite it."""
    if not text:
        return 0
    enc = _encoder()
    if enc is not None:  # pragma: no cover
        return len(enc.encode(text))
    # Heuristic: average English token ≈ 4 chars; also bound below by word count
    # so very short strings are not under-counted.
    chars = len(text)
    words = len(text.split())
    return max(words, round(chars / 4))


def method() -> str:
    return "tiktoken:cl100k_base" if _encoder() is not None else "heuristic:max(words, chars/4)"
