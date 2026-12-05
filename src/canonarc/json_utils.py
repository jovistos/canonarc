"""Pure, dependency-free JSON response helpers (Layer 0).

These helpers operate on raw model text only; they never import storage, LLM
clients, or Layer 1+ modules. Both ``canonarc.extractors`` and Layer 2 parsers
reuse them.
"""

from __future__ import annotations

import re

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)
_ANYWHERE_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)


def strip_json_fences(raw: str) -> str:
    """Strips reasoning blocks and markdown code fences from a model response."""
    stripped = _THINK_BLOCK_RE.sub("", raw).strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    any_match = _ANYWHERE_FENCE_RE.search(stripped)
    if any_match:
        return any_match.group(1).strip()
    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace and not stripped.startswith("{"):
        return stripped[first_brace : last_brace + 1].strip()
    return stripped


__all__ = ["strip_json_fences"]
