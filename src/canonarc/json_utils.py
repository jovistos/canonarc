"""Pure, dependency-free JSON response helpers (Layer 0).

These helpers operate on raw model text only; they never import storage, LLM
clients, or Layer 1+ modules.
"""

from __future__ import annotations

import re

_THINK_BLOCK_RE = re.compile(
    r"<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL | re.IGNORECASE
)
_UNCLOSED_THINK_RE = re.compile(
    r"<think(?:ing)?>.*", re.DOTALL | re.IGNORECASE
)
_CODE_FENCE_RE = re.compile(
    r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE
)
_ANYWHERE_FENCE_RE = re.compile(
    r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE
)


def strip_json_fences(raw: str) -> str:
    """Strips reasoning blocks, markdown code fences, and surrounding prose from JSON text."""
    stripped = _THINK_BLOCK_RE.sub("", raw)
    stripped = _UNCLOSED_THINK_RE.sub("", stripped).strip()
    match = _CODE_FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    any_match = _ANYWHERE_FENCE_RE.search(stripped)
    if any_match:
        return any_match.group(1).strip()
    if stripped.startswith(("{", "[")):
        return stripped
    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    first_bracket = stripped.find("[")
    last_bracket = stripped.rfind("]")
    has_obj = first_brace != -1 and last_brace > first_brace
    has_arr = first_bracket != -1 and last_bracket > first_bracket
    if has_obj and (not has_arr or first_brace < first_bracket):
        return stripped[first_brace : last_brace + 1].strip()
    if has_arr:
        return stripped[first_bracket : last_bracket + 1].strip()
    return stripped


__all__ = ["strip_json_fences"]
