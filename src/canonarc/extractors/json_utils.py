from __future__ import annotations

from ..json_utils import strip_json_fences
from .protocols import (
    _coerce_json_content,
    _invoke_with_optional_kwargs,
    _unpack_callable_result,
)

# Public, stable JSON/LLM utility surface for Layer 3 toolkits.
invoke_with_optional_kwargs = _invoke_with_optional_kwargs
unpack_callable_result = _unpack_callable_result
coerce_json_content = _coerce_json_content

__all__ = [
    "coerce_json_content",
    "invoke_with_optional_kwargs",
    "strip_json_fences",
    "unpack_callable_result",
]
