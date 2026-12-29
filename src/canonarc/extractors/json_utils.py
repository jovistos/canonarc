"""Unified structured-JSON LLM invocation, retry, and telemetry helpers (Layer 1)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any, TypeVar

from ..json_utils import strip_json_fences
from .protocols import (
    JsonCompletionClient,
    coerce_json_content,
    invoke_with_optional_kwargs,
    resolve_client_model,
    unpack_callable_result,
)
from .usage import (
    TokenUsage,
    UsageInput,
    record_usage,
    suppress_usage_recording,
)
from .usage import (
    _coerce_usage as coerce_usage,
)

T = TypeVar("T")


def parse_json_payload(raw: str) -> Any:
    """Strips markdown/think fences and strictly decodes JSON, raising ValueError on failure."""
    cleaned = strip_json_fences(raw)
    if not cleaned:
        raise ValueError("Empty JSON response.")
    return json.loads(cleaned)


def call_and_parse_json(
    client: JsonCompletionClient | Callable[..., Any],
    prompt: str,
    parser: Callable[[str], T],
    *,
    system_prompt: str | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    max_retries: int = 0,
    append_error_feedback: bool = True,
    retry_instruction: str = "Return ONLY valid JSON matching the requested schema.",
    on_attempt: Callable[[TokenUsage], None] | None = None,
) -> tuple[T, TokenUsage, int]:
    """Invokes ``client`` with wall-clock timing, retries, validation feedback, and usage recording.

    Supports both :class:`JsonCompletionClient` instances and plain Python callables
    returning ``str | dict | list`` (or ``(payload, usage)``). Emits one accurate
    :func:`record_usage` event per attempt (including ``retry_count`` and
    ``validation_errors``) and returns ``(parsed_value, cumulative_usage, api_calls_made)``.
    """
    json_client: JsonCompletionClient | None = (
        client if isinstance(client, JsonCompletionClient) else None
    )
    callable_client: Callable[..., Any] | None = (
        None if json_client is not None else (client if callable(client) else None)
    )
    if json_client is None and callable_client is None:
        raise TypeError(
            "client must implement JsonCompletionClient or be a Python callable."
        )

    model_name = resolve_client_model(client)
    cumulative = TokenUsage()
    current_prompt = prompt
    last_error: Exception | None = None
    attempts_allowed = max(0, int(max_retries)) + 1
    calls_made = 0

    for attempt in range(attempts_allowed):
        calls_made += 1
        t0 = time.perf_counter()
        raw_usage: UsageInput
        with suppress_usage_recording():
            if json_client is not None:
                raw_content, raw_usage = json_client.call_json_api(
                    current_prompt,
                    system_prompt=system_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            else:
                assert callable_client is not None
                raw_result = invoke_with_optional_kwargs(
                    callable_client,
                    current_prompt,
                    system_prompt=system_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                raw_payload, raw_usage = unpack_callable_result(raw_result)
                raw_content = coerce_json_content(raw_payload)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        attempt_usage = coerce_usage(raw_usage, latency_ms=elapsed_ms)
        if attempt > 0:
            attempt_usage.retry_count += 1

        try:
            parsed = parser(raw_content)
        except Exception as exc:  # noqa: BLE001
            attempt_usage.validation_errors += 1
            last_error = exc
            if append_error_feedback and attempt + 1 < attempts_allowed:
                current_prompt = (
                    f"{prompt}\n\n"
                    f"Previous output failed JSON validation ({exc}). "
                    f"{retry_instruction}"
                )
            continue
        finally:
            cumulative.add(attempt_usage)
            if on_attempt is not None:
                on_attempt(attempt_usage)
            record_usage(attempt_usage, model=model_name)

        return parsed, cumulative, calls_made

    assert last_error is not None
    raise last_error


__all__ = [
    "call_and_parse_json",
    "coerce_json_content",
    "coerce_usage",
    "invoke_with_optional_kwargs",
    "parse_json_payload",
    "strip_json_fences",
    "unpack_callable_result",
]
