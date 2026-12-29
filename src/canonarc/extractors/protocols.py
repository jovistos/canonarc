from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Mapping
from typing import Any, Protocol, runtime_checkable

from ..json_utils import strip_json_fences
from ..models import StepDelta
from .usage import TokenUsage, UsageInput

RawStepDelta = str | dict[str, Any] | StepDelta
CallableReturn = RawStepDelta | tuple[RawStepDelta, UsageInput]


class DeltaExtractor(Protocol):
    """Protocol for LLM-backed structured StepDelta extraction."""

    def extract_delta(
        self,
        system_prompt: str,
        user_prompt: str,
        scene_text: str,
    ) -> StepDelta: ...


@runtime_checkable
class JsonCompletionClient(Protocol):
    """Protocol for any LLM client capable of returning a JSON string and TokenUsage."""

    def call_json_api(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> tuple[str, TokenUsage]: ...


def resolve_client_model(client: Any) -> str:
    """Safely resolves a model identifier from any JsonCompletionClient or extractor."""
    model = getattr(client, "model", None) or getattr(client, "model_id", None)
    if isinstance(model, str) and model.strip():
        return model.strip()
    return type(client).__name__


def validate_json_completion_client(client: Any) -> JsonCompletionClient:
    """Validates eagerly that ``client`` (and any wrapping adapter) supports call_json_api."""
    if not isinstance(client, JsonCompletionClient):
        raise TypeError(
            f"{type(client).__name__} does not implement JsonCompletionClient.call_json_api()."
        )
    inner = getattr(client, "extractor", None)
    if inner is not None and inner is not client:
        validate_json_completion_client(inner)
    return client


def coerce_step_delta(raw: str | dict[str, Any] | StepDelta) -> StepDelta:
    if isinstance(raw, StepDelta):
        return raw
    if isinstance(raw, dict):
        return StepDelta.model_validate(raw)
    if isinstance(raw, str):
        return StepDelta.model_validate_json(strip_json_fences(raw))
    raise TypeError(f"Unsupported StepDelta payload type: {type(raw).__name__}")


def unpack_callable_result(raw: Any) -> tuple[Any, UsageInput]:
    if isinstance(raw, tuple) and len(raw) == 2:
        return raw[0], raw[1]
    return raw, None


def invoke_with_optional_kwargs(
    fn: Callable[..., Any],
    *args: Any,
    system_prompt: str | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> Any:
    kwargs: dict[str, Any] = {}
    if system_prompt is not None or max_tokens is not None or temperature is not None:
        try:
            params: tuple[inspect.Parameter, ...] = tuple(
                inspect.signature(fn).parameters.values()
            )
        except (TypeError, ValueError):
            params = ()
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        kw_names = {
            p.name
            for p in params
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        }
        if system_prompt is not None and (
            accepts_var_kw or "system_prompt" in kw_names
        ):
            kwargs["system_prompt"] = system_prompt
        if max_tokens is not None and (accepts_var_kw or "max_tokens" in kw_names):
            kwargs["max_tokens"] = max_tokens
        if temperature is not None and (accepts_var_kw or "temperature" in kw_names):
            kwargs["temperature"] = temperature
    return fn(*args, **kwargs)


def coerce_json_content(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, StepDelta):
        return raw.model_dump_json()
    if isinstance(raw, (Mapping, list)):
        return json.dumps(raw, ensure_ascii=False)
    raise TypeError(f"Unsupported JSON completion payload type: {type(raw).__name__}")


__all__ = [
    "CallableReturn",
    "DeltaExtractor",
    "JsonCompletionClient",
    "RawStepDelta",
    "coerce_json_content",
    "coerce_step_delta",
    "invoke_with_optional_kwargs",
    "resolve_client_model",
    "unpack_callable_result",
    "validate_json_completion_client",
]
