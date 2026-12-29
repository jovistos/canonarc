"""Pure Layer-2 morphological inflection protocol, deterministic span matching, and response parsers."""

from __future__ import annotations

import inspect
import json
import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from ..json_utils import strip_json_fences
from ..text_units import phrase_boundary_pattern
from .stems import build_name_stems

_NAME_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


@dataclass(frozen=True)
class InflectionRequest:
    """Input specification for a single morphological inflection request."""

    name: str
    lang: str
    gender: str | None = None
    kind: str = "character"
    declension: str | None = None


def coerce_inflection_request(
    item: InflectionRequest | Mapping[str, Any],
) -> InflectionRequest:
    if isinstance(item, InflectionRequest):
        return item
    if isinstance(item, Mapping):
        raw_gender = item.get("gender")
        raw_declension = item.get("declension")
        return InflectionRequest(
            name=str(item["name"]),
            lang=str(item["lang"]),
            gender=str(raw_gender) if raw_gender is not None else None,
            kind=str(item.get("kind") or "character"),
            declension=str(raw_declension) if raw_declension is not None else None,
        )
    raise TypeError(f"Unsupported inflection request item: {type(item).__name__}")


class InflectionGenerator(Protocol):
    """Protocol for one-shot morphological inflection & possessive form generation."""

    def generate_inflections(
        self,
        name: str,
        lang: str,
        *,
        gender: str | None = None,
        kind: str = "character",
        declension: str | None = None,
    ) -> list[str]: ...


def generate_inflections_batch(
    generator: InflectionGenerator,
    items: Sequence[InflectionRequest | Mapping[str, Any]],
    *,
    batch_size: int = 25,
) -> list[list[str]]:
    """Dispatches to ``generator.generate_inflections_batch()`` when available, with per-item fallback."""
    if not items:
        return []
    requests = [coerce_inflection_request(item) for item in items]
    batch_fn = getattr(generator, "generate_inflections_batch", None)
    if callable(batch_fn):
        return batch_fn(requests, batch_size=batch_size)
    return [
        generator.generate_inflections(
            req.name,
            req.lang,
            gender=req.gender,
            kind=req.kind,
            declension=req.declension,
        )
        for req in requests
    ]


def parse_inflection_forms(
    raw: str | Sequence[str] | dict[str, Any], base_name: str
) -> list[str]:
    """Parses a JSON array, JSON object (``{'forms': [...]}``), or Python sequence."""
    parsed: Any = json.loads(strip_json_fences(raw)) if isinstance(raw, str) else raw

    raw_items: list[Any]
    if isinstance(parsed, dict):
        extracted = (
            parsed.get("forms")
            or parsed.get("inflections")
            or parsed.get("variants")
            or next((v for v in parsed.values() if isinstance(v, list)), [])
        )
        raw_items = list(extracted) if isinstance(extracted, list) else []
    elif isinstance(parsed, (list, tuple, set)):
        raw_items = list(parsed)
    else:
        raise ValueError(
            f"Unsupported inflection response payload: {type(parsed).__name__}"
        )

    deduped: list[str] = []
    seen: set[str] = set()

    def _push(val: str) -> None:
        clean = val.strip()
        if not clean:
            return
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(clean)

    _push(base_name)
    for item in raw_items:
        if isinstance(item, str):
            _push(item)
    return deduped


def parse_batch_inflection_forms(
    raw: str | Sequence[Any] | dict[str, Any],
    chunk: Sequence[InflectionRequest],
) -> dict[int, list[str]]:
    """Parses a batched inflection JSON payload into a mapping of chunk index -> deduplicated forms."""
    parsed: Any = json.loads(strip_json_fences(raw)) if isinstance(raw, str) else raw
    results: dict[int, list[str]] = {}

    def _record(idx: int, raw_forms: Any) -> None:
        if 0 <= idx < len(chunk) and idx not in results:
            results[idx] = parse_inflection_forms(raw_forms, chunk[idx].name)

    if isinstance(parsed, dict):
        container: Any = (
            parsed.get("items") or parsed.get("results") or parsed.get("entries")
        )
        if container is None:
            if all(isinstance(k, str) and k.strip().isdigit() for k in parsed):
                container = parsed
            else:
                container = next(
                    (v for v in parsed.values() if isinstance(v, (list, dict))), None
                )
    elif isinstance(parsed, list):
        container = parsed
    else:
        raise ValueError(
            f"Unsupported batch inflection response payload: {type(parsed).__name__}"
        )

    if isinstance(container, dict):
        for k, v in container.items():
            if isinstance(k, str) and k.strip().isdigit():
                try:
                    _record(int(k.strip()), v)
                except ValueError:
                    continue
    elif isinstance(container, list):
        for pos, entry in enumerate(container):
            if isinstance(entry, dict) and "id" in entry:
                try:
                    idx = int(entry["id"])
                except (TypeError, ValueError):
                    continue
                raw_forms = (
                    entry.get("forms")
                    or entry.get("inflections")
                    or entry.get("variants")
                )
                if raw_forms is not None:
                    try:
                        _record(idx, raw_forms)
                    except ValueError:
                        continue
            elif isinstance(entry, (list, tuple)) and pos < len(chunk):
                try:
                    _record(pos, entry)
                except ValueError:
                    continue
    else:
        raise ValueError(
            "Batch inflection response did not contain a valid items list or id map."
        )

    return results


class CallableInflectionGenerator:
    """Adapter turning any Python callable into an InflectionGenerator with bounded LRU caching."""

    def __init__(
        self,
        fn: Callable[..., str | Sequence[str] | dict[str, Any]],
        *,
        use_cache: bool = True,
        max_cache_entries: int = 2048,
    ) -> None:
        self.fn = fn
        self.use_cache = use_cache
        self._max_cache_entries = max(1, int(max_cache_entries))
        self._lock = threading.RLock()
        self._cache: OrderedDict[
            tuple[str, str, str | None, str, str | None], list[str]
        ] = OrderedDict()
        try:
            self._params: list[inspect.Parameter] | None = list(
                inspect.signature(fn).parameters.values()
            )
        except (TypeError, ValueError):
            self._params = None

    def _invoke(
        self,
        name: str,
        lang: str,
        gender: str | None,
        kind: str,
        declension: str | None,
    ) -> str | Sequence[str] | dict[str, Any]:
        if self._params is None:
            return self.fn(name, lang)
        accepts_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in self._params
        )
        param_names = {p.name for p in self._params}
        kwargs: dict[str, Any] = {}
        if accepts_kwargs or "gender" in param_names:
            kwargs["gender"] = gender
        if accepts_kwargs or "kind" in param_names:
            kwargs["kind"] = kind
        if accepts_kwargs or "declension" in param_names:
            kwargs["declension"] = declension
        return self.fn(name, lang, **kwargs)

    def generate_inflections(
        self,
        name: str,
        lang: str,
        *,
        gender: str | None = None,
        kind: str = "character",
        declension: str | None = None,
    ) -> list[str]:
        cache_key = (name.strip(), lang.strip().lower(), gender, kind, declension)
        if self.use_cache:
            with self._lock:
                cached = self._cache.get(cache_key)
                if cached is not None:
                    self._cache.move_to_end(cache_key)
                    return list(cached)
        raw = self._invoke(name.strip(), lang.strip(), gender, kind, declension)
        forms = parse_inflection_forms(raw, name)
        if self.use_cache:
            with self._lock:
                if cache_key in self._cache:
                    self._cache.move_to_end(cache_key)
                elif len(self._cache) >= self._max_cache_entries:
                    self._cache.popitem(last=False)
                self._cache[cache_key] = list(forms)
        return forms

    def generate_inflections_batch(
        self,
        items: Sequence[InflectionRequest | Mapping[str, Any]],
        *,
        batch_size: int = 25,
    ) -> list[list[str]]:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        requests = [coerce_inflection_request(item) for item in items]
        return [
            self.generate_inflections(
                req.name,
                req.lang,
                gender=req.gender,
                kind=req.kind,
                declension=req.declension,
            )
            for req in requests
        ]


def find_inflected_name_spans(
    text: str,
    name: str,
    *,
    case_sensitive: bool = False,
) -> list[tuple[str, int, int]]:
    """Finds whole-name (CJK-aware) and deterministically inflected mentions of a name."""
    clean_name = name.strip()
    if not text or not clean_name:
        return []
    flags = 0 if case_sensitive else re.IGNORECASE
    spans: list[tuple[str, int, int]] = []
    base_pattern = phrase_boundary_pattern(clean_name, flags=flags)
    for match in base_pattern.finditer(text):
        spans.append((match.group(0), match.start(), match.end()))
    if " " in clean_name:
        return sorted(set(spans), key=lambda item: (item[1], item[2]))

    stems = build_name_stems(clean_name)
    if not stems:
        return sorted(set(spans), key=lambda item: (item[1], item[2]))
    for match in _NAME_TOKEN_RE.finditer(text):
        token = match.group(0)
        if (
            not case_sensitive
            and token
            and clean_name[0].isupper()
            and not token[0].isupper()
        ):
            continue
        lowered = token.casefold() if not case_sensitive else token
        for stem, suffixes in stems:
            if lowered == stem:
                continue
            if lowered.startswith(stem) and len(lowered) > len(stem):
                suffix = lowered[len(stem) :]
                if suffix in suffixes:
                    spans.append((token, match.start(), match.end()))
                    break
    return sorted(set(spans), key=lambda item: (item[1], item[2]))


def inflected_name_variants(name: str) -> tuple[str, ...]:
    """Returns the base name plus conservative stems and inflected forms used for matching."""
    variants = [name.strip()]
    for stem, suffixes in build_name_stems(name):
        variants.append(stem)
        variants.extend(stem + suffix for suffix in sorted(suffixes))
    return tuple(dict.fromkeys(variants))


__all__ = [
    "CallableInflectionGenerator",
    "InflectionGenerator",
    "InflectionRequest",
    "coerce_inflection_request",
    "find_inflected_name_spans",
    "generate_inflections_batch",
    "inflected_name_variants",
    "parse_batch_inflection_forms",
    "parse_inflection_forms",
]
