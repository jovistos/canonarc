from __future__ import annotations

import inspect
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from ._inflection_suffixes import (
    _SHORT_INFLECTION_SUFFIXES,
    _TWO_CHAR_STEM_SUFFIXES,
    _VOWELS,
)
from .json_utils import strip_json_fences as _strip_json_fences


@dataclass(frozen=True)
class InflectionRequest:
    """Input specification for a single morphological inflection request."""

    name: str
    lang: str
    gender: str | None = None
    kind: str = "character"
    declension: str | None = None


def _coerce_inflection_request(item: InflectionRequest | Mapping[str, Any]) -> InflectionRequest:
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
    """Dispatches to `generator.generate_inflections_batch()` when available, with per-item fallback."""
    if not items:
        return []
    requests = [_coerce_inflection_request(item) for item in items]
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


def _parse_inflection_forms(raw: str | Sequence[str] | dict[str, Any], base_name: str) -> list[str]:
    """Parses a JSON array, JSON object ({'forms': [...]} / {'inflections': [...]}), or Python sequence."""
    parsed: Any = raw
    if isinstance(raw, str):
        cleaned = _strip_json_fences(raw).strip()
        # Handle bare JSON array embedded in prose
        if not cleaned.startswith(("[", "{")):
            first_bracket = cleaned.find("[")
            last_bracket = cleaned.rfind("]")
            if first_bracket != -1 and last_bracket > first_bracket:
                cleaned = cleaned[first_bracket : last_bracket + 1]
        parsed = json.loads(cleaned)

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
        raise ValueError(f"Unsupported inflection response payload: {type(parsed).__name__}")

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


def build_inflection_prompt(
    name: str,
    lang: str,
    *,
    gender: str | None = None,
    kind: str = "character",
    declension: str | None = None,
) -> str:
    """Builds a compact, deterministic one-shot prompt for inflected & possessive forms."""
    hints: list[str] = []
    if gender:
        hints.append(gender)
    if declension:
        hints.append(declension)
    if kind and kind != "character":
        hints.append(kind)
    hint_str = f" ({', '.join(hints)})" if hints else ""
    return (
        f"Given {lang} proper name '{name}'{hint_str}, return a JSON object "
        f'{{"forms": [...]}} containing its common inflected (declined) and possessive forms '
        f"used in literary prose. Include the base form '{name}'. Return ONLY valid JSON."
    )


def build_batch_inflection_prompt(items: Sequence[InflectionRequest]) -> str:
    """Builds a compact, indexed JSON batch prompt for multiple morphological inflection requests."""
    payload_items: list[dict[str, Any]] = []
    for idx, req in enumerate(items):
        entry: dict[str, Any] = {
            "id": idx,
            "name": req.name.strip(),
            "lang": req.lang.strip(),
        }
        if req.gender:
            entry["gender"] = req.gender
        if req.declension:
            entry["declension"] = req.declension
        if req.kind and req.kind != "character":
            entry["kind"] = req.kind
        payload_items.append(entry)
    items_json = json.dumps(payload_items, ensure_ascii=False)
    return (
        "For each proper name in the JSON array below, return its common inflected (declined) "
        "and possessive forms used in literary prose (including the base form). "
        'Return ONLY a valid JSON object of the form {"items": [{"id": 0, "forms": [...]}, ...]} '
        "preserving every input id exactly.\n"
        f"Input: {items_json}"
    )


def _parse_batch_inflection_forms(
    raw: str | Sequence[Any] | dict[str, Any],
    chunk: Sequence[InflectionRequest],
) -> dict[int, list[str]]:
    """Parses a batched inflection JSON payload into a mapping of chunk index -> deduplicated forms."""
    parsed: Any = raw
    if isinstance(raw, str):
        cleaned = _strip_json_fences(raw).strip()
        if not cleaned.startswith(("{", "[")):
            first_brace = cleaned.find("{")
            last_brace = cleaned.rfind("}")
            first_bracket = cleaned.find("[")
            last_bracket = cleaned.rfind("]")
            if first_brace != -1 and last_brace > first_brace and (
                first_bracket == -1 or first_brace < first_bracket
            ):
                cleaned = cleaned[first_brace : last_brace + 1]
            elif first_bracket != -1 and last_bracket > first_bracket:
                cleaned = cleaned[first_bracket : last_bracket + 1]
        parsed = json.loads(cleaned)

    results: dict[int, list[str]] = {}

    def _record(idx: int, raw_forms: Any) -> None:
        if 0 <= idx < len(chunk) and idx not in results:
            results[idx] = _parse_inflection_forms(raw_forms, chunk[idx].name)

    if isinstance(parsed, dict):
        container: Any = (
            parsed.get("items")
            or parsed.get("results")
            or parsed.get("entries")
        )
        if container is None:
            # Handle direct {"0": [...], "1": [...]} mapping
            if all(isinstance(k, str) and k.strip().isdigit() for k in parsed):
                container = parsed
            else:
                container = next((v for v in parsed.values() if isinstance(v, (list, dict))), None)
    elif isinstance(parsed, list):
        container = parsed
    else:
        raise ValueError(f"Unsupported batch inflection response payload: {type(parsed).__name__}")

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
        raise ValueError("Batch inflection response did not contain a valid items list or id map.")

    return results


class CallableInflectionGenerator:
    """Adapter turning any Python callable into an InflectionGenerator with in-memory caching."""

    def __init__(
        self,
        fn: Callable[..., str | Sequence[str] | dict[str, Any]],
        *,
        use_cache: bool = True,
    ) -> None:
        self.fn = fn
        self.use_cache = use_cache
        self._cache: dict[tuple[str, str, str | None, str, str | None], list[str]] = {}
        self._params = list(inspect.signature(fn).parameters.values())

    def _invoke(
        self,
        name: str,
        lang: str,
        gender: str | None,
        kind: str,
        declension: str | None,
    ) -> str | Sequence[str] | dict[str, Any]:
        accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in self._params)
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
        if self.use_cache and cache_key in self._cache:
            return list(self._cache[cache_key])
        raw = self._invoke(name.strip(), lang.strip(), gender, kind, declension)
        forms = _parse_inflection_forms(raw, name)
        if self.use_cache:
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
        requests = [_coerce_inflection_request(item) for item in items]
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


_NAME_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def _name_stems(name: str) -> list[tuple[str, frozenset[str]]]:
    """Builds deterministic stem + allowed-suffix pairs for a proper name."""
    phrase = name.strip().casefold()
    if len(phrase) < 3 or " " in phrase:
        return []
    if any("\u3040" <= char <= "\u30ff" or "\u4e00" <= char <= "\u9fff" for char in phrase):
        return []
    stems: list[tuple[str, frozenset[str]]] = []
    if phrase[-1] in _VOWELS:
        stem = phrase[:-1]
        suffix_set = (
            _TWO_CHAR_STEM_SUFFIXES if len(stem) <= 2 else _SHORT_INFLECTION_SUFFIXES
        )
        if len(stem) >= 2:
            stems.append((stem, suffix_set))
    else:
        stems.append((phrase, _SHORT_INFLECTION_SUFFIXES))
        # Slavic fleeting vowel: Petar -> petr-, Mitar -> mitr-.
        if (
            len(phrase) >= 5
            and phrase[-2] in _VOWELS
            and phrase[-3] not in _VOWELS
        ):
            fleeting = phrase[:-2] + phrase[-1]
            if len(fleeting) >= 4:
                stems.append((fleeting, _SHORT_INFLECTION_SUFFIXES))
    return stems


def find_inflected_name_spans(
    text: str,
    name: str,
    *,
    case_sensitive: bool = False,
) -> list[tuple[str, int, int]]:
    """Finds whole-name and deterministically inflected mentions of a name.

    Returns ``(surface, start, end)`` spans in source order. Multi-word names are
    matched as phrases; single-word names also match common Slavic/Romance
    inflectional suffixes (for example ``Mordreda`` or ``Arturu``).
    """
    if not text or not name.strip():
        return []
    flags = 0 if case_sensitive else re.IGNORECASE
    spans: list[tuple[str, int, int]] = []
    base_pattern = re.compile(
        r"(?<![\w])" + re.escape(name.strip()) + r"(?![\w])", flags
    )
    for match in base_pattern.finditer(text):
        spans.append((match.group(0), match.start(), match.end()))
    if " " in name.strip():
        return sorted(set(spans), key=lambda item: (item[1], item[2]))

    stems = _name_stems(name)
    if not stems:
        return sorted(set(spans), key=lambda item: (item[1], item[2]))
    for match in _NAME_TOKEN_RE.finditer(text):
        token = match.group(0)
        if not case_sensitive and token and name.strip()[0].isupper() and not token[0].isupper():
            # Preserve proper-noun intent for capitalized names while still
            # catching common inflected lookup keys.
            continue
        lowered = token.casefold() if not case_sensitive else token
        for stem, suffixes in stems:
            if lowered == stem:
                continue
            if lowered.startswith(stem) and len(lowered) > len(stem):
                suffix = lowered[len(stem):]
                if suffix in suffixes:
                    spans.append((token, match.start(), match.end()))
                    break
    return sorted(set(spans), key=lambda item: (item[1], item[2]))


def inflected_name_variants(name: str) -> tuple[str, ...]:
    """Returns the base name plus conservative stems used for matching."""
    variants = [name.strip()]
    for stem, suffixes in _name_stems(name):
        variants.append(stem)
        variants.extend(stem + suffix for suffix in sorted(suffixes))
    return tuple(dict.fromkeys(variants))


__all__ = [
    "CallableInflectionGenerator",
    "InflectionGenerator",
    "InflectionRequest",
    "build_batch_inflection_prompt",
    "build_inflection_prompt",
    "find_inflected_name_spans",
    "generate_inflections_batch",
    "inflected_name_variants",
]
