"""Layer 3 LLM-backed morphological inflection generation.

The pure ``InflectionGenerator`` protocol, request model, and response parsers
live in ``canonarc.lexical`` (Layer 2). This module owns the LLM prompt builders,
the ``JsonCompletionClient`` adapter, and its usage/cache telemetry so Layer 2
never imports ``extractors``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..extractors import (
    JsonCompletionClient,
    TokenUsage,
    call_and_parse_json,
    resolve_client_model,
    validate_json_completion_client,
)
from ..lexical import (
    InflectionRequest,
    coerce_inflection_request,
    parse_batch_inflection_forms,
    parse_inflection_forms,
)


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


class LLMInflectionGenerator:
    """One-shot LLM inflection generator backed by any JsonCompletionClient with memory + disk caching."""

    DEFAULT_SYSTEM_PROMPT = (
        "You are a precise morphological inflection generator for literary localization. "
        "Respond ONLY with valid JSON."
    )

    def __init__(
        self,
        extractor: JsonCompletionClient,
        *,
        cache_dir: str | Path | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.0,
        max_retries: int = 1,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.extractor: JsonCompletionClient = validate_json_completion_client(extractor)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max(0, max_retries)
        self.system_prompt = system_prompt
        self._memory_cache: dict[str, list[str]] = {}
        self.api_calls: int = 0
        self.cache_hits: int = 0
        self.last_usage: TokenUsage = TokenUsage()
        self.total_usage: TokenUsage = TokenUsage()

    def _model_name(self) -> str:
        return resolve_client_model(self.extractor)

    def _cache_key(
        self,
        name: str,
        lang: str,
        gender: str | None,
        kind: str,
        declension: str | None,
    ) -> str:
        raw = (
            f"model={self._model_name()}\0"
            f"name={name.strip()}\0"
            f"lang={lang.strip().lower()}\0"
            f"gender={gender or ''}\0"
            f"kind={kind}\0"
            f"declension={declension or ''}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _load_cached(self, key: str, name: str) -> list[str] | None:
        if key in self._memory_cache:
            self.cache_hits += 1
            return list(self._memory_cache[key])

        cache_path = (self.cache_dir / f"{key}.json") if self.cache_dir is not None else None
        if cache_path is not None and cache_path.is_file():
            try:
                cached_data = json.loads(cache_path.read_text(encoding="utf-8"))
                forms = parse_inflection_forms(cached_data, name)
                self._memory_cache[key] = list(forms)
                self.cache_hits += 1
                return forms
            except Exception:  # noqa: BLE001, S110
                pass
        return None

    def _save_cached(
        self,
        key: str,
        *,
        name: str,
        lang: str,
        gender: str | None,
        kind: str,
        declension: str | None,
        forms: list[str],
    ) -> None:
        self._memory_cache[key] = list(forms)
        if self.cache_dir is not None:
            cache_path = self.cache_dir / f"{key}.json"
            cache_path.write_text(
                json.dumps(
                    {
                        "name": name.strip(),
                        "lang": lang.strip().lower(),
                        "gender": gender,
                        "kind": kind,
                        "declension": declension,
                        "model": self._model_name(),
                        "forms": forms,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

    def generate_inflections(
        self,
        name: str,
        lang: str,
        *,
        gender: str | None = None,
        kind: str = "character",
        declension: str | None = None,
    ) -> list[str]:
        key = self._cache_key(name, lang, gender, kind, declension)
        cached = self._load_cached(key, name)
        if cached is not None:
            return cached

        prompt = build_inflection_prompt(
            name.strip(),
            lang.strip(),
            gender=gender,
            kind=kind,
            declension=declension,
        )
        def _on_attempt(attempt_usage: TokenUsage) -> None:
            self.api_calls += 1
            self.last_usage = attempt_usage
            self.total_usage.add(attempt_usage)

        forms, _, _ = call_and_parse_json(
            self.extractor,
            prompt,
            lambda content: parse_inflection_forms(content, name),
            system_prompt=self.system_prompt,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            max_retries=self.max_retries,
            append_error_feedback=False,
            on_attempt=_on_attempt,
        )
        self._save_cached(
            key,
            name=name,
            lang=lang,
            gender=gender,
            kind=kind,
            declension=declension,
            forms=forms,
        )
        return forms

    def generate_inflections_batch(
        self,
        items: Sequence[InflectionRequest | Mapping[str, Any]],
        *,
        batch_size: int = 25,
    ) -> list[list[str]]:
        """Generates inflections in language-grouped batches with shared per-item cache and single-item fallback."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if not items:
            return []

        requests = [coerce_inflection_request(item) for item in items]
        item_keys: list[str] = []
        resolved_by_key: dict[str, list[str]] = {}
        unique_misses: list[tuple[str, InflectionRequest]] = []
        queued_miss_keys: set[str] = set()

        for req in requests:
            key = self._cache_key(req.name, req.lang, req.gender, req.kind, req.declension)
            item_keys.append(key)
            if key in resolved_by_key:
                continue
            cached = self._load_cached(key, req.name)
            if cached is not None:
                resolved_by_key[key] = cached
                continue
            if key not in queued_miss_keys:
                queued_miss_keys.add(key)
                unique_misses.append((key, req))

        # Group cache misses by normalized language so each prompt stays linguistically coherent
        misses_by_lang: dict[str, list[tuple[str, InflectionRequest]]] = {}
        for key, req in unique_misses:
            misses_by_lang.setdefault(req.lang.strip().lower(), []).append((key, req))

        for lang_group in misses_by_lang.values():
            for start in range(0, len(lang_group), batch_size):
                chunk_pairs = lang_group[start : start + batch_size]
                if len(chunk_pairs) == 1:
                    key, req = chunk_pairs[0]
                    resolved_by_key[key] = self.generate_inflections(
                        req.name,
                        req.lang,
                        gender=req.gender,
                        kind=req.kind,
                        declension=req.declension,
                    )
                    continue

                chunk_reqs = [req for _, req in chunk_pairs]
                prompt = build_batch_inflection_prompt(chunk_reqs)
                batch_max_tokens = (
                    self.max_tokens * len(chunk_reqs)
                    if self.max_tokens is not None
                    else None
                )
                def _parse_non_empty_batch(
                    content: str,
                    *,
                    reqs: Sequence[InflectionRequest] = chunk_reqs,
                ) -> dict[int, list[str]]:
                    parsed = parse_batch_inflection_forms(content, reqs)
                    if not parsed:
                        raise ValueError("Batch inflection response returned no items.")
                    return parsed

                def _on_attempt(attempt_usage: TokenUsage) -> None:
                    self.api_calls += 1
                    self.last_usage = attempt_usage
                    self.total_usage.add(attempt_usage)

                parsed_chunk: dict[int, list[str]] = {}
                try:
                    parsed_chunk, _, _ = call_and_parse_json(
                        self.extractor,
                        prompt,
                        _parse_non_empty_batch,
                        system_prompt=self.system_prompt,
                        max_tokens=batch_max_tokens,
                        temperature=self.temperature,
                        max_retries=self.max_retries,
                        append_error_feedback=False,
                        on_attempt=_on_attempt,
                    )
                except Exception:  # noqa: BLE001
                    parsed_chunk = {}

                # Save successfully parsed items and fall back to per-item calls for any dropped IDs
                for idx, (key, req) in enumerate(chunk_pairs):
                    if idx in parsed_chunk:
                        forms = parsed_chunk[idx]
                        self._save_cached(
                            key,
                            name=req.name,
                            lang=req.lang,
                            gender=req.gender,
                            kind=req.kind,
                            declension=req.declension,
                            forms=forms,
                        )
                        resolved_by_key[key] = forms
                    else:
                        resolved_by_key[key] = self.generate_inflections(
                            req.name,
                            req.lang,
                            gender=req.gender,
                            kind=req.kind,
                            declension=req.declension,
                        )

        return [list(resolved_by_key[key]) for key in item_keys]
