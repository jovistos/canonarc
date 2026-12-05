"""Layer 3 LLM-backed morphological inflection generation.

The pure ``InflectionGenerator`` protocol, request model, prompt builders, and
parsers live in ``canonarc.inflections`` (Layer 2). This module owns the
``JsonCompletionClient`` adapter and its usage/cache telemetry so Layer 2 never
imports ``extractors``.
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
    _coerce_usage,
    record_usage,
    resolve_client_model,
    suppress_usage_recording,
    validate_json_completion_client,
)
from ..inflections import (
    InflectionRequest,
    _coerce_inflection_request,
    _parse_batch_inflection_forms,
    _parse_inflection_forms,
    build_batch_inflection_prompt,
    build_inflection_prompt,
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
                forms = _parse_inflection_forms(cached_data, name)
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
        last_exc: Exception | None = None
        forms: list[str] | None = None
        for _attempt in range(self.max_retries + 1):
            with suppress_usage_recording():
                content, raw_usage = self.extractor.call_json_api(
                    prompt,
                    system_prompt=self.system_prompt,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                )
            self.api_calls += 1
            call_usage = _coerce_usage(raw_usage, latency_ms=0.0)
            self.last_usage = call_usage
            self.total_usage.add(call_usage)
            record_usage(call_usage, model=self._model_name())
            try:
                forms = _parse_inflection_forms(content, name)
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
        if forms is None:
            assert last_exc is not None
            raise last_exc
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

        requests = [_coerce_inflection_request(item) for item in items]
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
                parsed_chunk: dict[int, list[str]] = {}
                for _attempt in range(self.max_retries + 1):
                    with suppress_usage_recording():
                        content, raw_usage = self.extractor.call_json_api(
                            prompt,
                            system_prompt=self.system_prompt,
                            max_tokens=batch_max_tokens,
                            temperature=self.temperature,
                        )
                    self.api_calls += 1
                    call_usage = _coerce_usage(raw_usage, latency_ms=0.0)
                    self.last_usage = call_usage
                    self.total_usage.add(call_usage)
                    record_usage(call_usage, model=self._model_name())
                    try:
                        parsed_chunk = _parse_batch_inflection_forms(content, chunk_reqs)
                        if parsed_chunk:
                            break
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
