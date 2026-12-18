"""Sequential Series Bible builder and bootstrap entrypoint."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..extractors import (
    JsonCompletionClient,
    TokenUsage,
    _coerce_usage,
    resolve_client_model,
    validate_json_completion_client,
)
from ..models import AliasRecord, EntityRecord
from ..text_masking import compile_ignore_patterns
from ..verify.models import DuplicateCandidate
from ..verify.runner import find_duplicate_candidates
from .accumulator import _BibleAccumulator
from .draft import (
    BibleBootstrapReport,
    BibleConflict,
    BibleDraft,
    BibleSection,
    _coerce_section,
    _format_locked_ledger,
    _merge_notes,  # noqa: F401  (re-exported for compatibility)
    _parse_builder_response,
)
from .models import (
    BibleSyncMode,
    BibleSyncReport,
)
from .sync import _sync_parsed_bible

if TYPE_CHECKING:
    from ..engine.timeline import Timeline

__all__ = [
    "DEFAULT_ALLOWED_KINDS",
    "BibleBootstrapReport",
    "BibleBuilder",
    "BibleConflict",
    "BibleDraft",
    "BibleSection",
    "bootstrap_bible",
]

DEFAULT_ALLOWED_KINDS: tuple[str, ...] = (
    "character",
    "location",
    "faction",
    "organization",
    "artifact",
    "term",
)

_RESERVED_ENTITY_KEYS: frozenset[str] = frozenset(
    {
        "entity_id",
        "canonical_name",
        "kind",
        "aliases",
        "attributes",
        "base_attributes",
        "target_name",
        "target_lang",
        "gender",
        "declension",
        "notes",
    }
)


class BibleBuilder:
    """Domain-agnostic sequential Series Bible accumulator backed by any JsonCompletionClient.

    Feeds sections in reading order, propagates a compact locked-entity ledger forward,
    enforces immutable locks on canonical/target names with explicit conflict logging,
    and optionally caches per-section LLM responses on disk.
    """

    DEFAULT_SYSTEM_PROMPT = (
        "You are a precise Series Bible & terminology extraction engine. "
        "Maintain strict consistency with already-locked entities and respond ONLY with valid JSON."
    )

    def __init__(
        self,
        client: JsonCompletionClient,
        *,
        source_lang: str | None = None,
        target_lang: str | None = None,
        allowed_kinds: Sequence[str] = DEFAULT_ALLOWED_KINDS,
        instructions: str = "",
        system_prompt: str | None = None,
        prompt_builder: Callable[[BibleSection, str, Sequence[EntityRecord]], str] | None = None,
        ignore_patterns: Sequence[str | re.Pattern[str]] = (),
        max_notes_chars: int = 300,
        cache_dir: str | Path | None = None,
        bypass_cache: bool = False,
        max_tokens: int | None = None,
        temperature: float = 0.0,
        max_retries: int = 1,
    ) -> None:
        self.client: JsonCompletionClient = validate_json_completion_client(client)
        self.source_lang = source_lang.strip().lower() if source_lang and source_lang.strip() else None
        self.target_lang = target_lang.strip().lower() if target_lang and target_lang.strip() else None
        self.allowed_kinds: tuple[str, ...] = tuple(
            k.strip().lower() for k in allowed_kinds if k and k.strip()
        ) or DEFAULT_ALLOWED_KINDS
        self.instructions = instructions.strip()
        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        self.prompt_builder = prompt_builder
        self._compiled_ignore = compile_ignore_patterns(ignore_patterns)
        self.max_notes_chars = max(0, max_notes_chars)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.bypass_cache = bypass_cache
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max(0, max_retries)

        self.api_calls: int = 0
        self.cache_hits: int = 0
        self.last_usage: TokenUsage = TokenUsage()
        self.total_usage: TokenUsage = TokenUsage()

    def _model_name(self) -> str:
        return resolve_client_model(self.client)

    def _is_ignored_name(self, name: str) -> bool:
        clean = name.strip()
        if not clean:
            return True
        for pat in self._compiled_ignore:
            if pat.fullmatch(clean):
                return True
        return False

    def build_section_prompt(
        self,
        section: BibleSection,
        locked_ledger: str,
        locked_entities: Sequence[EntityRecord],
    ) -> str:
        """Builds the user prompt for a single section given the current locked-entity ledger."""
        if self.prompt_builder is not None:
            return self.prompt_builder(section, locked_ledger, locked_entities)

        kinds_str = ", ".join(self.allowed_kinds)
        header_title = f" ({section.title})" if section.title else ""
        if self.target_lang:
            lang_desc = (
                f"{self.source_lang} -> {self.target_lang}"
                if self.source_lang
                else f"target language '{self.target_lang}'"
            )
            schema_desc = (
                '{"entities": [{"canonical_name": "...", "kind": "...", '
                '"target_name": "...", "gender": "...", "declension": "...", '
                '"aliases": ["..."], "notes": "..."}], '
                '"alias_updates": [{"entity_id": "...", "add_aliases": ["..."]}]}'
            )
            mode_guidance = (
                f"Localization pair: {lang_desc}.\n"
                "- Provide `target_name` (canonical localized rendering), `gender` (when applicable), "
                "`declension` (if relevant for target language morphology), `aliases` (other source-text names/epithets), "
                "and concise `notes`.\n"
            )
        else:
            schema_desc = (
                '{"entities": [{"canonical_name": "...", "kind": "...", '
                '"aliases": ["..."], "attributes": {}, "notes": "..."}], '
                '"alias_updates": [{"entity_id": "...", "add_aliases": ["..."]}]}'
            )
            mode_guidance = (
                "- Provide `canonical_name`, `kind`, `aliases` (other names/titles/epithets), "
                "optional `attributes` dict, and concise `notes`.\n"
            )

        extra_block = f"\nEditorial guidelines:\n{self.instructions}\n" if self.instructions else ""
        return (
            f"Extract proper named entities from section '{section.section_id}'{header_title} "
            f"to build a canonical Series Bible.\n"
            f"Allowed kinds: {kinds_str}.\n"
            f"{mode_guidance}"
            "Rules:\n"
            "- Reuse already-locked entities below; DO NOT invent duplicate entities or change locked `target_name`s.\n"
            "- Only output newly introduced entities, OR existing entities for which this section reveals "
            "missing attributes (e.g. gender/declension/notes) or new aliases.\n"
            "- If a new epithet, title, or variant name refers to an already-locked entity, emit it in `alias_updates` "
            "referencing that entity's `entity_id`.\n"
            "- Ignore generic unnamed nouns (e.g. 'the guard', 'the street') unless they are recurring named entities.\n"
            f"{extra_block}\n"
            f"Already-locked entities:\n{locked_ledger}\n\n"
            f"Return ONLY valid JSON matching:\n{schema_desc}\n\n"
            f"Section '{section.section_id}' text:\n{section.text.strip()}"
        )

    def _cache_key(self, section: BibleSection, prompt: str) -> str:
        raw = (
            f"model={self._model_name()}\0"
            f"system={self.system_prompt}\0"
            f"section={section.section_id}\0"
            f"prompt={prompt}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _call_section(
        self,
        section: BibleSection,
        prompt: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], TokenUsage, bool]:
        key = self._cache_key(section, prompt)
        cache_path = (self.cache_dir / f"{key}.json") if self.cache_dir is not None else None
        if not self.bypass_cache and cache_path is not None and cache_path.is_file():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                entities = [item for item in cached.get("entities", []) if isinstance(item, dict)]
                updates = [item for item in cached.get("alias_updates", []) if isinstance(item, dict)]
                self.cache_hits += 1
                return entities, updates, TokenUsage(cache_hits=1), True
            except Exception:  # noqa: BLE001, S110
                pass

        last_exc: Exception | None = None
        section_usage = TokenUsage()
        parsed_result: tuple[list[dict[str, Any]], list[dict[str, Any]]] | None = None

        for attempt in range(self.max_retries + 1):
            content, raw_usage = self.client.call_json_api(
                prompt,
                system_prompt=self.system_prompt,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            self.api_calls += 1
            call_usage = _coerce_usage(raw_usage, latency_ms=0.0)
            if attempt > 0:
                call_usage.retry_count += 1
            section_usage.add(call_usage)
            self.last_usage = call_usage
            self.total_usage.add(call_usage)
            try:
                parsed_result = _parse_builder_response(content)
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                section_usage.validation_errors += 1
                self.total_usage.validation_errors += 1

        if parsed_result is None:
            assert last_exc is not None
            raise last_exc

        entities, updates = parsed_result
        if cache_path is not None:
            payload = {
                "cache_key": key,
                "model": self._model_name(),
                "section_id": section.section_id,
                "entities": entities,
                "alias_updates": updates,
                "usage": section_usage.to_dict(),
            }
            tmp_path = cache_path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp_path.replace(cache_path)

        return entities, updates, section_usage, False

    def _extract_incoming_attributes(self, item: Mapping[str, Any]) -> dict[str, Any]:
        incoming_attrs: dict[str, Any] = {}
        raw_nested_attrs = item.get("attributes") or item.get("base_attributes")
        if isinstance(raw_nested_attrs, dict):
            for k, v in raw_nested_attrs.items():
                if v is not None and str(v).strip():
                    incoming_attrs[str(k).strip()] = v

        for std_key in ("target_name", "target_lang", "gender", "declension", "notes"):
            val = item.get(std_key)
            if val is not None and str(val).strip():
                incoming_attrs[std_key] = str(val).strip()

        for k, v in item.items():
            if k not in _RESERVED_ENTITY_KEYS and v is not None and str(v).strip():
                incoming_attrs[str(k).strip()] = v

        if self.target_lang and "target_name" in incoming_attrs:
            incoming_attrs.setdefault("target_lang", self.target_lang)
        return incoming_attrs

    @staticmethod
    def _extract_incoming_aliases(item: Mapping[str, Any]) -> list[str]:
        raw_aliases_list = item.get("aliases") or []
        incoming_aliases: list[str] = []
        if isinstance(raw_aliases_list, list):
            for al_val in raw_aliases_list:
                if isinstance(al_val, str) and al_val.strip():
                    incoming_aliases.append(al_val.strip())
                elif isinstance(al_val, dict) and str(al_val.get("alias") or "").strip():
                    incoming_aliases.append(str(al_val["alias"]).strip())
        return incoming_aliases

    def build(
        self,
        sections: Sequence[BibleSection | Mapping[str, Any] | str],
        *,
        initial_entities: Sequence[EntityRecord] = (),
        initial_aliases: Sequence[AliasRecord] = (),
    ) -> BibleDraft:
        """Runs the sequential accumulator across sections and returns an inspectable BibleDraft."""
        acc = _BibleAccumulator(self, initial_entities=initial_entities, initial_aliases=initial_aliases)
        run_usage = TokenUsage()
        run_api_calls = 0
        run_cache_hits = 0
        sections_processed = 0

        for idx, raw_sec in enumerate(sections):
            section = _coerce_section(raw_sec, idx)
            if not section.text.strip():
                continue

            ordered_entities = acc.ordered_entities()
            locked_ledger = _format_locked_ledger(ordered_entities, acc.aliases_by_entity)
            prompt = self.build_section_prompt(section, locked_ledger, ordered_entities)

            raw_entities, raw_updates, sec_usage, was_cached = self._call_section(section, prompt)
            sections_processed += 1
            run_usage.add(sec_usage)
            if was_cached:
                run_cache_hits += 1
            else:
                run_api_calls += sec_usage.api_calls or 1

            for item in raw_entities:
                acc.ingest_entity_item(section.section_id, item)
            for upd in raw_updates:
                acc.apply_alias_update(section.section_id, upd)

        return acc.to_draft(
            sections_processed=sections_processed,
            cache_hits=run_cache_hits,
            api_calls=run_api_calls,
            usage=run_usage,
        )



def bootstrap_bible(
    timeline: Timeline,
    sections: Sequence[BibleSection | Mapping[str, Any] | str],
    *,
    client: JsonCompletionClient | None = None,
    builder: BibleBuilder | None = None,
    source_lang: str | None = None,
    target_lang: str | None = None,
    allowed_kinds: Sequence[str] = DEFAULT_ALLOWED_KINDS,
    instructions: str = "",
    system_prompt: str | None = None,
    prompt_builder: Callable[[BibleSection, str, Sequence[EntityRecord]], str] | None = None,
    ignore_patterns: Sequence[str | re.Pattern[str]] = (),
    max_notes_chars: int = 300,
    cache_dir: str | Path | None = None,
    bypass_cache: bool = False,
    max_tokens: int | None = None,
    temperature: float = 0.0,
    max_retries: int = 1,
    step: int = 0,
    mode: BibleSyncMode = "upsert",
    inherit_existing: bool = True,
    auto_inflect: bool = True,
    batch_size: int = 25,
    commit: bool = True,
    dry_run: bool = False,
    export_path: str | Path | None = None,
    export_format: Literal["auto", "csv", "json"] = "auto",
    check_duplicates: bool = True,
    fuzzy_threshold: float = 88.0,
    same_kind_only: bool = True,
) -> BibleBootstrapReport:
    """Runs BibleBuilder across ordered sections, optionally exports a checkpoint draft,
    commits into the timeline at `step` (with batched inflections), and checks for near-duplicates.
    """
    eff_builder = _resolve_builder(
        builder=builder,
        client=client,
        source_lang=source_lang,
        target_lang=target_lang,
        allowed_kinds=allowed_kinds,
        instructions=instructions,
        system_prompt=system_prompt,
        prompt_builder=prompt_builder,
        ignore_patterns=ignore_patterns,
        max_notes_chars=max_notes_chars,
        cache_dir=cache_dir,
        bypass_cache=bypass_cache,
        max_tokens=max_tokens,
        temperature=temperature,
        max_retries=max_retries,
    )

    initial_entities, initial_aliases = _initial_bible_state(
        timeline, step, inherit_existing=inherit_existing
    )
    draft = eff_builder.build(
        sections,
        initial_entities=initial_entities,
        initial_aliases=initial_aliases,
    )

    exported_str = _export_draft(
        draft,
        export_path=export_path,
        export_format=export_format,
        timeline_id=timeline.timeline_id,
        step=step,
    )

    sync_report: BibleSyncReport | None = None
    if commit:
        sync_report = _commit_bible_draft(
            timeline,
            draft,
            step=step,
            mode=mode,
            target_lang=target_lang or eff_builder.target_lang,
            auto_inflect=auto_inflect,
            batch_size=batch_size,
            dry_run=dry_run,
            source=exported_str or "bible_builder",
        )

    duplicate_candidates: list[DuplicateCandidate] = []
    if commit and not dry_run and check_duplicates:
        duplicate_candidates = find_duplicate_candidates(
            timeline,
            at_step=step,
            fuzzy_threshold=fuzzy_threshold,
            same_kind_only=same_kind_only,
        )

    return BibleBootstrapReport(
        draft=draft,
        sync_report=sync_report,
        duplicate_candidates=duplicate_candidates,
        export_path=exported_str,
    )


def _resolve_builder(
    *,
    builder: BibleBuilder | None,
    client: JsonCompletionClient | None,
    source_lang: str | None,
    target_lang: str | None,
    allowed_kinds: Sequence[str],
    instructions: str,
    system_prompt: str | None,
    prompt_builder: Callable[[BibleSection, str, Sequence[EntityRecord]], str] | None,
    ignore_patterns: Sequence[str | re.Pattern[str]],
    max_notes_chars: int,
    cache_dir: str | Path | None,
    bypass_cache: bool,
    max_tokens: int | None,
    temperature: float,
    max_retries: int,
) -> BibleBuilder:
    if builder is not None:
        return builder
    eff_client: Any = client
    if eff_client is None:
        raise ValueError(
            "bootstrap_bible() requires either `builder` or a `client` implementing "
            "JsonCompletionClient."
        )
    return BibleBuilder(
        eff_client,
        source_lang=source_lang,
        target_lang=target_lang,
        allowed_kinds=allowed_kinds,
        instructions=instructions,
        system_prompt=system_prompt,
        prompt_builder=prompt_builder,
        ignore_patterns=ignore_patterns,
        max_notes_chars=max_notes_chars,
        cache_dir=cache_dir,
        bypass_cache=bypass_cache,
        max_tokens=max_tokens,
        temperature=temperature,
        max_retries=max_retries,
    )


def _initial_bible_state(
    timeline: Timeline, step: int, *, inherit_existing: bool
) -> tuple[list[EntityRecord], list[AliasRecord]]:
    if not inherit_existing:
        return [], []
    snap = timeline.snapshot(step)
    return list(snap.entities), list(snap.aliases)


def _export_draft(
    draft: BibleDraft,
    *,
    export_path: str | Path | None,
    export_format: Literal["auto", "csv", "json"],
    timeline_id: str,
    step: int,
) -> str | None:
    if export_path is None:
        return None
    written = draft.export(
        export_path,
        format=export_format,
        timeline_id=timeline_id,
        at_step=step,
    )
    return str(written)


def _commit_bible_draft(
    timeline: Timeline,
    draft: BibleDraft,
    *,
    step: int,
    mode: BibleSyncMode,
    target_lang: str | None,
    auto_inflect: bool,
    batch_size: int,
    dry_run: bool,
    source: str,
) -> BibleSyncReport:
    return _sync_parsed_bible(
        timeline,
        draft.to_parsed_bible(),
        source=source,
        eff_format="json",
        reason_tag="bible_bootstrap",
        step=step,
        mode=mode,
        target_lang=target_lang,
        auto_inflect=auto_inflect,
        batch_size=batch_size,
        dry_run=dry_run,
    )
