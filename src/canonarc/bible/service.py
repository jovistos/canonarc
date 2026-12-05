from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..extractors import JsonCompletionClient
from ..models import EntityRecord
from .builder import (
    DEFAULT_ALLOWED_KINDS,
    BibleBootstrapReport,
    BibleBuilder,
    BibleSection,
    bootstrap_bible,
)
from .export import export_bible, render_bible
from .models import BibleExportFormat, BibleExportResult, BibleSyncMode, BibleSyncReport
from .sync import sync_bible, sync_bible_if_changed

if TYPE_CHECKING:
    from ..engine.timeline import Timeline


class BibleService:
    """Layer 3 service for exporting, syncing, and bootstrapping Series Bibles on a Timeline."""

    def __init__(self, timeline: Timeline) -> None:
        self._timeline = timeline

    @property
    def timeline(self) -> Timeline:
        return self._timeline

    def render(
        self,
        *,
        format: BibleExportFormat,
        at_step: int | None = None,
        kinds: Sequence[str] | None = None,
        include_state: bool = False,
        include_edges: bool | None = None,
        include_aliases: bool = True,
        include_inflections: bool | None = None,
        include_provenance: bool = False,
        lang: str | None = None,
    ) -> tuple[str, BibleExportResult]:
        return render_bible(
            self._timeline,
            format=format,
            at_step=at_step,
            kinds=kinds,
            include_state=include_state,
            include_edges=include_edges,
            include_aliases=include_aliases,
            include_inflections=include_inflections,
            include_provenance=include_provenance,
            lang=lang,
        )

    def export(
        self,
        path: str | Path,
        *,
        format: Literal["auto", "csv", "json", "md"] = "auto",
        at_step: int | None = None,
        kinds: Sequence[str] | None = None,
        include_state: bool = False,
        include_edges: bool | None = None,
        include_aliases: bool = True,
        include_inflections: bool | None = None,
        include_provenance: bool = False,
        lang: str | None = None,
        excel_bom: bool = False,
    ) -> BibleExportResult:
        return export_bible(
            self._timeline,
            path,
            format=format,
            at_step=at_step,
            kinds=kinds,
            include_state=include_state,
            include_edges=include_edges,
            include_aliases=include_aliases,
            include_inflections=include_inflections,
            include_provenance=include_provenance,
            lang=lang,
            excel_bom=excel_bom,
        )

    def sync(
        self,
        path: str | Path,
        *,
        format: Literal["auto", "csv", "json"] = "auto",
        step: int = 0,
        mode: BibleSyncMode = "upsert",
        target_lang: str | None = None,
        auto_inflect: bool = True,
        batch_size: int = 25,
        dry_run: bool = False,
        column_map: dict[str, str] | None = None,
        ignore_columns: Sequence[str] | None = None,
    ) -> BibleSyncReport:
        return sync_bible(
            self._timeline,
            path,
            format=format,
            step=step,
            mode=mode,
            target_lang=target_lang,
            auto_inflect=auto_inflect,
            batch_size=batch_size,
            dry_run=dry_run,
            column_map=column_map,
            ignore_columns=ignore_columns,
        )

    def sync_if_changed(
        self,
        path: str | Path,
        *,
        format: Literal["auto", "csv", "json"] = "auto",
        step: int = 0,
        mode: BibleSyncMode = "upsert",
        target_lang: str | None = None,
        auto_inflect: bool = True,
        batch_size: int = 25,
        dry_run: bool = False,
        column_map: dict[str, str] | None = None,
        ignore_columns: Sequence[str] | None = None,
        force: bool = False,
    ) -> BibleSyncReport:
        return sync_bible_if_changed(
            self._timeline,
            path,
            format=format,
            step=step,
            mode=mode,
            target_lang=target_lang,
            auto_inflect=auto_inflect,
            batch_size=batch_size,
            dry_run=dry_run,
            column_map=column_map,
            ignore_columns=ignore_columns,
            force=force,
        )

    def bootstrap(
        self,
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
        return bootstrap_bible(
            self._timeline,
            sections,
            client=client,
            builder=builder,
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
            step=step,
            mode=mode,
            inherit_existing=inherit_existing,
            auto_inflect=auto_inflect,
            batch_size=batch_size,
            commit=commit,
            dry_run=dry_run,
            export_path=export_path,
            export_format=export_format,
            check_duplicates=check_duplicates,
            fuzzy_threshold=fuzzy_threshold,
            same_kind_only=same_kind_only,
        )
