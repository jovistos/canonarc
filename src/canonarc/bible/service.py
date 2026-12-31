"""Timeline-bound Series Bible export, sync, bootstrap, and drift-proposal facade (Layer 3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Unpack

from ..engine.timeline import Timeline
from ..extractors import JsonCompletionClient
from ..models import VerificationScorecard
from .builder import (
    BibleBootstrapOptions,
    BibleBootstrapReport,
    BibleBuildConfig,
    BibleBuilder,
    BibleSection,
    bootstrap_bible,
)
from .drift import propose_drift_rules
from .export import export_bible, render_bible
from .models import (
    BibleDriftProposal,
    BibleExportFormat,
    BibleExportResult,
    BibleSyncMode,
    BibleSyncReport,
)
from .sync import sync_bible, sync_bible_if_changed


class BibleService:
    """Layer 3 service for exporting, syncing, and bootstrapping Series Bibles on a Timeline."""

    def __init__(self, timeline: Timeline) -> None:
        self._timeline = timeline

    @property
    def timeline(self) -> Timeline:
        return self._timeline

    @staticmethod
    def propose_drift_rules(
        scorecards: Sequence[VerificationScorecard],
        *,
        min_occurrences: int = 2,
    ) -> BibleDriftProposal:
        """Convenience service wrapper around :func:`propose_drift_rules`."""
        return propose_drift_rules(scorecards, min_occurrences=min_occurrences)

    @staticmethod
    def write_drift_proposal(
        proposal: BibleDriftProposal,
        path: str | Path,
    ) -> Path:
        """Writes a drift proposal as a JSON Bible patch consumable by ``sync*``."""
        return proposal.write_bible_patch(path)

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
        config: BibleBuildConfig | None = None,
        **options: Unpack[BibleBootstrapOptions],
    ) -> BibleBootstrapReport:
        return bootstrap_bible(
            self._timeline,
            sections,
            client=client,
            builder=builder,
            config=config,
            **options,
        )


__all__ = ["BibleService", "propose_drift_rules"]
