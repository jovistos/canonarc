from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..extractors import JsonCompletionClient
from ..models import EntityRecord, VerificationScorecard
from .builder import (
    DEFAULT_ALLOWED_KINDS,
    BibleBootstrapReport,
    BibleBuilder,
    BibleSection,
    bootstrap_bible,
)
from .export import export_bible, render_bible
from .models import (
    BibleDriftProposal,
    BibleExportFormat,
    BibleExportResult,
    BibleGlossarySuggestion,
    BibleRegisterEdgeSuggestion,
    BibleSyncMode,
    BibleSyncReport,
)
from .sync import sync_bible, sync_bible_if_changed

if TYPE_CHECKING:
    from ..engine.timeline import Timeline


_TERMINOLOGY_DRIFT_CODES = frozenset(
    {"exonym_leak", "target_term_mismatch", "target_term_missing"}
)


def _parse_edge_subject_key(subject_key: str) -> tuple[str, str, str] | None:
    """Parses ``source:relation->target`` into its three components."""
    if "->" not in subject_key or ":" not in subject_key:
        return None
    left, _, target = subject_key.rpartition("->")
    source, _, relation = left.partition(":")
    source = source.strip()
    target = target.strip()
    relation = relation.strip() or "stance"
    if not source or not target:
        return None
    return source, target, relation


def propose_drift_rules(
    scorecards: Sequence[VerificationScorecard],
    *,
    min_occurrences: int = 2,
) -> BibleDriftProposal:
    """Aggregates repeated verification drift into Bible-syncable suggestions.

    Terminology issues produce glossary/exonym lock suggestions, while
    register-compliance issues with edge evidence produce dyadic edge state patches.
    A suggestion is emitted only when the same target (or edge) drifts in at least
    ``min_occurrences`` distinct scorecards.  The returned proposal can be written
    as a JSON Bible patch and applied with ``BibleService.sync_if_changed(...,
    mode="merge")``.
    """
    if min_occurrences < 1:
        raise ValueError(
            f"min_occurrences must be >= 1, got {min_occurrences}."
        )

    term_acc: dict[tuple[str, str], dict[str, Any]] = {}
    edge_acc: dict[tuple[str, str, str], dict[str, Any]] = {}
    max_step = 0
    for scorecard in scorecards:
        for audited_step in scorecard.steps_audited:
            max_step = max(max_step, int(audited_step))
        seen_terms: set[tuple[str, str]] = set()
        seen_edges: set[tuple[str, str, str]] = set()
        for issue in scorecard.issues:
            if issue.step is not None:
                max_step = max(max_step, int(issue.step))

            if (
                issue.dimension == "terminology_fidelity"
                and (issue.code or issue.rule_id) in _TERMINOLOGY_DRIFT_CODES
            ):
                evidence = issue.evidence
                entity_id = str(
                    issue.target_key
                    or (issue.entity_ids[0] if issue.entity_ids else "")
                ).strip()
                target_name = str(
                    evidence.get("expected_target_name")
                    or evidence.get("target_name")
                    or ""
                ).strip()
                if not entity_id or not target_name:
                    continue
                term_key = (entity_id, target_name)
                if term_key in seen_terms:
                    continue
                seen_terms.add(term_key)
                acc = term_acc.setdefault(
                    term_key,
                    {
                        "canonical_name": "",
                        "kind": "character",
                        "base_attributes": {},
                        "issue_codes": set(),
                        "occurrence_count": 0,
                        "steps": set(),
                    },
                )
                canonical = str(evidence.get("canonical_name") or "").strip()
                if canonical:
                    acc["canonical_name"] = canonical
                kind = str(evidence.get("entity_kind") or "").strip()
                if kind:
                    acc["kind"] = kind
                base_attributes = evidence.get("current_base_attributes")
                if isinstance(base_attributes, Mapping):
                    acc["base_attributes"].update(dict(base_attributes))
                acc["issue_codes"].add(str(issue.code or issue.rule_id))
                acc["occurrence_count"] += 1
                if issue.step is not None:
                    acc["steps"].add(int(issue.step))
                continue

            if issue.dimension != "register_compliance":
                continue
            evidence = issue.evidence
            source_id = str(evidence.get("source_id") or "").strip()
            target_id = str(evidence.get("target_id") or "").strip()
            relation_type = str(evidence.get("relation_type") or "").strip()
            if not (source_id and target_id):
                parsed = _parse_edge_subject_key(issue.target_key or "")
                if parsed is not None:
                    source_id, target_id, relation_type = parsed
            if not (source_id and target_id):
                continue
            relation_type = relation_type or "stance"

            updates: dict[str, Any] = {}
            evidence_key = evidence.get("key")
            if isinstance(evidence_key, str) and evidence_key and "new_value" in evidence:
                updates[evidence_key] = evidence["new_value"]
            proposed_state = evidence.get("state")
            has_proposed_state = isinstance(proposed_state, Mapping)
            if not updates and not has_proposed_state:
                continue

            edge_key = (source_id, target_id, relation_type)
            if edge_key in seen_edges:
                continue
            seen_edges.add(edge_key)
            acc = edge_acc.setdefault(
                edge_key,
                {
                    "state": {},
                    "issue_codes": set(),
                    "occurrence_count": 0,
                    "steps": set(),
                },
            )
            current_state = evidence.get("current_edge_state")
            if isinstance(current_state, Mapping):
                acc["state"].update(dict(current_state))
            if has_proposed_state and isinstance(proposed_state, Mapping):
                acc["state"].update(dict(proposed_state))
            acc["state"].update(updates)
            acc["issue_codes"].add(str(issue.code or issue.rule_id))
            acc["occurrence_count"] += 1
            if issue.step is not None:
                acc["steps"].add(int(issue.step))

    glossary = [
        BibleGlossarySuggestion(
            entity_id=entity_id,
            canonical_name=str(acc["canonical_name"]),
            kind=str(acc["kind"]),
            target_name=target_name,
            base_attributes=dict(acc["base_attributes"]),
            issue_codes=tuple(sorted(acc["issue_codes"])),
            occurrence_count=int(acc["occurrence_count"]),
            steps=tuple(sorted(acc["steps"])),
            rationale=(
                f"Repeated terminology drift in {acc['occurrence_count']} scorecard(s); "
                "lock the target name in the Series Bible."
            ),
        )
        for (entity_id, target_name), acc in sorted(term_acc.items())
        if int(acc["occurrence_count"]) >= min_occurrences
    ]
    register_edges = [
        BibleRegisterEdgeSuggestion(
            source_id=source_id,
            target_id=target_id,
            relation_type=relation_type,
            state=dict(acc["state"]),
            issue_codes=tuple(sorted(acc["issue_codes"])),
            occurrence_count=int(acc["occurrence_count"]),
            steps=tuple(sorted(acc["steps"])),
            rationale=(
                f"Repeated register drift on this dyad in {acc['occurrence_count']} "
                "scorecard(s); lock the edge state in the Series Bible."
            ),
        )
        for (source_id, target_id, relation_type), acc in sorted(edge_acc.items())
        if int(acc["occurrence_count"]) >= min_occurrences
    ]
    timeline_id = (
        scorecards[0].timeline_id
        if scorecards and scorecards[0].timeline_id
        else "main"
    )
    return BibleDriftProposal(
        timeline_id=timeline_id,
        at_step=max_step,
        min_occurrences=min_occurrences,
        scorecard_count=len(scorecards),
        glossary=glossary,
        register_edges=register_edges,
    )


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
        return propose_drift_rules(
            scorecards, min_occurrences=min_occurrences
        )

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
