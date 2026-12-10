from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from ..audit.runner import AuditService
from ..engine.config import RetrievalQuery, StepCoordinates
from ..engine.timeline import Timeline
from ..engine.transaction import StepTransaction
from ..extractors import DeltaExtractor, UsageCollector
from ..models import (
    CommitResult,
    FuzzyEntityMatch,
    StepContext,
    StepDelta,
)
from .extraction import (
    ExtractionConfig,
    PromptAdapter,
    _needs_snapshot_edges,
    _needs_snapshot_episodes,
    build_extraction_messages_impl,
    normalize_delta_impl,
)
from .traces import (
    DraftAuditTrace,
    KnownEntityScope,
    StepTrace,
    VoiceHarvestTrace,
    _build_transaction_usage_summary,
)


@dataclass(frozen=True, slots=True)
class ExtractionOutcome:
    """Normalized result of one extraction call."""

    raw_delta: StepDelta
    normalized_delta: StepDelta
    fuzzy_matches: tuple[FuzzyEntityMatch, ...] = ()
    skipped_by_policy: bool = False


@dataclass(frozen=True, slots=True)
class StepRunResult:
    """Commit result plus the workflow-level trace for one orchestrated step."""

    commit: CommitResult | None
    trace: StepTrace


@dataclass(slots=True)
class _VoiceStats:
    candidates_extracted: int = 0
    gate1_rejected: int = 0
    gate2_rejected: int = 0
    harvested_count: int = 0
    harvested_ids: list[str] = field(default_factory=list)


class StepRunner:
    """High-level LLM step orchestrator composing extraction, normalization, auditing,
    voice harvesting, and trace collection on top of ``Timeline.step()``.
    """

    def __init__(
        self,
        timeline: Timeline,
        *,
        adapter: PromptAdapter | None = None,
        extractor: DeltaExtractor | None = None,
        auditor: AuditService | None = None,
        extraction: ExtractionConfig | None = None,
    ) -> None:
        self.timeline = timeline
        self.adapter = adapter
        self.extractor = extractor
        self.auditor = auditor
        self.extraction = extraction or ExtractionConfig()

    # --- Extraction ---

    def extract_delta(
        self,
        ctx: StepContext,
        scene_text: str,
        *,
        prev_text: str = "",
        next_text: str = "",
        known_entity_scope: KnownEntityScope = "scene",
        max_roster_entities: int | None = None,
        usage: UsageCollector | None = None,
    ) -> ExtractionOutcome:
        """Builds messages via the adapter, calls the extractor, and normalizes IDs."""
        if not self.timeline.policy.graph.has_tier(3):
            empty = StepDelta()
            return ExtractionOutcome(
                raw_delta=empty,
                normalized_delta=empty,
                skipped_by_policy=True,
            )
        if self.extractor is None:
            raise ValueError("No DeltaExtractor configured on StepRunner.")
        system_prompt, user_prompt = build_extraction_messages_impl(
            self.timeline.snapshot(
                max(0, ctx.step - 1),
                include_edges=_needs_snapshot_edges(
                    self.timeline.policy, self.extraction
                ),
                include_episodes=_needs_snapshot_episodes(
                    self.timeline.policy, self.extraction
                ),
            ),
            self.timeline.policy,
            ctx,
            scene_text,
            adapter=self.adapter,
            extraction=self.extraction,
            prev_text=prev_text,
            next_text=next_text,
            known_entity_scope=known_entity_scope,
            max_roster_entities=max_roster_entities,
            compact_schema=(
                self.extraction.schema.compact if self.adapter is not None else None
            ),
        )
        collector = usage if usage is not None else UsageCollector()
        with collector.stage("extraction"):
            raw = self.extractor.extract_delta(system_prompt, user_prompt, scene_text)
        fuzzy: list[FuzzyEntityMatch] = []
        normalized = normalize_delta_impl(
            self.timeline.snapshot(
                ctx.step,
                include_edges=_needs_snapshot_edges(
                    self.timeline.policy, self.extraction
                ),
                include_episodes=_needs_snapshot_episodes(
                    self.timeline.policy, self.extraction
                ),
            ),
            raw,
            step=ctx.step,
            matches_out=fuzzy,
            vocabulary=self.extraction.vocabulary,
        )
        return ExtractionOutcome(
            raw_delta=raw,
            normalized_delta=normalized,
            fuzzy_matches=tuple(fuzzy),
        )

    # --- Full step orchestration ---

    def run_step(
        self,
        step: int,
        scene_text: str,
        *,
        query: RetrievalQuery | None = None,
        coordinates: StepCoordinates | None = None,
        draft_text: str | None = None,
        harvest_voice: bool = False,
        audit_draft: bool = False,
        rerun_clean: bool = True,
        content_hash: str | None = None,
        checkpoint_metadata: dict[str, Any] | None = None,
        prev_text: str = "",
        next_text: str = "",
        known_entity_scope: KnownEntityScope = "scene",
        max_roster_entities: int | None = None,
    ) -> StepRunResult:
        """Executes retrieve -> optional audit -> extract -> optional harvest -> atomic commit."""
        started = time.perf_counter()
        usage = UsageCollector()
        audit_traces: list[DraftAuditTrace] = []
        outcome: ExtractionOutcome | None = None
        voice = _VoiceStats()

        # Extraction and voice scoring own explicit usage stages. The atomic commit
        # (tier gating, embeddings, storage writes) emits no LLM usage events; it is
        # deliberately not wrapped in an "inflection" stage, which previously
        # mis-attributed the entire step lifecycle.
        with self.timeline.step(
            step,
            query,
            coordinates=coordinates,
            rerun_clean=rerun_clean,
            content_hash=content_hash,
            checkpoint_metadata=checkpoint_metadata,
        ) as tx:
            ctx = tx.context

            if audit_draft and draft_text:
                self._audit_draft(ctx, draft_text, query, audit_traces)

            outcome = self.extract_delta(
                ctx,
                scene_text,
                prev_text=prev_text,
                next_text=next_text,
                known_entity_scope=known_entity_scope,
                max_roster_entities=max_roster_entities,
                usage=usage,
            )
            tx.stage_delta(outcome.normalized_delta)

            if harvest_voice:
                self._stage_voice_harvest(
                    tx,
                    step=step,
                    scene_text=scene_text,
                    ctx=ctx,
                    query=query,
                    prev_text=prev_text,
                    next_text=next_text,
                    outcome=outcome,
                    usage=usage,
                    voice=voice,
                )

        trace = self._build_step_trace(
            tx,
            step=step,
            started=started,
            rerun_clean=rerun_clean,
            content_hash=content_hash,
            checkpoint_metadata=checkpoint_metadata,
            usage=usage,
            audit_traces=audit_traces,
            outcome=outcome,
            voice=voice,
        )
        return StepRunResult(commit=tx.result, trace=trace)

    # --- Step internals ---

    def _audit_draft(
        self,
        ctx: StepContext,
        draft_text: str,
        query: RetrievalQuery | None,
        audit_traces: list[DraftAuditTrace],
    ) -> None:
        """Audits the draft and appends the attempt trace."""
        auditor = self.auditor or AuditService(self.timeline)
        report = auditor.audit_draft(
            ctx,
            draft_text,
            source_text=query.text if query is not None else "",
            lang=query.lang if query is not None else None,
        )
        audit_traces.append(
            DraftAuditTrace(
                attempt=len(audit_traces) + 1,
                label=None,
                passed=bool(report.passed),
                error_count=int(report.error_count),
                warning_count=int(report.warning_count),
                info_count=int(report.info_count),
                report=report,
            )
        )

    def _stage_voice_harvest(
        self,
        tx: StepTransaction,
        *,
        step: int,
        scene_text: str,
        ctx: StepContext,
        query: RetrievalQuery | None,
        prev_text: str,
        next_text: str,
        outcome: ExtractionOutcome,
        usage: UsageCollector,
        voice: _VoiceStats,
    ) -> None:
        """Harvests voice exemplars and stages them with their stats."""
        with usage.stage("voice_scoring"):
            harvest = self.timeline.voice.harvest(
                scene_text,
                step=step,
                context=ctx,
                source_text=scene_text,
                lang=query.lang if query is not None else None,
                prev_text=prev_text,
                next_text=next_text,
                staged_delta=outcome.normalized_delta,
            )
        voice.candidates_extracted += harvest.candidates_extracted
        voice.gate1_rejected += harvest.gate1_rejected
        voice.gate2_rejected += harvest.gate2_rejected
        if harvest.exemplars:
            tx.stage_exemplars(
                harvest.exemplars,
                bypass_gate=harvest.requires_bypass_gate,
            )
            voice.harvested_count += len(harvest.exemplars)
            voice.harvested_ids.extend(
                ex.exemplar_id for ex in harvest.exemplars if ex.exemplar_id
            )

    def _build_step_trace(
        self,
        tx: StepTransaction,
        *,
        step: int,
        started: float,
        rerun_clean: bool,
        content_hash: str | None,
        checkpoint_metadata: dict[str, Any] | None,
        usage: UsageCollector,
        audit_traces: list[DraftAuditTrace],
        outcome: ExtractionOutcome | None,
        voice: _VoiceStats,
    ) -> StepTrace:
        """Assembles the post-commit workflow trace."""
        commit = tx.result
        duration_ms = round((time.perf_counter() - started) * 1000.0, 3)

        normalized = outcome.normalized_delta if outcome is not None else StepDelta()
        delta_counts = {
            "entities": len(normalized.entities),
            "edges": len(normalized.edges),
            "episodes": len(normalized.episodes),
            "epistemic_updates": len(normalized.epistemic_updates),
        }
        return StepTrace(
            timeline_id=self.timeline.timeline_id,
            step=step,
            lang=tx.lang,
            rerun_clean=rerun_clean,
            status=tx.status,
            content_hash=content_hash,
            checkpoint_metadata=dict(checkpoint_metadata) if checkpoint_metadata else {},
            duration_ms=duration_ms,
            context=tx.context.to_summary(),
            audit_reports=audit_traces,
            extraction_skipped_by_policy=bool(
                outcome.skipped_by_policy if outcome is not None else False
            ),
            raw_delta=outcome.raw_delta if outcome is not None else None,
            staged_delta=normalized,
            fuzzy_entity_matches=list(outcome.fuzzy_matches) if outcome is not None else [],
            delta_counts=delta_counts,
            voice_harvest=VoiceHarvestTrace(
                candidates_extracted=voice.candidates_extracted,
                gate1_rejected=voice.gate1_rejected,
                gate2_rejected=voice.gate2_rejected,
                staged_count=voice.harvested_count,
                staged_exemplar_ids=list(voice.harvested_ids),
            ),
            harvested_voice_count=voice.harvested_count,
            committed_episode_ids=(
                [ep.episode_id for ep in commit.episodes] if commit is not None else []
            ),
            indexed_exemplar_ids=(
                [ex.exemplar_id for ex in commit.exemplars] if commit is not None else []
            ),
            error=tx.error,
            usage=_build_transaction_usage_summary(usage.events),
        )


__all__ = [
    "ExtractionOutcome",
    "StepRunResult",
    "StepRunner",
    "StepTrace",
]
