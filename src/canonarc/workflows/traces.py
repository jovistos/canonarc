"""Layer 3 workflow traces, usage/cost telemetry, and extraction-scope typing.

These types belong to workflow orchestration (LLM prompting, usage accounting, and
verification bookkeeping) and must never be imported by Layer 2 engine modules.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from ..extractors import UsageEvent
from ..models import (
    FuzzyEntityMatch,
    SituatedDigest,
    SituatedIntent,
    StepContextSummary,
    StepDelta,
    VerificationScorecard,
)

if TYPE_CHECKING:
    from ..engine import StepTransaction

KnownEntityScope = Literal["scene", "characters_compact", "all_compact"]


class VoiceHarvestTrace(BaseModel):
    """Per-transaction summary of Tier 5 dialogue harvesting and gating."""

    candidates_extracted: int = 0
    gate1_rejected: int = 0
    gate2_rejected: int = 0
    staged_count: int = 0
    staged_exemplar_ids: list[str] = Field(default_factory=list)


class StageUsageSummary(BaseModel):
    """Token, cache, latency, and estimated USD cost metrics for a single internal stage."""

    stage: str
    model: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_prompt_tokens: int = 0
    reasoning_tokens: int = 0
    api_calls: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    retry_count: int = 0
    validation_errors: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0


class TransactionUsageSummary(BaseModel):
    """Per-stage and rolled-up LLM usage captured during a workflow step.

    Rolled-up ``estimated_cost_usd`` sums each stage's model-specific cost rather than
    re-pricing combined tokens under a single model.
    """

    stages: dict[str, StageUsageSummary] = Field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_prompt_tokens: int = 0
    reasoning_tokens: int = 0
    api_calls: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    retry_count: int = 0
    validation_errors: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0


class DraftVerificationTrace(BaseModel):
    """Recorded pre-commit verification attempt within a workflow step.

    The full :class:`VerificationScorecard` is stored on the trace so a workflow's
    provenance JSON captures every dimension score, issue, and repair hint.
    """

    attempt: int
    label: str | None = None
    scorecard: VerificationScorecard

    @property
    def passed(self) -> bool:
        return self.scorecard.passed

    @property
    def error_count(self) -> int:
        return self.scorecard.error_count

    @property
    def warning_count(self) -> int:
        return self.scorecard.warning_count

    @property
    def info_count(self) -> int:
        return self.scorecard.info_count


class StepTrace(BaseModel):
    """Standardized, JSON-ready provenance trace for one orchestrated workflow step."""

    schema_version: str = "1.0"
    timeline_id: str
    step: int
    lang: str | None = None
    rerun_clean: bool = True
    status: Literal["open", "committed", "skipped", "rolled_back"] = "open"
    content_hash: str | None = None
    checkpoint_metadata: dict[str, Any] = Field(default_factory=dict)
    duration_ms: float | None = None
    context: StepContextSummary
    verification_traces: list[DraftVerificationTrace] = Field(default_factory=list)
    extraction_skipped_by_policy: bool = False
    raw_delta: StepDelta | None = None
    staged_delta: StepDelta | None = None
    fuzzy_entity_matches: list[FuzzyEntityMatch] = Field(default_factory=list)
    delta_counts: dict[str, int] = Field(default_factory=dict)
    staged_extra_episodes: int = 0
    staged_extra_exemplars: int = 0
    voice_harvest: VoiceHarvestTrace = Field(default_factory=VoiceHarvestTrace)
    harvested_voice_count: int = 0
    committed_episode_ids: list[str] = Field(default_factory=list)
    indexed_exemplar_ids: list[str] = Field(default_factory=list)
    error: str | None = None
    usage: TransactionUsageSummary = Field(default_factory=TransactionUsageSummary)
    # Situated-intent provenance (None for classic / deterministic turns).
    situated_digest: SituatedDigest | None = None
    situated_intent: SituatedIntent | None = None

    @classmethod
    def from_transaction(
        cls,
        tx: StepTransaction,
        *,
        timeline_id: str,
        step: int,
        duration_ms: float,
        rerun_clean: bool,
        content_hash: str | None,
        checkpoint_metadata: Mapping[str, Any] | None,
        usage_events: Sequence[UsageEvent],
        verification_traces: Sequence[DraftVerificationTrace],
        raw_delta: StepDelta | None = None,
        staged_delta: StepDelta | None = None,
        fuzzy_entity_matches: Sequence[FuzzyEntityMatch] = (),
        extraction_skipped_by_policy: bool = False,
        voice_harvest: VoiceHarvestTrace | None = None,
        situated_digest: SituatedDigest | None = None,
        situated_intent: SituatedIntent | None = None,
    ) -> StepTrace:
        """Assembles a standardized :class:`StepTrace` from a finished :class:`StepTransaction`."""
        commit = tx.result
        normalized = staged_delta if staged_delta is not None else StepDelta()
        eff_voice = voice_harvest if voice_harvest is not None else VoiceHarvestTrace()
        return cls(
            timeline_id=timeline_id,
            step=step,
            lang=tx.lang,
            rerun_clean=rerun_clean,
            status=tx.status,
            content_hash=content_hash,
            checkpoint_metadata=dict(checkpoint_metadata) if checkpoint_metadata else {},
            duration_ms=duration_ms,
            context=tx.context.to_summary(),
            verification_traces=list(verification_traces),
            extraction_skipped_by_policy=extraction_skipped_by_policy,
            raw_delta=raw_delta,
            staged_delta=normalized,
            fuzzy_entity_matches=list(fuzzy_entity_matches),
            delta_counts={
                "entities": len(normalized.entities),
                "edges": len(normalized.edges),
                "episodes": len(normalized.episodes),
                "epistemic_updates": len(normalized.epistemic_updates),
            },
            voice_harvest=eff_voice,
            harvested_voice_count=eff_voice.staged_count,
            committed_episode_ids=(
                [ep.episode_id for ep in commit.episodes] if commit is not None else []
            ),
            indexed_exemplar_ids=(
                [ex.exemplar_id for ex in commit.exemplars] if commit is not None else []
            ),
            error=tx.error,
            usage=_build_transaction_usage_summary(usage_events),
            situated_digest=situated_digest,
            situated_intent=situated_intent,
        )


def _stage_usage_from_event(event: UsageEvent) -> StageUsageSummary:
    """Converts one collected usage event into a per-stage summary with model-specific cost."""
    usage = event.usage
    model = event.model or "unknown"
    cost = float(usage.estimate_cost_usd(model=model)["total_cost_usd"])
    return StageUsageSummary(
        stage=event.stage,
        model=model,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
        cached_prompt_tokens=usage.cached_prompt_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        api_calls=usage.api_calls,
        cache_hits=usage.cache_hits,
        cache_misses=usage.cache_misses,
        retry_count=usage.retry_count,
        validation_errors=usage.validation_errors,
        latency_ms=usage.latency_ms,
        estimated_cost_usd=cost,
    )


def _merge_stage_usage(
    existing: StageUsageSummary | None,
    added: StageUsageSummary,
) -> StageUsageSummary:
    if existing is None:
        return added
    merged_model = existing.model if existing.model == added.model else "mixed"
    return StageUsageSummary(
        stage=existing.stage,
        model=merged_model,
        prompt_tokens=existing.prompt_tokens + added.prompt_tokens,
        completion_tokens=existing.completion_tokens + added.completion_tokens,
        total_tokens=existing.total_tokens + added.total_tokens,
        cached_prompt_tokens=existing.cached_prompt_tokens + added.cached_prompt_tokens,
        reasoning_tokens=existing.reasoning_tokens + added.reasoning_tokens,
        api_calls=existing.api_calls + added.api_calls,
        cache_hits=existing.cache_hits + added.cache_hits,
        cache_misses=existing.cache_misses + added.cache_misses,
        retry_count=existing.retry_count + added.retry_count,
        validation_errors=existing.validation_errors + added.validation_errors,
        latency_ms=round(existing.latency_ms + added.latency_ms, 3),
        estimated_cost_usd=round(existing.estimated_cost_usd + added.estimated_cost_usd, 6),
    )


def _build_transaction_usage_summary(
    events: Sequence[UsageEvent],
) -> TransactionUsageSummary:
    stage_copies: dict[str, StageUsageSummary] = {}
    for event in events:
        usage = event.usage
        if (
            usage.api_calls == 0
            and usage.cache_hits == 0
            and usage.cache_misses == 0
            and usage.total_tokens == 0
        ):
            continue
        summary = _stage_usage_from_event(event)
        stage_copies[event.stage] = _merge_stage_usage(stage_copies.get(event.stage), summary)
    return TransactionUsageSummary(
        stages=stage_copies,
        prompt_tokens=sum(s.prompt_tokens for s in stage_copies.values()),
        completion_tokens=sum(s.completion_tokens for s in stage_copies.values()),
        total_tokens=sum(s.total_tokens for s in stage_copies.values()),
        cached_prompt_tokens=sum(s.cached_prompt_tokens for s in stage_copies.values()),
        reasoning_tokens=sum(s.reasoning_tokens for s in stage_copies.values()),
        api_calls=sum(s.api_calls for s in stage_copies.values()),
        cache_hits=sum(s.cache_hits for s in stage_copies.values()),
        cache_misses=sum(s.cache_misses for s in stage_copies.values()),
        retry_count=sum(s.retry_count for s in stage_copies.values()),
        validation_errors=sum(s.validation_errors for s in stage_copies.values()),
        latency_ms=round(sum(s.latency_ms for s in stage_copies.values()), 3),
        estimated_cost_usd=round(sum(s.estimated_cost_usd for s in stage_copies.values()), 6),
    )


__all__ = [
    "DraftVerificationTrace",
    "KnownEntityScope",
    "StageUsageSummary",
    "StepTrace",
    "TransactionUsageSummary",
    "VoiceHarvestTrace",
]
