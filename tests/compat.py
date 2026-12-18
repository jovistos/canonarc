"""Test-only adapters that express the pre-refactor StepTransaction orchestration helpers
in terms of the new Layer 3 ``StepRunner`` API.

These helpers keep test intent (\u201cextract+stage\u201d, \u201charvest+stage\u201d) explicit without
reintroducing orchestration into the lean engine ``StepTransaction``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from canonarc.engine.timeline import Timeline
from canonarc.engine.transaction import StepTransaction
from canonarc.extractors import DeltaExtractor, UsageCollector
from canonarc.models import EntityPatch, EpisodeInput, StepDelta, VoiceExemplar
from canonarc.workflows import StepRunner


def extract_and_commit(
    tl: Timeline,
    tx: StepTransaction,
    scene_text: str,
    *,
    extractor: DeltaExtractor | None = None,
    adapter: Any | None = None,
    exemplars: Sequence[VoiceExemplar] = (),
    episodes: Sequence[EpisodeInput] = (),
    bypass_gate: bool = False,
    prev_text: str | None = None,
    next_text: str | None = None,
    compact_schema: bool | None = None,
    known_entity_scope: Any = "scene",
    max_roster_entities: int | None = None,
    content_hash: str | None = None,
    checkpoint_metadata: Mapping[str, object] | None = None,
) -> StepDelta:
    _ = compact_schema
    runner = StepRunner(tl, adapter=adapter, extractor=extractor)
    usage = UsageCollector()
    outcome = runner.extract_delta(
        tx.context,
        scene_text,
        prev_text=tx.prev_text if prev_text is None else prev_text,
        next_text=next_text or "",
        known_entity_scope=known_entity_scope,
        max_roster_entities=max_roster_entities,
        usage=usage,
    )
    tx.stage_delta(outcome.normalized_delta)
    if episodes:
        tx.stage_episodes(episodes)
    if exemplars:
        tx.stage_exemplars(exemplars, bypass_gate=bypass_gate)
    if content_hash is not None or checkpoint_metadata is not None:
        tx.set_checkpoint(content_hash=content_hash, metadata=checkpoint_metadata)
    tx.compat_outcome = outcome  # type: ignore[attr-defined]
    tx.compat_usage = usage  # type: ignore[attr-defined]
    return outcome.normalized_delta


def harvest_voice(
    tl: Timeline,
    tx: StepTransaction,
    text: str,
    *,
    stage: bool = True,
    bypass_gate: bool = False,
    **kwargs: Any,
) -> list[VoiceExemplar]:
    usage = getattr(tx, "compat_usage", None) or UsageCollector()
    kwargs.setdefault("staged_delta", tx._staged_delta)
    with usage.stage("voice_scoring"):
        result = tl.voice.harvest(text, step=tx.step, context=tx.context, **kwargs)
    tx.compat_usage = usage  # type: ignore[attr-defined]
    if stage and result.exemplars:
        tx.stage_exemplars(
            result.exemplars,
            bypass_gate=bypass_gate or result.requires_bypass_gate,
        )
    tx.compat_harvest = result  # type: ignore[attr-defined]
    return list(result.exemplars)


__all__ = ["extract_and_commit", "harvest_voice"]


def trace(tx: StepTransaction, *, include_raw_delta: bool = False):
    """Builds a StepTrace-shaped object from state recorded by the compat helpers."""
    from canonarc.workflows import StepTrace
    from canonarc.workflows.traces import VoiceHarvestTrace, _build_transaction_usage_summary

    if tx._context is None:
        raise RuntimeError("StepTransaction has not been entered.")
    outcome = getattr(tx, "compat_outcome", None)
    harvest = getattr(tx, "compat_harvest", None)
    usage = getattr(tx, "compat_usage", None)
    raw = outcome.raw_delta if outcome is not None else None
    normalized = outcome.normalized_delta if outcome is not None else StepDelta()
    committed = tx.result
    return StepTrace(
        timeline_id=tx.timeline_id,
        step=tx.step,
        lang=tx.lang,
        rerun_clean=tx.rerun_clean,
        status=tx.status,
        content_hash=tx._content_hash,
        checkpoint_metadata=dict(tx._checkpoint_metadata or {}),
        duration_ms=0.0,
        context=tx.context.to_summary(),
        extraction_skipped_by_policy=bool(
            outcome.skipped_by_policy if outcome is not None else False
        ),
        raw_delta=raw if include_raw_delta else None,
        staged_delta=normalized,
        verification_traces=list(getattr(tx, "compat_verifications", [])),
        fuzzy_entity_matches=list(outcome.fuzzy_matches) if outcome is not None else [],
        delta_counts={
            "entities": len(normalized.entities),
            "edges": len(normalized.edges),
            "episodes": len(normalized.episodes),
            "epistemic_updates": len(normalized.epistemic_updates),
        },
        staged_extra_episodes=0,
        staged_extra_exemplars=max(
            0,
            len(tx._staged_exemplars)
            - (len(harvest.exemplars) if harvest is not None else 0),
        ),
        voice_harvest=VoiceHarvestTrace(
            candidates_extracted=harvest.candidates_extracted if harvest else 0,
            gate1_rejected=harvest.gate1_rejected if harvest else 0,
            gate2_rejected=harvest.gate2_rejected if harvest else 0,
            staged_count=len(harvest.exemplars) if harvest else 0,
            staged_exemplar_ids=(
                [ex.exemplar_id for ex in (committed.exemplars if committed else [])]
                if harvest is not None
                else []
            ),
        ),
        harvested_voice_count=len(harvest.exemplars) if harvest else 0,
        committed_episode_ids=[ep.episode_id for ep in (committed.episodes if committed else [])],
        indexed_exemplar_ids=[ex.exemplar_id for ex in (committed.exemplars if committed else [])],
        error=tx.error,
        usage=_build_transaction_usage_summary(usage.events if usage is not None else []),
    )


def to_trace_dict(tx: StepTransaction, *, include_raw_delta: bool = False, exclude_none: bool = True):
    return trace(tx, include_raw_delta=include_raw_delta).model_dump(
        mode="json", exclude_none=exclude_none
    )


__all__ = ["extract_and_commit", "harvest_voice", "to_trace_dict", "trace"]


def apply_delta(tl, step: int, delta):
    """Test-compatible non-checkpoint pipeline write (the removed ``Timeline.apply_delta``)."""
    return tl.commit_step(step, delta=delta, record_checkpoint=False).episodes


def register_entity(store, timeline_id, entity, *, aliases=(), step=0):
    """Test-compatible entity registration through the public GraphPatch surface."""
    from canonarc.models import GraphPatch

    store.graph.apply_patch(
        timeline_id,
        step,
        GraphPatch(
            entities=[
                EntityPatch(
                    entity_id=entity.entity_id,
                    canonical_name=entity.canonical_name,
                    kind=entity.kind,
                    base_attributes=dict(entity.base_attributes),
                    state=dict(entity.state),
                    private_state=dict(entity.private_state),
                    add_aliases=list(aliases),
                    caused_by_episode_id=entity.caused_by_episode_id,
                    reason=entity.reason,
                )
            ]
        ),
    )
