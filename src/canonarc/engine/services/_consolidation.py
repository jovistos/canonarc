"""Episode consolidation primitives used by :mod:`canonarc.engine.services.episodes`."""

from __future__ import annotations

from collections.abc import Sequence

from ...episodic import EpisodeConsolidator
from ...models import EpisodeRecord
from ...store import EpisodeQuery
from ..config import ConsolidationConfig
from ..runtime import EngineContext
from ._consolidation_batch import (
    _assert_consolidation_branch_safe,
    _commit_auto_consolidation_batch,
    _commit_consolidated_batch,
)


def _active_provenance_episode_ids(runtime: EngineContext, step: int, timeline_id: str) -> set[str]:
    """Returns episode_ids referenced by active entities or edges at `step`."""
    pinned: set[str] = set()
    for ent in runtime.store.graph.get_all_entities(timeline_id, step):
        if ent.caused_by_episode_id:
            pinned.add(ent.caused_by_episode_id)
    for edge in runtime.store.graph.get_all_edges(timeline_id, step):
        if edge.caused_by_episode_id:
            pinned.add(edge.caused_by_episode_id)
    return pinned


def _select_consolidation_targets(
    runtime: EngineContext,
    step: int,
    *,
    before_step: int,
    max_salience: float = 4.0,
    predicate: str = "consolidated_summary",
    chapter_id: str | None = None,
    preserve_provenance: bool = True,
    preserve_deceived: bool = True,
    timeline_id: str,
) -> list[EpisodeRecord]:
    if before_step <= 0:
        return []
    candidates = runtime.store.episodes.query(
        timeline_id,
        cutoff_step=before_step - 1,
        query=EpisodeQuery(),
    )
    pinned_ids = (
        _active_provenance_episode_ids(runtime, step, timeline_id)
        if preserve_provenance
        else set()
    )

    def _has_deceived_belief(ep_id: str) -> bool:
        info = runtime.store.epistemics.get_target_observers(timeline_id, step, "episode", ep_id)
        return info.has_divergent_belief

    targets = [
        ep
        for ep in candidates
        if ep.salience <= max_salience
        and ep.predicate != predicate
        and (chapter_id is None or ep.chapter_id == chapter_id)
        and (not preserve_provenance or ep.episode_id not in pinned_ids)
        and (not preserve_deceived or not _has_deceived_belief(ep.episode_id))
    ]
    targets.sort(key=lambda ep: (ep.step, ep.seq, ep.episode_id))
    return targets


def count_consolidatable_episodes_impl(
    runtime: EngineContext,
    timeline_id: str,
    step: int,
    *,
    before_step: int,
    chapter_id: str | None = None,
    config: ConsolidationConfig | None = None,
) -> int:
    if not runtime.policy.graph.has_tier(6):
        return 0
    cfg = config or runtime.policy.episodic.consolidation
    tl = timeline_id
    return len(
        _select_consolidation_targets(
            runtime,
            step,
            before_step=before_step,
            max_salience=cfg.max_salience,
            predicate=cfg.predicate,
            chapter_id=chapter_id,
            preserve_provenance=cfg.preserve_provenance,
            preserve_deceived=cfg.preserve_deceived,
            timeline_id=tl,
        )
    )


def consolidate_episodes_impl(
    runtime: EngineContext,
    timeline_id: str,
    step: int,
    *,
    before_step: int,
    summary: str,
    episode_id: str | None = None,
    chapter_id: str | None = None,
    location_id: str | None = None,
    key_participant_ids: Sequence[str] | None = None,
    config: ConsolidationConfig | None = None,
) -> EpisodeRecord | None:
    if not runtime.policy.graph.has_tier(6):
        return None
    cfg = config or ConsolidationConfig(
        salience=7.5, max_participants=None, anchor_step="current"
    )
    tl = timeline_id
    targets = _select_consolidation_targets(
        runtime,
        step,
        before_step=before_step,
        max_salience=cfg.max_salience,
        predicate=cfg.predicate,
        chapter_id=chapter_id,
        preserve_provenance=cfg.preserve_provenance,
        preserve_deceived=cfg.preserve_deceived,
        timeline_id=tl,
    )
    if not targets:
        return None
    return _commit_consolidated_batch(
        runtime,
        step,
        targets,
        summary=summary,
        predicate=cfg.predicate,
        episode_id=episode_id,
        chapter_id=chapter_id,
        salience=cfg.salience if cfg.salience is not None else 7.5,
        location_id=location_id,
        key_participant_ids=key_participant_ids,
        max_participants=cfg.max_participants,
        epistemic_merge=cfg.epistemic_merge,
        anchor_step=cfg.anchor_step,
        force=cfg.force,
        timeline_id=tl,
    )


def resolve_episode_consolidator(
    runtime: EngineContext,
    consolidator: EpisodeConsolidator | None,
) -> EpisodeConsolidator:
    """Returns an explicit consolidator or the one configured on the World.

    Layer 2 intentionally does not construct LLM-backed consolidators; Layer 3
    callers pass an ``EpisodeConsolidator`` instance (e.g.
    ``LLMEpisodeConsolidator(client)``) or configure one on ``World``.
    """
    if consolidator is not None:
        return consolidator
    if runtime.episode_consolidator is not None:
        return runtime.episode_consolidator
    raise ValueError(
        "No EpisodeConsolidator provided. Pass consolidator=... or configure "
        "episode_consolidator on World."
    )


def _plan_consolidation_batches(
    targets: list[EpisodeRecord],
    *,
    max_episodes_per_batch: int,
    min_episodes: int,
) -> list[list[EpisodeRecord]]:
    batches: list[list[EpisodeRecord]] = [
        targets[i : i + max_episodes_per_batch]
        for i in range(0, len(targets), max_episodes_per_batch)
    ]
    if len(batches) > 1 and len(batches[-1]) < min_episodes:
        batches[-2].extend(batches[-1])
        batches.pop()
    return batches


def consolidate_episodes_auto_impl(
    runtime: EngineContext,
    timeline_id: str,
    step: int,
    *,
    before_step: int,
    consolidator: EpisodeConsolidator | None = None,
    chapter_id: str | None = None,
    config: ConsolidationConfig | None = None,
) -> list[EpisodeRecord]:
    if not runtime.policy.graph.has_tier(6):
        return []
    cfg = config or runtime.policy.episodic.consolidation
    if cfg.max_episodes_per_batch < 1:
        raise ValueError("max_episodes_per_batch must be >= 1.")
    if cfg.min_episodes < 1:
        raise ValueError("min_episodes must be >= 1.")

    tl = timeline_id
    targets = _select_consolidation_targets(
        runtime,
        step,
        before_step=before_step,
        max_salience=cfg.max_salience,
        predicate=cfg.predicate,
        chapter_id=chapter_id,
        preserve_provenance=cfg.preserve_provenance,
        preserve_deceived=cfg.preserve_deceived,
        timeline_id=tl,
    )
    if len(targets) < cfg.min_episodes:
        return []

    _assert_consolidation_branch_safe(runtime, targets[0].step, tl, force=cfg.force)

    active_consolidator = resolve_episode_consolidator(runtime, consolidator)
    entity_names = {
        e.entity_id: e.canonical_name
        for e in runtime.store.graph.get_all_entities(tl, step)
    }

    batches = _plan_consolidation_batches(
        targets,
        max_episodes_per_batch=cfg.max_episodes_per_batch,
        min_episodes=cfg.min_episodes,
    )

    committed_records: list[EpisodeRecord] = []
    for batch in batches:
        committed_records.append(
            _commit_auto_consolidation_batch(
                runtime,
                step,
                batch,
                cfg=cfg,
                entity_names=entity_names,
                chapter_id=chapter_id,
                active_consolidator=active_consolidator,
                timeline_id=tl,
            )
        )
    return committed_records


def consolidate_chapter_impl(
    runtime: EngineContext,
    timeline_id: str,
    step: int,
    chapter_id: str,
    *,
    before_step: int | None = None,
    consolidator: EpisodeConsolidator | None = None,
    config: ConsolidationConfig | None = None,
) -> list[EpisodeRecord]:
    if not chapter_id or not chapter_id.strip():
        raise ValueError("chapter_id must be a non-empty string.")
    eff_before_step = (step + 1) if before_step is None else before_step
    return consolidate_episodes_auto_impl(
        runtime,
        timeline_id,
        step,
        before_step=eff_before_step,
        consolidator=consolidator,
        chapter_id=chapter_id,
        config=config,
    )
