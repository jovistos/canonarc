from __future__ import annotations

import uuid
from collections import Counter
from collections.abc import Sequence
from typing import Literal

from ...episodic import EpisodeConsolidator
from ...models import EpisodeInput, EpisodeRecord, EpistemicUpdate, StepDelta
from ...store import EpisodeQuery, ObserverFilter, TimelineBranchConflictError
from ..config import ConsolidationConfig
from ..mutations import index_episodes_impl
from ..pipeline import StepCommitBatch, WritePipeline
from ..runtime import EngineContext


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


def _assert_consolidation_branch_safe(
    runtime: EngineContext,
    min_target_step: int,
    timeline_id: str,
    *,
    force: bool,
) -> None:
    if force:
        return
    for tl_info in runtime.store.timelines.list_all():
        if (
            tl_info.parent_id == timeline_id
            and tl_info.fork_step is not None
            and tl_info.fork_step >= min_target_step
        ):
            raise TimelineBranchConflictError(
                f"Cannot consolidate episodes on '{timeline_id}' at step {min_target_step}: "
                f"child branch '{tl_info.timeline_id}' forked at step {tl_info.fork_step}. "
                "Pass force=True to override."
            )


def _commit_consolidated_batch(
    runtime: EngineContext,
    step: int,
    targets: Sequence[EpisodeRecord],
    *,
    summary: str,
    predicate: str,
    episode_id: str | None,
    chapter_id: str | None,
    salience: float,
    location_id: str | None,
    key_participant_ids: Sequence[str] | None,
    max_participants: int | None,
    epistemic_merge: Literal["union", "intersection"],
    anchor_step: Literal["current", "last_target"],
    force: bool,
    timeline_id: str,
) -> EpisodeRecord:
    min_target_step = min(ep.step for ep in targets)
    _assert_consolidation_branch_safe(runtime, min_target_step, timeline_id, force=force)

    all_participants: dict[str, str] = {}
    participant_counts: Counter[str] = Counter()
    for ep in targets:
        for eid, role in ep.participants.items():
            all_participants.setdefault(eid, role)
            participant_counts[eid] += 1

    if key_participant_ids:
        selected_ids = [eid for eid in key_participant_ids if eid in all_participants]
        if max_participants is not None:
            selected_ids = selected_ids[: max(1, max_participants)]
        if not selected_ids:
            selected_ids = list(all_participants.keys())
            if max_participants is not None:
                selected_ids = [
                    eid for eid, _ in participant_counts.most_common(max(1, max_participants))
                ]
        participants = {eid: all_participants[eid] for eid in selected_ids}
    elif max_participants is not None and len(all_participants) > max_participants:
        top_ids = [eid for eid, _ in participant_counts.most_common(max(1, max_participants))]
        participants = {eid: all_participants[eid] for eid in top_ids}
    else:
        participants = all_participants

    restrict_witnesses = key_participant_ids is not None or max_participants is not None
    allowed_witnesses = set(participants.keys()) if restrict_witnesses else None
    witnesses: list[str] = []
    seen_witnesses: set[str] = set()
    for ep in targets:
        for wid in ep.witnesses:
            if allowed_witnesses is not None and wid not in allowed_witnesses:
                continue
            if wid not in seen_witnesses:
                seen_witnesses.add(wid)
                witnesses.append(wid)

    per_ep_observers: list[set[str]] = []
    any_public = False
    all_public = bool(targets)
    for ep in targets:
        obs_info = runtime.store.epistemics.get_target_observers(timeline_id, step, "episode", ep.episode_id)
        ep_is_pub = obs_info.is_public
        any_public = any_public or ep_is_pub
        all_public = all_public and ep_is_pub
        clean_obs: set[str] = obs_info.observers - obs_info.deceived_observers
        per_ep_observers.append(clean_obs)

    merged_public = all_public if epistemic_merge == "intersection" else any_public
    if epistemic_merge == "intersection":
        merged_observers = (
            set.intersection(*per_ep_observers) if per_ep_observers else set()
        )
    else:
        merged_observers = set().union(*per_ep_observers) if per_ep_observers else set()

    eff_location = location_id
    if eff_location is None:
        distinct_locs = {ep.location_id for ep in targets if ep.location_id}
        if len(distinct_locs) == 1:
            eff_location = next(iter(distinct_locs))

    eff_chapter = chapter_id
    if eff_chapter is None:
        distinct_chapters = {ep.chapter_id for ep in targets if ep.chapter_id}
        if len(distinct_chapters) == 1:
            eff_chapter = next(iter(distinct_chapters))

    eff_step = max(ep.step for ep in targets) if anchor_step == "last_target" else step

    summary_ep = EpisodeRecord(
        episode_id=episode_id or f"ep_consolidated_{eff_step}_{uuid.uuid4().hex[:8]}",
        timeline_id=timeline_id,
        step=eff_step,
        predicate=predicate,
        summary=summary,
        participants=participants,
        witnesses=witnesses,
        location_id=eff_location,
        chapter_id=eff_chapter,
        consolidated_from=[ep.episode_id for ep in targets if ep.episode_id],
        salience=salience,
    )
    committed_id = summary_ep.episode_id
    extra_epistemics: list[EpistemicUpdate] = []
    if merged_public:
        extra_epistemics.append(
            EpistemicUpdate(
                scope="public",
                target_type="episode",
                target_key=committed_id,
                status="active",
                source="memory",
                as_of_step=eff_step,
            )
        )
    else:
        direct_set = set(participants.keys()) | set(witnesses)
        if epistemic_merge == "intersection":
            # Suppress any participant/witness who did not know all consolidated episodes
            for excluded in sorted(direct_set - merged_observers):
                extra_epistemics.append(
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=[excluded],
                        target_type="episode",
                        target_key=committed_id,
                        status="suppressed",
                        source="memory",
                    )
                )
        extra_obs = sorted(merged_observers - direct_set)
        if len(extra_obs) >= 2:
            extra_epistemics.append(
                EpistemicUpdate(
                    scope="group",
                    group_members=extra_obs,
                    target_type="episode",
                    target_key=committed_id,
                    status="active",
                    source="testimony",
                    as_of_step=eff_step,
                )
            )
        elif len(extra_obs) == 1:
            extra_epistemics.append(
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=extra_obs,
                    target_type="episode",
                    target_key=committed_id,
                    status="active",
                    source="testimony",
                    as_of_step=eff_step,
                )
            )
    prepared = WritePipeline.prepare(
        runtime,
        timeline_id,
        eff_step,
        StepCommitBatch(
            delta=StepDelta(
                episodes=[summary_ep],
                epistemic_updates=extra_epistemics,
            ),
            record_checkpoint=False,
        ),
    )
    with runtime.store.transaction():
        result = WritePipeline.persist(runtime, prepared)
        committed = result.episodes[0] if result.episodes else summary_ep
        runtime.store.episodes.delete(timeline_id, [ep.episode_id for ep in targets])
    WritePipeline.emit_after_commit(runtime, timeline_id, eff_step, result)
    for hook in runtime.hooks:
        emitter = getattr(hook, "on_episodes_consolidated", None)
        if emitter is not None:
            emitter(timeline_id, eff_step, committed, [ep.episode_id for ep in targets])
    return committed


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

    batches: list[list[EpisodeRecord]] = [
        targets[i : i + cfg.max_episodes_per_batch]
        for i in range(0, len(targets), cfg.max_episodes_per_batch)
    ]
    if len(batches) > 1 and len(batches[-1]) < cfg.min_episodes:
        batches[-2].extend(batches[-1])
        batches.pop()

    committed_records: list[EpisodeRecord] = []
    for batch in batches:
        result = active_consolidator.summarize_episodes(
            batch,
            entity_names=entity_names,
            chapter_id=chapter_id,
        )
        eff_salience = (
            float(cfg.salience)
            if cfg.salience is not None
            else (
                result.salience
                if result.salience is not None
                else float(cfg.default_salience)
            )
        )
        committed = _commit_consolidated_batch(
            runtime,
            step,
            batch,
            summary=result.summary,
            predicate=cfg.predicate,
            episode_id=None,
            chapter_id=chapter_id,
            salience=eff_salience,
            location_id=result.location_id,
            key_participant_ids=result.key_participant_ids or None,
            max_participants=cfg.max_participants,
            epistemic_merge=cfg.epistemic_merge,
            anchor_step=cfg.anchor_step,
            force=cfg.force,
            timeline_id=tl,
        )
        committed_records.append(committed)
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


class EpisodeService:
    """Timeline-bound Tier 6 episode indexing, querying, and consolidation."""

    def __init__(self, runtime: EngineContext, timeline_id: str) -> None:
        self._runtime = runtime
        self._timeline_id = timeline_id

    def index(self, step: int, episodes: Sequence[EpisodeInput]) -> list[EpisodeRecord]:
        return index_episodes_impl(self._runtime, self._timeline_id, step, episodes)

    def query(
        self,
        *,
        cutoff_step: int | None = None,
        query: EpisodeQuery | None = None,
        participants: Sequence[str] = (),
        match_all_participants: bool = False,
        predicate: str | None = None,
        location_id: str | None = None,
        known_to: Sequence[str] = (),
        min_salience: float = 0.0,
        step_range: tuple[int, int] | None = None,
    ) -> list[EpisodeRecord]:
        effective = query or EpisodeQuery(
            participants=tuple(participants),
            match_all_participants=match_all_participants,
            predicate=predicate,
            location_id=location_id,
            min_salience=min_salience,
            step_range=step_range,
            observer_filter=(
                ObserverFilter(
                    observer_chains=tuple((eid,) for eid in known_to if eid),
                    mode="any",
                )
                if known_to
                else None
            ),
        )
        return self._runtime.store.episodes.query(
            self._timeline_id,
            cutoff_step=cutoff_step,
            query=effective,
        )

    def count_consolidatable(
        self,
        step: int,
        *,
        before_step: int,
        chapter_id: str | None = None,
        config: ConsolidationConfig | None = None,
    ) -> int:
        cfg = config or self._runtime.policy.episodic.consolidation
        return count_consolidatable_episodes_impl(
            self._runtime,
            self._timeline_id,
            step,
            before_step=before_step,
            chapter_id=chapter_id,
            config=cfg,
        )

    def consolidate(
        self,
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
        # Manual consolidation intentionally keeps its explicit manual-mode defaults
        # (salience=7.5, no participant cap, anchor at the current step). Pass ``config``
        # to override any of them; automatic/chapter consolidation default to
        # ``runtime.policy.episodic.consolidation``.
        cfg = config or ConsolidationConfig(
            salience=7.5, max_participants=None, anchor_step="current"
        )
        return consolidate_episodes_impl(
            self._runtime,
            self._timeline_id,
            step,
            before_step=before_step,
            summary=summary,
            episode_id=episode_id,
            chapter_id=chapter_id,
            location_id=location_id,
            key_participant_ids=key_participant_ids,
            config=cfg,
        )

    def consolidate_auto(
        self,
        step: int,
        *,
        before_step: int,
        consolidator: EpisodeConsolidator | None = None,
        chapter_id: str | None = None,
        config: ConsolidationConfig | None = None,
    ) -> list[EpisodeRecord]:
        cfg = config or self._runtime.policy.episodic.consolidation
        return consolidate_episodes_auto_impl(
            self._runtime,
            self._timeline_id,
            step,
            before_step=before_step,
            consolidator=consolidator,
            chapter_id=chapter_id,
            config=cfg,
        )

    def consolidate_chapter(
        self,
        step: int,
        chapter_id: str,
        *,
        before_step: int | None = None,
        consolidator: EpisodeConsolidator | None = None,
        config: ConsolidationConfig | None = None,
    ) -> list[EpisodeRecord]:
        cfg = config or self._runtime.policy.episodic.consolidation
        return consolidate_chapter_impl(
            self._runtime,
            self._timeline_id,
            step,
            chapter_id,
            before_step=before_step,
            consolidator=consolidator,
            config=cfg,
        )


__all__ = [
    "EpisodeService",
    "consolidate_chapter_impl",
    "consolidate_episodes_auto_impl",
    "consolidate_episodes_impl",
    "count_consolidatable_episodes_impl",
    "resolve_episode_consolidator",
]
