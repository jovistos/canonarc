"""Consolidated-batch construction helpers for episode consolidation."""

from __future__ import annotations

import uuid
from collections import Counter
from collections.abc import Sequence
from typing import Literal

from ...episodic import EpisodeConsolidator
from ...models import EpisodeRecord, EpistemicUpdate, StepDelta
from ...store import TimelineBranchConflictError
from ..config import ConsolidationConfig
from ..pipeline import StepCommitBatch, WritePipeline
from ..runtime import EngineContext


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


def _select_consolidated_participants(
    targets: Sequence[EpisodeRecord],
    key_participant_ids: Sequence[str] | None,
    max_participants: int | None,
) -> dict[str, str]:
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
    return participants


def _collect_consolidated_witnesses(
    targets: Sequence[EpisodeRecord],
    participants: dict[str, str],
    *,
    restrict_witnesses: bool,
) -> list[str]:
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
    return witnesses


def _merge_episode_observers(
    runtime: EngineContext,
    timeline_id: str,
    step: int,
    targets: Sequence[EpisodeRecord],
    epistemic_merge: Literal["union", "intersection"],
) -> tuple[set[str], bool]:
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
    return merged_observers, merged_public


def _resolve_consolidation_location(
    targets: Sequence[EpisodeRecord],
    location_id: str | None,
) -> str | None:
    eff_location = location_id
    if eff_location is None:
        distinct_locs = {ep.location_id for ep in targets if ep.location_id}
        if len(distinct_locs) == 1:
            eff_location = next(iter(distinct_locs))
    return eff_location


def _resolve_consolidation_chapter(
    targets: Sequence[EpisodeRecord],
    chapter_id: str | None,
) -> str | None:
    eff_chapter = chapter_id
    if eff_chapter is None:
        distinct_chapters = {ep.chapter_id for ep in targets if ep.chapter_id}
        if len(distinct_chapters) == 1:
            eff_chapter = next(iter(distinct_chapters))
    return eff_chapter


def _resolve_consolidation_step(
    targets: Sequence[EpisodeRecord],
    anchor_step: Literal["current", "last_target"],
    step: int,
) -> int:
    return max(ep.step for ep in targets) if anchor_step == "last_target" else step


def _build_consolidation_summary_episode(
    targets: Sequence[EpisodeRecord],
    *,
    episode_id: str | None,
    timeline_id: str,
    eff_step: int,
    predicate: str,
    summary: str,
    participants: dict[str, str],
    witnesses: Sequence[str],
    eff_location: str | None,
    eff_chapter: str | None,
    salience: float,
) -> EpisodeRecord:
    return EpisodeRecord(
        episode_id=episode_id or f"ep_consolidated_{eff_step}_{uuid.uuid4().hex[:8]}",
        timeline_id=timeline_id,
        step=eff_step,
        predicate=predicate,
        summary=summary,
        participants=participants,
        witnesses=list(witnesses),
        location_id=eff_location,
        chapter_id=eff_chapter,
        consolidated_from=[ep.episode_id for ep in targets if ep.episode_id],
        salience=salience,
    )


def _build_consolidation_epistemics(
    committed_id: str,
    participants: dict[str, str],
    witnesses: Sequence[str],
    merged_observers: set[str],
    merged_public: bool,
    epistemic_merge: Literal["union", "intersection"],
    eff_step: int,
) -> list[EpistemicUpdate]:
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
    return extra_epistemics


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

    participants = _select_consolidated_participants(
        targets, key_participant_ids, max_participants
    )
    restrict_witnesses = key_participant_ids is not None or max_participants is not None
    witnesses = _collect_consolidated_witnesses(
        targets, participants, restrict_witnesses=restrict_witnesses
    )
    merged_observers, merged_public = _merge_episode_observers(
        runtime, timeline_id, step, targets, epistemic_merge
    )
    eff_location = _resolve_consolidation_location(targets, location_id)
    eff_chapter = _resolve_consolidation_chapter(targets, chapter_id)
    eff_step = _resolve_consolidation_step(targets, anchor_step, step)

    summary_ep = _build_consolidation_summary_episode(
        targets,
        episode_id=episode_id,
        timeline_id=timeline_id,
        eff_step=eff_step,
        predicate=predicate,
        summary=summary,
        participants=participants,
        witnesses=witnesses,
        eff_location=eff_location,
        eff_chapter=eff_chapter,
        salience=salience,
    )
    committed_id = summary_ep.episode_id
    extra_epistemics = _build_consolidation_epistemics(
        committed_id,
        participants,
        witnesses,
        merged_observers,
        merged_public,
        epistemic_merge,
        eff_step,
    )
    return _persist_consolidated_episode(
        runtime, timeline_id, eff_step, summary_ep, extra_epistemics, targets
    )


def _persist_consolidated_episode(
    runtime: EngineContext,
    timeline_id: str,
    eff_step: int,
    summary_ep: EpisodeRecord,
    extra_epistemics: Sequence[EpistemicUpdate],
    targets: Sequence[EpisodeRecord],
) -> EpisodeRecord:
    prepared = WritePipeline.prepare(
        runtime,
        timeline_id,
        eff_step,
        StepCommitBatch(
            delta=StepDelta(
                episodes=[summary_ep],
                epistemic_updates=list(extra_epistemics),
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


def _commit_auto_consolidation_batch(
    runtime: EngineContext,
    step: int,
    batch: Sequence[EpisodeRecord],
    *,
    cfg: ConsolidationConfig,
    entity_names: dict[str, str],
    chapter_id: str | None,
    active_consolidator: EpisodeConsolidator,
    timeline_id: str,
) -> EpisodeRecord:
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
    return _commit_consolidated_batch(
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
        timeline_id=timeline_id,
    )


