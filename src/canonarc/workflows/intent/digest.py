"""Deterministic, POV-safe situated digest compiler (Layer 3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ...engine.timeline import Timeline
from ...keys import edge_subject_key, is_masked_entity_id, parse_edge_subject_key
from ...models import (
    BystanderEpistemicCue,
    DirectedEdgeRecord,
    FacadeDivergenceCue,
    OmniscientView,
    POVView,
    ProjectedEntity,
    SituatedDigest,
    StateTrajectoryCue,
    StepContext,
)

_DIVERGENT_GAP_KINDS = frozenset({"stale", "false", "deceived", "divergent"})
_AGENT_KINDS = frozenset({"character", "agent"})


def find_context_entity(ctx: StepContext, entity_id: str) -> ProjectedEntity | None:
    for entity in (*ctx.entities, *ctx.related_entities):
        if entity.entity_id == entity_id:
            return entity
    return None


def _resolve_focal_entity_id(
    ctx: StepContext,
    focal_entity_id: str | None,
    *,
    allow_omniscient: bool,
) -> str:
    view = ctx.view
    if isinstance(view, OmniscientView) and not allow_omniscient:
        raise ValueError(
            "build_situated_digest() requires a POV-projected StepContext with an "
            "identifiable focal observer; got an unfiltered OmniscientView. Pass a "
            "POVSpec to retrieve_context() or explicitly set allow_omniscient=True."
        )

    if focal_entity_id and focal_entity_id.strip():
        return focal_entity_id.strip()

    if isinstance(view, POVView):
        if view.pov_chain:
            return view.pov_chain[0]
        if len(view.pov_entity_ids) == 1:
            return view.pov_entity_ids[0]
        raise ValueError(
            "Cannot infer a focal observer from a multi-observer POVView; "
            "pass focal_entity_id explicitly."
        )

    if isinstance(view, OmniscientView):
        raise ValueError(
            "An omniscient context has no identifiable focal observer; pass "
            "focal_entity_id explicitly when allow_omniscient=True."
        )

    raise ValueError(
        f"Cannot infer a focal observer from context view {type(view).__name__}; "
        "pass focal_entity_id explicitly."
    )


def _changed_state_shifts(
    prior_state: Mapping[str, Any] | None,
    current_state: Mapping[str, Any],
) -> dict[str, tuple[Any, Any]]:
    prior = dict(prior_state or {})
    current = dict(current_state or {})
    shifts: dict[str, tuple[Any, Any]] = {}
    for key in sorted(set(prior) | set(current)):
        prior_value = prior.get(key)
        current_value = current.get(key)
        if prior_value == current_value:
            continue
        if prior_value is None and current_value is None:
            continue
        shifts[key] = (prior_value, current_value)
    return shifts


def _collect_trajectories(
    focal: ProjectedEntity | None,
    focal_entity_id: str,
    edges: Sequence[DirectedEdgeRecord],
    summary_by_episode_id: Mapping[str, str],
) -> list[StateTrajectoryCue]:
    trajectories: list[StateTrajectoryCue] = []
    if focal is not None and focal.prior_state is not None:
        shifts = _changed_state_shifts(focal.prior_state, focal.state)
        if shifts:
            episode_id = focal.caused_by_episode_id
            trajectories.append(
                StateTrajectoryCue(
                    subject_key=focal_entity_id,
                    shifts=shifts,
                    prior_step=focal.prior_step,
                    caused_by_episode_id=episode_id,
                    caused_by_summary=(
                        summary_by_episode_id.get(episode_id) if episode_id else None
                    ),
                    reason=focal.reason,
                )
            )

    for edge in edges:
        if edge.source_id != focal_entity_id or edge.prior_state is None:
            continue
        shifts = _changed_state_shifts(edge.prior_state, edge.state)
        if not shifts:
            continue
        episode_id = edge.caused_by_episode_id
        trajectories.append(
            StateTrajectoryCue(
                subject_key=edge_subject_key(
                    edge.source_id, edge.target_id, edge.relation_type
                ),
                shifts=shifts,
                prior_step=edge.prior_step,
                caused_by_episode_id=episode_id,
                caused_by_summary=(
                    summary_by_episode_id.get(episode_id) if episode_id else None
                ),
                reason=edge.reason,
            )
        )
    return trajectories


def _collect_facade_divergences(
    focal_entity_id: str,
    edges: Sequence[DirectedEdgeRecord],
    *,
    facade_relation: str,
    edge_layer_order: Sequence[str],
) -> list[FacadeDivergenceCue]:
    inner_relations = [
        relation
        for relation in edge_layer_order
        if relation and relation != facade_relation
    ]
    by_target: dict[str, list[DirectedEdgeRecord]] = {}
    for edge in edges:
        if edge.source_id == focal_entity_id:
            by_target.setdefault(edge.target_id, []).append(edge)

    cues: list[FacadeDivergenceCue] = []
    for target_id, target_edges in by_target.items():
        facade_edge = next(
            (e for e in target_edges if e.relation_type == facade_relation), None
        )
        if facade_edge is None:
            continue
        layered_inner_edges = [
            e for e in target_edges if e.relation_type in inner_relations
        ]
        inner_edge = next(
            (e for e in layered_inner_edges if e.relation_type == "stance"), None
        )
        if inner_edge is None and layered_inner_edges:
            inner_edge = layered_inner_edges[0]
        if inner_edge is None:
            continue
        inner_state = dict(inner_edge.state)
        outer_state = dict(facade_edge.state)
        if inner_state == outer_state:
            continue
        cues.append(
            FacadeDivergenceCue(
                target_id=target_id,
                inner_stance=inner_state,
                outer_facade=outer_state,
            )
        )
    return cues


def _effective_bystander_cutoff(ctx: StepContext, cutoff_step: int | None) -> int:
    if cutoff_step is not None:
        return cutoff_step
    if any(ep.step == ctx.step for ep in ctx.episodes):
        return ctx.step
    return max(0, ctx.step - 1)


def _gap_touches_scene(
    target_type: str,
    target_key: str,
    *,
    retrieved_episode_ids: set[str],
    scene_entity_ids: set[str],
) -> bool:
    if target_type == "episode":
        return target_key in retrieved_episode_ids
    if target_type == "entity":
        return target_key in scene_entity_ids
    if target_type == "edge":
        parsed = parse_edge_subject_key(target_key)
        if parsed is None:
            return False
        return (
            parsed.source_id in scene_entity_ids
            or parsed.target_id in scene_entity_ids
        )
    return False


def _collect_bystander_cues(
    timeline: Timeline,
    ctx: StepContext,
    *,
    focal_entity_id: str,
    focal: ProjectedEntity | None,
    cutoff_step: int | None,
) -> list[BystanderEpistemicCue]:
    if not timeline.policy.graph.has_tier(6):
        return []

    focal_location_id = focal.state.get("location_id") if focal is not None else None
    retrieved_episode_ids = {ep.episode_id for ep in ctx.episodes}
    scene_entity_ids = {focal_entity_id} | {e.entity_id for e in ctx.entities}

    cues: list[BystanderEpistemicCue] = []
    for bystander in ctx.entities:
        if bystander.entity_id == focal_entity_id or bystander.kind not in _AGENT_KINDS:
            continue
        if focal_location_id is not None:
            bystander_location_id = bystander.state.get("location_id")
            if bystander_location_id not in (None, focal_location_id):
                continue
        if bystander.is_masked or is_masked_entity_id(bystander.entity_id):
            continue

        report = timeline.epistemics.diff(
            focal_entity_id,
            bystander.entity_id,
            at_step=_effective_bystander_cutoff(ctx, cutoff_step),
            perspective="subjective",
        )
        unshared_episode_ids: list[str] = []
        divergent_targets: list[str] = []
        for gap in report.gaps:
            if not _gap_touches_scene(
                gap.target_type,
                gap.target_key,
                retrieved_episode_ids=retrieved_episode_ids,
                scene_entity_ids=scene_entity_ids,
            ):
                continue
            if (
                gap.gap_kind == "missing"
                and gap.observer_a_belief is not None
                and gap.target_type == "episode"
            ):
                if gap.target_key not in unshared_episode_ids:
                    unshared_episode_ids.append(gap.target_key)
            elif gap.gap_kind in _DIVERGENT_GAP_KINDS:
                label = f"{gap.target_type}:{gap.target_key}"
                if label not in divergent_targets:
                    divergent_targets.append(label)
        if unshared_episode_ids or divergent_targets:
            cues.append(
                BystanderEpistemicCue(
                    bystander_id=bystander.entity_id,
                    unshared_episode_ids=unshared_episode_ids,
                    divergent_targets=divergent_targets,
                )
            )
    return cues


def _collect_co_present_ids(
    ctx: StepContext,
    *,
    focal_entity_id: str,
    focal: ProjectedEntity | None,
) -> list[str]:
    focal_location_id = focal.state.get("location_id") if focal is not None else None
    co_present: list[str] = []
    for entity in ctx.entities:
        if entity.entity_id == focal_entity_id or entity.kind not in _AGENT_KINDS:
            continue
        if focal_location_id is not None:
            entity_location_id = entity.state.get("location_id")
            if entity_location_id not in (None, focal_location_id):
                continue
        if entity.entity_id not in co_present:
            co_present.append(entity.entity_id)
    return co_present


def build_situated_digest(
    timeline: Timeline,
    ctx: StepContext,
    *,
    focal_entity_id: str | None = None,
    cutoff_step: int | None = None,
    include_bystander_diffs: bool = True,
    allow_omniscient: bool = False,
) -> SituatedDigest:
    """Deterministically compiles a POV-safe situated digest (<1 ms, zero LLM)."""
    resolved_focal_id = _resolve_focal_entity_id(
        ctx, focal_entity_id, allow_omniscient=allow_omniscient
    )
    focal = find_context_entity(ctx, resolved_focal_id)
    private_state = dict(focal.private_state) if focal is not None else {}
    co_present_ids = _collect_co_present_ids(
        ctx, focal_entity_id=resolved_focal_id, focal=focal
    )
    summary_by_episode_id = {ep.episode_id: ep.summary for ep in ctx.episodes}
    trajectories = _collect_trajectories(
        focal, resolved_focal_id, ctx.active_edges, summary_by_episode_id
    )
    facade_divergences = _collect_facade_divergences(
        resolved_focal_id,
        ctx.active_edges,
        facade_relation=timeline.policy.graph.facade_relation,
        edge_layer_order=timeline.policy.graph.edge_layer_order,
    )
    bystander_cues = (
        _collect_bystander_cues(
            timeline,
            ctx,
            focal_entity_id=resolved_focal_id,
            focal=focal,
            cutoff_step=cutoff_step,
        )
        if include_bystander_diffs
        else []
    )
    unobserved_gap_count = (
        len(ctx.view.episode_gaps) if isinstance(ctx.view, POVView) else 0
    )
    return SituatedDigest(
        focal_entity_id=resolved_focal_id,
        step=ctx.step,
        co_present_ids=co_present_ids,
        private_state=private_state,
        trajectories=trajectories,
        facade_divergences=facade_divergences,
        bystander_cues=bystander_cues,
        unobserved_gap_count=unobserved_gap_count,
    )


__all__ = ["build_situated_digest", "find_context_entity"]
