from __future__ import annotations

from collections.abc import Sequence  # noqa: F401  (re-exported for backward compatibility)
from dataclasses import dataclass  # noqa: F401  (re-exported for backward compatibility)
from typing import Any, Literal  # noqa: F401  (Any re-exported for backward compatibility)

from ..keys import edge_subject_key, is_masked_entity_id  # noqa: F401  (re-exported)
from ..models import (
    AliasRecord,
    DirectedEdgeRecord,
    EdgeDelta,
    EdgePatch,
    EntityDelta,
    EntityMergeReport,
    EntityPatch,
    EntityRecord,
    GraphPatch,
)
from ._merging_plan import (
    _AliasMigrationPlan,
    _AttributeMergePlan,
    _EdgeMigrationPlan,
    _is_empty_val,  # noqa: F401  (re-exported for backward compatibility)
    _merge_dict_fields,  # noqa: F401  (re-exported for backward compatibility)
    _merge_entity_attributes,
    _plan_alias_migration,
    _plan_edge_migration,
    _plan_location_ref_updates,
    _validate_merge_args,
)
from .runtime import EngineContext


def _resolve_merge_step(
    runtime: EngineContext,
    timeline_id: str,
    step: int | None,
) -> tuple[str, int]:
    """Resolves the effective merge step for the timeline."""
    tl = timeline_id
    tl_info = runtime.store.timelines.get(tl)
    if tl_info is None:
        raise ValueError(f"Timeline '{tl}' does not exist.")
    eff_step = tl_info.head_step if step is None else step
    if eff_step < 0:
        raise ValueError(f"step must be non-negative, got {eff_step}.")
    return tl, eff_step


def _load_merge_context(
    runtime: EngineContext,
    timeline_id: str,
    step: int,
    dup_id: str,
    canon_id: str,
    *,
    allow_kind_mismatch: bool,
) -> tuple[
    list[EntityRecord],
    list[AliasRecord],
    list[DirectedEdgeRecord],
    EntityRecord,
    EntityRecord,
    list[str],
]:
    """Loads active state and validates both merge targets plus their kinds."""
    active_entities, active_aliases, active_edges = runtime.store.graph.get_active_state(
        timeline_id, step
    )
    entity_by_id = {e.entity_id: e for e in active_entities}
    dup_ent = entity_by_id.get(dup_id)
    if dup_ent is None:
        raise ValueError(
            f"Duplicate entity '{dup_id}' is not active on timeline '{timeline_id}' at step {step}."
        )
    canon_ent = entity_by_id.get(canon_id)
    if canon_ent is None:
        raise ValueError(
            f"Canonical entity '{canon_id}' is not active on timeline '{timeline_id}' at step {step}."
        )

    warnings_list: list[str] = []
    if dup_ent.kind != canon_ent.kind:
        msg = (
            f"Kind mismatch: duplicate '{dup_id}' has kind='{dup_ent.kind}', "
            f"canonical '{canon_id}' has kind='{canon_ent.kind}'."
        )
        if not allow_kind_mismatch:
            raise ValueError(f"{msg} Pass allow_kind_mismatch=True to override.")
        warnings_list.append(msg)
    return active_entities, active_aliases, active_edges, dup_ent, canon_ent, warnings_list


def _build_merge_entity_deltas(
    *,
    dup_id: str,
    canon_id: str,
    reason: str,
    alias_plan: _AliasMigrationPlan,
    attr_plan: _AttributeMergePlan,
    location_ref_deltas: list[EntityDelta],
    has_tier3: bool,
) -> list[EntityDelta]:
    """Builds entity deltas for the canonical, duplicate, and location refs."""
    entity_deltas: list[EntityDelta] = [
        EntityDelta(
            entity_id=canon_id,
            base_attributes=attr_plan.merged_base_attrs,
            state=attr_plan.merged_state if has_tier3 else {},
            private_state=attr_plan.merged_private if has_tier3 else {},
            merge_state=not has_tier3,
            add_aliases=list(alias_plan.aliases_to_add),
            reason=reason,
        )
    ]
    if alias_plan.dup_aliases_to_tombstone:
        entity_deltas.append(
            EntityDelta(
                entity_id=dup_id,
                remove_aliases=alias_plan.dup_aliases_to_tombstone,
            )
        )
    for other_eid, updated_aliases in alias_plan.other_alias_updates.items():
        entity_deltas.append(
            EntityDelta(entity_id=other_eid, add_aliases=list(updated_aliases))
        )
    entity_deltas.extend(location_ref_deltas)
    return entity_deltas


def _commit_merge_plan(
    runtime: EngineContext,
    *,
    dup_id: str,
    canon_id: str,
    timeline_id: str,
    step: int,
    reason: str,
    alias_plan: _AliasMigrationPlan,
    attr_plan: _AttributeMergePlan,
    location_ref_deltas: list[EntityDelta],
    edge_plan: _EdgeMigrationPlan,
    migrate_voice: bool,
    migrate_episodes: bool,
) -> tuple[int, int, int]:
    has_tier3 = runtime.policy.graph.has_tier(3)
    entity_deltas = _build_merge_entity_deltas(
        dup_id=dup_id,
        canon_id=canon_id,
        reason=reason,
        alias_plan=alias_plan,
        attr_plan=attr_plan,
        location_ref_deltas=location_ref_deltas,
        has_tier3=has_tier3,
    )

    voice_migrated = 0
    episodes_migrated = 0
    epistemics_migrated = 0

    tombstone_edges = [
        EdgeDelta(
            source_id=old_edge.source_id,
            target_id=old_edge.target_id,
            relation_type=old_edge.relation_type,
            remove=True,
        )
        for old_edge in edge_plan.edges_to_tombstone
    ]
    entity_deltas.append(
        EntityPatch(
            entity_id=dup_id,
            remove=True,
            reason=reason,
            tombstone_payload={"merged_into": canon_id, "reason": reason},
        )
    )

    with runtime.store.transaction():
        runtime.store.graph.apply_patch(
            timeline_id,
            step,
            GraphPatch(
                entities=[
                    EntityPatch(**ed.model_dump()) for ed in entity_deltas
                ],
                edges=[
                    EdgePatch(**ed.model_dump())
                    for ed in [*edge_plan.edges_to_write, *tombstone_edges]
                ],
            ),
        )
        if migrate_voice and runtime.policy.graph.has_tier(5):
            voice_migrated = runtime.store.voice.migrate_entity(
                timeline_id, dup_id, canon_id, step=step, dry_run=False
            )
        if migrate_episodes and runtime.policy.graph.has_tier(6):
            episodes_migrated = runtime.store.episodes.migrate_entity(
                timeline_id, dup_id, canon_id, step=step, dry_run=False
            )
            epistemics_migrated = runtime.store.epistemics.migrate_entity(
                timeline_id, dup_id, canon_id, step=step, dry_run=False
            )

    return voice_migrated, episodes_migrated, epistemics_migrated


def _plan_merge_mutations(
    runtime: EngineContext,
    *,
    dup_id: str,
    canon_id: str,
    dup_ent: EntityRecord,
    canon_ent: EntityRecord,
    active_entities: list[EntityRecord],
    active_aliases: list[AliasRecord],
    active_edges: list[DirectedEdgeRecord],
    merge_attributes: bool,
    migrate_edges: bool,
    conflict_strategy: Literal["canonical_wins", "duplicate_wins"],
    has_tier3: bool,
    reason: str,
    warnings_list: list[str],
) -> tuple[
    _AliasMigrationPlan,
    _AttributeMergePlan,
    list[EntityDelta],
    list[str],
    _EdgeMigrationPlan,
]:
    """Plans alias, attribute, location-ref, and edge migrations."""
    alias_plan = _plan_alias_migration(dup_ent, canon_ent, active_aliases)
    attr_plan = _merge_entity_attributes(
        dup_ent,
        canon_ent,
        merge_attributes=merge_attributes,
        conflict_strategy=conflict_strategy,
        has_tier3=has_tier3,
    )
    location_ref_deltas, location_refs_updated = _plan_location_ref_updates(
        dup_ent,
        canon_id,
        active_entities,
        attr_plan.merged_state,
        has_tier3=has_tier3,
        reason=reason,
    )
    if migrate_edges and runtime.policy.graph.has_tier(2):
        edge_plan = _plan_edge_migration(
            dup_id,
            canon_id,
            active_edges,
            conflict_strategy=conflict_strategy,
            hard_keys=runtime.policy.voice.hard_filter_keys,
            reason=reason,
            warnings_list=warnings_list,
        )
    else:
        edge_plan = _EdgeMigrationPlan([], [], [], [], [], [])
    return alias_plan, attr_plan, location_ref_deltas, location_refs_updated, edge_plan


def _run_merge_migrations(
    runtime: EngineContext,
    *,
    timeline_id: str,
    step: int,
    dup_id: str,
    canon_id: str,
    reason: str,
    alias_plan: _AliasMigrationPlan,
    attr_plan: _AttributeMergePlan,
    location_ref_deltas: list[EntityDelta],
    edge_plan: _EdgeMigrationPlan,
    migrate_voice: bool,
    migrate_episodes: bool,
    dry_run: bool,
) -> tuple[int, int, int]:
    """Previews or commits Tier 5/6 migrations for the merge."""
    if dry_run:
        voice_migrated = (
            runtime.store.voice.migrate_entity(
                timeline_id, dup_id, canon_id, step=step, dry_run=True
            )
            if migrate_voice and runtime.policy.graph.has_tier(5)
            else 0
        )
        if migrate_episodes and runtime.policy.graph.has_tier(6):
            episodes_migrated = runtime.store.episodes.migrate_entity(
                timeline_id, dup_id, canon_id, step=step, dry_run=True
            )
            epistemics_migrated = runtime.store.epistemics.migrate_entity(
                timeline_id, dup_id, canon_id, step=step, dry_run=True
            )
        else:
            episodes_migrated = 0
            epistemics_migrated = 0
        return voice_migrated, episodes_migrated, epistemics_migrated

    return _commit_merge_plan(
        runtime,
        dup_id=dup_id,
        canon_id=canon_id,
        timeline_id=timeline_id,
        step=step,
        reason=reason,
        alias_plan=alias_plan,
        attr_plan=attr_plan,
        location_ref_deltas=location_ref_deltas,
        edge_plan=edge_plan,
        migrate_voice=migrate_voice,
        migrate_episodes=migrate_episodes,
    )


def _build_merge_report(
    *,
    timeline_id: str,
    step: int,
    duplicate_id: str,
    canonical_id: str,
    dry_run: bool,
    alias_plan: _AliasMigrationPlan,
    attr_plan: _AttributeMergePlan,
    edge_plan: _EdgeMigrationPlan,
    location_refs_updated: list[str],
    voice_migrated: int,
    episodes_migrated: int,
    epistemics_migrated: int,
    warnings_list: list[str],
) -> EntityMergeReport:
    """Builds the public merge report from the planning results."""
    return EntityMergeReport(
        timeline_id=timeline_id,
        step=step,
        duplicate_id=duplicate_id,
        canonical_id=canonical_id,
        dry_run=dry_run,
        aliases_added=[a.alias for a in alias_plan.aliases_to_add],
        aliases_tombstoned=alias_plan.dup_aliases_to_tombstone,
        base_attributes_merged=attr_plan.base_attrs_merged,
        state_keys_merged=attr_plan.state_keys_merged,
        edges_migrated=edge_plan.edges_migrated,
        edges_merged_on_collision=edge_plan.edges_merged_on_collision,
        edges_tombstoned=edge_plan.edges_tombstoned_keys,
        self_loops_dropped=edge_plan.self_loops_dropped,
        location_refs_updated=location_refs_updated,
        voice_exemplars_migrated=voice_migrated,
        episodes_migrated=episodes_migrated,
        epistemics_migrated=epistemics_migrated,
        warnings=warnings_list,
    )


def merge_entities_impl(
    runtime: EngineContext,
    timeline_id: str,
    duplicate_id: str,
    canonical_id: str,
    *,
    step: int | None = None,
    merge_attributes: bool = True,
    migrate_edges: bool = True,
    migrate_voice: bool = True,
    migrate_episodes: bool = True,
    conflict_strategy: Literal["canonical_wins", "duplicate_wins"] = "canonical_wins",
    allow_kind_mismatch: bool = False,
    reason: str | None = None,
    dry_run: bool = False,
) -> EntityMergeReport:
    """Atomically merges duplicate_id into canonical_id at (timeline_id, step)."""
    dup_id, canon_id = _validate_merge_args(duplicate_id, canonical_id, conflict_strategy)
    tl, eff_step = _resolve_merge_step(runtime, timeline_id, step)

    (active_entities, active_aliases, active_edges, dup_ent, canon_ent, warnings_list) = (
        _load_merge_context(
            runtime,
            tl,
            eff_step,
            dup_id,
            canon_id,
            allow_kind_mismatch=allow_kind_mismatch,
        )
    )

    eff_reason = reason if reason is not None else f"Merged entity '{dup_id}' into '{canon_id}'"
    has_tier3 = runtime.policy.graph.has_tier(3)

    alias_plan, attr_plan, location_ref_deltas, location_refs_updated, edge_plan = (
        _plan_merge_mutations(
            runtime,
            dup_id=dup_id,
            canon_id=canon_id,
            dup_ent=dup_ent,
            canon_ent=canon_ent,
            active_entities=active_entities,
            active_aliases=active_aliases,
            active_edges=active_edges,
            merge_attributes=merge_attributes,
            migrate_edges=migrate_edges,
            conflict_strategy=conflict_strategy,
            has_tier3=has_tier3,
            reason=eff_reason,
            warnings_list=warnings_list,
        )
    )

    voice_migrated, episodes_migrated, epistemics_migrated = _run_merge_migrations(
        runtime, timeline_id=tl, step=eff_step, dup_id=dup_id, canon_id=canon_id,
        reason=eff_reason, alias_plan=alias_plan, attr_plan=attr_plan,
        location_ref_deltas=location_ref_deltas, edge_plan=edge_plan,
        migrate_voice=migrate_voice, migrate_episodes=migrate_episodes, dry_run=dry_run,
    )

    return _build_merge_report(
        timeline_id=tl, step=eff_step, duplicate_id=dup_id, canonical_id=canon_id,
        dry_run=dry_run, alias_plan=alias_plan, attr_plan=attr_plan, edge_plan=edge_plan,
        location_refs_updated=location_refs_updated, voice_migrated=voice_migrated,
        episodes_migrated=episodes_migrated, epistemics_migrated=epistemics_migrated,
        warnings_list=warnings_list,
    )
