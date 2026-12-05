from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from ..keys import edge_subject_key, is_masked_entity_id
from ..models import (
    AliasRecord,
    DirectedEdgeRecord,
    EdgeDelta,
    EntityDelta,
    EntityRecord,
)


@dataclass
class _AliasMigrationPlan:
    aliases_to_add: list[AliasRecord]
    dup_aliases_to_tombstone: list[str]
    other_alias_updates: dict[str, list[AliasRecord]]


@dataclass
class _AttributeMergePlan:
    merged_base_attrs: dict[str, Any]
    base_attrs_merged: list[str]
    merged_state: dict[str, Any]
    state_keys_merged: list[str]
    merged_private: dict[str, Any]


@dataclass
class _EdgeMigrationPlan:
    edges_to_write: list[EdgeDelta]
    edges_to_tombstone: list[DirectedEdgeRecord]
    edges_migrated: list[str]
    edges_merged_on_collision: list[str]
    edges_tombstoned_keys: list[str]
    self_loops_dropped: list[str]


def _is_empty_val(val: Any) -> bool:
    return val is None or (isinstance(val, str) and not val.strip())


def _validate_merge_args(
    duplicate_id: str,
    canonical_id: str,
    conflict_strategy: Literal["canonical_wins", "duplicate_wins"],
) -> tuple[str, str]:
    dup_id = duplicate_id.strip()
    canon_id = canonical_id.strip()
    if not dup_id or not canon_id:
        raise ValueError("Both duplicate_id and canonical_id must be non-empty.")
    if dup_id == canon_id:
        raise ValueError(f"Cannot merge entity '{dup_id}' into itself.")
    if is_masked_entity_id(dup_id) or is_masked_entity_id(canon_id):
        raise ValueError("Cannot merge synthetic 'masked:' disguise entity IDs.")
    if conflict_strategy not in ("canonical_wins", "duplicate_wins"):
        raise ValueError(
            f"Unsupported conflict_strategy: {conflict_strategy!r}. "
            "Expected 'canonical_wins' or 'duplicate_wins'."
        )
    return dup_id, canon_id


def _plan_alias_migration(
    dup_ent: EntityRecord,
    canon_ent: EntityRecord,
    active_aliases: Sequence[AliasRecord],
) -> _AliasMigrationPlan:
    dup_id = dup_ent.entity_id
    canon_id = canon_ent.entity_id
    canon_aliases = [a for a in active_aliases if a.entity_id == canon_id]
    dup_aliases = [a for a in active_aliases if a.entity_id == dup_id]
    existing_canon_alias_keys = {
        a.alias.strip().lower() for a in canon_aliases if a.alias.strip()
    }
    canon_name_lower = canon_ent.canonical_name.strip().lower()
    aliases_to_add: list[AliasRecord] = []

    def _queue_alias(rec: AliasRecord, *, allow_canonical: bool = False) -> None:
        clean = rec.alias.strip()
        if not clean:
            return
        key = clean.lower()
        if key in existing_canon_alias_keys:
            return
        if not allow_canonical and key == canon_name_lower:
            return
        existing_canon_alias_keys.add(key)
        aliases_to_add.append(
            rec.model_copy(
                update={
                    "alias": clean,
                    "entity_id": canon_id,
                }
            )
        )

    _queue_alias(
        AliasRecord(alias=dup_ent.canonical_name, entity_id=canon_id, kind="permanent")
    )

    dup_target = dup_ent.base_attributes.get("target_name")
    if isinstance(dup_target, str) and dup_target.strip():
        raw_lang = dup_ent.base_attributes.get("target_lang") or dup_ent.base_attributes.get("lang")
        eff_lang = (
            raw_lang.strip().lower()
            if isinstance(raw_lang, str) and raw_lang.strip()
            else None
        )
        canon_target = canon_ent.base_attributes.get("target_name")
        canon_target_lower = (
            canon_target.strip().lower()
            if isinstance(canon_target, str) and canon_target.strip()
            else ""
        )
        if dup_target.strip().lower() != canon_target_lower:
            _queue_alias(
                AliasRecord(
                    alias=dup_target.strip(),
                    entity_id=canon_id,
                    kind="permanent",
                    lang=eff_lang,
                ),
                allow_canonical=eff_lang is not None,
            )

    for dup_alias in dup_aliases:
        _queue_alias(dup_alias, allow_canonical=dup_alias.lang is not None)

    other_alias_updates: dict[str, list[AliasRecord]] = {}

    return _AliasMigrationPlan(
        aliases_to_add=aliases_to_add,
        dup_aliases_to_tombstone=[a.alias for a in dup_aliases],
        other_alias_updates=other_alias_updates,
    )


def _merge_dict_fields(
    target: dict[str, Any],
    source: dict[str, Any],
    *,
    conflict_strategy: Literal["canonical_wins", "duplicate_wins"],
    skip_keys: frozenset[str] = frozenset(),
) -> list[str]:
    merged_keys: list[str] = []
    for k, v in source.items():
        if k in skip_keys or _is_empty_val(v):
            continue
        if (
            conflict_strategy == "duplicate_wins" or k not in target or _is_empty_val(target[k])
        ) and target.get(k) != v:
            target[k] = v
            merged_keys.append(k)
    return merged_keys


def _merge_entity_attributes(
    dup_ent: EntityRecord,
    canon_ent: EntityRecord,
    *,
    merge_attributes: bool,
    conflict_strategy: Literal["canonical_wins", "duplicate_wins"],
    has_tier3: bool,
) -> _AttributeMergePlan:
    merged_base_attrs: dict[str, Any] = dict(canon_ent.base_attributes)
    base_attrs_merged: list[str] = []
    merged_state: dict[str, Any] = dict(canon_ent.state)
    state_keys_merged: list[str] = []
    merged_private: dict[str, Any] = dict(canon_ent.private_state)

    if merge_attributes:
        base_attrs_merged = _merge_dict_fields(
            merged_base_attrs,
            dup_ent.base_attributes,
            conflict_strategy=conflict_strategy,
            skip_keys=frozenset({"merged_from"}),
        )
        if has_tier3:
            state_keys_merged = _merge_dict_fields(
                merged_state,
                dup_ent.state,
                conflict_strategy=conflict_strategy,
            )
            _merge_dict_fields(
                merged_private,
                dup_ent.private_state,
                conflict_strategy=conflict_strategy,
            )

    dup_id = dup_ent.entity_id
    canon_id = canon_ent.entity_id
    merged_from_list: list[str] = []
    for src_list in (
        canon_ent.base_attributes.get("merged_from"),
        dup_ent.base_attributes.get("merged_from"),
        [dup_id],
    ):
        if isinstance(src_list, list):
            for item in src_list:
                if (
                    isinstance(item, str)
                    and item.strip()
                    and item != canon_id
                    and item not in merged_from_list
                ):
                    merged_from_list.append(item)
    merged_base_attrs["merged_from"] = merged_from_list

    return _AttributeMergePlan(
        merged_base_attrs=merged_base_attrs,
        base_attrs_merged=base_attrs_merged,
        merged_state=merged_state,
        state_keys_merged=state_keys_merged,
        merged_private=merged_private,
    )


def _plan_location_ref_updates(
    dup_ent: EntityRecord,
    canon_id: str,
    active_entities: Sequence[EntityRecord],
    merged_state: dict[str, Any],
    *,
    has_tier3: bool,
    reason: str,
) -> tuple[list[EntityDelta], list[str]]:
    location_ref_deltas: list[EntityDelta] = []
    location_refs_updated: list[str] = []
    if dup_ent.kind != "location" or not has_tier3:
        return location_ref_deltas, location_refs_updated

    dup_id = dup_ent.entity_id
    for ent in active_entities:
        if ent.entity_id == dup_id or ent.state.get("location_id") != dup_id:
            continue
        location_refs_updated.append(ent.entity_id)
        if ent.entity_id == canon_id:
            merged_state["location_id"] = canon_id
        else:
            location_ref_deltas.append(
                EntityDelta(
                    entity_id=ent.entity_id,
                    state={"location_id": canon_id},
                    merge_state=True,
                    reason=reason,
                )
            )
    return location_ref_deltas, location_refs_updated


def _warn_edge_collisions(
    new_key: str,
    edge: DirectedEdgeRecord,
    existing_edge: DirectedEdgeRecord,
    *,
    sorted_hard_keys: Sequence[str],
    conflict_strategy: Literal["canonical_wins", "duplicate_wins"],
    warnings_list: list[str],
) -> None:
    """Warns about conflicting hard-key values on a migrated edge collision."""
    for hk in sorted_hard_keys:
        dup_val = edge.state.get(hk)
        canon_val = existing_edge.state.get(hk)
        if (
            dup_val is not None
            and canon_val is not None
            and str(dup_val).strip().lower() != str(canon_val).strip().lower()
        ):
            winner = canon_val if conflict_strategy == "canonical_wins" else dup_val
            warnings_list.append(
                f"Edge collision on {new_key}: '{hk}' conflicted "
                f"(canonical={canon_val!r} vs duplicate={dup_val!r}); kept {winner!r}."
            )


def _plan_edge_migration(
    dup_id: str,
    canon_id: str,
    active_edges: Sequence[DirectedEdgeRecord],
    *,
    conflict_strategy: Literal["canonical_wins", "duplicate_wins"],
    hard_keys: Sequence[str],
    reason: str,
    warnings_list: list[str],
) -> _EdgeMigrationPlan:
    plan = _EdgeMigrationPlan(
        edges_to_write=[],
        edges_to_tombstone=[],
        edges_migrated=[],
        edges_merged_on_collision=[],
        edges_tombstoned_keys=[],
        self_loops_dropped=[],
    )
    edge_index: dict[tuple[str, str, str], DirectedEdgeRecord] = {
        (e.source_id, e.target_id, e.relation_type): e for e in active_edges
    }
    sorted_hard_keys = sorted(set(hard_keys))

    for edge in active_edges:
        if edge.source_id != dup_id and edge.target_id != dup_id:
            continue
        old_key = edge_subject_key(edge.source_id, edge.target_id, edge.relation_type)
        plan.edges_to_tombstone.append(edge)
        plan.edges_tombstoned_keys.append(old_key)

        new_src = canon_id if edge.source_id == dup_id else edge.source_id
        new_tgt = canon_id if edge.target_id == dup_id else edge.target_id
        if new_src == new_tgt:
            plan.self_loops_dropped.append(old_key)
            continue

        new_key = edge_subject_key(new_src, new_tgt, edge.relation_type)
        existing_edge = edge_index.get((new_src, new_tgt, edge.relation_type))
        if existing_edge is None:
            plan.edges_to_write.append(
                EdgeDelta(
                    source_id=new_src,
                    target_id=new_tgt,
                    relation_type=edge.relation_type,
                    state=dict(edge.state),
                    merge=False,
                    caused_by_episode_id=edge.caused_by_episode_id,
                    reason=reason,
                )
            )
            plan.edges_migrated.append(new_key)
        else:
            _warn_edge_collisions(
                new_key,
                edge,
                existing_edge,
                sorted_hard_keys=sorted_hard_keys,
                conflict_strategy=conflict_strategy,
                warnings_list=warnings_list,
            )
            merged_edge_state = (
                {**edge.state, **existing_edge.state}
                if conflict_strategy == "canonical_wins"
                else {**existing_edge.state, **edge.state}
            )
            if merged_edge_state != existing_edge.state:
                plan.edges_to_write.append(
                    EdgeDelta(
                        source_id=new_src,
                        target_id=new_tgt,
                        relation_type=edge.relation_type,
                        state=merged_edge_state,
                        merge=False,
                        caused_by_episode_id=existing_edge.caused_by_episode_id
                        or edge.caused_by_episode_id,
                        reason=reason,
                    )
                )
            plan.edges_merged_on_collision.append(new_key)
    return plan
