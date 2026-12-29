from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from ..keys import alias_subject_key, edge_subject_key, masked_entity_id
from ..models import (
    AliasRecord,
    DirectedEdgeRecord,
    EntityRecord,
    ProjectedEntity,
    ResolvedBelief,
    ResolvedMention,
)
from ..policy import GraphPolicy


@dataclass(frozen=True)
class MentionProjection:
    """Result of projecting raw mentions through the active POV."""

    mentions: list[ResolvedMention] = field(default_factory=list)
    disguise_masks: dict[str, AliasRecord] = field(default_factory=dict)
    pierced_disguises: dict[str, AliasRecord] = field(default_factory=dict)


@dataclass(frozen=True)
class GraphProjection:
    """POV-projected scene + background graph slices."""

    entities: list[ProjectedEntity]
    edges: list[DirectedEdgeRecord]
    related_entities: list[ProjectedEntity]
    background_edges: list[DirectedEdgeRecord]
    pov_known_episode_ids: set[str] = field(default_factory=set)


def _lookup_alias(
    mention: ResolvedMention,
    alias_by_key: Mapping[tuple[str, str], AliasRecord],
    alias_by_surface: Mapping[str, AliasRecord],
) -> AliasRecord | None:
    is_alias_match = mention.matched_via == "alias" or mention.matched_source == "alias"
    lookup_key = (mention.matched_phrase or mention.surface_text).strip().lower()
    return (
        alias_by_key.get((mention.entity_id, lookup_key)) or alias_by_surface.get(lookup_key)
        if is_alias_match
        else None
    )


def _is_pierced_belief(belief: ResolvedBelief) -> bool:
    if belief.status != "active":
        return False
    if isinstance(belief.believed_value, dict) and belief.believed_value.get("masked"):
        return False
    return belief.truth_status not in ("deceived", "false")


def _is_disguise_pierced(
    beliefs: Sequence[ResolvedBelief],
    *,
    pov_mode: Literal["any", "all"],
    pov_chain_count: int,
) -> bool:
    pierced_count = sum(1 for b in beliefs if _is_pierced_belief(b))
    return (
        (pov_chain_count > 0 and pierced_count >= pov_chain_count)
        if pov_mode == "all"
        else (pierced_count > 0)
    )


def _effective_disguise_alias(
    alias_rec: AliasRecord,
    beliefs: Sequence[ResolvedBelief],
) -> AliasRecord:
    effective_alias = alias_rec
    for b in beliefs:
        if isinstance(b.believed_value, dict) and b.believed_value.get("persona_name"):
            effective_alias = alias_rec.model_copy(
                update={"persona_name": str(b.believed_value["persona_name"])}
            )
            break
    return effective_alias


def _masked_mention(
    mention: ResolvedMention,
    alias_rec: AliasRecord,
    *,
    masked_id: str,
    real_entity_id: str,
) -> ResolvedMention:
    return ResolvedMention(
        surface_text=mention.surface_text,
        entity_id=masked_id,
        matched_via="alias",
        confidence=mention.confidence,
        matched_source="alias",
        matched_phrase=alias_rec.alias.lower(),
        alias_kind="disguise",
        lang=alias_rec.lang,
        is_masked=True,
        masked_real_entity_id=real_entity_id,
    )


def resolve_epistemic_disguises(
    *,
    raw_mentions: Sequence[ResolvedMention],
    aliases: Sequence[AliasRecord],
    alias_beliefs: Mapping[str, Sequence[ResolvedBelief]] | None = None,
    has_pov: bool = False,
    pov_mode: Literal["any", "all"] = "any",
    pov_chain_count: int = 0,
) -> tuple[list[ResolvedMention], dict[str, AliasRecord], dict[str, AliasRecord]]:
    """Resolves POV-aware disguise masking & piercing via target_type='alias' beliefs."""
    resolved: list[ResolvedMention] = []
    seen_entities: set[str] = set()
    disguise_masks: dict[str, AliasRecord] = {}
    pierced_disguises: dict[str, AliasRecord] = {}

    alias_by_key: dict[tuple[str, str], AliasRecord] = {
        (a.entity_id, a.alias.lower()): a for a in aliases if a.alias
    }
    alias_by_surface: dict[str, AliasRecord] = {
        a.alias.lower(): a for a in aliases if a.alias
    }

    ordered_mentions = sorted(
        raw_mentions,
        key=lambda m: (0 if (m.matched_via == "alias" or m.matched_source == "alias") else 1),
    )

    for m in ordered_mentions:
        alias_rec = _lookup_alias(m, alias_by_key, alias_by_surface)
        if alias_rec is not None and alias_rec.kind == "disguise":
            ent_id = alias_rec.entity_id
            if has_pov:
                subject_key = alias_subject_key(ent_id, alias_rec.alias)
                beliefs = (alias_beliefs or {}).get(subject_key, ())
                pierced = _is_disguise_pierced(
                    beliefs, pov_mode=pov_mode, pov_chain_count=pov_chain_count
                )
                if not pierced:
                    masked_id = masked_entity_id(ent_id)
                    if masked_id not in seen_entities:
                        seen_entities.add(masked_id)
                        # Allow believed_value persona_name override if present
                        disguise_masks[ent_id] = _effective_disguise_alias(alias_rec, beliefs)
                        resolved.append(
                            _masked_mention(
                                m, alias_rec, masked_id=masked_id, real_entity_id=ent_id
                            )
                        )
                    continue
            pierced_disguises[ent_id] = alias_rec

        if m.entity_id in disguise_masks:
            continue

        if m.entity_id not in seen_entities:
            seen_entities.add(m.entity_id)
            resolved.append(m)

    return resolved, disguise_masks, pierced_disguises


def _is_suppressed_for_pov(
    target_type: str,
    target_key: str,
    *,
    has_pov: bool,
    inactive_keys_by_chain: Sequence[set[tuple[str, str]]] | None,
    pov_mode: Literal["any", "all"],
) -> bool:
    if not has_pov or not inactive_keys_by_chain:
        return False
    key = (target_type, target_key)
    if pov_mode == "all":
        return any(key in chain_inactive for chain_inactive in inactive_keys_by_chain)
    return all(key in chain_inactive for chain_inactive in inactive_keys_by_chain)


def _first_order_self_ids(
    observer_chains: Sequence[Sequence[str]],
    *,
    has_pov: bool,
    is_multipov_all: bool,
) -> set[str]:
    first_order_self_ids: set[str] = set()
    if has_pov and not is_multipov_all:
        for chain in observer_chains:
            if len(chain) == 1:
                first_order_self_ids.add(chain[0])
    return first_order_self_ids


def _index_scene_beliefs(
    resolved_beliefs_by_chain: Sequence[Sequence[ResolvedBelief]],
) -> tuple[dict[str, list[ResolvedBelief]], dict[str, list[ResolvedBelief]]]:
    entity_beliefs: dict[str, list[ResolvedBelief]] = {}
    edge_beliefs: dict[str, list[ResolvedBelief]] = {}
    for chain_beliefs in resolved_beliefs_by_chain:
        for b in chain_beliefs:
            if b.target_type == "entity":
                entity_beliefs.setdefault(b.target_key, []).append(b)
            elif b.target_type == "edge":
                edge_beliefs.setdefault(b.target_key, []).append(b)
    return entity_beliefs, edge_beliefs


def _merge_state_beliefs(
    beliefs: Sequence[ResolvedBelief],
    *,
    observer_chains: Sequence[Sequence[str]],
    pov_mode: Literal["any", "all"],
) -> dict[str, Any] | None:
    dict_vals = [b.believed_value for b in beliefs if isinstance(b.believed_value, dict)]
    if not dict_vals:
        return None
    if len(observer_chains) > 1 and pov_mode == "all":
        if len(dict_vals) < len(observer_chains):
            return None
        shared: dict[str, Any] = {}
        first = dict_vals[0]
        for k, v in first.items():
            if all(k in d and d[k] == v for d in dict_vals[1:]):
                shared[k] = v
        return shared
    merged: dict[str, Any] = {}
    for d in dict_vals:
        merged.update(d)
    return merged


def _facade_pairs(
    scene_edges: Sequence[DirectedEdgeRecord],
    eff_graph: GraphPolicy,
) -> set[tuple[str, str]]:
    return {
        (edge.source_id, edge.target_id)
        for edge in scene_edges
        if edge.relation_type == eff_graph.facade_relation
    }


def _project_scene_entities(
    scene_entities: Sequence[EntityRecord],
    *,
    has_pov: bool,
    pov_mode: Literal["any", "all"],
    epistemic_default: Literal["closed", "open"],
    observer_chains: Sequence[Sequence[str]],
    inactive_keys_by_chain: Sequence[set[tuple[str, str]]] | None,
    first_order_self_ids: set[str],
    entity_beliefs: Mapping[str, list[ResolvedBelief]],
    disguise_masks: dict[str, AliasRecord],
    pierced_disguises: dict[str, AliasRecord],
    pov_known_episode_ids: set[str],
    eff_graph: GraphPolicy,
) -> list[ProjectedEntity]:
    projected_entities: list[ProjectedEntity] = []
    for ent in scene_entities:
        if _is_suppressed_for_pov(
            "entity",
            ent.entity_id,
            has_pov=has_pov,
            inactive_keys_by_chain=inactive_keys_by_chain,
            pov_mode=pov_mode,
        ):
            continue
        ent_belief_list = entity_beliefs.get(ent.entity_id, [])
        if has_pov and epistemic_default == "closed":
            # A pierced disguise alias establishes the entity's identity even when
            # the observer has no separate entity belief row.
            identity_pierced = ent.entity_id in pierced_disguises
            if not identity_pierced:
                if pov_mode == "all":
                    if len(ent_belief_list) < len(observer_chains):
                        continue
                elif not ent_belief_list:
                    continue

        ent_updates: dict[str, Any] = {}
        if ent.entity_id in pierced_disguises:
            alias_rec = pierced_disguises[ent.entity_id]
            ent_updates["disguised_as"] = alias_rec.persona_name or alias_rec.alias

        if has_pov:
            if ent.entity_id not in first_order_self_ids:
                ent_updates["private_state"] = {}
                if (
                    ent.caused_by_episode_id
                    and ent.caused_by_episode_id not in pov_known_episode_ids
                ):
                    ent_updates["caused_by_episode_id"] = None
                    ent_updates["reason"] = None
            merged_state = _merge_state_beliefs(
                ent_belief_list, observer_chains=observer_chains, pov_mode=pov_mode
            )
            if merged_state is not None:
                ent_updates["state"] = merged_state

        ent_copy = ProjectedEntity.from_record(ent)
        if ent_updates:
            ent_copy = ent_copy.model_copy(update=ent_updates)

        projected_entities.append(ent_copy)

    for real_id, alias_rec in disguise_masks.items():
        persona_label = alias_rec.persona_name or alias_rec.alias
        projected_entities.append(
            ProjectedEntity(
                entity_id=masked_entity_id(real_id),
                kind=eff_graph.masked_entity_kind,
                canonical_name=persona_label,
                state={eff_graph.entity_disguise_key: persona_label},
                is_masked=True,
                masked_real_entity_id=real_id,
            )
        )

    return projected_entities


def _project_scene_edges(
    scene_edges: Sequence[DirectedEdgeRecord],
    *,
    has_pov: bool,
    pov_mode: Literal["any", "all"],
    epistemic_default: Literal["closed", "open"],
    observer_chains: Sequence[Sequence[str]],
    inactive_keys_by_chain: Sequence[set[tuple[str, str]]] | None,
    first_order_self_ids: set[str],
    edge_beliefs: Mapping[str, list[ResolvedBelief]],
    pov_known_episode_ids: set[str],
    facade_pairs: set[tuple[str, str]],
    eff_graph: GraphPolicy,
) -> list[DirectedEdgeRecord]:
    projected_edges: list[DirectedEdgeRecord] = []
    for edge in scene_edges:
        ekey = edge_subject_key(
            edge.source_id, edge.target_id, edge.relation_type
        )
        if _is_suppressed_for_pov(
            "edge",
            ekey,
            has_pov=has_pov,
            inactive_keys_by_chain=inactive_keys_by_chain,
            pov_mode=pov_mode,
        ):
            continue
        edge_belief_list = edge_beliefs.get(ekey, [])
        if has_pov and epistemic_default == "closed":
            if pov_mode == "all":
                if len(edge_belief_list) < len(observer_chains):
                    continue
            elif not edge_belief_list:
                continue

        is_self_edge = edge.source_id in first_order_self_ids
        if (
            has_pov
            and edge.relation_type in eff_graph.edge_layer_order
            and edge.relation_type != eff_graph.facade_relation
            and not is_self_edge
            and (edge.source_id, edge.target_id) in facade_pairs
        ):
            continue

        edge_updates: dict[str, Any] = {}
        if has_pov:
            if (
                not is_self_edge
                and edge.caused_by_episode_id
                and edge.caused_by_episode_id not in pov_known_episode_ids
            ):
                edge_updates["caused_by_episode_id"] = None
                edge_updates["reason"] = None
            merged_edge_state = _merge_state_beliefs(
                edge_belief_list, observer_chains=observer_chains, pov_mode=pov_mode
            )
            if merged_edge_state is not None:
                edge_updates["state"] = merged_edge_state

        edge_copy = edge.model_copy(deep=True, update=edge_updates or None)

        projected_edges.append(edge_copy)

    return projected_edges


def project_scene_for_pov(
    *,
    scene_entities: Sequence[EntityRecord],
    scene_edges: Sequence[DirectedEdgeRecord],
    observer_chains: Sequence[Sequence[str]],
    resolved_beliefs_by_chain: Sequence[Sequence[ResolvedBelief]],
    pov_mode: Literal["any", "all"] = "any",
    epistemic_default: Literal["closed", "open"] = "open",
    pov_known_episode_ids: set[str],
    disguise_masks: dict[str, AliasRecord],
    pierced_disguises: dict[str, AliasRecord],
    graph: GraphPolicy | None = None,
    inactive_keys_by_chain: Sequence[set[tuple[str, str]]] | None = None,
) -> tuple[list[ProjectedEntity], list[DirectedEdgeRecord]]:
    """Projects scene entities and edges through unified ResolvedBelief state.

    Always returns :class:`ProjectedEntity` views, including the omniscient (no-POV)
    path where ``is_masked`` simply stays ``False``.
    """
    eff_graph = graph or GraphPolicy()
    has_pov = len(observer_chains) > 0
    is_multipov_all = len(observer_chains) > 1 and pov_mode == "all"

    # Self-visibility for private_state: only when a 1st-order observer_chain matches entity_id
    first_order_self_ids = _first_order_self_ids(
        observer_chains, has_pov=has_pov, is_multipov_all=is_multipov_all
    )
    entity_beliefs, edge_beliefs = _index_scene_beliefs(resolved_beliefs_by_chain)
    facade_pairs = _facade_pairs(scene_edges, eff_graph)

    projected_entities = _project_scene_entities(
        scene_entities,
        has_pov=has_pov,
        pov_mode=pov_mode,
        epistemic_default=epistemic_default,
        observer_chains=observer_chains,
        inactive_keys_by_chain=inactive_keys_by_chain,
        first_order_self_ids=first_order_self_ids,
        entity_beliefs=entity_beliefs,
        disguise_masks=disguise_masks,
        pierced_disguises=pierced_disguises,
        pov_known_episode_ids=pov_known_episode_ids,
        eff_graph=eff_graph,
    )
    projected_edges = _project_scene_edges(
        scene_edges,
        has_pov=has_pov,
        pov_mode=pov_mode,
        epistemic_default=epistemic_default,
        observer_chains=observer_chains,
        inactive_keys_by_chain=inactive_keys_by_chain,
        first_order_self_ids=first_order_self_ids,
        edge_beliefs=edge_beliefs,
        pov_known_episode_ids=pov_known_episode_ids,
        facade_pairs=facade_pairs,
        eff_graph=eff_graph,
    )
    return projected_entities, projected_edges
