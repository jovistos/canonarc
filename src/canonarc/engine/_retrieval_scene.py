from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from ..epistemics.projector import (
    EpistemicProjector,
    MentionProjection,
)
from ..keys import (
    is_masked_entity_id,
    masked_entity_id,
    unmask_entity_id,
)
from ..models import AliasRecord, DirectedEdgeRecord, EntityRecord
from .runtime import EngineContext


def _resolve_mentions_with_halo(
    runtime: EngineContext,
    projector: EpistemicProjector,
    *,
    text: str,
    prev_text: str,
    explicit_mentions: Sequence[str],
    active_entities: Sequence[EntityRecord],
    active_aliases: Sequence[AliasRecord],
    lang: str | None,
    allow_halo: bool,
) -> MentionProjection:
    raw_mentions = runtime.text.resolve_mentions(
        text=text,
        explicit_mentions=explicit_mentions,
        entities=active_entities,
        aliases=active_aliases,
        lang=lang,
    )
    main = projector.project_mentions(raw_mentions, active_aliases)
    resolved_mentions = list(main.mentions)
    disguise_masks = dict(main.disguise_masks)
    pierced_disguises = dict(main.pierced_disguises)

    entity_by_id = {e.entity_id: e for e in active_entities}
    primary_char_ids = {
        m.entity_id
        for m in resolved_mentions
        if m.is_masked
        or (
            (ent := entity_by_id.get(m.entity_id)) is None
            or ent.kind == "character"
        )
    }
    if allow_halo and prev_text.strip() and len(primary_char_ids) < 2:
        halo_raw = runtime.text.resolve_mentions(
            text=prev_text,
            explicit_mentions=(),
            entities=active_entities,
            aliases=active_aliases,
            lang=lang,
        )
        halo = projector.project_mentions(halo_raw, active_aliases)
        seen_resolved_ids = {m.entity_id for m in resolved_mentions}
        for m in halo.mentions:
            real_id = m.masked_real_entity_id or unmask_entity_id(m.entity_id)
            if (
                m.entity_id in seen_resolved_ids
                or real_id in seen_resolved_ids
                or masked_entity_id(real_id) in seen_resolved_ids
            ):
                continue
            seen_resolved_ids.add(m.entity_id)
            resolved_mentions.append(m)
            if real_id in halo.disguise_masks:
                disguise_masks.setdefault(real_id, halo.disguise_masks[real_id])
        for k, v in halo.pierced_disguises.items():
            if k not in disguise_masks:
                pierced_disguises.setdefault(k, v)

    return MentionProjection(
        mentions=resolved_mentions,
        disguise_masks=disguise_masks,
        pierced_disguises=pierced_disguises,
    )


def _partition_scene_graph(
    *,
    active_entities: Sequence[EntityRecord],
    active_edges: Sequence[DirectedEdgeRecord],
    resolved_entity_ids: set[str],
    masked_real_ids: set[str],
    disguise_masks: dict[str, AliasRecord],
    location_id: str | None,
    pov_root_ids: set[str],
    fallback_on_empty_mentions: Literal["all", "pov_only", "none"],
) -> tuple[
    list[EntityRecord],
    list[EntityRecord],
    list[DirectedEdgeRecord],
    list[DirectedEdgeRecord],
    set[str],
]:
    present_entity_ids = {
        eid for eid in resolved_entity_ids if not is_masked_entity_id(eid)
    }
    active_location_ids: set[str] = set()
    if location_id is not None:
        active_location_ids.add(location_id)
    for ent in active_entities:
        if ent.entity_id in present_entity_ids and ent.kind == "location":
            active_location_ids.add(ent.entity_id)
    if active_location_ids:
        for ent in active_entities:
            if ent.entity_id in masked_real_ids:
                continue
            ent_loc = ent.state.get("location_id") or ent.base_attributes.get("location_id")
            if ent_loc in active_location_ids:
                present_entity_ids.add(ent.entity_id)

    if not present_entity_ids and not disguise_masks:
        if fallback_on_empty_mentions == "all":
            present_entity_ids = {
                e.entity_id for e in active_entities if e.entity_id not in masked_real_ids
            }
        elif fallback_on_empty_mentions == "pov_only" and pov_root_ids:
            present_entity_ids = {
                eid for eid in pov_root_ids if eid not in masked_real_ids
            }

    in_scene_edges: list[DirectedEdgeRecord] = []
    background_edges: list[DirectedEdgeRecord] = []
    neighbor_entity_ids: set[str] = set()
    for edge in active_edges:
        if edge.source_id in masked_real_ids or edge.target_id in masked_real_ids:
            continue
        src_present = edge.source_id in present_entity_ids
        tgt_present = edge.target_id in present_entity_ids
        if src_present and tgt_present:
            in_scene_edges.append(edge)
        elif src_present or tgt_present:
            background_edges.append(edge)
            if not src_present:
                neighbor_entity_ids.add(edge.source_id)
            if not tgt_present:
                neighbor_entity_ids.add(edge.target_id)

    scene_entities = [e for e in active_entities if e.entity_id in present_entity_ids]
    neighbor_entities = [e for e in active_entities if e.entity_id in neighbor_entity_ids]
    return (
        scene_entities,
        neighbor_entities,
        in_scene_edges,
        background_edges,
        active_location_ids,
    )
