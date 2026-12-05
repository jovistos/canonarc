from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from ..epistemics.projector import (
    EpistemicProjector,
    MentionProjection,
    ProjectedEpisode,
    ResolvedPOV,
)
from ..keys import (
    is_masked_entity_id,
    masked_entity_id,
    parse_edge_subject_key,
    unmask_entity_id,
)
from ..models import (
    AliasRecord,
    DirectedEdgeRecord,
    EntityRecord,
    EpisodeRecord,
    OmniscientView,
    POVView,
    ProjectedEntity,
    ResolvedMention,
    StepContext,
    VoiceExemplar,
)
from ..policy import EpisodicPolicy, GraphPolicy, VoicePolicy
from ..store import EpisodeQuery, ObserverFilter
from ..voice import resolve_speaker_voice_targets
from .config import RetrievalQuery, StepCoordinates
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


def _retrieve_voice_exemplars(
    runtime: EngineContext,
    *,
    timeline_id: str,
    cutoff_step: int,
    text: str,
    resolved_mentions: Sequence[ResolvedMention],
    resolved_entity_ids: set[str],
    masked_real_ids: set[str],
    projected_entities: Sequence[ProjectedEntity],
    active_edges: Sequence[DirectedEdgeRecord],
    in_scene_edges: Sequence[DirectedEdgeRecord],
    background_edges: Sequence[DirectedEdgeRecord],
    graph: GraphPolicy,
    voice: VoicePolicy,
    voice_constraints: tuple[tuple[str, str], ...],
    top_k_voice: int,
) -> list[VoiceExemplar]:
    speaker_ids = resolved_entity_ids | {masked_entity_id(rid) for rid in masked_real_ids}
    speakers = (
        [e for e in projected_entities if e.entity_id in speaker_ids]
        if speaker_ids
        else list(projected_entities)
    )
    if top_k_voice <= 0 or not speakers:
        return []

    voice_exemplars: list[VoiceExemplar] = []
    in_scene_ids = resolved_entity_ids or {e.entity_id for e in projected_entities}
    clean_query = runtime.text.strip(text)
    constraint_map = dict(voice_constraints)

    for speaker in speakers:
        is_masked_speaker = (
            speaker.is_masked or is_masked_entity_id(speaker.entity_id)
        )
        real_speaker_id = (
            speaker.masked_real_entity_id or unmask_entity_id(speaker.entity_id)
        )
        edge_pool = active_edges if is_masked_speaker else [*in_scene_edges, *background_edges]
        voice_targets = resolve_speaker_voice_targets(
            real_speaker_id=real_speaker_id,
            is_masked_speaker=is_masked_speaker,
            edges=edge_pool,
            in_scene_ids=in_scene_ids,
            resolved_mentions=resolved_mentions,
            text=text,
            graph=graph,
            voice=voice,
            voice_constraints=constraint_map,
        )

        candidates = runtime.store.voice.get_lineage(
            timeline_id, cutoff_step, real_speaker_id
        )
        disguise_persona = (
            speaker.state.get(graph.entity_disguise_key) if is_masked_speaker else None
        )
        if disguise_persona:
            persona_candidates = [
                (ex, emb)
                for ex, emb in candidates
                if ex.metadata.get(graph.exemplar_persona_key, "").lower()
                == str(disguise_persona).lower()
            ]
            if persona_candidates:
                candidates = persona_candidates

        ranked = runtime.voice_bank.rank_exemplars_for_targets(
            query_text=clean_query,
            candidates=candidates,
            targets=voice_targets,
            policy=voice,
            top_k=top_k_voice,
        )
        if is_masked_speaker:
            ranked = [
                ex.model_copy(update={"speaker_id": speaker.entity_id})
                for ex in ranked
            ]
        voice_exemplars.extend(ranked)
    return voice_exemplars


def _retrieve_episodes(
    runtime: EngineContext,
    projector: EpistemicProjector,
    *,
    step: int,
    text: str,
    projected_entities: Sequence[EntityRecord],
    projected_edges: Sequence[DirectedEdgeRecord],
    resolved_entity_ids: set[str],
    active_location_ids: set[str],
    top_k_episodes: int,
    episodic: EpisodicPolicy,
) -> tuple[list[EpisodeRecord], dict[str, ProjectedEpisode]]:
    if top_k_episodes <= 0:
        return [], {}

    pov = projector.pov
    pinned_episode_ids = {
        eid
        for eid in (
            *(ent.caused_by_episode_id for ent in projected_entities),
            *(edge.caused_by_episode_id for edge in projected_edges),
        )
        if eid
    }
    cue_entity_ids = (
        resolved_entity_ids
        if resolved_entity_ids
        else {e.entity_id for e in projected_entities}
    )
    clean_query = runtime.text.strip(text)

    candidate_limit = max(top_k_episodes * 20, 200)
    sql_cue_ids = sorted(cue_entity_ids | active_location_ids)
    candidate_episodes = runtime.store.episodes.get_lineage_candidates(
        projector.timeline_id,
        projector.cutoff_step,
        EpisodeQuery(
            limit=candidate_limit,
            observer_filter=(
                ObserverFilter(
                    observer_chains=pov.observer_chains,
                    mode=pov.pov_mode,
                )
                if pov.is_pov
                else None
            ),
            cue_entity_ids=tuple(sql_cue_ids),
            pinned_episode_ids=tuple(sorted(pinned_episode_ids)),
            query_text=clean_query,
        ),
    )
    if not candidate_episodes:
        return [], {}

    projected = projector.project_episodes(candidate_episodes)
    if not projected:
        return [], {}

    ranked = runtime.episode_ranker.rank_episodes(
        current_step=step,
        query_text=clean_query,
        candidates=projected,
        scene_entity_ids=cue_entity_ids,
        pinned_episode_ids=pinned_episode_ids,
        policy=episodic.scoring,
        top_k=top_k_episodes,
    )
    projected_by_id = {cand.episode.episode_id: cand for cand in projected}
    return ranked, projected_by_id


def _build_entity_names_map(
    runtime: EngineContext,
    *,
    timeline_id: str,
    cutoff_step: int,
    projected_entities: Sequence[EntityRecord],
    projected_related_entities: Sequence[EntityRecord],
    projected_edges: Sequence[DirectedEdgeRecord],
    projected_background_edges: Sequence[DirectedEdgeRecord],
    voice_exemplars: Sequence[VoiceExemplar],
    episodes: Sequence[EpisodeRecord],
    extra_entity_ids: Sequence[str] = (),
) -> dict[str, str]:
    entity_names: dict[str, str] = {
        e.entity_id: e.canonical_name
        for e in (*projected_entities, *projected_related_entities)
    }
    referenced_ids: set[str] = set(extra_entity_ids)
    for edge in (*projected_edges, *projected_background_edges):
        referenced_ids.add(edge.source_id)
        referenced_ids.add(edge.target_id)
    for ex in voice_exemplars:
        if ex.speaker_id:
            referenced_ids.add(ex.speaker_id)
        if ex.addressee_id:
            referenced_ids.add(ex.addressee_id)
    for ep in episodes:
        referenced_ids.update(ep.participants.keys())
        referenced_ids.update(ep.witnesses)
        if ep.location_id:
            referenced_ids.add(ep.location_id)
    for missing_id in sorted(referenced_ids - entity_names.keys()):
        if is_masked_entity_id(missing_id):
            continue
        rec = runtime.store.graph.get_entity(
            timeline_id, missing_id, cutoff_step=cutoff_step
        )
        if rec is not None:
            entity_names[missing_id] = rec.canonical_name
    return entity_names


def _collect_view_referenced_entity_ids(
    view: POVView | OmniscientView,
    pov: ResolvedPOV,
) -> list[str]:
    ids: list[str] = []
    if isinstance(view, POVView):
        ids.extend(pov.pov_chain)
        ids.extend(pov.pov_entity_ids)
        ids.extend(
            prov.informed_by
            for prov in view.episode_provenance.values()
            if prov.informed_by
        )
        return ids

    for report in view.episode_awareness.values():
        ids.extend(report.aware)
        ids.extend(report.deceived)
        ids.extend(report.forgotten)
        ids.extend(report.suppressed)
    for belief in view.epistemic_beliefs:
        ids.extend(belief.observer_chain)
        if belief.target_type == "entity":
            ids.append(belief.target_key)
        elif belief.target_type == "edge":
            parsed = parse_edge_subject_key(belief.target_key)
            if parsed is not None:
                ids.append(parsed.source_id)
                ids.append(parsed.target_id)
        for val_dict in (belief.believed_value, belief.ground_truth_value):
            if isinstance(val_dict, Mapping):
                for k, v in val_dict.items():
                    if isinstance(v, str) and v and (k == "location_id" or k.endswith("_id")):
                        ids.append(v)
    return ids


def retrieve_context_impl(
    runtime: EngineContext,
    timeline_id: str,
    step: int,
    query: RetrievalQuery,
    *,
    coordinates: StepCoordinates | None = None,
) -> StepContext:
    """Six-stage Tier 1-6 retrieval pipeline.

    1. Resolve cutoff/tier flags/POV and load active graph state.
    2. Resolve mentions (+ halo) through the epistemic projector.
    3. Partition and project the scene/background graph.
    4. Retrieve and rank Tier 5 voice exemplars.
    5. Fetch, project, and rank Tier 6 episode candidates.
    6. Build the POV/omniscient view, entity-name map, and StepContext.
    """
    tl = timeline_id
    coords = coordinates or StepCoordinates()
    graph = runtime.policy.graph
    voice = runtime.policy.voice
    episodic = runtime.policy.episodic
    cutoff_step = step if query.inclusive else (step - 1)

    has_edges = graph.has_tier(2)
    has_state = graph.has_tier(3)
    has_voice = graph.has_tier(5)
    has_episodes = graph.has_tier(6)
    eff_top_k_voice = 0 if not has_voice else (3 if query.top_k_voice is None else query.top_k_voice)
    eff_top_k_episodes = (
        0 if not has_episodes else (5 if query.top_k_episodes is None else query.top_k_episodes)
    )

    active_entities, active_aliases, active_edges = runtime.store.graph.get_active_state(
        tl,
        cutoff_step,
        edge_types=query.edge_types,
        include_edges=has_edges,
    )

    # 1. Normalize POV once; all downstream projection is driven by this object.
    pov = ResolvedPOV.from_spec(
        query.pov,
        default_visibility=runtime.policy.epistemic_default,
    )
    projector = EpistemicProjector(
        runtime.store,
        tl,
        cutoff_step,
        pov,
        graph,
        episodic,
    )

    # 2. Mentions (+ sliding-window halo) through the same projector.
    mention_projection = _resolve_mentions_with_halo(
        runtime,
        projector,
        text=query.text,
        prev_text=query.prev_text,
        explicit_mentions=query.mentions,
        active_entities=active_entities,
        active_aliases=active_aliases,
        lang=query.lang,
        allow_halo=has_edges or has_state,
    )
    resolved_mentions = mention_projection.mentions
    resolved_entity_ids = {m.entity_id for m in resolved_mentions}
    masked_real_ids = set(mention_projection.disguise_masks.keys())

    # 3. Partition scene vs. background, then project both through the POV.
    (
        scene_entities,
        neighbor_entities,
        in_scene_edges,
        background_edges,
        active_location_ids,
    ) = _partition_scene_graph(
        active_entities=active_entities,
        active_edges=active_edges,
        resolved_entity_ids=resolved_entity_ids,
        masked_real_ids=masked_real_ids,
        disguise_masks=mention_projection.disguise_masks,
        location_id=query.location_id,
        pov_root_ids=set(pov.pov_root_ids),
        fallback_on_empty_mentions=query.fallback_on_empty_mentions,
    )
    graph_projection = projector.project_graph(
        scene_entities,
        in_scene_edges,
        neighbor_entities,
        background_edges,
        disguise_masks=mention_projection.disguise_masks,
        pierced_disguises=mention_projection.pierced_disguises,
        has_episodes=has_episodes,
    )

    # 4. Tier 5 voice exemplars.
    voice_exemplars = _retrieve_voice_exemplars(
        runtime,
        timeline_id=tl,
        cutoff_step=cutoff_step,
        text=query.text,
        resolved_mentions=resolved_mentions,
        resolved_entity_ids=resolved_entity_ids,
        masked_real_ids=masked_real_ids,
        projected_entities=graph_projection.entities,
        active_edges=active_edges,
        in_scene_edges=in_scene_edges,
        background_edges=background_edges,
        graph=graph,
        voice=voice,
        voice_constraints=query.voice_constraints,
        top_k_voice=eff_top_k_voice,
    )

    # 5. Tier 6 candidates -> epistemic projection -> ranker.
    episodes, projected_by_id = _retrieve_episodes(
        runtime,
        projector,
        step=step,
        text=query.text,
        projected_entities=graph_projection.entities,
        projected_edges=graph_projection.edges,
        resolved_entity_ids=resolved_entity_ids,
        active_location_ids=active_location_ids,
        top_k_episodes=eff_top_k_episodes,
        episodic=episodic,
    )

    # 6. Orientation-specific view metadata.
    if pov.is_pov:
        include_gaps = bool(
            has_episodes
            and query.pov is not None
            and query.pov.include_epistemic_gaps
        )
        view: POVView | OmniscientView = projector.build_pov_view(
            episodes,
            projected_by_id,
            include_gaps=include_gaps,
        )
    else:
        view = projector.build_omniscient_view(active_entities, episodes)

    entity_names = _build_entity_names_map(
        runtime,
        timeline_id=tl,
        cutoff_step=cutoff_step,
        projected_entities=graph_projection.entities,
        projected_related_entities=graph_projection.related_entities,
        projected_edges=graph_projection.edges,
        projected_background_edges=graph_projection.background_edges,
        voice_exemplars=voice_exemplars,
        episodes=episodes,
        extra_entity_ids=_collect_view_referenced_entity_ids(view, pov),
    )

    return StepContext(
        timeline_id=tl,
        step=step,
        story_time=coords.story_time,
        chapter_id=coords.chapter_id,
        scene_id=coords.scene_id,
        resolved_mentions=resolved_mentions,
        entities=graph_projection.entities,
        active_edges=graph_projection.edges,
        related_entities=graph_projection.related_entities,
        background_edges=graph_projection.background_edges,
        voice_exemplars=voice_exemplars,
        episodes=episodes,
        view=view,
        entity_names=entity_names,
    )
