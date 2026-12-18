from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from ..epistemics.projector import (
    EpistemicProjector,
    GraphProjection,
    MentionProjection,  # noqa: F401  (re-exported for backward compatibility)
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
from ._retrieval_scene import _partition_scene_graph, _resolve_mentions_with_halo
from .config import RetrievalQuery, StepCoordinates
from .runtime import EngineContext


@dataclass(frozen=True)
class _RetrievalSetup:
    """Stage 1 output: resolved policy, cutoff/tier flags, and active graph state."""

    tl: str
    step: int
    coords: StepCoordinates
    graph: GraphPolicy
    voice: VoicePolicy
    episodic: EpisodicPolicy
    cutoff_step: int
    has_edges: bool
    has_state: bool
    has_episodes: bool
    eff_top_k_voice: int
    eff_top_k_episodes: int
    active_entities: list[EntityRecord]
    active_aliases: list[AliasRecord]
    active_edges: list[DirectedEdgeRecord]
    pov: ResolvedPOV
    projector: EpistemicProjector


@dataclass(frozen=True)
class _ResolvedScene:
    """Stages 2-3 output: resolved mentions plus the projected scene graph."""

    graph_projection: GraphProjection
    resolved_mentions: list[ResolvedMention]
    resolved_entity_ids: set[str]
    masked_real_ids: set[str]
    active_location_ids: set[str]
    in_scene_edges: list[DirectedEdgeRecord]
    background_edges: list[DirectedEdgeRecord]


def _prepare_retrieval(
    runtime: EngineContext,
    timeline_id: str,
    step: int,
    query: RetrievalQuery,
    coordinates: StepCoordinates | None,
) -> _RetrievalSetup:
    """Stage 1: resolves cutoff/tier flags/POV and loads active graph state."""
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

    # Normalize POV once; all downstream projection is driven by this object.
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
    return _RetrievalSetup(
        tl=tl,
        step=step,
        coords=coords,
        graph=graph,
        voice=voice,
        episodic=episodic,
        cutoff_step=cutoff_step,
        has_edges=has_edges,
        has_state=has_state,
        has_episodes=has_episodes,
        eff_top_k_voice=eff_top_k_voice,
        eff_top_k_episodes=eff_top_k_episodes,
        active_entities=active_entities,
        active_aliases=active_aliases,
        active_edges=active_edges,
        pov=pov,
        projector=projector,
    )


def _resolve_scene(
    runtime: EngineContext,
    setup: _RetrievalSetup,
    query: RetrievalQuery,
) -> _ResolvedScene:
    """Stages 2-3: resolve mentions (+ halo), partition, and project the graph."""
    mention_projection = _resolve_mentions_with_halo(
        runtime,
        setup.projector,
        text=query.text,
        prev_text=query.prev_text,
        explicit_mentions=query.mentions,
        active_entities=setup.active_entities,
        active_aliases=setup.active_aliases,
        lang=query.lang,
        allow_halo=setup.has_edges or setup.has_state,
    )
    resolved_mentions = mention_projection.mentions
    resolved_entity_ids = {m.entity_id for m in resolved_mentions}
    masked_real_ids = set(mention_projection.disguise_masks.keys())

    (
        scene_entities,
        neighbor_entities,
        in_scene_edges,
        background_edges,
        active_location_ids,
    ) = _partition_scene_graph(
        active_entities=setup.active_entities,
        active_edges=setup.active_edges,
        resolved_entity_ids=resolved_entity_ids,
        masked_real_ids=masked_real_ids,
        disguise_masks=mention_projection.disguise_masks,
        location_id=query.location_id,
        pov_root_ids=set(setup.pov.pov_root_ids),
        fallback_on_empty_mentions=query.fallback_on_empty_mentions,
    )
    graph_projection = setup.projector.project_graph(
        scene_entities,
        in_scene_edges,
        neighbor_entities,
        background_edges,
        disguise_masks=mention_projection.disguise_masks,
        pierced_disguises=mention_projection.pierced_disguises,
        has_episodes=setup.has_episodes,
    )
    return _ResolvedScene(
        graph_projection=graph_projection,
        resolved_mentions=resolved_mentions,
        resolved_entity_ids=resolved_entity_ids,
        masked_real_ids=masked_real_ids,
        active_location_ids=active_location_ids,
        in_scene_edges=in_scene_edges,
        background_edges=background_edges,
    )


def _retrieve_scene_voice(
    runtime: EngineContext,
    setup: _RetrievalSetup,
    scene: _ResolvedScene,
    query: RetrievalQuery,
) -> list[VoiceExemplar]:
    """Stage 4: ranks Tier 5 voice exemplars for the resolved scene."""
    return _retrieve_voice_exemplars(
        runtime,
        timeline_id=setup.tl,
        cutoff_step=setup.cutoff_step,
        text=query.text,
        resolved_mentions=scene.resolved_mentions,
        resolved_entity_ids=scene.resolved_entity_ids,
        masked_real_ids=scene.masked_real_ids,
        projected_entities=scene.graph_projection.entities,
        active_edges=setup.active_edges,
        in_scene_edges=scene.in_scene_edges,
        background_edges=scene.background_edges,
        graph=setup.graph,
        voice=setup.voice,
        voice_constraints=query.voice_constraints,
        voice_speakers=query.voice_speakers,
        pov_root_ids=setup.pov.pov_root_ids,
        top_k_voice=setup.eff_top_k_voice,
        skip_semantic_scoring=query.skip_semantic_scoring,
    )


def _retrieve_scene_episodes(
    runtime: EngineContext,
    setup: _RetrievalSetup,
    scene: _ResolvedScene,
    query: RetrievalQuery,
) -> tuple[list[EpisodeRecord], dict[str, ProjectedEpisode]]:
    """Stage 5: fetches, projects, and ranks Tier 6 episode candidates."""
    return _retrieve_episodes(
        runtime,
        setup.projector,
        step=setup.step,
        text=query.text,
        projected_entities=scene.graph_projection.entities,
        projected_edges=scene.graph_projection.edges,
        resolved_entity_ids=scene.resolved_entity_ids,
        active_location_ids=scene.active_location_ids,
        top_k_episodes=setup.eff_top_k_episodes,
        episodic=setup.episodic,
        skip_semantic_scoring=query.skip_semantic_scoring,
    )


def _build_orientation_view(
    setup: _RetrievalSetup,
    query: RetrievalQuery,
    episodes: Sequence[EpisodeRecord],
    projected_by_id: dict[str, ProjectedEpisode],
) -> POVView | OmniscientView:
    """Stage 6: builds the orientation-specific view metadata."""
    if setup.pov.is_pov:
        include_gaps = bool(
            setup.has_episodes
            and query.pov is not None
            and query.pov.include_epistemic_gaps
        )
        return setup.projector.build_pov_view(
            episodes,
            projected_by_id,
            include_gaps=include_gaps,
        )
    return setup.projector.build_omniscient_view(setup.active_entities, episodes)


def _build_step_context(
    runtime: EngineContext,
    setup: _RetrievalSetup,
    scene: _ResolvedScene,
    voice_exemplars: list[VoiceExemplar],
    episodes: list[EpisodeRecord],
    view: POVView | OmniscientView,
) -> StepContext:
    """Stage 6: builds the entity-name map and final StepContext."""
    graph_projection = scene.graph_projection
    entity_names = _build_entity_names_map(
        runtime,
        timeline_id=setup.tl,
        cutoff_step=setup.cutoff_step,
        projected_entities=graph_projection.entities,
        projected_related_entities=graph_projection.related_entities,
        projected_edges=graph_projection.edges,
        projected_background_edges=graph_projection.background_edges,
        voice_exemplars=voice_exemplars,
        episodes=episodes,
        extra_entity_ids=_collect_view_referenced_entity_ids(view, setup.pov),
    )

    return StepContext(
        timeline_id=setup.tl,
        step=setup.step,
        story_time=setup.coords.story_time,
        chapter_id=setup.coords.chapter_id,
        scene_id=setup.coords.scene_id,
        resolved_mentions=scene.resolved_mentions,
        entities=graph_projection.entities,
        active_edges=graph_projection.edges,
        related_entities=graph_projection.related_entities,
        background_edges=graph_projection.background_edges,
        voice_exemplars=voice_exemplars,
        episodes=episodes,
        view=view,
        entity_names=entity_names,
    )


def _filter_persona_candidates(
    candidates: list[tuple[VoiceExemplar, bytes]],
    *,
    speaker: ProjectedEntity,
    graph: GraphPolicy,
    is_masked_speaker: bool,
) -> list[tuple[VoiceExemplar, bytes]]:
    """Restricts a masked speaker's candidates to its disguise persona."""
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
            return persona_candidates
    return candidates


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
    voice_speakers: tuple[str, ...] | Literal["pov_only"] | None = None,
    pov_root_ids: frozenset[str] = frozenset(),
    skip_semantic_scoring: bool = False,
) -> list[VoiceExemplar]:
    if voice_speakers == "pov_only":
        target_speaker_ids: set[str] | None = set(pov_root_ids)
    elif voice_speakers is not None:
        target_speaker_ids = {sid for sid in voice_speakers if sid}
    else:
        target_speaker_ids = None

    if target_speaker_ids is not None:
        speakers = [
            e
            for e in projected_entities
            if e.entity_id in target_speaker_ids
            or (
                e.masked_real_entity_id is not None
                and e.masked_real_entity_id in target_speaker_ids
            )
        ]
    else:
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
    clean_query = "" if skip_semantic_scoring else runtime.text.strip(text)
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
        candidates = _filter_persona_candidates(
            candidates,
            speaker=speaker,
            graph=graph,
            is_masked_speaker=is_masked_speaker,
        )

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
    skip_semantic_scoring: bool = False,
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
                    observer_chains=pov.resolution_chains,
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
        query_text="" if skip_semantic_scoring else clean_query,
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
    setup = _prepare_retrieval(runtime, timeline_id, step, query, coordinates)

    # 2-3. Mentions (+ sliding-window halo), scene partition, and POV projection.
    scene = _resolve_scene(runtime, setup, query)

    # 4. Tier 5 voice exemplars.
    voice_exemplars = _retrieve_scene_voice(runtime, setup, scene, query)

    # 5. Tier 6 candidates -> epistemic projection -> ranker.
    episodes, projected_by_id = _retrieve_scene_episodes(runtime, setup, scene, query)

    # 6. Orientation-specific view metadata.
    view = _build_orientation_view(setup, query, episodes, projected_by_id)

    return _build_step_context(
        runtime, setup, scene, voice_exemplars, episodes, view
    )
