from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

from ..episodic import DEFAULT_EPISODIC_POLICY
from ..models import (
    AliasRecord,
    DirectedEdgeRecord,
    EntityRecord,
    EpisodeEpistemicMeta,
    EpisodeGap,
    EpisodeRecord,
    EpistemicSource,
    GapRecapRef,
    RecapCompleteness,
    ResolvedBelief,
    ResolvedMention,
    StepContext,
    TargetAwarenessReport,
    VoiceExemplar,
    extract_episode_override_summary,
)
from ..presets import SchemaPolicy
from ..store.protocols import fetch_active_graph_state
from .epistemics import (
    collect_omniscient_beliefs,
    project_scene_for_pov,
    query_awareness,
    resolve_epistemic_disguises,
    resolve_pov,
    resolve_speaker_voice_targets,
)

if TYPE_CHECKING:
    from .core import CanonArcEngine


def _resolve_mentions_with_halo(
    engine: CanonArcEngine,
    *,
    text: str,
    prev_text: str,
    explicit_mentions: Sequence[str],
    active_entities: Sequence[EntityRecord],
    active_aliases: Sequence[AliasRecord],
    alias_beliefs: dict[str, list[ResolvedBelief]],
    has_pov: bool,
    pov_mode: Literal["any", "all"],
    pov_chain_count: int,
    lang: str | None,
    allow_halo: bool,
) -> tuple[list[ResolvedMention], dict[str, AliasRecord], dict[str, AliasRecord]]:
    raw_mentions = engine._resolve_mentions(
        text=text,
        explicit_mentions=explicit_mentions,
        entities=active_entities,
        aliases=active_aliases,
        lang=lang,
    )
    resolved_mentions, disguise_masks, pierced_disguises = resolve_epistemic_disguises(
        raw_mentions=raw_mentions,
        aliases=active_aliases,
        alias_beliefs=alias_beliefs,
        has_pov=has_pov,
        pov_mode=pov_mode,
        pov_chain_count=pov_chain_count,
    )

    entity_by_id = {e.entity_id: e for e in active_entities}
    primary_char_ids = {
        m.entity_id
        for m in resolved_mentions
        if m.entity_id.startswith("masked:")
        or ((ent := entity_by_id.get(m.entity_id)) is None or ent.kind == "character")
    }
    if allow_halo and prev_text.strip() and len(primary_char_ids) < 2:
        halo_raw = engine._resolve_mentions(
            text=prev_text,
            explicit_mentions=(),
            entities=active_entities,
            aliases=active_aliases,
            lang=lang,
        )
        halo_mentions, halo_masks, halo_pierced = resolve_epistemic_disguises(
            raw_mentions=halo_raw,
            aliases=active_aliases,
            alias_beliefs=alias_beliefs,
            has_pov=has_pov,
            pov_mode=pov_mode,
            pov_chain_count=pov_chain_count,
        )
        seen_resolved_ids = {m.entity_id for m in resolved_mentions}
        for m in halo_mentions:
            real_id = m.entity_id.removeprefix("masked:")
            if (
                m.entity_id in seen_resolved_ids
                or real_id in seen_resolved_ids
                or f"masked:{real_id}" in seen_resolved_ids
            ):
                continue
            seen_resolved_ids.add(m.entity_id)
            resolved_mentions.append(m)
            if real_id in halo_masks:
                disguise_masks.setdefault(real_id, halo_masks[real_id])
        for k, v in halo_pierced.items():
            if k not in disguise_masks:
                pierced_disguises.setdefault(k, v)

    return resolved_mentions, disguise_masks, pierced_disguises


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
        eid for eid in resolved_entity_ids if not eid.startswith("masked:")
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


def _fetch_pov_known_episode_ids(
    engine: CanonArcEngine,
    *,
    timeline_id: str,
    cutoff_step: int,
    pov_entity_ids: Sequence[str] | None,
    pov_chain: Sequence[str] | None,
    pov_mode: Literal["any", "all"],
    scene_entities: Sequence[EntityRecord],
    neighbor_entities: Sequence[EntityRecord],
    in_scene_edges: Sequence[DirectedEdgeRecord],
    background_edges: Sequence[DirectedEdgeRecord],
) -> set[str]:
    provenance_ep_ids = {
        eid
        for eid in (
            *(e.caused_by_episode_id for e in scene_entities),
            *(e.caused_by_episode_id for e in neighbor_entities),
            *(e.caused_by_episode_id for e in in_scene_edges),
            *(e.caused_by_episode_id for e in background_edges),
        )
        if eid
    }
    if not provenance_ep_ids:
        return set()

    get_known_fn = getattr(engine.store, "get_known_episode_ids", None)
    if callable(get_known_fn):
        return get_known_fn(
            timeline_id,
            cutoff_step,
            pov_entity_ids or (),
            pov_chain=pov_chain,
            pov_mode=pov_mode,
            episode_ids=sorted(provenance_ep_ids),
        )
    return set()


def _retrieve_voice_exemplars(
    engine: CanonArcEngine,
    *,
    timeline_id: str,
    cutoff_step: int,
    text: str,
    resolved_mentions: Sequence[ResolvedMention],
    resolved_entity_ids: set[str],
    masked_real_ids: set[str],
    projected_entities: Sequence[EntityRecord],
    active_edges: Sequence[DirectedEdgeRecord],
    in_scene_edges: Sequence[DirectedEdgeRecord],
    background_edges: Sequence[DirectedEdgeRecord],
    policy: SchemaPolicy,
    voice_constraints: dict[str, str] | None,
    top_k_voice: int,
) -> list[VoiceExemplar]:
    speaker_ids = resolved_entity_ids | {f"masked:{rid}" for rid in masked_real_ids}
    speakers = (
        [e for e in projected_entities if e.entity_id in speaker_ids]
        if speaker_ids
        else list(projected_entities)
    )
    if top_k_voice <= 0 or not speakers:
        return []

    voice_exemplars: list[VoiceExemplar] = []
    in_scene_ids = resolved_entity_ids or {e.entity_id for e in projected_entities}
    clean_query = engine._strip_text(text)

    for speaker in speakers:
        is_masked_speaker = speaker.entity_id.startswith("masked:")
        real_speaker_id = (
            speaker.entity_id.removeprefix("masked:")
            if is_masked_speaker
            else speaker.entity_id
        )
        edge_pool = active_edges if is_masked_speaker else [*in_scene_edges, *background_edges]
        voice_targets = resolve_speaker_voice_targets(
            real_speaker_id=real_speaker_id,
            is_masked_speaker=is_masked_speaker,
            edges=edge_pool,
            in_scene_ids=in_scene_ids,
            resolved_mentions=resolved_mentions,
            text=text,
            policy=policy,
            voice_constraints=voice_constraints,
        )

        candidates = engine.store.get_lineage_voice_exemplars(
            timeline_id, cutoff_step, real_speaker_id
        )
        disguise_persona = (
            speaker.state.get(policy.entity_disguise_key) if is_masked_speaker else None
        )
        if disguise_persona:
            persona_candidates = [
                (ex, emb)
                for ex, emb in candidates
                if ex.metadata.get(policy.exemplar_persona_key, "").lower()
                == str(disguise_persona).lower()
            ]
            if persona_candidates:
                candidates = persona_candidates

        ranked = engine.voice_bank.rank_exemplars_for_targets(
            query_text=clean_query,
            candidates=candidates,
            targets=voice_targets,
            policy=policy,
            top_k=top_k_voice,
        )
        if is_masked_speaker:
            ranked = [
                ex.model_copy(update={"speaker_id": speaker.entity_id})
                for ex in ranked
            ]
        voice_exemplars.extend(ranked)
    return voice_exemplars


def _extract_common_knowledge_episode_ids(
    episodes: Sequence[EpisodeRecord],
    episode_beliefs: dict[str, list[dict[str, Any]]] | None,
    *,
    observer_chains: Sequence[Sequence[str]],
    pov_chain: Sequence[str] | None,
    pov_mode: Literal["any", "all"],
) -> list[str]:
    """Identifies returned episodes backed by active group/public (common-knowledge) beliefs."""
    if not episodes or not episode_beliefs or not observer_chains:
        return []

    common_ids: list[str] = []
    for ep in episodes:
        beliefs = episode_beliefs.get(ep.episode_id)
        if not beliefs:
            continue
        active_ck = [
            b
            for b in beliefs
            if b.get("scope") in ("group", "public")
            and b.get("status", "active") == "active"
        ]
        if not active_ck:
            continue

        if pov_chain or len(observer_chains) == 1 or pov_mode == "any":
            common_ids.append(ep.episode_id)
            continue

        # Multi-entity pov_mode="all": require a shared public belief or a shared group belief ID
        # covering every queried chain.
        if any(b.get("scope") == "public" for b in active_ck):
            common_ids.append(ep.episode_id)
            continue

        group_ids_by_chain: dict[tuple[str, ...], set[Any]] = {}
        for b in active_ck:
            if b.get("scope") != "group":
                continue
            qchain = tuple(b.get("queried_chain") or ())
            if qchain:
                group_ids_by_chain.setdefault(qchain, set()).add(b.get("id"))
        required_chains = [tuple(c) for c in observer_chains]
        if all(c in group_ids_by_chain for c in required_chains):
            shared_group_ids = set.intersection(*(group_ids_by_chain[c] for c in required_chains))
            if shared_group_ids:
                common_ids.append(ep.episode_id)

    return common_ids


def _extract_recap_completeness(metadata: Any) -> RecapCompleteness | None:
    if isinstance(metadata, Mapping):
        raw = metadata.get("recap_completeness")
        if isinstance(raw, str):
            norm = raw.strip().lower()
            if norm == "full":
                return "full"
            if norm == "partial":
                return "partial"
    return None


def _merge_recap_completeness(
    values: Sequence[RecapCompleteness | None],
) -> RecapCompleteness | None:
    if "full" in values:
        return "full"
    if "partial" in values:
        return "partial"
    return None


def _extract_episode_provenance(
    episodes: Sequence[EpisodeRecord],
    episode_beliefs: dict[str, list[dict[str, Any]]] | None,
    *,
    common_knowledge_episode_ids: Sequence[str],
    pov_mode: Literal["any", "all"],
) -> dict[str, EpisodeEpistemicMeta]:
    """Derives POV-relative epistemic provenance (direct witnessing vs. secondhand testimony)
    for each returned episode from its active belief rows."""
    if not episodes or not episode_beliefs:
        return {}

    ck_set = set(common_knowledge_episode_ids)
    provenance: dict[str, EpisodeEpistemicMeta] = {}

    for ep in episodes:
        beliefs = episode_beliefs.get(ep.episode_id)
        if not beliefs:
            continue

        classified: list[tuple[dict[str, Any], str | None, bool, EpistemicSource, int]] = []
        for b in beliefs:
            ov_summary = extract_episode_override_summary(
                b.get("believed_payload"), b.get("metadata")
            )
            ov_deceptive = bool(b.get("is_deceptive", False))
            src: EpistemicSource = b.get("source") or "perception"
            fstep = int(b.get("step", ep.step))
            classified.append((b, ov_summary, ov_deceptive, src, fstep))

        deceptive_items = [c for c in classified if c[1] is not None and c[2]]
        if len(deceptive_items) == len(classified):
            chosen_b, _, _, chosen_src, chosen_step = deceptive_items[0]
            meta = chosen_b.get("metadata")
            informed_by = (
                str(meta.get("informed_by") or meta.get("speaker_id"))
                if isinstance(meta, Mapping)
                and (meta.get("informed_by") or meta.get("speaker_id"))
                else None
            )
            completeness = _merge_recap_completeness(
                [_extract_recap_completeness(c[0].get("metadata")) for c in deceptive_items]
            )
            provenance[ep.episode_id] = EpisodeEpistemicMeta(
                source=chosen_src,
                formed_at_step=chosen_step,
                is_direct_witness=False,
                is_relayed_summary=True,
                is_deceived=True,
                is_common_knowledge=ep.episode_id in ck_set,
                informed_by=informed_by,
                recap_completeness=completeness,
            )
            continue

        non_deceptive = [c for c in classified if not (c[1] is not None and c[2])]
        direct_items = [c for c in non_deceptive if c[3] == "perception" and c[1] is None]
        secondhand_items = [
            c for c in non_deceptive if not (c[3] == "perception" and c[1] is None)
        ]

        use_secondhand = (
            bool(secondhand_items)
            if pov_mode == "all"
            else (not direct_items and bool(secondhand_items))
        )

        if use_secondhand:
            relayed_items = [c for c in secondhand_items if c[1] is not None]
            chosen_b, ov_summary, _, chosen_src, _ = (
                relayed_items[0] if relayed_items else secondhand_items[0]
            )
            formed_step = max(c[4] for c in secondhand_items)
            meta = chosen_b.get("metadata")
            informed_by = (
                str(meta.get("informed_by") or meta.get("speaker_id"))
                if isinstance(meta, Mapping)
                and (meta.get("informed_by") or meta.get("speaker_id"))
                else None
            )
            completeness = _merge_recap_completeness(
                [_extract_recap_completeness(c[0].get("metadata")) for c in secondhand_items]
            )
            provenance[ep.episode_id] = EpisodeEpistemicMeta(
                source=chosen_src,
                formed_at_step=formed_step,
                is_direct_witness=False,
                is_relayed_summary=ov_summary is not None,
                is_deceived=False,
                is_common_knowledge=ep.episode_id in ck_set,
                informed_by=informed_by,
                recap_completeness=completeness,
            )
        else:
            formed_step = (
                min(c[4] for c in direct_items) if direct_items else ep.step
            )
            provenance[ep.episode_id] = EpisodeEpistemicMeta(
                source="perception",
                formed_at_step=formed_step,
                is_direct_witness=True,
                is_relayed_summary=False,
                is_deceived=False,
                is_common_knowledge=ep.episode_id in ck_set,
                informed_by=None,
            )

    return provenance


def _compute_episode_gaps(
    engine: CanonArcEngine,
    *,
    timeline_id: str,
    cutoff_step: int,
    pov_entity_ids: Sequence[str] | None,
    pov_chain: Sequence[str] | None,
    observer_chains: Sequence[Sequence[str]],
    pov_mode: Literal["any", "all"],
) -> list[EpisodeGap]:
    """Computes non-leaking step-range gaps by comparing all lineage episode steps up to
    ``cutoff_step`` against POV-accessible episode steps prior to ``top_k_episodes`` truncation.
    """
    if cutoff_step < 0 or not observer_chains:
        return []

    all_lineage = engine.store.get_lineage_episodes(timeline_id, cutoff_step)
    if not all_lineage:
        return []

    all_steps = sorted({ep.step for ep, _ in all_lineage})
    if not all_steps:
        return []

    all_episodes = [ep for ep, _ in all_lineage]
    provenance_by_ep: dict[str, EpisodeEpistemicMeta] = {}
    get_ep_beliefs_fn = getattr(engine.store, "get_known_episode_beliefs", None)
    if callable(get_ep_beliefs_fn):
        beliefs_by_ep = get_ep_beliefs_fn(
            timeline_id,
            cutoff_step,
            observer_chains,
            pov_mode=pov_mode,
            episode_ids=[ep.episode_id for ep in all_episodes],
        )
        provenance_by_ep = _extract_episode_provenance(
            all_episodes,
            beliefs_by_ep,
            common_knowledge_episode_ids=(),
            pov_mode=pov_mode,
        )
        accessible_steps = {
            ep.step
            for ep in all_episodes
            if (prov := provenance_by_ep.get(ep.episode_id)) is not None
            and prov.is_direct_witness
        }
    else:
        try:
            pov_lineage = engine.store.get_lineage_episodes(
                timeline_id,
                cutoff_step,
                limit=None,
                pov_entity_ids=pov_entity_ids if not pov_chain else None,
                pov_chain=pov_chain,
                pov_mode=pov_mode,
            )
        except TypeError:
            pov_lineage = all_lineage
        accessible_steps = {ep.step for ep, _ in pov_lineage}

    def _build_gap(start: int, end: int, count: int) -> EpisodeGap:
        reported: list[GapRecapRef] = []
        if provenance_by_ep:
            for ep in all_episodes:
                if not (start <= ep.step <= end):
                    continue
                prov = provenance_by_ep.get(ep.episode_id)
                if prov is None or prov.is_direct_witness:
                    continue
                reported.append(
                    GapRecapRef(
                        episode_id=ep.episode_id,
                        episode_step=ep.step,
                        reported_at_step=prov.formed_at_step,
                        source=prov.source,
                        completeness=prov.recap_completeness,
                    )
                )
            reported.sort(
                key=lambda r: (r.reported_at_step, r.episode_step, r.episode_id)
            )
        return EpisodeGap(
            start_step=start,
            end_step=end,
            count=count,
            reported_episodes=reported,
        )

    gaps: list[EpisodeGap] = []
    gap_start: int | None = None
    gap_end: int | None = None
    gap_count = 0
    for s in all_steps:
        if s not in accessible_steps:
            if gap_start is None:
                gap_start = s
            gap_end = s
            gap_count += 1
        else:
            if gap_start is not None and gap_end is not None:
                gaps.append(_build_gap(gap_start, gap_end, gap_count))
                gap_start = None
                gap_end = None
                gap_count = 0
    if gap_start is not None and gap_end is not None:
        gaps.append(_build_gap(gap_start, gap_end, gap_count))
    return gaps


def _retrieve_episodes(
    engine: CanonArcEngine,
    *,
    timeline_id: str,
    step: int,
    cutoff_step: int,
    text: str,
    projected_entities: Sequence[EntityRecord],
    projected_edges: Sequence[DirectedEdgeRecord],
    resolved_entity_ids: set[str],
    active_location_ids: set[str],
    pov_entity_ids: Sequence[str] | None,
    pov_chain: Sequence[str] | None,
    observer_chains: Sequence[Sequence[str]],
    pov_mode: Literal["any", "all"],
    policy: SchemaPolicy,
    top_k_episodes: int,
) -> tuple[list[EpisodeRecord], list[str], dict[str, EpisodeEpistemicMeta]]:
    if top_k_episodes <= 0:
        return [], [], {}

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
    clean_query = engine._strip_text(text)

    candidate_limit = max(top_k_episodes * 20, 200)
    sql_cue_ids = sorted(cue_entity_ids | active_location_ids)
    try:
        candidate_episodes = engine.store.get_lineage_episodes(
            timeline_id,
            cutoff_step,
            limit=candidate_limit,
            pov_entity_ids=pov_entity_ids if not pov_chain else None,
            pov_chain=pov_chain,
            pov_mode=pov_mode,
            cue_entity_ids=sql_cue_ids,
            pinned_episode_ids=sorted(pinned_episode_ids),
            query_text=clean_query,
        )
    except TypeError:
        candidate_episodes = engine.store.get_lineage_episodes(timeline_id, cutoff_step)

    if not candidate_episodes:
        return [], [], {}

    episode_beliefs: dict[str, list[dict[str, Any]]] | None = None
    if observer_chains:
        get_ep_beliefs_fn = getattr(engine.store, "get_known_episode_beliefs", None)
        if callable(get_ep_beliefs_fn):
            episode_beliefs = get_ep_beliefs_fn(
                timeline_id,
                cutoff_step,
                observer_chains,
                pov_mode=pov_mode,
                episode_ids=[ep.episode_id for ep, _ in candidate_episodes],
            )

    episodic_policy = getattr(policy, "episodic_policy", DEFAULT_EPISODIC_POLICY)
    ranked = engine.voice_bank.rank_episodes(
        current_step=step,
        query_text=clean_query,
        candidates=candidate_episodes,
        scene_entity_ids=cue_entity_ids,
        pinned_episode_ids=pinned_episode_ids,
        pov_entity_ids=pov_entity_ids,
        pov_chain=pov_chain,
        pov_mode=pov_mode,
        episode_beliefs=episode_beliefs,
        policy=episodic_policy,
        top_k=top_k_episodes,
    )
    common_knowledge_ids = _extract_common_knowledge_episode_ids(
        ranked,
        episode_beliefs,
        observer_chains=observer_chains,
        pov_chain=pov_chain,
        pov_mode=pov_mode,
    )
    episode_provenance = _extract_episode_provenance(
        ranked,
        episode_beliefs,
        common_knowledge_episode_ids=common_knowledge_ids,
        pov_mode=pov_mode,
    )
    return ranked, common_knowledge_ids, episode_provenance


def _build_entity_names_map(
    engine: CanonArcEngine,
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
        if missing_id.startswith("masked:"):
            continue
        rec = engine.store.get_active_entity(
            missing_id, timeline_id=timeline_id, cutoff_step=cutoff_step
        )
        if rec is not None:
            entity_names[missing_id] = rec.canonical_name
    return entity_names


def retrieve_context_impl(
    engine: CanonArcEngine,
    step: int,
    *,
    text: str = "",
    prev_text: str = "",
    mentions: Sequence[str] = (),
    top_k_voice: int | None = None,
    top_k_episodes: int | None = None,
    pov_entity_ids: Sequence[str] | None = None,
    pov_chain: Sequence[str] | None = None,
    pov_mode: Literal["any", "all"] = "any",
    epistemic_default: Literal["closed", "open"] | None = None,
    edge_types: Sequence[str] | None = None,
    location_id: str | None = None,
    inclusive: bool = False,
    timeline_id: str | None = None,
    fallback_on_empty_mentions: Literal["all", "pov_only", "none"] = "pov_only",
    story_time: float | str | None = None,
    chapter_id: str | None = None,
    scene_id: str | None = None,
    voice_constraints: dict[str, str] | None = None,
    lang: str | None = None,
    include_epistemic_gaps: bool = False,
) -> StepContext:
    tl = timeline_id or engine.active_timeline
    policy = engine._policy
    cutoff_step = step if inclusive else (step - 1)
    eff_default: Literal["closed", "open"] = (
        epistemic_default if epistemic_default is not None else engine.epistemic_default
    )

    has_edges = policy.has_tier(2)
    has_state = policy.has_tier(3)
    has_voice = policy.has_tier(5)
    has_episodes = policy.has_tier(6)
    eff_top_k_voice = 0 if not has_voice else (3 if top_k_voice is None else top_k_voice)
    eff_top_k_episodes = 0 if not has_episodes else (5 if top_k_episodes is None else top_k_episodes)

    active_entities, active_aliases, active_edges = fetch_active_graph_state(
        engine.store,
        tl,
        cutoff_step,
        edge_types=edge_types,
        include_edges=has_edges,
    )

    clean_pov_chain = [c.strip() for c in (pov_chain or ()) if isinstance(c, str) and c.strip()]
    clean_pov_entity_ids: list[str] = []
    if clean_pov_chain:
        observer_chains: list[list[str]] = [clean_pov_chain]
        eff_pov_mode: Literal["any", "all"] = "all"
        pov_root_ids = {clean_pov_chain[0]}
    elif pov_entity_ids:
        clean_pov_entity_ids = [
            pid.strip() for pid in pov_entity_ids if isinstance(pid, str) and pid.strip()
        ]
        observer_chains = [[pid] for pid in clean_pov_entity_ids]
        eff_pov_mode = pov_mode
        pov_root_ids = set(clean_pov_entity_ids)
    else:
        observer_chains = []
        eff_pov_mode = pov_mode
        pov_root_ids = set()

    has_pov = len(observer_chains) > 0
    resolved_beliefs_by_chain: list[list[ResolvedBelief]] = []
    inactive_keys_by_chain: list[set[tuple[str, str]]] = []
    alias_beliefs: dict[str, list[ResolvedBelief]] = {}
    if has_pov:
        for chain in observer_chains:
            chain_beliefs = resolve_pov(
                engine.store,
                tl,
                cutoff_step,
                chain,
                epistemic_default=eff_default,
            )
            resolved_beliefs_by_chain.append(chain_beliefs)
            all_latest = engine.store.get_active_beliefs(
                tl, cutoff_step, chain, include_inactive=True
            )
            inactive_keys_by_chain.append(
                {
                    (str(b["target_type"]), str(b["target_key"]))
                    for b in all_latest
                    if b["status"] != "active"
                }
            )
            for b in chain_beliefs:
                if b.target_type == "alias":
                    alias_beliefs.setdefault(b.target_key, []).append(b)

    resolved_mentions, disguise_masks, pierced_disguises = _resolve_mentions_with_halo(
        engine,
        text=text,
        prev_text=prev_text,
        explicit_mentions=mentions,
        active_entities=active_entities,
        active_aliases=active_aliases,
        alias_beliefs=alias_beliefs,
        has_pov=has_pov,
        pov_mode=eff_pov_mode,
        pov_chain_count=len(observer_chains),
        lang=lang,
        allow_halo=has_edges or has_state,
    )

    resolved_entity_ids = {m.entity_id for m in resolved_mentions}
    masked_real_ids = set(disguise_masks.keys())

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
        disguise_masks=disguise_masks,
        location_id=location_id,
        pov_root_ids=pov_root_ids,
        fallback_on_empty_mentions=fallback_on_empty_mentions,
    )

    pov_known_episode_ids: set[str] = set()
    if has_pov and has_episodes:
        pov_known_episode_ids = _fetch_pov_known_episode_ids(
            engine,
            timeline_id=tl,
            cutoff_step=cutoff_step,
            pov_entity_ids=pov_entity_ids if not clean_pov_chain else None,
            pov_chain=clean_pov_chain or None,
            pov_mode=eff_pov_mode,
            scene_entities=scene_entities,
            neighbor_entities=neighbor_entities,
            in_scene_edges=in_scene_edges,
            background_edges=background_edges,
        )

    projected_entities, projected_edges = project_scene_for_pov(
        scene_entities=scene_entities,
        scene_edges=in_scene_edges,
        observer_chains=observer_chains,
        resolved_beliefs_by_chain=resolved_beliefs_by_chain,
        pov_mode=eff_pov_mode,
        epistemic_default=eff_default,
        pov_known_episode_ids=pov_known_episode_ids,
        disguise_masks=disguise_masks,
        pierced_disguises=pierced_disguises,
        policy=policy,
        inactive_keys_by_chain=inactive_keys_by_chain,
    )
    projected_related_entities, projected_background_edges = project_scene_for_pov(
        scene_entities=neighbor_entities,
        scene_edges=background_edges,
        observer_chains=observer_chains,
        resolved_beliefs_by_chain=resolved_beliefs_by_chain,
        pov_mode=eff_pov_mode,
        epistemic_default=eff_default,
        pov_known_episode_ids=pov_known_episode_ids,
        disguise_masks={},
        pierced_disguises=pierced_disguises,
        policy=policy,
        inactive_keys_by_chain=inactive_keys_by_chain,
    )

    voice_exemplars = _retrieve_voice_exemplars(
        engine,
        timeline_id=tl,
        cutoff_step=cutoff_step,
        text=text,
        resolved_mentions=resolved_mentions,
        resolved_entity_ids=resolved_entity_ids,
        masked_real_ids=masked_real_ids,
        projected_entities=projected_entities,
        active_edges=active_edges,
        in_scene_edges=in_scene_edges,
        background_edges=background_edges,
        policy=policy,
        voice_constraints=voice_constraints,
        top_k_voice=eff_top_k_voice,
    )

    episodes, common_knowledge_episode_ids, episode_provenance = _retrieve_episodes(
        engine,
        timeline_id=tl,
        step=step,
        cutoff_step=cutoff_step,
        text=text,
        projected_entities=projected_entities,
        projected_edges=projected_edges,
        resolved_entity_ids=resolved_entity_ids,
        active_location_ids=active_location_ids,
        pov_entity_ids=clean_pov_entity_ids if (clean_pov_entity_ids and not clean_pov_chain) else None,
        pov_chain=clean_pov_chain or None,
        observer_chains=observer_chains,
        pov_mode=eff_pov_mode,
        policy=policy,
        top_k_episodes=eff_top_k_episodes,
    )

    episode_awareness: dict[str, TargetAwarenessReport] = {}
    if not has_pov and episodes and callable(getattr(engine.store, "get_target_observers", None)):
        candidate_observers = [
            e.entity_id for e in active_entities if e.kind in ("character", "agent")
        ]
        for ep in episodes:
            episode_awareness[ep.episode_id] = query_awareness(
                engine.store,
                tl,
                cutoff_step,
                "episode",
                ep.episode_id,
                candidate_observers=candidate_observers,
                epistemic_default=eff_default,
            )

    epistemic_beliefs: list[ResolvedBelief] = []
    if not has_pov and callable(getattr(engine.store, "list_epistemic_observer_chains", None)):
        epistemic_beliefs = collect_omniscient_beliefs(
            engine.store,
            tl,
            cutoff_step,
        )

    episode_gaps: list[EpisodeGap] = []
    if include_epistemic_gaps and has_pov and has_episodes:
        episode_gaps = _compute_episode_gaps(
            engine,
            timeline_id=tl,
            cutoff_step=cutoff_step,
            pov_entity_ids=clean_pov_entity_ids if (clean_pov_entity_ids and not clean_pov_chain) else None,
            pov_chain=clean_pov_chain or None,
            observer_chains=observer_chains,
            pov_mode=eff_pov_mode,
        )

    awareness_entity_ids: list[str] = []
    for report in episode_awareness.values():
        awareness_entity_ids.extend(report.aware)
        awareness_entity_ids.extend(report.deceived)
        awareness_entity_ids.extend(report.forgotten)
        awareness_entity_ids.extend(report.suppressed)

    belief_entity_ids: list[str] = []
    for belief in epistemic_beliefs:
        belief_entity_ids.extend(belief.observer_chain)
        if belief.target_type == "entity":
            belief_entity_ids.append(belief.target_key)
        elif belief.target_type == "edge" and "->" in belief.target_key:
            left, dst = belief.target_key.split("->", 1)
            src = left.split(":", 1)[0]
            if src:
                belief_entity_ids.append(src)
            if dst:
                belief_entity_ids.append(dst)
        for val_dict in (belief.believed_value, belief.ground_truth_value):
            if isinstance(val_dict, dict):
                for k, v in val_dict.items():
                    if isinstance(v, str) and v and (k == "location_id" or k.endswith("_id")):
                        belief_entity_ids.append(v)

    entity_names = _build_entity_names_map(
        engine,
        timeline_id=tl,
        cutoff_step=cutoff_step,
        projected_entities=projected_entities,
        projected_related_entities=projected_related_entities,
        projected_edges=projected_edges,
        projected_background_edges=projected_background_edges,
        voice_exemplars=voice_exemplars,
        episodes=episodes,
        extra_entity_ids=[
            *clean_pov_chain,
            *clean_pov_entity_ids,
            *(prov.informed_by for prov in episode_provenance.values() if prov.informed_by),
            *awareness_entity_ids,
            *belief_entity_ids,
        ],
    )

    return StepContext(
        timeline_id=tl,
        step=step,
        story_time=story_time,
        chapter_id=chapter_id,
        scene_id=scene_id,
        resolved_mentions=resolved_mentions,
        entities=projected_entities,
        active_edges=projected_edges,
        related_entities=projected_related_entities,
        background_edges=projected_background_edges,
        voice_exemplars=voice_exemplars,
        episodes=episodes,
        episode_gaps=episode_gaps,
        pov_chain=clean_pov_chain,
        pov_entity_ids=clean_pov_entity_ids,
        pov_mode=eff_pov_mode,
        common_knowledge_episode_ids=common_knowledge_episode_ids,
        episode_provenance=episode_provenance,
        episode_awareness=episode_awareness,
        epistemic_beliefs=epistemic_beliefs,
        entity_names=entity_names,
    )
