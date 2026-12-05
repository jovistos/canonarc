from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from ..keys import alias_subject_key, edge_subject_key, masked_entity_id
from ..models import (
    AliasRecord,
    DirectedEdgeRecord,
    EntityRecord,
    EpisodeEpistemicMeta,
    EpisodeGap,
    EpisodeRecord,
    EpistemicSource,
    GapRecapRef,
    OmniscientView,
    POVView,
    ProjectedEntity,
    ProjectedEpisode,
    RecapCompleteness,
    ResolvedBelief,
    ResolvedMention,
    TargetAwarenessReport,
    extract_episode_override_summary,
)
from ..policy import EpisodicPolicy, EpisodicScoringPolicy, GraphPolicy
from ..store import ObserverFilter, StorageBackend
from ..store.records import BeliefRow
from .pov import ResolvedPOV
from .resolver import collect_omniscient_beliefs, query_awareness, resolve_pov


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


@dataclass(frozen=True)
class _EpisodeClassification:
    """Internal single-pass result of episode belief classification."""

    provenance: EpisodeEpistemicMeta
    visible: bool
    summary: str
    embedding: bytes
    recency_anchor_step: int
    suppress_location_bonus: bool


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


def _extract_informed_by(belief: BeliefRow) -> str | None:
    meta = belief.metadata
    informed_by = meta.get("informed_by") or meta.get("speaker_id")
    return str(informed_by) if informed_by else None


def _classify_episode_beliefs(
    episode: EpisodeRecord,
    beliefs: Sequence[BeliefRow] | None,
    *,
    embedding: bytes,
    pov_mode: Literal["any", "all"],
    policy: EpisodicScoringPolicy,
    is_common_knowledge: bool,
) -> _EpisodeClassification | None:
    """Single source of truth for POV episode visibility, projection, and provenance.

    Mirrors the historical classifier that was duplicated between the ranker
    (projection/visibility) and retrieval (provenance). Returns ``None`` when the
    episode has no active belief for the queried observer chain(s).
    """
    if not beliefs:
        return None

    classified: list[tuple[BeliefRow, str | None, bool, EpistemicSource, int]] = []
    for b in beliefs:
        classified.append(
            (
                b,
                extract_episode_override_summary(b.believed_payload, b.metadata),
                b.is_deceptive,
                b.source or "perception",
                b.step,
            )
        )

    deceptive_items = [c for c in classified if c[1] is not None and c[2]]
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
    all_deceptive = len(deceptive_items) == len(classified)

    # --- Provenance (historical _extract_episode_provenance semantics) ---
    if all_deceptive:
        chosen_b, _, _, chosen_src, chosen_step = deceptive_items[0]
        provenance = EpisodeEpistemicMeta(
            source=chosen_src,
            formed_at_step=chosen_step,
            is_direct_witness=False,
            is_relayed_summary=True,
            is_deceived=True,
            is_common_knowledge=is_common_knowledge,
            informed_by=_extract_informed_by(chosen_b),
            recap_completeness=_merge_recap_completeness(
                [_extract_recap_completeness(c[0].metadata) for c in deceptive_items]
            ),
        )
    elif use_secondhand:
        relayed_items = [c for c in secondhand_items if c[1] is not None]
        chosen_b, ov_summary, _, chosen_src, _ = (
            relayed_items[0] if relayed_items else secondhand_items[0]
        )
        provenance = EpisodeEpistemicMeta(
            source=chosen_src,
            formed_at_step=max(c[4] for c in secondhand_items),
            is_direct_witness=False,
            is_relayed_summary=ov_summary is not None,
            is_deceived=False,
            is_common_knowledge=is_common_knowledge,
            informed_by=_extract_informed_by(chosen_b),
            recap_completeness=_merge_recap_completeness(
                [_extract_recap_completeness(c[0].metadata) for c in secondhand_items]
            ),
        )
    else:
        formed_step = min(c[4] for c in direct_items) if direct_items else episode.step
        provenance = EpisodeEpistemicMeta(
            source="perception",
            formed_at_step=formed_step,
            is_direct_witness=True,
            is_relayed_summary=False,
            is_deceived=False,
            is_common_knowledge=is_common_knowledge,
            informed_by=None,
        )

    # --- Ranking projection (historical DefaultEpisodeRanker filter semantics) ---
    effective_summary = episode.summary
    effective_embedding = embedding
    recency_anchor_step = episode.step
    suppress_location_bonus = False
    visible = True

    if all_deceptive:
        believed_summaries = {str(c[1]) for c in deceptive_items}
        if pov_mode == "all" and len(believed_summaries) > 1:
            visible = False
        chosen_b, chosen_summary, _, chosen_src, chosen_step = deceptive_items[0]
        effective_summary = str(chosen_summary)
        effective_embedding = chosen_b.believed_embedding
        suppress_location_bonus = True
        if chosen_src != "perception":
            recency_anchor_step = max(episode.step, chosen_step)
    elif pov_mode == "all" and deceptive_items:
        # Mixed deceived + truthful POVs do not share ground-truth common ground.
        visible = False
    elif use_secondhand:
        suppress_location_bonus = True
        relayed_items = [c for c in secondhand_items if c[1] is not None]
        if relayed_items:
            relayed_summaries = {str(c[1]) for c in relayed_items}
            if pov_mode == "all" and len(relayed_summaries) > 1:
                visible = False
            chosen_b, chosen_summary, _, _, chosen_step = relayed_items[0]
            effective_summary = str(chosen_summary)
            effective_embedding = chosen_b.believed_embedding
            recency_anchor_step = max(episode.step, chosen_step)
        else:
            report_step = max(c[4] for c in secondhand_items)
            recency_anchor_step = max(episode.step, report_step)
            if policy.testimony_without_summary == "omit":
                visible = False
            elif policy.testimony_without_summary == "stub":
                effective_summary = (
                    f"[Secondhand report at Turn {report_step} referencing "
                    f"Turn {episode.step}; verbatim details not witnessed]"
                )
                effective_embedding = b""

    return _EpisodeClassification(
        provenance=provenance,
        visible=visible,
        summary=effective_summary,
        embedding=effective_embedding,
        recency_anchor_step=recency_anchor_step,
        suppress_location_bonus=suppress_location_bonus,
    )


def _is_common_knowledge(
    beliefs: Sequence[BeliefRow] | None,
    *,
    observer_chains: Sequence[Sequence[str]],
    pov_chain: Sequence[str],
    pov_mode: Literal["any", "all"],
) -> bool:
    """True when the episode is backed by active group/public common-knowledge beliefs."""
    if not beliefs or not observer_chains:
        return False

    active_ck = [
        b for b in beliefs if b.scope in ("group", "public") and b.status == "active"
    ]
    if not active_ck:
        return False

    if pov_chain or len(observer_chains) == 1 or pov_mode == "any":
        return True

    # Multi-entity pov_mode="all": require a shared public belief or a shared group belief ID
    # covering every queried chain.
    if any(b.scope == "public" for b in active_ck):
        return True

    group_ids_by_chain: dict[tuple[str, ...], set[int]] = {}
    for b in active_ck:
        if b.scope != "group":
            continue
        qchain = tuple(b.queried_chain)
        if qchain:
            group_ids_by_chain.setdefault(qchain, set()).add(b.id)

    required_chains = [tuple(c) for c in observer_chains]
    if not all(c in group_ids_by_chain for c in required_chains):
        return False
    shared_group_ids = set.intersection(*(group_ids_by_chain[c] for c in required_chains))
    return bool(shared_group_ids)


class EpistemicProjector:
    """Single owner of all ``BeliefRow`` and POV projection for one retrieval call."""

    def __init__(
        self,
        store: StorageBackend,
        timeline_id: str,
        cutoff_step: int,
        pov: ResolvedPOV,
        graph: GraphPolicy,
        episodic: EpisodicPolicy,
    ) -> None:
        self.store = store
        self.timeline_id = timeline_id
        self.cutoff_step = cutoff_step
        self.pov = pov
        self.graph = graph
        self.episodic = episodic
        self._resolved_beliefs_by_chain: list[list[ResolvedBelief]] = []
        self._inactive_keys_by_chain: list[set[tuple[str, str]]] = []
        self._alias_beliefs: dict[str, list[ResolvedBelief]] = {}
        self._prepared = False
        if self.pov.is_pov:
            self.prepare()

    def prepare(self) -> EpistemicProjector:
        """Loads each observer chain's resolved beliefs, inactive keys, and alias beliefs once."""
        if self._prepared:
            return self
        for chain in self.pov.observer_chains:
            chain_beliefs = resolve_pov(
                self.store,
                self.timeline_id,
                self.cutoff_step,
                chain,
                epistemic_default=self.pov.epistemic_default,
                include_episodes=self.graph.has_tier(6),
            )
            self._resolved_beliefs_by_chain.append(chain_beliefs)
            all_latest = self.store.epistemics.get_active_beliefs(
                self.timeline_id, self.cutoff_step, chain, include_inactive=True
            )
            self._inactive_keys_by_chain.append(
                {
                    (b.target_type, b.target_key)
                    for b in all_latest
                    if b.status != "active"
                }
            )
            for b in chain_beliefs:
                if b.target_type == "alias":
                    self._alias_beliefs.setdefault(b.target_key, []).append(b)
        self._prepared = True
        return self

    def project_mentions(
        self,
        raw_mentions: Sequence[ResolvedMention],
        aliases: Sequence[AliasRecord],
    ) -> MentionProjection:
        """Applies POV-aware disguise masking/piercing to resolved raw mentions."""
        mentions, disguise_masks, pierced_disguises = resolve_epistemic_disguises(
            raw_mentions=raw_mentions,
            aliases=aliases,
            alias_beliefs=self._alias_beliefs,
            has_pov=self.pov.is_pov,
            pov_mode=self.pov.pov_mode,
            pov_chain_count=len(self.pov.observer_chains),
        )
        return MentionProjection(
            mentions=mentions,
            disguise_masks=disguise_masks,
            pierced_disguises=pierced_disguises,
        )

    def project_graph(
        self,
        scene_entities: Sequence[EntityRecord],
        scene_edges: Sequence[DirectedEdgeRecord],
        neighbor_entities: Sequence[EntityRecord],
        background_edges: Sequence[DirectedEdgeRecord],
        *,
        disguise_masks: dict[str, AliasRecord],
        pierced_disguises: dict[str, AliasRecord],
        has_episodes: bool,
    ) -> GraphProjection:
        """Projects both the in-scene and background graph slices through the POV."""
        pov_known_episode_ids: set[str] = set()
        if self.pov.is_pov and has_episodes:
            pov_known_episode_ids = self._fetch_pov_known_episode_ids(
                scene_entities=scene_entities,
                scene_edges=scene_edges,
                neighbor_entities=neighbor_entities,
                background_edges=background_edges,
            )

        projected_entities, projected_edges = project_scene_for_pov(
            scene_entities=scene_entities,
            scene_edges=scene_edges,
            observer_chains=self.pov.observer_chains,
            resolved_beliefs_by_chain=self._resolved_beliefs_by_chain,
            pov_mode=self.pov.pov_mode,
            epistemic_default=self.pov.epistemic_default,
            pov_known_episode_ids=pov_known_episode_ids,
            disguise_masks=disguise_masks,
            pierced_disguises=pierced_disguises,
            graph=self.graph,
            inactive_keys_by_chain=self._inactive_keys_by_chain,
        )
        projected_related_entities, projected_background_edges = project_scene_for_pov(
            scene_entities=neighbor_entities,
            scene_edges=background_edges,
            observer_chains=self.pov.observer_chains,
            resolved_beliefs_by_chain=self._resolved_beliefs_by_chain,
            pov_mode=self.pov.pov_mode,
            epistemic_default=self.pov.epistemic_default,
            pov_known_episode_ids=pov_known_episode_ids,
            disguise_masks={},
            pierced_disguises=pierced_disguises,
            graph=self.graph,
            inactive_keys_by_chain=self._inactive_keys_by_chain,
        )
        return GraphProjection(
            entities=projected_entities,
            edges=projected_edges,
            related_entities=projected_related_entities,
            background_edges=projected_background_edges,
            pov_known_episode_ids=pov_known_episode_ids,
        )

    def _fetch_pov_known_episode_ids(
        self,
        *,
        scene_entities: Sequence[EntityRecord],
        scene_edges: Sequence[DirectedEdgeRecord],
        neighbor_entities: Sequence[EntityRecord],
        background_edges: Sequence[DirectedEdgeRecord],
    ) -> set[str]:
        provenance_ep_ids = {
            eid
            for eid in (
                *(e.caused_by_episode_id for e in scene_entities),
                *(e.caused_by_episode_id for e in neighbor_entities),
                *(e.caused_by_episode_id for e in scene_edges),
                *(e.caused_by_episode_id for e in background_edges),
            )
            if eid
        }
        if not provenance_ep_ids:
            return set()
        beliefs_by_episode = self.store.epistemics.get_known_episode_beliefs(
            self.timeline_id,
            self.cutoff_step,
            ObserverFilter(
                observer_chains=self.pov.observer_chains,
                mode=self.pov.pov_mode,
            ),
            episode_ids=sorted(provenance_ep_ids),
        )
        known: set[str] = set()
        for ep_id, beliefs in beliefs_by_episode.items():
            non_deceived = [b for b in beliefs if not b.is_deceptive]
            if self.pov.pov_mode == "all":
                if len(non_deceived) == len(self.pov.observer_chains):
                    known.add(ep_id)
            elif non_deceived:
                known.add(ep_id)
        return known

    def project_episodes(
        self,
        candidates: Sequence[tuple[EpisodeRecord, bytes]],
    ) -> list[ProjectedEpisode]:
        """Classifies, redacts, and wraps episode candidates for ranker consumption."""
        if not candidates:
            return []
        if not self.pov.is_pov:
            return [
                ProjectedEpisode(
                    episode=ep,
                    embedding=emb,
                    recency_anchor_step=ep.step,
                )
                for ep, emb in candidates
            ]

        beliefs_by_episode = self.store.epistemics.get_known_episode_beliefs(
            self.timeline_id,
            self.cutoff_step,
            ObserverFilter(
                observer_chains=self.pov.observer_chains,
                mode=self.pov.pov_mode,
            ),
            episode_ids=[ep.episode_id for ep, _ in candidates],
        )

        projected: list[ProjectedEpisode] = []
        for ep, emb in candidates:
            beliefs = beliefs_by_episode.get(ep.episode_id)
            common_knowledge = _is_common_knowledge(
                beliefs,
                observer_chains=self.pov.observer_chains,
                pov_chain=self.pov.pov_chain,
                pov_mode=self.pov.pov_mode,
            )
            classification = _classify_episode_beliefs(
                ep,
                beliefs,
                embedding=emb,
                pov_mode=self.pov.pov_mode,
                policy=self.episodic.scoring,
                is_common_knowledge=common_knowledge,
            )
            if classification is None or not classification.visible:
                continue

            projected_episode = ep.model_copy(deep=True)
            projected_episode.summary = classification.summary
            if classification.suppress_location_bonus:
                projected_episode.location_id = None

            projected.append(
                ProjectedEpisode(
                    episode=projected_episode,
                    embedding=classification.embedding,
                    recency_anchor_step=classification.recency_anchor_step,
                    suppress_location_bonus=classification.suppress_location_bonus,
                    provenance=classification.provenance,
                    is_common_knowledge=common_knowledge,
                )
            )
        return projected

    def compute_episode_gaps(self) -> list[EpisodeGap]:
        """Computes non-leaking step-range gaps from the shared episode classifier."""
        if (
            self.cutoff_step < 0
            or not self.pov.is_pov
            or not self.graph.has_tier(6)
        ):
            return []

        all_lineage = self.store.episodes.get_lineage_candidates(
            self.timeline_id, self.cutoff_step
        )
        if not all_lineage:
            return []

        all_episodes = [ep for ep, _ in all_lineage]
        all_steps = sorted({ep.step for ep in all_episodes})
        if not all_steps:
            return []

        beliefs_by_episode = self.store.epistemics.get_known_episode_beliefs(
            self.timeline_id,
            self.cutoff_step,
            ObserverFilter(
                observer_chains=self.pov.observer_chains,
                mode=self.pov.pov_mode,
            ),
            episode_ids=[ep.episode_id for ep in all_episodes],
        )
        provenance_by_episode: dict[str, EpisodeEpistemicMeta] = {}
        for ep in all_episodes:
            classification = _classify_episode_beliefs(
                ep,
                beliefs_by_episode.get(ep.episode_id),
                embedding=b"",
                pov_mode=self.pov.pov_mode,
                policy=self.episodic.scoring,
                is_common_knowledge=False,
            )
            if classification is not None:
                provenance_by_episode[ep.episode_id] = classification.provenance

        accessible_steps = {
            ep.step
            for ep in all_episodes
            if (prov := provenance_by_episode.get(ep.episode_id)) is not None
            and prov.is_direct_witness
        }

        def _build_gap(start: int, end: int, count: int) -> EpisodeGap:
            reported: list[GapRecapRef] = []
            if provenance_by_episode:
                for ep in all_episodes:
                    if not (start <= ep.step <= end):
                        continue
                    prov = provenance_by_episode.get(ep.episode_id)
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

    def build_omniscient_view(
        self,
        active_entities: Sequence[EntityRecord],
        episodes: Sequence[EpisodeRecord],
    ) -> OmniscientView:
        """Builds omniscient awareness/belief metadata for unfiltered contexts."""
        episode_awareness: dict[str, TargetAwarenessReport] = {}
        epistemic_beliefs: list[ResolvedBelief] = []
        if not self.pov.is_pov:
            if episodes:
                candidate_observers = [
                    e.entity_id for e in active_entities if e.kind in ("character", "agent")
                ]
                for ep in episodes:
                    episode_awareness[ep.episode_id] = query_awareness(
                        self.store,
                        self.timeline_id,
                        self.cutoff_step,
                        "episode",
                        ep.episode_id,
                        candidate_observers=candidate_observers,
                        epistemic_default=self.pov.epistemic_default,
                    )
            epistemic_beliefs = collect_omniscient_beliefs(
                self.store,
                self.timeline_id,
                self.cutoff_step,
            )
        return OmniscientView(
            episode_awareness=episode_awareness,
            epistemic_beliefs=epistemic_beliefs,
        )

    def build_pov_view(
        self,
        ranked_episodes: Sequence[EpisodeRecord],
        projected_by_id: Mapping[str, ProjectedEpisode],
        *,
        include_gaps: bool,
    ) -> POVView:
        """Builds POV metadata from already-classified candidates without re-querying beliefs."""
        episode_provenance: dict[str, EpisodeEpistemicMeta] = {}
        common_knowledge_episode_ids: list[str] = []
        for ep in ranked_episodes:
            projected = projected_by_id.get(ep.episode_id)
            if projected is None:
                continue
            if projected.provenance is not None:
                episode_provenance[ep.episode_id] = projected.provenance
            if projected.is_common_knowledge:
                common_knowledge_episode_ids.append(ep.episode_id)

        return POVView(
            pov_chain=list(self.pov.pov_chain),
            pov_entity_ids=list(self.pov.pov_entity_ids),
            pov_mode=self.pov.pov_mode,
            episode_gaps=self.compute_episode_gaps() if include_gaps else [],
            common_knowledge_episode_ids=common_knowledge_episode_ids,
            episode_provenance=episode_provenance,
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
        is_alias_match = m.matched_via == "alias" or m.matched_source == "alias"
        lookup_key = (m.matched_phrase or m.surface_text).strip().lower()
        alias_rec = (
            alias_by_key.get((m.entity_id, lookup_key)) or alias_by_surface.get(lookup_key)
            if is_alias_match
            else None
        )
        if alias_rec is not None and alias_rec.kind == "disguise":
            ent_id = alias_rec.entity_id
            if has_pov:
                subject_key = alias_subject_key(ent_id, alias_rec.alias)
                beliefs = (alias_beliefs or {}).get(subject_key, ())

                def _is_pierced(b: ResolvedBelief) -> bool:
                    if b.status != "active":
                        return False
                    if isinstance(b.believed_value, dict) and b.believed_value.get("masked"):
                        return False
                    return b.truth_status not in ("deceived", "false")

                pierced_count = sum(1 for b in beliefs if _is_pierced(b))
                pierced = (
                    (pov_chain_count > 0 and pierced_count >= pov_chain_count)
                    if pov_mode == "all"
                    else (pierced_count > 0)
                )
                if not pierced:
                    masked_id = masked_entity_id(ent_id)
                    if masked_id not in seen_entities:
                        seen_entities.add(masked_id)
                        # Allow believed_value persona_name override if present
                        effective_alias = alias_rec
                        for b in beliefs:
                            if isinstance(b.believed_value, dict) and b.believed_value.get("persona_name"):
                                effective_alias = alias_rec.model_copy(
                                    update={"persona_name": str(b.believed_value["persona_name"])}
                                )
                                break
                        disguise_masks[ent_id] = effective_alias
                        resolved.append(
                            ResolvedMention(
                                surface_text=m.surface_text,
                                entity_id=masked_id,
                                matched_via="alias",
                                confidence=m.confidence,
                                matched_source="alias",
                                matched_phrase=alias_rec.alias.lower(),
                                alias_kind="disguise",
                                lang=alias_rec.lang,
                                is_masked=True,
                                masked_real_entity_id=ent_id,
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

    def _is_suppressed_for_pov(target_type: str, target_key: str) -> bool:
        if not has_pov or not inactive_keys_by_chain:
            return False
        key = (target_type, target_key)
        if pov_mode == "all":
            return any(key in chain_inactive for chain_inactive in inactive_keys_by_chain)
        return all(key in chain_inactive for chain_inactive in inactive_keys_by_chain)

    # Self-visibility for private_state: only when a 1st-order observer_chain matches entity_id
    first_order_self_ids: set[str] = set()
    if has_pov and not is_multipov_all:
        for chain in observer_chains:
            if len(chain) == 1:
                first_order_self_ids.add(chain[0])

    # Index resolved beliefs per (target_type, target_key) across chains
    entity_beliefs: dict[str, list[ResolvedBelief]] = {}
    edge_beliefs: dict[str, list[ResolvedBelief]] = {}
    for chain_beliefs in resolved_beliefs_by_chain:
        for b in chain_beliefs:
            if b.target_type == "entity":
                entity_beliefs.setdefault(b.target_key, []).append(b)
            elif b.target_type == "edge":
                edge_beliefs.setdefault(b.target_key, []).append(b)

    def _merge_state_beliefs(beliefs: Sequence[ResolvedBelief]) -> dict[str, Any] | None:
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

    facade_pairs: set[tuple[str, str]] = {
        (edge.source_id, edge.target_id)
        for edge in scene_edges
        if edge.relation_type == eff_graph.facade_relation
    }

    projected_entities: list[ProjectedEntity] = []
    for ent in scene_entities:
        if _is_suppressed_for_pov("entity", ent.entity_id):
            continue
        ent_belief_list = entity_beliefs.get(ent.entity_id, [])
        if has_pov and epistemic_default == "closed":
            if pov_mode == "all":
                if len(ent_belief_list) < len(observer_chains):
                    continue
            elif not ent_belief_list:
                continue

        ent_copy = ProjectedEntity.from_record(ent)
        if ent_copy.entity_id in pierced_disguises:
            alias_rec = pierced_disguises[ent_copy.entity_id]
            ent_copy.disguised_as = alias_rec.persona_name or alias_rec.alias

        if has_pov:
            if ent_copy.entity_id not in first_order_self_ids:
                ent_copy.private_state = {}
                if (
                    ent_copy.caused_by_episode_id
                    and ent_copy.caused_by_episode_id not in pov_known_episode_ids
                ):
                    ent_copy.caused_by_episode_id = None
                    ent_copy.reason = None
            merged_state = _merge_state_beliefs(ent_belief_list)
            if merged_state is not None:
                ent_copy.state = merged_state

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

    projected_edges: list[DirectedEdgeRecord] = []
    for edge in scene_edges:
        ekey = edge_subject_key(
            edge.source_id, edge.target_id, edge.relation_type
        )
        if _is_suppressed_for_pov("edge", ekey):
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

        edge_copy = edge.model_copy(deep=True)
        if has_pov:
            if (
                not is_self_edge
                and edge_copy.caused_by_episode_id
                and edge_copy.caused_by_episode_id not in pov_known_episode_ids
            ):
                edge_copy.caused_by_episode_id = None
                edge_copy.reason = None
            merged_edge_state = _merge_state_beliefs(edge_belief_list)
            if merged_edge_state is not None:
                edge_copy.state = merged_edge_state

        projected_edges.append(edge_copy)

    return projected_entities, projected_edges


