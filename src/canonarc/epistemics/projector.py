from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from ..models import (
    AliasRecord,
    DirectedEdgeRecord,
    EntityRecord,
    EpisodeEpistemicMeta,
    EpisodeGap,
    EpisodeRecord,
    EpistemicSource,
    OmniscientView,
    POVView,
    ProjectedEntity,  # noqa: F401  (re-exported for compatibility)
    ProjectedEpisode,
    ResolvedBelief,
    ResolvedMention,
    extract_episode_override_summary,
)
from ..policy import EpisodicPolicy, EpisodicScoringPolicy, GraphPolicy
from ..store import ObserverFilter, StorageBackend
from ..store.records import BeliefRow
from ._awareness import query_awareness  # noqa: F401  (re-exported for compatibility)
from ._episode_projection import (
    _EpisodeClassification,
    _extract_recap_completeness,
    _merge_recap_completeness,
    build_episode_gaps,
    collect_pov_known_episode_ids,
)
from ._episode_projection import (
    build_omniscient_view as _build_omniscient_view,
)
from ._scene_projection import (
    GraphProjection,
    MentionProjection,
    project_scene_for_pov,
    resolve_epistemic_disguises,
)
from .pov import ResolvedPOV
from .resolver import _collect_tracked_targets, resolve_pov


def _extract_informed_by(belief: BeliefRow) -> str | None:
    meta = belief.metadata
    informed_by = meta.get("informed_by") or meta.get("speaker_id")
    return str(informed_by) if informed_by else None


_ClassifiedBelief = tuple[BeliefRow, str | None, bool, EpistemicSource, int]


def _extract_episode_provenance(
    episode: EpisodeRecord,
    deceptive_items: Sequence[_ClassifiedBelief],
    secondhand_items: Sequence[_ClassifiedBelief],
    direct_items: Sequence[_ClassifiedBelief],
    *,
    all_deceptive: bool,
    use_secondhand: bool,
    is_common_knowledge: bool,
) -> EpisodeEpistemicMeta:
    """Builds episode provenance metadata from pre-grouped belief rows."""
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
    return provenance


def _project_episode_for_ranking(
    episode: EpisodeRecord,
    deceptive_items: Sequence[_ClassifiedBelief],
    secondhand_items: Sequence[_ClassifiedBelief],
    *,
    embedding: bytes,
    pov_mode: Literal["any", "all"],
    policy: EpisodicScoringPolicy,
    all_deceptive: bool,
    use_secondhand: bool,
) -> tuple[bool, str, bytes, int, bool]:
    """Projects episode fields used by ranking from pre-grouped belief rows."""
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

    return (
        visible,
        effective_summary,
        effective_embedding,
        recency_anchor_step,
        suppress_location_bonus,
    )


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

    classified: list[_ClassifiedBelief] = []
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

    provenance = _extract_episode_provenance(
        episode,
        deceptive_items,
        secondhand_items,
        direct_items,
        all_deceptive=all_deceptive,
        use_secondhand=use_secondhand,
        is_common_knowledge=is_common_knowledge,
    )
    (
        visible,
        effective_summary,
        effective_embedding,
        recency_anchor_step,
        suppress_location_bonus,
    ) = _project_episode_for_ranking(
        episode,
        deceptive_items,
        secondhand_items,
        embedding=embedding,
        pov_mode=pov_mode,
        policy=policy,
        all_deceptive=all_deceptive,
        use_secondhand=use_secondhand,
    )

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
        for chain in self.pov.resolution_chains:
            chain_beliefs = resolve_pov(
                self.store,
                self.timeline_id,
                self.cutoff_step,
                chain,
                epistemic_default=self.pov.epistemic_default,
                include_episodes=self.graph.has_tier(6),
                scope_mode=(
                    self.pov.scope_mode
                    if self.pov.scope_mode in ("public", "reader")
                    else "chains"
                ),
            )
            self._resolved_beliefs_by_chain.append(chain_beliefs)
            all_latest = self.store.epistemics.get_active_beliefs(
                self.timeline_id, self.cutoff_step, chain, include_inactive=True
            )
            inactive_keys: set[tuple[str, str]] = {
                (b.target_type, b.target_key)
                for b in all_latest
                if b.status != "active"
            }
            if self.pov.scope_mode in ("public", "reader"):
                tracked = _collect_tracked_targets(
                    self.store, self.timeline_id, self.cutoff_step
                )
                resolved_keys = {
                    (b.target_type, b.target_key) for b in chain_beliefs
                }
                inactive_keys.update(tracked - resolved_keys)
            self._inactive_keys_by_chain.append(inactive_keys)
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
            pov_chain_count=len(self.pov.resolution_chains),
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
            observer_chains=self.pov.resolution_chains,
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
            observer_chains=self.pov.resolution_chains,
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
        return collect_pov_known_episode_ids(
            self.store,
            self.timeline_id,
            self.cutoff_step,
            self.pov,
            scene_entities=scene_entities,
            scene_edges=scene_edges,
            neighbor_entities=neighbor_entities,
            background_edges=background_edges,
        )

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
                observer_chains=self.pov.resolution_chains,
                mode=self.pov.pov_mode,
            ),
            episode_ids=[ep.episode_id for ep, _ in candidates],
        )

        projected: list[ProjectedEpisode] = []
        for ep, emb in candidates:
            beliefs = beliefs_by_episode.get(ep.episode_id)
            common_knowledge = _is_common_knowledge(
                beliefs,
                observer_chains=self.pov.resolution_chains,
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
                observer_chains=self.pov.resolution_chains,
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

        return build_episode_gaps(all_episodes, all_steps, provenance_by_episode)

    def build_omniscient_view(
        self,
        active_entities: Sequence[EntityRecord],
        episodes: Sequence[EpisodeRecord],
    ) -> OmniscientView:
        """Builds omniscient awareness/belief metadata for unfiltered contexts."""
        return _build_omniscient_view(
            self.store,
            self.timeline_id,
            self.cutoff_step,
            self.pov,
            active_entities=active_entities,
            episodes=episodes,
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
