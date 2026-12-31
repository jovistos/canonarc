"""Per-retrieval POV projection coordinator (Layer 2)."""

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
    OmniscientView,
    POVView,
    ProjectedEpisode,
    ResolvedBelief,
    ResolvedMention,
)
from ..policy import EpisodicPolicy, GraphPolicy
from ..store import ObserverFilter, StorageBackend
from ._episode_projection import (
    build_episode_gaps,
    classify_episode_beliefs,
    collect_pov_known_episode_ids,
    is_common_knowledge,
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
from .resolver import resolve_pov_chains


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
        effective_scope: Literal["chains", "public", "reader"] = (
            self.pov.scope_mode
            if self.pov.scope_mode in ("public", "reader")
            else "chains"
        )
        need_open_world = (
            len(self.pov.resolution_chains) > 1 and self.pov.pov_mode == "all"
        )
        batch = resolve_pov_chains(
            self.store,
            self.timeline_id,
            self.cutoff_step,
            self.pov.resolution_chains,
            epistemic_default=self.pov.epistemic_default,
            include_episodes=self.graph.has_tier(6),
            scope_mode=effective_scope,
            include_open_world=need_open_world,
        )
        for chain in self.pov.resolution_chains:
            resolution = batch.get(tuple(chain))
            chain_beliefs = list(resolution.beliefs) if resolution is not None else []
            self._resolved_beliefs_by_chain.append(chain_beliefs)
            self._inactive_keys_by_chain.append(
                set(resolution.inactive_keys) if resolution is not None else set()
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
            pov_known_episode_ids = collect_pov_known_episode_ids(
                self.store,
                self.timeline_id,
                self.cutoff_step,
                self.pov,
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
            common_knowledge = is_common_knowledge(
                beliefs,
                observer_chains=self.pov.resolution_chains,
                pov_chain=self.pov.pov_chain,
                pov_mode=self.pov.pov_mode,
            )
            classification = classify_episode_beliefs(
                ep,
                beliefs,
                embedding=emb,
                pov_mode=self.pov.pov_mode,
                policy=self.episodic.scoring,
                is_common_knowledge=common_knowledge,
            )
            if classification is None or not classification.visible:
                continue

            ep_updates: dict[str, object] = {"summary": classification.summary}
            if classification.suppress_location_bonus:
                ep_updates["location_id"] = None
            projected_episode = ep.model_copy(deep=True, update=ep_updates)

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
        if self.cutoff_step < 0 or not self.pov.is_pov or not self.graph.has_tier(6):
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
            classification = classify_episode_beliefs(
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


__all__ = [
    "EpistemicProjector",
    "GraphProjection",
    "MentionProjection",
    "project_scene_for_pov",
    "resolve_epistemic_disguises",
]
