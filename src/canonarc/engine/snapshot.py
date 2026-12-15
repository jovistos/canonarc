from __future__ import annotations

from dataclasses import dataclass, field

from ..models import (
    AliasInput,
    AliasRecord,
    DirectedEdgeRecord,
    EdgeDelta,
    EntityDelta,
    EntityRecord,
    EpisodeInput,
    EpisodeRecord,
    StepDelta,
)
from ..policy import WorldPolicy
from .runtime import EngineContext, TextProcessor


@dataclass(frozen=True, slots=True)
class TimelineSnapshot:
    """Immutable, read-only view of a timeline's active state at a single step.

    Layer 3 toolkits (audit, bible, conversational analysis) consume this snapshot
    instead of reaching into ``timeline.world.store``.
    """

    timeline_id: str
    step: int
    entities: tuple[EntityRecord, ...] = field(default_factory=tuple)
    aliases: tuple[AliasRecord, ...] = field(default_factory=tuple)
    edges: tuple[DirectedEdgeRecord, ...] = field(default_factory=tuple)
    episodes: tuple[EpisodeRecord, ...] = field(default_factory=tuple)
    policy: WorldPolicy | None = None
    text_processor: TextProcessor | None = None

    @classmethod
    def build(
        cls,
        runtime: EngineContext,
        timeline_id: str,
        at_step: int | None,
        *,
        include_edges: bool = True,
        include_episodes: bool = False,
    ) -> TimelineSnapshot:
        if at_step is None:
            info = runtime.store.timelines.get(timeline_id)
            step = info.head_step if info is not None else 0
        else:
            step = at_step
        entities, aliases, edges = runtime.store.graph.get_active_state(
            timeline_id,
            step,
            include_edges=include_edges,
        )
        episodes: list[EpisodeRecord] = []
        if include_episodes:
            episodes = [
                ep
                for ep, _ in runtime.store.episodes.get_lineage_candidates(timeline_id, step)
            ]
        return cls(
            timeline_id=timeline_id,
            step=step,
            entities=tuple(entities),
            aliases=tuple(aliases),
            edges=tuple(edges),
            episodes=tuple(episodes),
            policy=runtime.policy,
            text_processor=runtime.text,
        )


@dataclass
class SnapshotOverlay:
    """In-memory copy-on-write overlay over a :class:`TimelineSnapshot`.

    Multi-ply search (MCTS/beam lookahead) needs hypothetical rollouts without
    SQLite writes.  An overlay keeps entity/edge/episode maps in memory; every
    mutation forks first, then applies deltas to the fork, so branches remain
    isolated and forks are O(number of active records) shallow copies.
    """

    timeline_id: str
    step: int
    entities: dict[str, EntityRecord] = field(default_factory=dict)
    aliases: dict[tuple[str, str], AliasRecord] = field(default_factory=dict)
    edges: dict[tuple[str, str, str], DirectedEdgeRecord] = field(
        default_factory=dict
    )
    episodes: list[EpisodeRecord] = field(default_factory=list)
    policy: WorldPolicy | None = None
    text_processor: TextProcessor | None = None

    @classmethod
    def from_snapshot(cls, snapshot: TimelineSnapshot) -> SnapshotOverlay:
        """Builds an overlay from an immutable timeline snapshot."""
        return cls(
            timeline_id=snapshot.timeline_id,
            step=int(snapshot.step),
            entities={entity.entity_id: entity for entity in snapshot.entities},
            aliases={
                (alias.entity_id, alias.alias): alias for alias in snapshot.aliases
            },
            edges={
                (edge.source_id, edge.target_id, edge.relation_type): edge
                for edge in snapshot.edges
            },
            episodes=list(snapshot.episodes),
            policy=snapshot.policy,
            text_processor=snapshot.text_processor,
        )

    def fork(self) -> SnapshotOverlay:
        """Returns an isolated shallow copy suitable for one search branch."""
        return SnapshotOverlay(
            timeline_id=self.timeline_id,
            step=self.step,
            entities=dict(self.entities),
            aliases=dict(self.aliases),
            edges=dict(self.edges),
            episodes=list(self.episodes),
            policy=self.policy,
            text_processor=self.text_processor,
        )

    # -- Delta application ------------------------------------------------
    @staticmethod
    def _clean_state(state: dict) -> dict:
        return {key: value for key, value in state.items() if value is not None}

    def apply_delta(
        self,
        delta: StepDelta,
        *,
        step: int | None = None,
    ) -> SnapshotOverlay:
        """Returns a forked overlay advanced by one step with ``delta`` applied."""
        overlay = self.fork()
        new_step = int(self.step + 1) if step is None else int(step)
        overlay.step = new_step
        for entity_delta in delta.entities:
            overlay._apply_entity_delta(entity_delta, new_step)
        for edge_delta in delta.edges:
            overlay._apply_edge_delta(edge_delta, new_step)
        for episode in delta.episodes:
            seq = len(overlay.episodes)
            overlay.episodes.append(
                overlay._episode_record(
                    episode,
                    new_step,
                    seq,
                    story_time=delta.story_time,
                    chapter_id=delta.chapter_id,
                    scene_id=delta.scene_id,
                )
            )
        return overlay

    def _apply_entity_delta(self, delta: EntityDelta, step: int) -> None:
        if delta.remove:
            self.entities.pop(delta.entity_id, None)
            for key in [
                alias_key
                for alias_key in self.aliases
                if alias_key[0] == delta.entity_id
            ]:
                self.aliases.pop(key, None)
            return

        existing = self.entities.get(delta.entity_id)
        base_attributes: dict = {}
        current_state: dict = {}
        current_private: dict = {}
        if existing is not None:
            base_attributes = dict(existing.base_attributes)
            if delta.merge_state:
                current_state = dict(existing.state)
                current_private = dict(existing.private_state)
        base_attributes.update(delta.base_attributes)
        current_state.update(delta.state)
        current_state = self._clean_state(current_state)
        current_private.update(delta.private_state)
        current_private = self._clean_state(current_private)

        canonical_name = delta.canonical_name or (
            existing.canonical_name if existing is not None else delta.entity_id
        )
        kind = delta.kind or (existing.kind if existing is not None else "character")
        caused_by = delta.caused_by_episode_id
        if caused_by is None and existing is not None and delta.merge_state:
            caused_by = existing.caused_by_episode_id
        reason = delta.reason
        if reason is None and existing is not None and delta.merge_state:
            reason = existing.reason

        changed = (
            existing is None
            or canonical_name != existing.canonical_name
            or kind != existing.kind
            or base_attributes != existing.base_attributes
            or current_state != existing.state
            or current_private != existing.private_state
            or caused_by != existing.caused_by_episode_id
            or reason != existing.reason
        )
        if changed:
            if existing is None:
                record = EntityRecord(
                    entity_id=delta.entity_id,
                    kind=kind,
                    canonical_name=canonical_name,
                    base_attributes=base_attributes,
                    state=current_state,
                    private_state=current_private,
                    valid_from_step=step,
                    first_seen_step=step,
                    caused_by_episode_id=caused_by,
                    reason=reason,
                    prior_state=None,
                    prior_step=None,
                    revision_count=1,
                )
            else:
                record = existing.model_copy(
                    update={
                        "kind": kind,
                        "canonical_name": canonical_name,
                        "base_attributes": base_attributes,
                        "state": current_state,
                        "private_state": current_private,
                        "valid_from_step": step,
                        "first_seen_step": (
                            existing.first_seen_step
                            if existing.first_seen_step is not None
                            else existing.valid_from_step
                        ),
                        "caused_by_episode_id": caused_by,
                        "reason": reason,
                        "prior_state": dict(existing.state),
                        "prior_step": existing.valid_from_step,
                        "revision_count": int(existing.revision_count) + 1,
                    }
                )
            self.entities[delta.entity_id] = record

        for raw_alias in delta.add_aliases:
            alias_record = self._alias_record(raw_alias, delta.entity_id, step)
            if alias_record is not None:
                self.aliases[(alias_record.entity_id, alias_record.alias)] = (
                    alias_record
                )
        for alias_text in delta.remove_aliases:
            alias_name = str(alias_text).strip()
            if alias_name:
                self.aliases.pop((delta.entity_id, alias_name), None)

    def _apply_edge_delta(self, delta: EdgeDelta, step: int) -> None:
        key = (delta.source_id, delta.target_id, delta.relation_type)
        if delta.remove:
            self.edges.pop(key, None)
            return
        existing = self.edges.get(key)
        edge_state = dict(existing.state) if (existing is not None and delta.merge) else {}
        edge_state.update(delta.state)
        edge_state = self._clean_state(edge_state)
        has_mutation = bool(delta.state or not delta.merge)
        caused_by = delta.caused_by_episode_id
        if (
            caused_by is None
            and existing is not None
            and delta.merge
            and not has_mutation
        ):
            caused_by = existing.caused_by_episode_id
        reason = delta.reason
        if reason is None and existing is not None and delta.merge and not has_mutation:
            reason = existing.reason
        if existing is not None and edge_state == existing.state:
            return
        if existing is None:
            record = DirectedEdgeRecord(
                source_id=delta.source_id,
                target_id=delta.target_id,
                relation_type=delta.relation_type,
                state=edge_state,
                valid_from_step=step,
                first_seen_step=step,
                caused_by_episode_id=caused_by,
                reason=reason,
                prior_state=None,
                prior_step=None,
                revision_count=1,
            )
        else:
            record = existing.model_copy(
                update={
                    "state": edge_state,
                    "valid_from_step": step,
                    "first_seen_step": (
                        existing.first_seen_step
                        if existing.first_seen_step is not None
                        else existing.valid_from_step
                    ),
                    "caused_by_episode_id": caused_by,
                    "reason": reason,
                    "prior_state": dict(existing.state),
                    "prior_step": existing.valid_from_step,
                    "revision_count": int(existing.revision_count) + 1,
                }
            )
        self.edges[key] = record

    def _alias_record(
        self, raw_alias: str | AliasInput, entity_id: str, step: int
    ) -> AliasRecord | None:
        if isinstance(raw_alias, AliasInput):
            alias_text = raw_alias.alias.strip()
            if not alias_text:
                return None
            target_id = raw_alias.entity_id or entity_id
            return AliasRecord(
                alias=alias_text,
                entity_id=target_id,
                kind=raw_alias.kind,
                lang=raw_alias.lang,
                persona_name=raw_alias.persona_name,
                valid_from_step=step,
            )
        alias_text = str(raw_alias).strip()
        if not alias_text:
            return None
        return AliasRecord(
            alias=alias_text,
            entity_id=entity_id,
            kind="epithet",
            valid_from_step=step,
        )

    def _episode_record(
        self,
        episode: EpisodeInput,
        step: int,
        seq: int,
        *,
        story_time: float | str | None = None,
        chapter_id: str | None = None,
        scene_id: str | None = None,
    ) -> EpisodeRecord:
        data = episode.model_dump()
        data["episode_id"] = (
            episode.episode_id or f"ep_{step}_{seq}"
        )
        data["timeline_id"] = self.timeline_id
        data["step"] = step
        data["seq"] = seq
        if data.get("story_time") is None and story_time is not None:
            data["story_time"] = story_time
        if data.get("chapter_id") is None and chapter_id is not None:
            data["chapter_id"] = chapter_id
        if data.get("scene_id") is None and scene_id is not None:
            data["scene_id"] = scene_id
        allowed = set(EpisodeRecord.model_fields)
        return EpisodeRecord(**{key: value for key, value in data.items() if key in allowed})

    # -- Read helpers -----------------------------------------------------
    def to_snapshot(self) -> TimelineSnapshot:
        """Materializes the overlay as an immutable :class:`TimelineSnapshot`."""
        return TimelineSnapshot(
            timeline_id=self.timeline_id,
            step=self.step,
            entities=tuple(self.entities.values()),
            aliases=tuple(self.aliases.values()),
            edges=tuple(self.edges.values()),
            episodes=tuple(self.episodes),
            policy=self.policy,
            text_processor=self.text_processor,
        )

    def edge_state(
        self,
        source_id: str,
        target_id: str,
        relation_type: str = "stance",
    ) -> dict | None:
        """Returns the active state dict for one edge, or ``None`` if absent."""
        edge = self.edges.get((source_id, target_id, relation_type))
        return dict(edge.state) if edge is not None else None

    def episodes_by_predicate(self, predicate: str) -> list[EpisodeRecord]:
        """Returns all overlay episodes with the given predicate."""
        return [
            episode
            for episode in self.episodes
            if str(getattr(episode, "predicate", "")) == str(predicate)
        ]


__all__ = ["SnapshotOverlay", "TimelineSnapshot"]
