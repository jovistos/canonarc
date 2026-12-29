from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

from ..models import (
    AliasRecord,
    CommitmentRecord,
    DirectedEdgeRecord,
    EdgePatch,
    EntityPatch,
    EntityRecord,
    EpisodeInput,
    EpisodeRecord,
    StepDelta,
)
from ..policy import WorldPolicy
from ..store import (
    materialize_alias_patch,
    materialize_edge_patch,
    materialize_entity_patch,
    unpack_edge_payload,
)
from .runtime import EngineContext, TextProcessor


@dataclass(frozen=True, slots=True)
class TimelineSnapshot:
    """Immutable, read-only view of a timeline's active state at a single step.

    Layer 3 toolkits (verify, bible, tom) consume this snapshot instead of
    reaching into ``timeline.store``.
    """

    timeline_id: str
    step: int
    entities: tuple[EntityRecord, ...] = field(default_factory=tuple)
    aliases: tuple[AliasRecord, ...] = field(default_factory=tuple)
    edges: tuple[DirectedEdgeRecord, ...] = field(default_factory=tuple)
    episodes: tuple[EpisodeRecord, ...] = field(default_factory=tuple)
    commitments: tuple[CommitmentRecord, ...] = field(default_factory=tuple)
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
        include_commitments: bool = False,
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
                for ep, _ in runtime.store.episodes.get_lineage_candidates(
                    timeline_id, step
                )
            ]
        commitments: list[CommitmentRecord] = []
        if include_commitments:
            commitments = runtime.store.commitments.list_active(
                timeline_id, cutoff_step=step
            )
        return cls(
            timeline_id=timeline_id,
            step=step,
            entities=tuple(entities),
            aliases=tuple(aliases),
            edges=tuple(edges),
            episodes=tuple(episodes),
            commitments=tuple(commitments),
            policy=runtime.policy,
            text_processor=runtime.text,
        )


@dataclass
class SnapshotOverlay:
    """In-memory copy-on-write overlay over a :class:`TimelineSnapshot`."""

    timeline_id: str
    step: int
    entities: dict[str, EntityRecord] = field(default_factory=dict)
    aliases: dict[tuple[str, str], AliasRecord] = field(default_factory=dict)
    edges: dict[tuple[str, str, str], DirectedEdgeRecord] = field(
        default_factory=dict
    )
    episodes: list[EpisodeRecord] = field(default_factory=list)
    commitments: dict[str, CommitmentRecord] = field(default_factory=dict)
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
                (alias.entity_id, alias.alias.strip().lower()): alias
                for alias in snapshot.aliases
            },
            edges={
                (edge.source_id, edge.target_id, edge.relation_type): edge
                for edge in snapshot.edges
            },
            episodes=list(snapshot.episodes),
            commitments={c.commitment_id: c for c in snapshot.commitments},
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
            commitments=dict(self.commitments),
            policy=self.policy,
            text_processor=self.text_processor,
        )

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
        patch = delta.to_graph_patch()
        for entity_patch in patch.entities:
            overlay._apply_entity_patch(entity_patch, new_step)
        for edge_patch in patch.edges:
            overlay._apply_edge_patch(edge_patch, new_step)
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
        for commitment in delta.commitments:
            overlay.commitments[commitment.commitment_id] = commitment
        return overlay

    def _apply_entity_patch(self, patch: EntityPatch, step: int) -> None:
        if patch.remove:
            self.entities.pop(patch.entity_id, None)
            return
        existing = self.entities.get(patch.entity_id)
        mat = materialize_entity_patch(patch, existing)
        if mat is not None:
            _, valid_until, payload = mat
            raw_inv = payload.get("_invalidated_by_predicates")
            inv_preds = (
                tuple(str(x) for x in raw_inv)
                if isinstance(raw_inv, (list, tuple))
                else ()
            )
            raw_hl = payload.get("_salience_half_life")
            half_life = float(raw_hl) if isinstance(raw_hl, (int, float)) else None
            if existing is None:
                record = EntityRecord(
                    entity_id=patch.entity_id,
                    kind=payload["kind"],
                    canonical_name=payload["canonical_name"],
                    base_attributes=dict(payload.get("base_attributes", {})),
                    state=dict(payload.get("state", {})),
                    private_state=dict(payload.get("private_state", {})),
                    valid_from_step=step,
                    valid_until_step=valid_until,
                    invalidated_by_predicates=inv_preds,
                    salience_half_life=half_life,
                    first_seen_step=step,
                    caused_by_episode_id=payload.get("caused_by_episode_id"),
                    reason=payload.get("reason"),
                    prior_state=None,
                    prior_step=None,
                    revision_count=1,
                )
            else:
                record = existing.model_copy(
                    update={
                        "kind": payload["kind"],
                        "canonical_name": payload["canonical_name"],
                        "base_attributes": dict(payload.get("base_attributes", {})),
                        "state": dict(payload.get("state", {})),
                        "private_state": dict(payload.get("private_state", {})),
                        "valid_from_step": step,
                        "valid_until_step": valid_until,
                        "invalidated_by_predicates": inv_preds,
                        "salience_half_life": half_life,
                        "first_seen_step": (
                            existing.first_seen_step
                            if existing.first_seen_step is not None
                            else existing.valid_from_step
                        ),
                        "caused_by_episode_id": payload.get("caused_by_episode_id"),
                        "reason": payload.get("reason"),
                        "prior_state": dict(existing.state),
                        "prior_step": existing.valid_from_step,
                        "revision_count": int(existing.revision_count) + 1,
                    }
                )
            self.entities[patch.entity_id] = record

        for raw_alias in patch.add_aliases:
            raw_text = (
                raw_alias.alias.strip()
                if hasattr(raw_alias, "alias")
                else str(raw_alias).strip()
            )
            if not raw_text:
                continue
            target_id = (
                (getattr(raw_alias, "entity_id", None) or patch.entity_id)
                if hasattr(raw_alias, "alias")
                else patch.entity_id
            )
            existing_al = self.aliases.get((target_id, raw_text.lower()))
            existing_payload: dict[str, Any] | None = None
            if existing_al is not None:
                existing_payload = {"alias": existing_al.alias, "kind": existing_al.kind}
                if existing_al.lang:
                    existing_payload["lang"] = existing_al.lang
                if existing_al.persona_name is not None:
                    existing_payload["persona_name"] = existing_al.persona_name
            alias_mat = materialize_alias_patch(
                raw_alias, patch.entity_id, existing_payload
            )
            if alias_mat is not None:
                _, target_entity_id, al_payload = alias_mat
                self.aliases[(target_entity_id, al_payload["alias"].lower())] = (
                    AliasRecord(
                        alias=al_payload["alias"],
                        entity_id=target_entity_id,
                        kind=cast(Any, al_payload.get("kind", "epithet")),
                        lang=al_payload.get("lang"),
                        persona_name=al_payload.get("persona_name"),
                        valid_from_step=step,
                    )
                )
        for alias_text in patch.remove_aliases:
            alias_name = str(alias_text).strip().lower()
            if alias_name:
                self.aliases.pop((patch.entity_id, alias_name), None)

    def _apply_edge_patch(self, patch: EdgePatch, step: int) -> None:
        key = (patch.source_id, patch.target_id, patch.relation_type)
        if patch.remove:
            self.edges.pop(key, None)
            return
        existing = self.edges.get(key)
        mat = materialize_edge_patch(patch, existing)
        if mat is None:
            return
        _, _, valid_until, edge_payload = mat
        edge_state, caused_by, reason = unpack_edge_payload(edge_payload)
        raw_inv = edge_state.pop("_invalidated_by_predicates", None)
        inv_preds = (
            tuple(str(x) for x in raw_inv)
            if isinstance(raw_inv, (list, tuple))
            else ()
        )
        raw_hl = edge_state.pop("_salience_half_life", None)
        half_life = float(raw_hl) if isinstance(raw_hl, (int, float)) else None
        if existing is None:
            record = DirectedEdgeRecord(
                source_id=patch.source_id,
                target_id=patch.target_id,
                relation_type=patch.relation_type,
                state=edge_state,
                valid_from_step=step,
                valid_until_step=valid_until,
                invalidated_by_predicates=inv_preds,
                salience_half_life=half_life,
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
                    "valid_until_step": valid_until,
                    "invalidated_by_predicates": inv_preds,
                    "salience_half_life": half_life,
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
        data["episode_id"] = episode.episode_id or f"ep_{step}_{seq}"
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

    def to_snapshot(self) -> TimelineSnapshot:
        """Materializes the overlay as an immutable :class:`TimelineSnapshot`."""
        return TimelineSnapshot(
            timeline_id=self.timeline_id,
            step=self.step,
            entities=tuple(self.entities.values()),
            aliases=tuple(self.aliases.values()),
            edges=tuple(self.edges.values()),
            episodes=tuple(self.episodes),
            commitments=tuple(self.commitments.values()),
            policy=self.policy,
            text_processor=self.text_processor,
        )

    def edge_state(
        self,
        source_id: str,
        target_id: str,
        relation_type: str = "stance",
    ) -> dict[str, Any] | None:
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
