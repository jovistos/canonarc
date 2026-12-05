from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from .keys import edge_subject_key
from .models import (
    DirectedEdgeRecord,
    EdgeDelta,
    EntityDelta,
    EntityRecord,
    EpisodeInput,
    EpistemicUpdate,
    StepDelta,
    TargetType,
)


@runtime_checkable
class ObservabilityPolicy(Protocol):
    """Write-side middleware that derives EpistemicUpdate rows from a StepDelta."""

    requires_active_state: bool

    def derive_epistemics(
        self,
        *,
        step: int,
        delta: StepDelta,
        active_entities: Sequence[EntityRecord],
        active_edges: Sequence[DirectedEdgeRecord],
    ) -> list[EpistemicUpdate]: ...


def _compile_witness_update(
    *,
    observers: Sequence[str],
    target_type: TargetType,
    target_key: str,
    step: int | None,
    believed_payload: Mapping[str, object] | None = None,
) -> EpistemicUpdate | None:
    unique = sorted({obs.strip() for obs in observers if isinstance(obs, str) and obs.strip()})
    if not unique:
        return None
    payload = dict(believed_payload) if believed_payload is not None else None
    if len(unique) >= 2:
        return EpistemicUpdate(
            scope="group",
            group_members=unique,
            target_type=target_type,
            target_key=target_key,
            status="active",
            source="perception",
            as_of_step=step,
            believed_payload=payload,
        )
    return EpistemicUpdate(
        scope="chain",
        observer_chain=unique,
        target_type=target_type,
        target_key=target_key,
        status="active",
        source="perception",
        as_of_step=step,
        believed_payload=payload,
    )


class ExplicitWitnessPolicy:
    """Default observability policy: compiles episode participants/witnesses and passes through explicit updates."""

    requires_active_state: bool = False

    def derive_epistemics(
        self,
        *,
        step: int,
        delta: StepDelta,
        active_entities: Sequence[EntityRecord],
        active_edges: Sequence[DirectedEdgeRecord],
    ) -> list[EpistemicUpdate]:
        derived: list[EpistemicUpdate] = []
        for ep in delta.episodes:
            if not ep.episode_id:
                continue
            direct_witnesses = sorted(
                {eid for eid in (*ep.participants.keys(), *ep.witnesses) if eid}
            )
            upd = _compile_witness_update(
                observers=direct_witnesses,
                target_type="episode",
                target_key=ep.episode_id,
                step=step,
            )
            if upd is not None:
                derived.append(upd)
        # Explicit updates come after derived witness updates so overrides/suppressions win at the same step.
        derived.extend(delta.epistemic_updates)
        return derived


@dataclass(slots=True)
class _StepObservation:
    """Resolved pre/post-delta spatial state used while deriving witness updates."""

    step: int
    delta: StepDelta
    entity_kinds: dict[str, str]
    entity_locations: dict[str, str]
    prior_locations: dict[str, str]
    removed_entities: set[str]
    agents_by_location: dict[str, set[str]]


class CoLocationObservabilityPolicy:
    """Spatial / embodied observability policy for multi-agent simulations (e.g., EnactToM).

    Whenever an entity, edge, or episode mutates at ``step`` in ``location_id``, emits a single
    ``scope="group"`` common-knowledge watermark (``as_of_step=step``) for all co-located,
    unrestricted agents (or ``scope="chain"`` for a single agent). Absent agents receive no update,
    so their prior ``as_of_step`` automatically resolves as a ``"stale"`` belief on read.
    """

    requires_active_state: bool = True

    def __init__(
        self,
        *,
        restricted_rooms: Mapping[str, Collection[str]] | None = None,
        hidden_triggers: Mapping[str, Collection[str]] | None = None,
        location_state_key: str = "location",
        location_relation: str = "located_at",
        agent_kinds: Collection[str] = ("character", "agent"),
    ) -> None:
        self.restricted_rooms: dict[str, set[str]] = {
            room: set(agents) for room, agents in (restricted_rooms or {}).items()
        }
        self.hidden_triggers: dict[str, set[str]] = {
            target: set(items) for target, items in (hidden_triggers or {}).items()
        }
        self.location_state_key = location_state_key
        self.location_relation = location_relation
        self.agent_kinds: set[str] = set(agent_kinds)

    # -- spatial indexing -------------------------------------------------

    def _extract_location(self, state: Mapping[str, object]) -> str | None:
        val = state.get(self.location_state_key)
        if val is None and self.location_state_key != "location_id":
            val = state.get("location_id")
        if isinstance(val, str) and val.strip():
            return val.strip()
        return None

    def _declares_location(self, state: Mapping[str, object]) -> bool:
        if self.location_state_key in state:
            return True
        return self.location_state_key != "location_id" and "location_id" in state

    def _index_active_state(
        self,
        active_entities: Sequence[EntityRecord],
        active_edges: Sequence[DirectedEdgeRecord],
    ) -> tuple[dict[str, str], dict[str, str]]:
        """Collect pre-delta entity kinds and locations from active state."""
        entity_kinds: dict[str, str] = {e.entity_id: e.kind for e in active_entities}
        entity_locations: dict[str, str] = {}
        for ent in active_entities:
            loc = self._extract_location(ent.state)
            if loc is not None:
                entity_locations[ent.entity_id] = loc
        for edge in active_edges:
            if edge.relation_type == self.location_relation and edge.target_id:
                entity_locations[edge.source_id] = edge.target_id
        return entity_kinds, entity_locations

    def _apply_delta_locations(
        self,
        delta: StepDelta,
        entity_kinds: dict[str, str],
        entity_locations: dict[str, str],
        removed_entities: set[str],
    ) -> None:
        """Fold the delta's entity/edge mutations into the location index in place."""
        for ed in delta.entities:
            if ed.remove:
                removed_entities.add(ed.entity_id)
                entity_locations.pop(ed.entity_id, None)
                continue
            if ed.kind is not None:
                entity_kinds[ed.entity_id] = ed.kind
            elif ed.entity_id not in entity_kinds:
                entity_kinds[ed.entity_id] = "character"
            if self._declares_location(ed.state):
                new_loc = self._extract_location(ed.state)
                if new_loc is None:
                    entity_locations.pop(ed.entity_id, None)
                else:
                    entity_locations[ed.entity_id] = new_loc

        for rd in delta.edges:
            if rd.relation_type != self.location_relation:
                continue
            if rd.remove:
                entity_locations.pop(rd.source_id, None)
            elif rd.target_id:
                entity_locations[rd.source_id] = rd.target_id

    def _agents_by_location(
        self,
        entity_kinds: Mapping[str, str],
        entity_locations: Mapping[str, str],
        removed_entities: set[str],
    ) -> dict[str, set[str]]:
        agents: dict[str, set[str]] = {}
        for eid, loc in entity_locations.items():
            if eid in removed_entities:
                continue
            if entity_kinds.get(eid) in self.agent_kinds:
                agents.setdefault(loc, set()).add(eid)
        return agents

    def _observers_in_room(
        self,
        location_id: str,
        agents_by_location: Mapping[str, set[str]],
        *,
        excluded_agents: set[str] | None = None,
    ) -> list[str]:
        present = agents_by_location.get(location_id, set())
        restricted = self.restricted_rooms.get(location_id, set())
        blocked = restricted | (excluded_agents or set())
        return sorted(a for a in present if a not in blocked)

    # -- hidden-trigger handling -----------------------------------------

    def _hidden_triggers(self, *trigger_keys: str) -> set[str]:
        hidden: set[str] = set()
        for key in trigger_keys:
            hidden |= self.hidden_triggers.get(key, set())
        return hidden

    @staticmethod
    def _hiding_suppresses(hidden: set[str], state: Mapping[str, object] | None) -> bool:
        """A mutation is invisible when all of its payload keys are hidden, or ``"*"`` hides it."""
        if not hidden:
            return False
        if "*" in hidden:
            return True
        if not state:
            return False
        return set(state.keys()).issubset(hidden)

    # -- derived updates --------------------------------------------------

    @staticmethod
    def _append_witness_update(
        derived: list[EpistemicUpdate],
        *,
        observers: Sequence[str],
        target_type: TargetType,
        target_key: str,
        step: int | None,
        believed_payload: Mapping[str, object] | None = None,
    ) -> None:
        upd = _compile_witness_update(
            observers=observers,
            target_type=target_type,
            target_key=target_key,
            step=step,
            believed_payload=believed_payload,
        )
        if upd is not None:
            derived.append(upd)

    def derive_epistemics(
        self,
        *,
        step: int,
        delta: StepDelta,
        active_entities: Sequence[EntityRecord],
        active_edges: Sequence[DirectedEdgeRecord],
    ) -> list[EpistemicUpdate]:
        entity_kinds, entity_locations = self._index_active_state(active_entities, active_edges)

        # Snapshot pre-delta locations before folding the delta in; departures need both sides.
        prior_locations: dict[str, str] = dict(entity_locations)
        removed_entities: set[str] = set()
        self._apply_delta_locations(delta, entity_kinds, entity_locations, removed_entities)

        obs = _StepObservation(
            step=step,
            delta=delta,
            entity_kinds=entity_kinds,
            entity_locations=entity_locations,
            prior_locations=prior_locations,
            removed_entities=removed_entities,
            agents_by_location=self._agents_by_location(
                entity_kinds, entity_locations, removed_entities
            ),
        )

        derived: list[EpistemicUpdate] = []
        self._derive_entity_updates(derived, obs)
        self._derive_edge_updates(derived, obs)
        self._derive_episode_updates(derived, obs)

        # Append explicit updates last so manual overrides/deceptions win.
        derived.extend(delta.epistemic_updates)
        return derived

    def _derive_entity_updates(
        self, derived: list[EpistemicUpdate], obs: _StepObservation
    ) -> None:
        for ed in obs.delta.entities:
            hidden = self._hidden_triggers(ed.entity_id)
            if self._hiding_suppresses(hidden, ed.state):
                continue

            new_loc = obs.entity_locations.get(ed.entity_id)
            old_loc = obs.prior_locations.get(ed.entity_id)

            # Emit old_loc departure updates BEFORE new_loc arrival updates so that
            # a departing agent's own 1st-order belief resolves to its new_loc watermark
            # while Order-2 departure knowledge (e.g. ["alice", "bob"]) matches old_loc.
            if old_loc is not None and old_loc != new_loc:
                self._emit_entity_departure(
                    derived, obs, ed, old_loc=old_loc, new_loc=new_loc, hidden=hidden
                )

            if new_loc is not None:
                observers = self._observers_in_room(
                    new_loc, obs.agents_by_location, excluded_agents=hidden
                )
                self._append_witness_update(
                    derived,
                    observers=observers,
                    target_type="entity",
                    target_key=ed.entity_id,
                    step=obs.step,
                )

    def _emit_entity_departure(
        self,
        derived: list[EpistemicUpdate],
        obs: _StepObservation,
        ed: EntityDelta,
        *,
        old_loc: str,
        new_loc: str | None,
        hidden: set[str],
    ) -> None:
        remaining_old = self._observers_in_room(
            old_loc, obs.agents_by_location, excluded_agents=hidden
        )
        if not remaining_old:
            return

        departing_is_witness = (
            obs.entity_kinds.get(ed.entity_id) in self.agent_kinds
            and ed.entity_id not in obs.removed_entities
            and ed.entity_id not in self.restricted_rooms.get(old_loc, set())
            and ed.entity_id not in hidden
        )
        dest_restricted = (
            self.restricted_rooms.get(new_loc, set()) if new_loc is not None else set()
        )
        unrestricted_old = [o for o in remaining_old if o not in dest_restricted]
        restricted_old = [o for o in remaining_old if o in dest_restricted]

        if unrestricted_old:
            observers = list(unrestricted_old)
            if departing_is_witness:
                observers.append(ed.entity_id)
            self._append_witness_update(
                derived,
                observers=observers,
                target_type="entity",
                target_key=ed.entity_id,
                step=obs.step,
            )

        if restricted_old:
            # Observers restricted from new_loc witness the departure from old_loc
            # without receiving a watermark to step (which would leak new_loc).
            observers = list(restricted_old)
            if departing_is_witness:
                observers.append(ed.entity_id)
            loc_key = (
                "location_id"
                if (
                    self.location_state_key not in ed.state
                    and "location_id" in ed.state
                )
                else self.location_state_key
            )
            self._append_witness_update(
                derived,
                observers=observers,
                target_type="entity",
                target_key=ed.entity_id,
                step=(obs.step - 1) if obs.step > 0 else None,
                believed_payload={loc_key: None},
            )

    def _derive_edge_updates(
        self, derived: list[EpistemicUpdate], obs: _StepObservation
    ) -> None:
        for rd in obs.delta.edges:
            ekey = edge_subject_key(rd.source_id, rd.target_id, rd.relation_type)
            hidden = self._hidden_triggers(ekey, rd.relation_type)
            if self._hiding_suppresses(hidden, rd.state):
                continue

            if rd.relation_type == self.location_relation:
                self._emit_location_edge_updates(derived, obs, rd, ekey=ekey, hidden=hidden)
            else:
                self._emit_generic_edge_updates(derived, obs, rd, ekey=ekey, hidden=hidden)

    def _emit_location_edge_updates(
        self,
        derived: list[EpistemicUpdate],
        obs: _StepObservation,
        rd: EdgeDelta,
        *,
        ekey: str,
        hidden: set[str],
    ) -> None:
        new_loc = rd.target_id if (not rd.remove and rd.target_id) else None
        old_loc = obs.prior_locations.get(rd.source_id)

        if old_loc is not None and old_loc != new_loc:
            remaining_old = self._observers_in_room(
                old_loc, obs.agents_by_location, excluded_agents=hidden
            )
            if remaining_old:
                dest_restricted = (
                    self.restricted_rooms.get(new_loc, set()) if new_loc is not None else set()
                )
                # Only propagate the new location edge to old_loc observers not restricted
                # from new_loc (since target_key itself contains new_loc).
                unrestricted_old = [o for o in remaining_old if o not in dest_restricted]
                if unrestricted_old:
                    observers = list(unrestricted_old)
                    if (
                        obs.entity_kinds.get(rd.source_id) in self.agent_kinds
                        and rd.source_id not in obs.removed_entities
                        and rd.source_id not in self.restricted_rooms.get(old_loc, set())
                        and rd.source_id not in hidden
                    ):
                        observers.append(rd.source_id)
                    self._append_witness_update(
                        derived,
                        observers=observers,
                        target_type="edge",
                        target_key=ekey,
                        step=obs.step,
                    )

        if new_loc is not None:
            observers = self._observers_in_room(
                new_loc, obs.agents_by_location, excluded_agents=hidden
            )
            self._append_witness_update(
                derived,
                observers=observers,
                target_type="edge",
                target_key=ekey,
                step=obs.step,
            )

    def _emit_generic_edge_updates(
        self,
        derived: list[EpistemicUpdate],
        obs: _StepObservation,
        rd: EdgeDelta,
        *,
        ekey: str,
        hidden: set[str],
    ) -> None:
        src_loc = obs.entity_locations.get(rd.source_id) or obs.prior_locations.get(rd.source_id)
        tgt_loc = obs.entity_locations.get(rd.target_id) or obs.prior_locations.get(rd.target_id)
        observer_loc = src_loc if src_loc is not None else tgt_loc
        if observer_loc is None:
            return
        observers = self._observers_in_room(
            observer_loc, obs.agents_by_location, excluded_agents=hidden
        )
        self._append_witness_update(
            derived,
            observers=observers,
            target_type="edge",
            target_key=ekey,
            step=obs.step,
        )

    def _derive_episode_updates(
        self, derived: list[EpistemicUpdate], obs: _StepObservation
    ) -> None:
        for ep in obs.delta.episodes:
            if not ep.episode_id:
                continue
            hidden = self._hidden_triggers(ep.episode_id, ep.predicate)

            # Direct participants/witnesses always know; co-located unrestricted agents also observe.
            observers_set: set[str] = {
                eid for eid in (*ep.participants.keys(), *ep.witnesses) if eid
            }
            ep_locations = self._episode_locations(ep, obs)
            if ep_locations and "*" not in hidden:
                for loc in ep_locations:
                    observers_set.update(
                        self._observers_in_room(
                            loc, obs.agents_by_location, excluded_agents=hidden
                        )
                    )

            self._append_witness_update(
                derived,
                observers=sorted(observers_set),
                target_type="episode",
                target_key=ep.episode_id,
                step=obs.step,
            )

    @staticmethod
    def _episode_locations(ep: EpisodeInput, obs: _StepObservation) -> list[str]:
        if ep.location_id:
            return [ep.location_id]
        locations: list[str] = []
        for pid in ep.participants:
            ploc = obs.entity_locations.get(pid) or obs.prior_locations.get(pid)
            if ploc and ploc not in locations:
                locations.append(ploc)
        return locations
