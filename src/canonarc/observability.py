from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Protocol, runtime_checkable

from .keys import edge_subject_key
from .models import (
    DirectedEdgeRecord,
    EntityRecord,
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

    def _extract_location(self, state: Mapping[str, object]) -> str | None:
        val = state.get(self.location_state_key)
        if val is None and self.location_state_key != "location_id":
            val = state.get("location_id")
        if isinstance(val, str) and val.strip():
            return val.strip()
        return None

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

    def derive_epistemics(
        self,
        *,
        step: int,
        delta: StepDelta,
        active_entities: Sequence[EntityRecord],
        active_edges: Sequence[DirectedEdgeRecord],
    ) -> list[EpistemicUpdate]:
        # 1. Build pre-delta entity kinds and locations
        entity_kinds: dict[str, str] = {e.entity_id: e.kind for e in active_entities}
        entity_locations: dict[str, str] = {}
        for ent in active_entities:
            loc = self._extract_location(ent.state)
            if loc is not None:
                entity_locations[ent.entity_id] = loc
        for edge in active_edges:
            if edge.relation_type == self.location_relation and edge.target_id:
                entity_locations[edge.source_id] = edge.target_id

        # 2. Compute post-delta locations and track old locations for entities that move or are removed
        prior_locations: dict[str, str] = dict(entity_locations)
        removed_entities: set[str] = set()

        for ed in delta.entities:
            if ed.remove:
                removed_entities.add(ed.entity_id)
                entity_locations.pop(ed.entity_id, None)
                continue
            if ed.kind is not None:
                entity_kinds[ed.entity_id] = ed.kind
            elif ed.entity_id not in entity_kinds:
                entity_kinds[ed.entity_id] = "character"
            if self.location_state_key in ed.state or (
                self.location_state_key != "location_id" and "location_id" in ed.state
            ):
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

        # 3. Map each location_id to its active post-delta agents
        agents_by_location: dict[str, set[str]] = {}
        for eid, loc in entity_locations.items():
            if eid in removed_entities:
                continue
            if entity_kinds.get(eid) in self.agent_kinds:
                agents_by_location.setdefault(loc, set()).add(eid)

        derived: list[EpistemicUpdate] = []

        # 4. Derive watermarks for mutated entities
        for ed in delta.entities:
            hidden_set = self.hidden_triggers.get(ed.entity_id, set())
            if hidden_set:
                if "*" in hidden_set:
                    continue
                if ed.state and set(ed.state.keys()).issubset(hidden_set):
                    continue

            new_loc = entity_locations.get(ed.entity_id)
            old_loc = prior_locations.get(ed.entity_id)

            # Emit old_loc departure updates BEFORE new_loc arrival updates so that
            # a departing agent's own 1st-order belief resolves to its new_loc watermark
            # while Order-2 departure knowledge (e.g. ["alice", "bob"]) matches old_loc.
            if old_loc is not None and old_loc != new_loc:
                remaining_old = self._observers_in_room(
                    old_loc, agents_by_location, excluded_agents=hidden_set
                )
                if remaining_old:
                    departing_is_witness = (
                        entity_kinds.get(ed.entity_id) in self.agent_kinds
                        and ed.entity_id not in removed_entities
                        and ed.entity_id not in self.restricted_rooms.get(old_loc, set())
                        and ed.entity_id not in hidden_set
                    )
                    dest_restricted = (
                        self.restricted_rooms.get(new_loc, set()) if new_loc is not None else set()
                    )
                    unrestricted_old = [o for o in remaining_old if o not in dest_restricted]
                    restricted_old = [o for o in remaining_old if o in dest_restricted]

                    if unrestricted_old:
                        obs_group = list(unrestricted_old)
                        if departing_is_witness:
                            obs_group.append(ed.entity_id)
                        upd = _compile_witness_update(
                            observers=obs_group,
                            target_type="entity",
                            target_key=ed.entity_id,
                            step=step,
                        )
                        if upd is not None:
                            derived.append(upd)

                    if restricted_old:
                        # Observers restricted from new_loc witness the departure from old_loc
                        # without receiving a watermark to step (which would leak new_loc).
                        obs_group = list(restricted_old)
                        if departing_is_witness:
                            obs_group.append(ed.entity_id)
                        loc_key = (
                            "location_id"
                            if (
                                self.location_state_key not in ed.state
                                and "location_id" in ed.state
                            )
                            else self.location_state_key
                        )
                        upd = _compile_witness_update(
                            observers=obs_group,
                            target_type="entity",
                            target_key=ed.entity_id,
                            step=(step - 1) if step > 0 else None,
                            believed_payload={loc_key: None},
                        )
                        if upd is not None:
                            derived.append(upd)

            if new_loc is not None:
                observers = self._observers_in_room(
                    new_loc, agents_by_location, excluded_agents=hidden_set
                )
                upd = _compile_witness_update(
                    observers=observers,
                    target_type="entity",
                    target_key=ed.entity_id,
                    step=step,
                )
                if upd is not None:
                    derived.append(upd)

        # 5. Derive watermarks for mutated edges
        for rd in delta.edges:
            ekey = edge_subject_key(
                rd.source_id, rd.target_id, rd.relation_type
            )
            hidden_set = (
                self.hidden_triggers.get(ekey, set())
                | self.hidden_triggers.get(rd.relation_type, set())
            )
            if hidden_set:
                if "*" in hidden_set:
                    continue
                if rd.state and set(rd.state.keys()).issubset(hidden_set):
                    continue

            if rd.relation_type == self.location_relation:
                new_loc = rd.target_id if (not rd.remove and rd.target_id) else None
                old_loc = prior_locations.get(rd.source_id)
                if old_loc is not None and old_loc != new_loc:
                    remaining_old = self._observers_in_room(
                        old_loc, agents_by_location, excluded_agents=hidden_set
                    )
                    if remaining_old:
                        dest_restricted = (
                            self.restricted_rooms.get(new_loc, set())
                            if new_loc is not None
                            else set()
                        )
                        # Only propagate the new location edge to old_loc observers not restricted
                        # from new_loc (since target_key itself contains new_loc).
                        unrestricted_old = [o for o in remaining_old if o not in dest_restricted]
                        if unrestricted_old:
                            obs_group = list(unrestricted_old)
                            if (
                                entity_kinds.get(rd.source_id) in self.agent_kinds
                                and rd.source_id not in removed_entities
                                and rd.source_id not in self.restricted_rooms.get(old_loc, set())
                                and rd.source_id not in hidden_set
                            ):
                                obs_group.append(rd.source_id)
                            upd = _compile_witness_update(
                                observers=obs_group,
                                target_type="edge",
                                target_key=ekey,
                                step=step,
                            )
                            if upd is not None:
                                derived.append(upd)
                if new_loc is not None:
                    observers = self._observers_in_room(
                        new_loc, agents_by_location, excluded_agents=hidden_set
                    )
                    upd = _compile_witness_update(
                        observers=observers,
                        target_type="edge",
                        target_key=ekey,
                        step=step,
                    )
                    if upd is not None:
                        derived.append(upd)
                continue

            relevant_locs = []
            src_loc = entity_locations.get(rd.source_id) or prior_locations.get(rd.source_id)
            tgt_loc = entity_locations.get(rd.target_id) or prior_locations.get(rd.target_id)
            if src_loc is not None:
                relevant_locs.append(src_loc)
            elif tgt_loc is not None:
                relevant_locs.append(tgt_loc)

            for loc in relevant_locs:
                observers = self._observers_in_room(
                    loc, agents_by_location, excluded_agents=hidden_set
                )
                upd = _compile_witness_update(
                    observers=observers,
                    target_type="edge",
                    target_key=ekey,
                    step=step,
                )
                if upd is not None:
                    derived.append(upd)

        # 6. Derive epistemics for episodes (direct witnesses + co-located unrestricted agents)
        for ep in delta.episodes:
            if not ep.episode_id:
                continue
            hidden_set = (
                self.hidden_triggers.get(ep.episode_id, set())
                | self.hidden_triggers.get(ep.predicate, set())
            )
            observers_set: set[str] = {
                eid for eid in (*ep.participants.keys(), *ep.witnesses) if eid
            }
            ep_locations: list[str] = []
            if ep.location_id:
                ep_locations.append(ep.location_id)
            else:
                for pid in ep.participants:
                    ploc = entity_locations.get(pid) or prior_locations.get(pid)
                    if ploc and ploc not in ep_locations:
                        ep_locations.append(ploc)
            if ep_locations and "*" not in hidden_set:
                for loc in ep_locations:
                    observers_set.update(
                        self._observers_in_room(
                            loc, agents_by_location, excluded_agents=hidden_set
                        )
                    )
            upd = _compile_witness_update(
                observers=sorted(observers_set),
                target_type="episode",
                target_key=ep.episode_id,
                step=step,
            )
            if upd is not None:
                derived.append(upd)

        # 7. Append explicit updates last so manual overrides/deceptions win
        derived.extend(delta.epistemic_updates)
        return derived
