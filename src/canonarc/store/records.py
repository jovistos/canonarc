from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from ..models import (
    CommitmentRecord,
    EpistemicRepresentation,
    EpistemicScope,
    EpistemicSource,
    EpistemicStatus,
    TargetType,
)


@dataclass(frozen=True)
class BeliefRow:
    """Typed epistemic belief row returned by EpistemicRepo."""

    id: int
    timeline_id: str
    step: int
    scope: EpistemicScope
    observer_chain: list[str]
    belief_order: int
    target_type: TargetType
    target_key: str
    status: EpistemicStatus
    source: EpistemicSource
    representation: EpistemicRepresentation
    as_of_step: int | None
    believed_payload: dict[str, Any] | None
    is_deceptive: bool
    believed_embedding: bytes
    metadata: dict[str, Any] = field(default_factory=dict)
    queried_chain: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class WatermarkedRevisionRow:
    """Typed belief joined with its watermarked graph revision returned by EpistemicRepo.

    ``rev_state`` is the decoded, storage-neutral comparable state (edge state without
    ``_provenance``, entity ``state`` dict, or alias descriptor). It is never raw
    SQLite payload JSON.
    """

    id: int
    timeline_id: str
    formed_at_step: int
    scope: EpistemicScope
    observer_chain: list[str]
    belief_order: int
    target_type: TargetType
    target_key: str
    status: EpistemicStatus
    source: EpistemicSource
    representation: EpistemicRepresentation
    as_of_step: int | None
    believed_payload: dict[str, Any] | None
    is_deceptive: bool
    metadata: dict[str, Any]
    rev_step: int | None
    relation_type: str | None
    source_id: str | None
    target_id: str | None
    is_tombstone: bool
    rev_state: dict[str, Any] | None


@dataclass(frozen=True)
class TargetObserversRow:
    """Typed inverse-awareness breakdown returned by EpistemicRepo.get_target_observers."""

    is_public: bool
    public_source: EpistemicSource | None
    observers: set[str]
    observer_sources: dict[str, EpistemicSource]
    deceived_observers: set[str]
    forgotten_observers: set[str]
    suppressed_observers: set[str]
    has_divergent_belief: bool


@dataclass(frozen=True)
class HistoryEntry:
    """Single chronological interval entry returned by GraphRepo.get_history."""

    revision_id: int
    timeline_id: str
    record_type: str
    valid_from_step: int
    valid_to_step: int | None
    is_tombstone: bool
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ObserverFilter:
    """Single normalized POV filter accepted by storage repositories.

    ``observer_chains`` is a tuple of observer paths (``(("alice",), ("bob",))`` for a
    multi-observer query or ``(("alice", "bob"),)`` for a nested chain). Storage may push
    this filter down to SQL as an optimization; non-supporting backends must ignore it and
    let the engine-side projector apply the same semantics.
    """

    observer_chains: tuple[tuple[str, ...], ...] = ()
    mode: Literal["any", "all"] = "any"

    def __post_init__(self) -> None:
        normalized = tuple(
            tuple(c.strip() for c in chain if isinstance(c, str) and c.strip())
            for chain in self.observer_chains
        )
        object.__setattr__(self, "observer_chains", tuple(c for c in normalized if c))
        if self.mode not in ("any", "all"):
            raise ValueError(f"Invalid observer filter mode: {self.mode!r}.")

    @property
    def is_empty(self) -> bool:
        return not self.observer_chains

    @classmethod
    def from_chains(
        cls,
        chains: tuple[tuple[str, ...], ...] | list[tuple[str, ...]],
        *,
        mode: Literal["any", "all"] = "any",
    ) -> ObserverFilter:
        return cls(observer_chains=tuple(tuple(c) for c in chains), mode=mode)


@dataclass(frozen=True, slots=True)
class EpisodeQuery:
    """Unified episode query replacing ``EpisodeCandidateQuery`` and ``query()`` kwargs."""

    episode_ids: tuple[str, ...] | None = None
    participants: tuple[str, ...] = ()
    match_all_participants: bool = False
    predicate: str | None = None
    location_id: str | None = None
    min_salience: float = 0.0
    step_range: tuple[int, int] | None = None
    cue_entity_ids: tuple[str, ...] = ()
    pinned_episode_ids: tuple[str, ...] = ()
    query_text: str = ""
    observer_filter: ObserverFilter | None = None
    limit: int | None = None


@dataclass(frozen=True)
class TimelineDiffChange:
    """Per-subject payload difference between two timelines at a step."""

    subject_key: str
    timeline_a: dict[str, Any]
    timeline_b: dict[str, Any]


@dataclass(frozen=True)
class TimelineDiff:
    """Typed comparison of active graph states between two timelines at a step."""

    only_in_a: list[str]
    only_in_b: list[str]
    changed: list[TimelineDiffChange]
    identical: list[str]


def commitment_visible_to(
    record: CommitmentRecord,
    observer_filter: ObserverFilter | None,
) -> bool:
    """Evaluates POV-scoped visibility for a stored commitment."""
    if observer_filter is None or observer_filter.is_empty:
        return True
    scope = (record.scope or "").strip().lower()
    if scope == "public":
        return True
    if scope == "private":
        allowed = {record.actor_id}
    elif scope in ("group", "bilateral", "chain") or record.addressee_ids:
        allowed = {record.actor_id, *record.addressee_ids}
    else:
        return True

    agents_per_chain = [set(chain) for chain in observer_filter.observer_chains]
    if observer_filter.mode == "all":
        return all(bool(chain_agents) and chain_agents.issubset(allowed) for chain_agents in agents_per_chain)
    return any(bool(chain_agents) and chain_agents.issubset(allowed) for chain_agents in agents_per_chain)


def commitment_is_active_at(
    record: CommitmentRecord,
    cutoff_step: int | None,
) -> bool:
    """Returns True when a commitment is open and not expired at ``cutoff_step``."""
    if record.status != "open":
        return False
    if cutoff_step is not None and record.valid_until_step is not None:
        return int(cutoff_step) < int(record.valid_until_step)
    return True
