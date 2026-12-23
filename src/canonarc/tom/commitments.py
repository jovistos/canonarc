"""Deterministic commitment-vs-behavior and facade-reversal detection (Layer 3).

The detector compares explicit :class:`~canonarc.models.CommitmentRecord` rows
against later :class:`~canonarc.models.ObservedBehavior` rows and abrupt
Tier-2 ``facade`` edge polarity flips. It is intentionally domain-general: no
game-specific metadata keys or role names are interpreted here.

When bound to a :class:`~canonarc.engine.timeline.Timeline`, every candidate
breach is checked through the *actor's own* POV. If the actor witnessed, or
received testimony about, an intervening episode involving the commitment
targets, the breach is suppressed: a stance change grounded in new information
is not a contradiction.

Everything here consumes only the public ``Timeline`` surface (never
``timeline.store``).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ..engine.config import RetrievalQuery
from ..epistemics import POVSpec
from ..models import (
    CommitmentRecord,
    ContradictionRecord,
    DirectedEdgeRecord,
    EpisodeRecord,
    ObservedBehavior,
)
from ..store.records import commitment_is_active_at

if TYPE_CHECKING:
    from ..engine.timeline import Timeline

_POSITIVE_POLARITIES: frozenset[str] = frozenset({"affirm", "include", "promise"})
_NEGATIVE_POLARITIES: frozenset[str] = frozenset({"deny", "exclude"})
_PRIOR_STATE_KEYS: tuple[str, ...] = (
    "prior_stated_stance",
    "previous_stated_stance",
    "prior_polarity",
)


def _polarity_sign(polarity: str) -> int | None:
    clean = str(polarity).strip().lower()
    if clean in _POSITIVE_POLARITIES:
        return 1
    if clean in _NEGATIVE_POLARITIES:
        return -1
    return None


def _terms_from_context(
    target_ids: Sequence[str],
    *,
    resolved_mentions: Sequence[Any] = (),
    entities: Sequence[Any] = (),
) -> tuple[str, ...]:
    """Collects surface terms that identify the target entities in episode text."""
    targets = {str(target) for target in target_ids if str(target).strip()}
    terms: set[str] = set(targets)
    for mention in resolved_mentions or ():
        entity_id = str(getattr(mention, "entity_id", "") or "")
        if entity_id not in targets:
            continue
        for attr in ("surface_text", "matched_phrase", "matched_via"):
            value = getattr(mention, attr, None)
            if isinstance(value, str) and value.strip():
                terms.add(value.strip())
    for entity in entities or ():
        if str(getattr(entity, "entity_id", "") or "") not in targets:
            continue
        for attr in ("canonical_name",):
            value = getattr(entity, attr, None)
            if isinstance(value, str) and value.strip():
                terms.add(value.strip())
    return tuple(sorted(terms, key=lambda item: (-len(item), item.casefold())))


def _text_mentions_any(text: str, terms: Sequence[str]) -> bool:
    folded = text.casefold()
    for term in terms:
        needle = term.casefold()
        if not needle:
            continue
        pattern = rf"(?<![0-9a-z_]){re.escape(needle)}(?![0-9a-z_])"
        if re.search(pattern, folded):
            return True
    return False


def _value_mentions_any(value: Any, terms: Sequence[str]) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return _text_mentions_any(value, terms)
    if isinstance(value, Mapping):
        return any(
            _value_mentions_any(item, terms)
            for pair in value.items()
            for item in pair
        )
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_value_mentions_any(item, terms) for item in value)
    return False


def _episode_involves_targets(
    episode: EpisodeRecord,
    target_ids: Sequence[str],
    terms: Sequence[str],
) -> bool:
    participants = episode.participants or {}
    witnesses = episode.witnesses or ()
    target_set = {str(target) for target in target_ids}
    if any(str(participant) in target_set for participant in participants):
        return True
    if any(str(witness) in target_set for witness in witnesses):
        return True
    if _value_mentions_any(episode.metadata or {}, terms):
        return True
    if _text_mentions_any(episode.summary or "", terms):
        return True
    return bool(_text_mentions_any(episode.predicate or "", terms))


def find_intervening_episode_ids(
    timeline: Timeline,
    *,
    actor_id: str,
    target_ids: Sequence[str],
    prior_step: int,
    step: int,
    exclude_episode_ids: Sequence[str] = (),
) -> tuple[str, ...]:
    """Returns episodes the actor knows about that involve the targets in between.

    Visibility is evaluated strictly from the actor's own POV using
    ``timeline.retrieve_context``; direct witnesses and testimony recaps are
    both visible to that POV, while unwitnessed secrets are not.
    """
    clean_targets = tuple(
        dict.fromkeys(str(target).strip() for target in target_ids if str(target).strip())
    )
    if not clean_targets or int(step) <= int(prior_step) + 1:
        return ()
    query = RetrievalQuery(
        mentions=clean_targets,
        pov=POVSpec.single(actor_id),
    )
    context = timeline.retrieve_context(int(step), query)
    target_set = set(clean_targets)
    terms = _terms_from_context(
        clean_targets,
        resolved_mentions=context.resolved_mentions,
        entities=[*context.entities, *context.related_entities],
    )
    excluded = {str(item) for item in exclude_episode_ids if str(item).strip()}
    found: dict[str, EpisodeRecord] = {}
    for episode in context.episodes:
        episode_id = str(episode.episode_id or "")
        if not episode_id or episode_id in excluded:
            continue
        episode_step = int(episode.step)
        if not (int(prior_step) < episode_step < int(step)):
            continue
        if not _episode_involves_targets(episode, tuple(target_set), terms):
            continue
        found.setdefault(episode_id, episode)
    ordered = sorted(
        found.values(),
        key=lambda item: (int(item.step), int(item.seq), item.episode_id),
    )
    return tuple(item.episode_id for item in ordered)


def _numeric_stance(raw: Any) -> float | None:
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value


def _state_polarity(state: Mapping[str, Any] | None) -> tuple[int, float | str] | None:
    """Extracts a signed polarity from a facade edge state."""
    if not isinstance(state, Mapping):
        return None
    for key in ("stated_stance", "stance", "polarity"):
        raw = state.get(key)
        if isinstance(raw, str):
            sign = _polarity_sign(raw)
            if sign is not None:
                return sign, raw.strip().lower()
        numeric = _numeric_stance(raw)
        if numeric is None or numeric == 0.0:
            continue
        return (1 if numeric > 0.0 else -1), numeric
    return None


def _prior_facade_polarity(
    edge: DirectedEdgeRecord,
) -> tuple[int, float | str] | None:
    prior_state = edge.prior_state
    if isinstance(prior_state, Mapping):
        extracted = _state_polarity(prior_state)
        if extracted is not None:
            return extracted
    state = edge.state if isinstance(edge.state, Mapping) else {}
    for key in _PRIOR_STATE_KEYS:
        if key not in state:
            continue
        raw = state.get(key)
        if isinstance(raw, str):
            sign = _polarity_sign(raw)
            if sign is not None:
                return sign, raw.strip().lower()
        numeric = _numeric_stance(raw)
        if numeric is not None and numeric != 0.0:
            return (1 if numeric > 0.0 else -1), numeric
    return None


class ContradictionDetector:
    """Deterministic commitment-vs-behavior and public facade-reversal detector."""

    def __init__(
        self,
        timeline: Timeline | None = None,
        *,
        max_step_window: int | None = None,
        flip_threshold: float = 0.60,
        min_prior_stance: float = 0.0,
        require_same_predicate: bool = False,
        facade_relation: str = "facade",
    ) -> None:
        self.timeline = timeline
        self.max_step_window = (
            None if max_step_window is None else max(1, int(max_step_window))
        )
        self.flip_threshold = float(flip_threshold)
        self.min_prior_stance = float(min_prior_stance)
        self.require_same_predicate = bool(require_same_predicate)
        self.facade_relation = str(facade_relation or "facade")

    def intervening_episode_ids(
        self,
        *,
        actor_id: str,
        target_ids: Sequence[str],
        prior_step: int,
        step: int,
        timeline: Timeline | None = None,
        exclude_episode_ids: Sequence[str] = (),
    ) -> tuple[str, ...]:
        effective = timeline if timeline is not None else self.timeline
        if effective is None:
            return ()
        return find_intervening_episode_ids(
            effective,
            actor_id=actor_id,
            target_ids=target_ids,
            prior_step=prior_step,
            step=step,
            exclude_episode_ids=exclude_episode_ids,
        )

    def _intervening(
        self,
        *,
        actor_id: str,
        target_ids: Sequence[str],
        prior_step: int,
        step: int,
        timeline: Timeline | None,
        exclude_episode_ids: Sequence[str] = (),
    ) -> tuple[str, ...]:
        return self.intervening_episode_ids(
            actor_id=actor_id,
            target_ids=target_ids,
            prior_step=prior_step,
            step=step,
            timeline=timeline,
            exclude_episode_ids=exclude_episode_ids,
        )

    def _predicates_match(
        self, commitment: CommitmentRecord, behavior: ObservedBehavior
    ) -> bool:
        if not self.require_same_predicate:
            return True
        left = commitment.predicate.strip().casefold()
        right = behavior.predicate.strip().casefold()
        if not left or not right:
            return True
        return left == right

    def _facade_records(
        self,
        edges: Sequence[DirectedEdgeRecord],
        *,
        actor_ids: set[str] | None,
        timeline: Timeline | None,
    ) -> list[ContradictionRecord]:
        records: list[ContradictionRecord] = []
        for edge in edges or ():
            if str(getattr(edge, "relation_type", "")) != self.facade_relation:
                continue
            actor_id = str(getattr(edge, "source_id", "") or "")
            target_id = str(getattr(edge, "target_id", "") or "")
            if not actor_id or not target_id:
                continue
            if actor_ids is not None and actor_id not in actor_ids:
                continue
            state = edge.state if isinstance(edge.state, Mapping) else {}
            current = _state_polarity(state)
            prior = _prior_facade_polarity(edge)
            if current is None or prior is None:
                continue
            current_sign, current_value = current
            prior_sign, prior_value = prior
            if current_sign == prior_sign:
                continue
            if isinstance(current_value, float) and isinstance(prior_value, float):
                if abs(current_value - prior_value) < self.flip_threshold:
                    continue
                if abs(prior_value) < self.min_prior_stance:
                    continue
            step = int(getattr(edge, "valid_from_step", 0) or 0)
            prior_step_raw = getattr(edge, "prior_step", None)
            prior_step = int(prior_step_raw) if prior_step_raw is not None else max(0, step - 1)
            if prior_step >= step:
                continue
            intervening = self._intervening(
                actor_id=actor_id,
                target_ids=(target_id,),
                prior_step=prior_step,
                step=step,
                timeline=timeline,
            )
            if intervening:
                continue
            records.append(
                ContradictionRecord(
                    actor_id=actor_id,
                    kind="facade_reversal",
                    prior_step=prior_step,
                    step=step,
                    target_ids=(target_id,),
                    intervening_episode_ids=intervening,
                    summary=(
                        f"{actor_id} reversed their public facade stance toward "
                        f"{target_id}: {prior_value} -> {current_value}"
                    ),
                )
            )
        return records

    def _breach_records(
        self,
        commitments: Sequence[CommitmentRecord],
        behaviors: Sequence[ObservedBehavior],
        *,
        actor_ids: set[str] | None,
        timeline: Timeline | None,
    ) -> list[ContradictionRecord]:
        records: list[ContradictionRecord] = []
        ordered_commitments = sorted(
            commitments,
            key=lambda item: (int(item.step), item.actor_id, item.commitment_id),
        )
        for behavior in sorted(
            behaviors,
            key=lambda item: (int(item.step), item.actor_id, item.predicate, item.episode_id or ""),
        ):
            if actor_ids is not None and behavior.actor_id not in actor_ids:
                continue
            behavior_targets = {str(target) for target in behavior.target_ids if str(target).strip()}
            if not behavior_targets:
                continue
            for commitment in ordered_commitments:
                if commitment.actor_id != behavior.actor_id:
                    continue
                if int(behavior.step) < int(commitment.step):
                    continue
                if not commitment_is_active_at(commitment, int(behavior.step)):
                    continue
                if (
                    int(behavior.step) == int(commitment.step)
                    and commitment.episode_id
                    and behavior.episode_id
                    and commitment.episode_id == behavior.episode_id
                ):
                    continue
                if (
                    self.max_step_window is not None
                    and int(behavior.step) - int(commitment.step) > self.max_step_window
                ):
                    continue
                if not self._predicates_match(commitment, behavior):
                    continue
                commitment_sign = _polarity_sign(commitment.polarity)
                behavior_sign = _polarity_sign(behavior.polarity)
                if commitment_sign is None or behavior_sign is None:
                    continue
                if commitment_sign == behavior_sign:
                    continue
                commitment_targets = {
                    str(target) for target in commitment.target_ids if str(target).strip()
                }
                overlap = tuple(sorted(commitment_targets & behavior_targets))
                if not overlap:
                    continue
                intervening = self._intervening(
                    actor_id=commitment.actor_id,
                    target_ids=overlap,
                    prior_step=int(commitment.step),
                    step=int(behavior.step),
                    timeline=timeline,
                    exclude_episode_ids=tuple(
                        item
                        for item in (commitment.episode_id, behavior.episode_id)
                        if item
                    ),
                )
                if intervening:
                    continue
                records.append(
                    ContradictionRecord(
                        actor_id=commitment.actor_id,
                        kind="commitment_breach",
                        prior_step=int(commitment.step),
                        step=int(behavior.step),
                        target_ids=overlap,
                        commitment=commitment,
                        behavior=behavior,
                        intervening_episode_ids=intervening,
                        summary=(
                            f"{commitment.actor_id} made a {commitment.polarity} "
                            f"commitment about {', '.join(overlap)} "
                            f"({commitment.predicate}) at step {commitment.step}, but "
                            f"exhibited {behavior.polarity} behavior "
                            f"({behavior.predicate}) at step {behavior.step}"
                        ),
                    )
                )
        return records

    def detect(
        self,
        commitments: Sequence[CommitmentRecord] = (),
        behaviors: Sequence[ObservedBehavior] = (),
        edges: Sequence[DirectedEdgeRecord] | None = None,
        *,
        actor_ids: Sequence[str] | None = None,
        timeline: Timeline | None = None,
        include_commitments: bool = True,
        include_facade: bool = True,
        facade_edges: Sequence[DirectedEdgeRecord] | None = None,
    ) -> list[ContradictionRecord]:
        """Detects commitment breaches and abrupt facade reversals."""
        allowed_actors = (
            {str(actor_id) for actor_id in actor_ids if str(actor_id).strip()}
            if actor_ids is not None
            else None
        )
        effective_timeline = timeline if timeline is not None else self.timeline
        edge_list = facade_edges if facade_edges is not None else edges
        if edge_list is None and effective_timeline is not None:
            edge_list = effective_timeline.snapshot().edges
        records: list[ContradictionRecord] = []
        if include_commitments:
            records.extend(
                self._breach_records(
                    tuple(commitments or ()),
                    tuple(behaviors or ()),
                    actor_ids=allowed_actors,
                    timeline=effective_timeline,
                )
            )
        if include_facade and edge_list:
            records.extend(
                self._facade_records(
                    tuple(edge_list),
                    actor_ids=allowed_actors,
                    timeline=effective_timeline,
                )
            )
        deduped: dict[
            tuple[str, str, int, int, tuple[str, ...], str, str],
            ContradictionRecord,
        ] = {}
        for record in records:
            key = (
                record.actor_id,
                record.kind,
                int(record.prior_step),
                int(record.step),
                tuple(sorted(record.target_ids)),
                record.commitment.commitment_id if record.commitment is not None else "",
                record.behavior.episode_id or "" if record.behavior is not None else "",
            )
            deduped.setdefault(key, record)
        return sorted(
            deduped.values(),
            key=lambda item: (
                int(item.step),
                int(item.prior_step),
                item.actor_id,
                item.kind,
                ",".join(sorted(item.target_ids)),
            ),
        )

    def detect_commitment_breaches(
        self,
        commitments: Sequence[CommitmentRecord],
        behaviors: Sequence[ObservedBehavior],
        *,
        actor_ids: Sequence[str] | None = None,
        timeline: Timeline | None = None,
    ) -> list[ContradictionRecord]:
        """Detects only commitment-vs-behavior breaches (no facade edges)."""
        return self.detect(
            commitments,
            behaviors,
            (),
            actor_ids=actor_ids,
            timeline=timeline,
            include_facade=False,
        )

    def detect_facade_reversals(
        self,
        edges: Sequence[DirectedEdgeRecord] = (),
        *,
        actor_ids: Sequence[str] | None = None,
        timeline: Timeline | None = None,
    ) -> list[ContradictionRecord]:
        """Detects only abrupt Tier-2 facade polarity reversals."""
        return self.detect(
            (),
            (),
            edges,
            actor_ids=actor_ids,
            timeline=timeline,
            include_commitments=False,
        )


def detect_contradictions(
    commitments: Sequence[CommitmentRecord] = (),
    behaviors: Sequence[ObservedBehavior] = (),
    edges: Sequence[DirectedEdgeRecord] | None = None,
    *,
    timeline: Timeline | None = None,
    actor_ids: Sequence[str] | None = None,
    max_step_window: int | None = None,
    flip_threshold: float = 0.60,
    min_prior_stance: float = 0.0,
    require_same_predicate: bool = False,
) -> list[ContradictionRecord]:
    """Convenience wrapper around :class:`ContradictionDetector`."""
    detector = ContradictionDetector(
        timeline,
        max_step_window=max_step_window,
        flip_threshold=flip_threshold,
        min_prior_stance=min_prior_stance,
        require_same_predicate=require_same_predicate,
    )
    return detector.detect(
        commitments,
        behaviors,
        edges,
        actor_ids=actor_ids,
        timeline=timeline,
    )


__all__ = [
    "ContradictionDetector",
    "detect_contradictions",
    "find_intervening_episode_ids",
]
