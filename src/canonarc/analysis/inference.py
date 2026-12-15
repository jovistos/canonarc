"""Deterministic joint-assignment inference and LLM-assisted abductive goal inversion.

This Layer 3 toolkit provides two complementary abductive primitives:

* :class:`JointAssignmentSpace` — a small, exact NumPy factor engine over finite
  hidden-role / culprit / latent-trait assignment spaces.  It supports hard
  N-ary hyperedge elimination (e.g. "at least two of these three entities are
  Evil"), numerically stable log-space Bayesian updates, exact joint subset
  queries, and native ``target_type="edge"`` epistemic write-back.
* :func:`infer_actor_goals` — an AutoToM-inspired, POV-conditioned action-to-goal
  inverter that pulls observed actor actions from the observer's single POV and
  attributed actor beliefs from a nested POV, scores closed/open hypothesis
  likelihoods with one or two structured JSON LLM calls, and performs the
  Bayesian update in NumPy.

Everything here consumes only the public :class:`~canonarc.engine.timeline.Timeline`
surface (never ``timeline.store``) and never mutates the SQLite schema.
"""

from __future__ import annotations

import json
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ..engine.config import RetrievalQuery
from ..epistemics import POVSpec
from ..extractors import JsonCompletionClient
from ..extractors.json_utils import (
    invoke_with_optional_kwargs,
    strip_json_fences,
    unpack_callable_result,
)
from ..keys import edge_subject_key
from ..models import EpistemicUpdate
from .types import RecapLinkerClient

if TYPE_CHECKING:
    from ..engine.timeline import Timeline

GoalInferenceClient = RecapLinkerClient

_GOAL_SYSTEM_PROMPT = (
    "You are a precise, calibrated abductive theory-of-mind reasoner. "
    "You infer hidden goals, motives, or identities strictly from the evidence "
    "available to the given observer. Never invent unseen facts. "
    "Give comparative, calibrated likelihoods rather than verbalized certainty. "
    "Return strict JSON only."
)


# ---------------------------------------------------------------------------
# Deterministic joint assignment space
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SubsetCountConstraint:
    """Hard N-ary cardinality constraint over a subset of entities.

    The constraint is satisfied by an assignment when the number of entities in
    ``entities`` whose label is in ``target_labels`` lies in
    ``[min_count, max_count]`` (with ``max_count=None`` meaning unbounded above).
    """

    entities: frozenset[str]
    target_labels: frozenset[str]
    min_count: int = 0
    max_count: int | None = None
    reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "entities", frozenset(self.entities))
        object.__setattr__(self, "target_labels", frozenset(self.target_labels))
        if not self.entities:
            raise ValueError("SubsetCountConstraint requires at least one entity")
        if not self.target_labels:
            raise ValueError("SubsetCountConstraint requires at least one target label")
        if int(self.min_count) < 0:
            raise ValueError("min_count must be >= 0")
        if self.max_count is not None and int(self.max_count) < int(self.min_count):
            raise ValueError("max_count must be >= min_count")
        object.__setattr__(self, "min_count", int(self.min_count))
        if self.max_count is not None:
            object.__setattr__(self, "max_count", int(self.max_count))

    def count_in(self, assignment: Mapping[str, str]) -> int:
        """Counts assigned entities in ``entities`` that carry a target label."""
        return sum(
            1
            for entity_id in self.entities
            if assignment.get(entity_id) in self.target_labels
        )

    def is_satisfied(self, assignment: Mapping[str, str]) -> bool:
        count = self.count_in(assignment)
        if count < self.min_count:
            return False
        return self.max_count is None or count <= self.max_count

    def violated_assignment_indices(
        self, assignments: Sequence[Mapping[str, str]]
    ) -> np.ndarray:
        """Returns a boolean mask of assignments that violate this constraint."""
        return np.fromiter(
            (not self.is_satisfied(assignment) for assignment in assignments),
            dtype=bool,
            count=len(assignments),
        )


def _log_normalize(log_weights: np.ndarray) -> np.ndarray | None:
    """Returns log-probabilities normalized with log-sum-exp stability, or ``None``."""
    finite = np.isfinite(log_weights)
    if not bool(finite.any()):
        return None
    max_finite = float(np.max(log_weights[finite]))
    shifted = np.full(log_weights.shape, -np.inf, dtype=float)
    shifted[finite] = log_weights[finite] - max_finite
    exp_weights = np.exp(shifted)
    total = float(exp_weights.sum())
    if not math.isfinite(total) or total <= 0.0:
        return None
    with np.errstate(divide="ignore"):
        normalized = np.where(
            np.isfinite(log_weights),
            log_weights - (max_finite + math.log(total)),
            -np.inf,
        )
    return normalized.astype(float)


class JointAssignmentSpace:
    """Exact finite distribution over hidden multi-label entity assignments.

    Every world assigns exactly one label from ``labels`` to every entity.  The
    representation is a dense vector of log-weights, which keeps this engine at
    well under a millisecond for the small spaces typical of social deduction
    and mystery games (e.g. 60 worlds for a 5-player Avalon role layout).
    """

    def __init__(
        self,
        entities: Sequence[str],
        labels: Sequence[str],
        assignments: Sequence[Mapping[str, str]],
        *,
        prior_weights: Sequence[float] | None = None,
    ) -> None:
        clean_entities = tuple(str(entity) for entity in entities)
        if not clean_entities or len(set(clean_entities)) != len(clean_entities):
            raise ValueError("entities must be non-empty and unique")
        clean_labels = tuple(str(label) for label in labels)
        if not clean_labels or len(set(clean_labels)) != len(clean_labels):
            raise ValueError("labels must be non-empty and unique")

        entity_set = set(clean_entities)
        label_set = set(clean_labels)
        normalized_assignments: list[dict[str, str]] = []
        for index, assignment in enumerate(assignments):
            if set(assignment.keys()) != entity_set:
                raise ValueError(
                    f"assignment {index} keys must match entities exactly"
                )
            world = {entity: str(assignment[entity]) for entity in clean_entities}
            unknown = {value for value in world.values() if value not in label_set}
            if unknown:
                raise ValueError(
                    f"assignment {index} uses labels outside labels: {sorted(unknown)}"
                )
            normalized_assignments.append(world)
        if not normalized_assignments:
            raise ValueError("JointAssignmentSpace requires at least one assignment")

        count = len(normalized_assignments)
        if prior_weights is None:
            weights = np.ones(count, dtype=float)
        else:
            weights = np.asarray(list(prior_weights), dtype=float)
            if weights.shape != (count,):
                raise ValueError(
                    f"prior_weights must have length {count}; got {weights.shape}"
                )
            if not bool(np.all(np.isfinite(weights))) or bool(np.any(weights <= 0.0)):
                raise ValueError("prior_weights must be finite and strictly positive")
        weights = weights / float(weights.sum())
        with np.errstate(divide="ignore"):
            initial_log_weights = np.log(weights)

        self.entities: tuple[str, ...] = clean_entities
        self.labels: tuple[str, ...] = clean_labels
        self.assignments: tuple[dict[str, str], ...] = tuple(normalized_assignments)
        self.log_weights: np.ndarray = initial_log_weights.astype(float)
        self.constraints: list[SubsetCountConstraint] = []
        self.conflict_detected: bool = False

    # -- Constructors -----------------------------------------------------
    @classmethod
    def from_label_counts(
        cls,
        entities: Sequence[str],
        label_counts: Mapping[str, int],
        *,
        pinned_labels: Mapping[str, Collection[str]] | None = None,
    ) -> JointAssignmentSpace:
        """Enumerates all distinct multiset permutations satisfying global counts.

        ``pinned_labels`` maps an entity id to the collection of labels that the
        observer already knows are possible for that entity (e.g. self-role pins
        or known-side constraints).  Worlds violating a pin are never generated.
        """
        clean_entities = tuple(str(entity) for entity in entities)
        if not clean_entities or len(set(clean_entities)) != len(clean_entities):
            raise ValueError("entities must be non-empty and unique")
        labels = tuple(str(label) for label in label_counts)
        if not labels:
            raise ValueError("label_counts must be non-empty")
        counts: dict[str, int] = {}
        for label in labels:
            value = int(label_counts[label])
            if value < 0:
                raise ValueError("label_counts values must be >= 0")
            counts[label] = value
        if sum(counts.values()) != len(clean_entities):
            raise ValueError(
                "sum(label_counts) must equal the number of entities; "
                f"got {sum(counts.values())} vs {len(clean_entities)}"
            )

        allowed_by_entity: dict[str, frozenset[str]] = {}
        for entity in clean_entities:
            allowed = frozenset(labels)
            if pinned_labels is not None and entity in pinned_labels:
                allowed = frozenset(str(label) for label in pinned_labels[entity])
                if not allowed:
                    raise ValueError(f"pinned_labels for {entity!r} is empty")
                unknown = allowed - set(labels)
                if unknown:
                    raise ValueError(
                        f"pinned_labels for {entity!r} uses unknown labels: {sorted(unknown)}"
                    )
            allowed_by_entity[entity] = allowed

        remaining = dict(counts)
        current: dict[str, str] = {}
        generated: list[dict[str, str]] = []

        def backtrack(position: int) -> None:
            if position == len(clean_entities):
                if all(value == 0 for value in remaining.values()):
                    generated.append(dict(current))
                return
            entity = clean_entities[position]
            for label in labels:
                if label not in allowed_by_entity[entity]:
                    continue
                if remaining[label] <= 0:
                    continue
                remaining[label] -= 1
                current[entity] = label
                backtrack(position + 1)
                del current[entity]
                remaining[label] += 1

        backtrack(0)
        if not generated:
            raise ValueError(
                "label_counts and pinned_labels admit zero valid assignments"
            )
        return cls(clean_entities, labels, generated)

    @classmethod
    def from_assignments(
        cls,
        entities: Sequence[str],
        assignments: Sequence[Mapping[str, str]],
        *,
        prior_weights: Sequence[float] | None = None,
    ) -> JointAssignmentSpace:
        """Builds a space from arbitrary hypothesis worlds.

        Labels are inferred from the assignment values in first-seen order.
        """
        labels: list[str] = []
        seen: set[str] = set()
        for assignment in assignments:
            for value in assignment.values():
                text = str(value)
                if text not in seen:
                    seen.add(text)
                    labels.append(text)
        return cls(
            entities,
            labels,
            assignments,
            prior_weights=prior_weights,
        )

    # -- Copy / inspection ------------------------------------------------
    def copy(self) -> JointAssignmentSpace:
        clone = JointAssignmentSpace(
            self.entities,
            self.labels,
            [dict(assignment) for assignment in self.assignments],
        )
        clone.log_weights = self.log_weights.copy()
        clone.constraints = list(self.constraints)
        clone.conflict_detected = self.conflict_detected
        return clone

    def support_size(self) -> int:
        return int(np.isfinite(self.log_weights).sum())

    def _probabilities(self) -> np.ndarray:
        normalized = _log_normalize(self.log_weights)
        if normalized is None:
            raise ValueError("JointAssignmentSpace has no surviving worlds")
        return np.exp(normalized)

    def _set_log_weights(self, candidate: np.ndarray) -> bool:
        normalized = _log_normalize(candidate)
        if normalized is None:
            self.conflict_detected = True
            return False
        self.log_weights = normalized
        return True

    # -- Hard constraints -------------------------------------------------
    def add_constraint(
        self, constraint: SubsetCountConstraint, *, allow_empty_fallback: bool = True
    ) -> bool:
        """Hard-eliminates violating worlds, preserving the prior on conflict.

        Returns ``True`` when the constraint was applied.  If every world would
        be eliminated and ``allow_empty_fallback`` is true, the pre-conflict
        distribution is preserved and ``conflict_detected`` is set instead of
        collapsing the space to ``NaN``.
        """
        unknown = set(constraint.entities) - set(self.entities)
        if unknown:
            raise ValueError(
                f"constraint references unknown entities: {sorted(unknown)}"
            )
        unknown_labels = set(constraint.target_labels) - set(self.labels)
        if unknown_labels:
            raise ValueError(
                f"constraint references unknown labels: {sorted(unknown_labels)}"
            )
        violated = constraint.violated_assignment_indices(self.assignments)
        candidate = np.where(violated, -np.inf, self.log_weights)
        self.constraints.append(constraint)
        if not bool(np.isfinite(candidate).any()):
            self.conflict_detected = True
            if allow_empty_fallback:
                return False
            raise ValueError(
                "Constraint eliminated every world"
                + (f": {constraint.reason}" if constraint.reason else "")
            )
        return self._set_log_weights(candidate)

    # -- Bayesian updates -------------------------------------------------
    def apply_world_log_likelihoods(
        self,
        log_likelihoods: Sequence[float] | np.ndarray,
        *,
        temperature: float = 1.0,
    ) -> bool:
        """Adds per-world log-likelihoods in log space and renormalizes."""
        if not math.isfinite(float(temperature)) or float(temperature) <= 0.0:
            raise ValueError("temperature must be finite and > 0")
        values = np.asarray(list(log_likelihoods), dtype=float)
        if values.shape != self.log_weights.shape:
            raise ValueError(
                f"log_likelihoods must have length {self.log_weights.shape[0]}; "
                f"got {values.shape}"
            )
        if bool(np.isnan(values).any()) or bool(np.isposinf(values).any()):
            raise ValueError("log_likelihoods must not contain NaN or +inf")
        candidate = self.log_weights + values / float(temperature)
        if not bool(np.isfinite(candidate).any()):
            self.conflict_detected = True
            return False
        return self._set_log_weights(candidate)

    def apply_world_likelihoods(
        self,
        likelihoods: Sequence[float] | np.ndarray,
        *,
        likelihood_floor: float = 1e-3,
        temperature: float = 1.0,
    ) -> bool:
        """Applies per-world likelihoods with a floor on surviving worlds.

        Hard-eliminated worlds (``-inf`` log weight) stay eliminated.  Surviving
        worlds receive ``max(likelihood, likelihood_floor)`` before taking the
        log, which prevents one noisy cue from permanently zero-locking a valid
        world.
        """
        floor = float(likelihood_floor)
        if not math.isfinite(floor) or floor <= 0.0 or floor > 1.0:
            raise ValueError("likelihood_floor must be in (0, 1]")
        values = np.asarray(list(likelihoods), dtype=float)
        if values.shape != self.log_weights.shape:
            raise ValueError(
                f"likelihoods must have length {self.log_weights.shape[0]}; "
                f"got {values.shape}"
            )
        if bool(np.isnan(values).any()) or bool(np.any(values < 0.0)):
            raise ValueError("likelihoods must be finite, non-negative values")
        surviving = np.isfinite(self.log_weights)
        clamped = np.where(surviving, np.maximum(values, floor), 1.0)
        with np.errstate(divide="ignore"):
            log_likelihoods = np.where(surviving, np.log(clamped), 0.0)
        return self.apply_world_log_likelihoods(
            log_likelihoods, temperature=temperature
        )

    def apply_entity_likelihoods(
        self,
        entity_id: str,
        label_likelihoods: Mapping[str, float],
        *,
        likelihood_floor: float = 1e-3,
        temperature: float = 1.0,
    ) -> bool:
        """Applies a per-label likelihood for one entity across all worlds."""
        if entity_id not in self.entities:
            raise ValueError(f"unknown entity {entity_id!r}")
        unknown = set(label_likelihoods.keys()) - set(self.labels)
        if unknown:
            raise ValueError(
                f"label_likelihoods references unknown labels: {sorted(unknown)}"
            )
        likelihoods = np.fromiter(
            (
                float(label_likelihoods.get(assignment[entity_id], 1.0))
                for assignment in self.assignments
            ),
            dtype=float,
            count=len(self.assignments),
        )
        return self.apply_world_likelihoods(
            likelihoods,
            likelihood_floor=likelihood_floor,
            temperature=temperature,
        )

    # -- Exact marginals and joint queries --------------------------------
    def marginals(self) -> dict[str, dict[str, float]]:
        """Returns ``P(label(e_i) = l)`` for every entity and label."""
        probabilities = self._probabilities()
        result: dict[str, dict[str, float]] = {}
        for entity_id in self.entities:
            label_mass = {label: 0.0 for label in self.labels}
            for index, assignment in enumerate(self.assignments):
                probability = float(probabilities[index])
                if probability:
                    label_mass[assignment[entity_id]] += probability
            result[entity_id] = label_mass
        return result

    def group_marginals(
        self, target_labels: Collection[str]
    ) -> dict[str, float]:
        """Returns ``P(label(e_i) in target_labels)`` for every entity."""
        targets = {str(label) for label in target_labels}
        unknown = targets - set(self.labels)
        if unknown:
            raise ValueError(f"group_marginals references unknown labels: {sorted(unknown)}")
        marginals = self.marginals()
        return {
            entity_id: float(
                sum(
                    probability
                    for label, probability in label_probs.items()
                    if label in targets
                )
            )
            for entity_id, label_probs in marginals.items()
        }

    def _subset_count_array(
        self,
        subset: Collection[str],
        target_labels: Collection[str],
    ) -> np.ndarray:
        members = tuple(str(entity) for entity in subset)
        unknown = set(members) - set(self.entities)
        if unknown:
            raise ValueError(f"prob_subset_count references unknown entities: {sorted(unknown)}")
        targets = {str(label) for label in target_labels}
        unknown_labels = targets - set(self.labels)
        if unknown_labels:
            raise ValueError(
                "prob_subset_count references unknown labels: "
                f"{sorted(unknown_labels)}"
            )
        member_set = set(members)
        counts = np.fromiter(
            (
                sum(
                    1
                    for entity_id in member_set
                    if assignment[entity_id] in targets
                )
                for assignment in self.assignments
            ),
            dtype=float,
            count=len(self.assignments),
        )
        return counts

    def prob_subset_count(
        self,
        subset: Collection[str],
        target_labels: Collection[str],
        *,
        min_count: int = 0,
        max_count: int | None = None,
    ) -> float:
        """Exact joint probability that a subset's target-label count is in range.

        For example ``prob_subset_count(team, EVIL_LABELS, max_count=0)`` is the
        exact probability that the team is 100% Good.
        """
        if int(min_count) < 0:
            raise ValueError("min_count must be >= 0")
        if max_count is not None and int(max_count) < int(min_count):
            raise ValueError("max_count must be >= min_count")
        counts = self._subset_count_array(subset, target_labels)
        mask = counts >= int(min_count)
        if max_count is not None:
            mask &= counts <= int(max_count)
        probabilities = self._probabilities()
        return float(probabilities[mask].sum())

    def subset_count_bounds(
        self,
        subset: Collection[str],
        target_labels: Collection[str],
    ) -> tuple[int, int]:
        """Min/max target-label count over all currently surviving worlds."""
        counts = self._subset_count_array(subset, target_labels)
        surviving = counts[np.isfinite(self.log_weights)]
        if surviving.size == 0:
            return 0, 0
        return int(surviving.min()), int(surviving.max())

    def prob_entity_label(self, entity_id: str, labels: Collection[str]) -> float:
        """Convenience wrapper for one entity's probability of a label group."""
        return self.group_marginals(labels)[entity_id]

    def entropy(self, normalized: bool = True) -> float:
        """Shannon entropy of the world distribution (nats, optionally normalized)."""
        probabilities = self._probabilities()
        positive = probabilities[probabilities > 0.0]
        entropy = float(-np.sum(positive * np.log(positive)))
        if not normalized:
            return entropy
        support = self.support_size()
        if support <= 1:
            return 0.0
        return float(entropy / math.log(support))

    def map_assignment(self) -> dict[str, str]:
        """Returns the highest-probability world's entity -> label mapping."""
        index = int(np.argmax(self.log_weights))
        return dict(self.assignments[index])

    # -- Epistemic write-back --------------------------------------------
    def to_epistemic_updates(
        self,
        observer_id: str,
        *,
        relation_type: str = "inferred_role",
        group_labels: Mapping[str, Collection[str]] | None = None,
    ) -> list[EpistemicUpdate]:
        """Emits edge-targeted ``source="inference"`` updates for other entities.

        Using ``target_type="edge"`` avoids the perception-clobbering problem
        documented for entity-scoped goal payloads: a later direct perception of
        the actor cannot overwrite the observer's inferred-role edge.
        """
        marginals = self.marginals()
        map_world = self.map_assignment()
        group_names = dict(group_labels or {})
        entropy = self.entropy(normalized=False)
        normalized_entropy = self.entropy(normalized=True)
        support = self.support_size()
        updates: list[EpistemicUpdate] = []
        for entity_id in self.entities:
            if entity_id == observer_id:
                continue
            label_posteriors = marginals[entity_id]
            group_posteriors = {
                name: float(
                    sum(
                        probability
                        for label, probability in label_posteriors.items()
                        if label in set(labels)
                    )
                )
                for name, labels in group_names.items()
            }
            payload: dict[str, Any] = {
                "relation_type": relation_type,
                "label_posterior": {
                    label: float(probability)
                    for label, probability in label_posteriors.items()
                },
                "map_label": map_world[entity_id],
                "group_posterior": group_posteriors,
                "entropy": entropy,
                "normalized_entropy": normalized_entropy,
                "support_size": support,
            }
            updates.append(
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=[observer_id],
                    target_type="edge",
                    target_key=edge_subject_key(
                        observer_id, entity_id, relation_type
                    ),
                    status="active",
                    source="inference",
                    believed_payload=payload,
                    metadata={
                        "method": "joint_assignment_space",
                        "entropy": entropy,
                        "normalized_entropy": normalized_entropy,
                        "support_size": support,
                    },
                )
            )
        return updates


# ---------------------------------------------------------------------------
# POV-conditioned LLM action-to-goal inversion
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GoalInferenceResult:
    """Structured posterior from :func:`infer_actor_goals`."""

    observer_id: str
    actor_id: str
    hypotheses: tuple[str, ...] = ()
    posterior: dict[str, float] = field(default_factory=dict)
    prior: dict[str, float] = field(default_factory=dict)
    likelihoods: dict[str, float] = field(default_factory=dict)
    entropy: float = 0.0
    normalized_entropy: float = 0.0
    map_hypothesis: str = ""
    committed: bool = False
    updates: tuple[EpistemicUpdate, ...] = ()
    evidence_episode_ids: tuple[str, ...] = ()
    attributed_belief_episode_ids: tuple[str, ...] = ()
    open_set: bool = False


def _episode_involves(episode: Any, actor_id: str) -> bool:
    participants = getattr(episode, "participants", None) or {}
    return actor_id in participants


@dataclass(frozen=True)
class _ActionEvidence:
    episode_id: str
    step: int
    predicate: str
    summary: str


def _collect_pov_evidence(
    timeline: Timeline,
    *,
    observer_id: str,
    actor_id: str,
    max_episodes: int,
) -> tuple[list[_ActionEvidence], list[_ActionEvidence], int]:
    """Two POV queries (Gotcha #1): observed actions and attributed actor beliefs."""
    snapshot = timeline.snapshot()
    step = int(snapshot.step)
    query_step = step + 1

    def _query(pov: POVSpec) -> list[Any]:
        context = timeline.retrieve_context(
            query_step,
            RetrievalQuery(
                pov=pov,
                top_k_episodes=max_episodes,
                top_k_voice=0,
                fallback_on_empty_mentions="all",
                skip_semantic_scoring=True,
            ),
        )
        return list(getattr(context, "episodes", ()) or ())

    observed = [
        event
        for event in _query(
            POVSpec.single(
                observer_id,
                epistemic_default="closed",
                include_epistemic_gaps=True,
            )
        )
        if _episode_involves(event, actor_id)
    ]
    attributed = _query(
        POVSpec.nested(
            observer_id,
            actor_id,
            epistemic_default="closed",
            include_epistemic_gaps=True,
        )
    )

    def _to_evidence(events: Sequence[Any]) -> list[_ActionEvidence]:
        ordered = sorted(
            events,
            key=lambda event: (
                int(getattr(event, "step", 0)),
                int(getattr(event, "seq", 0)),
                str(getattr(event, "episode_id", "")),
            ),
        )
        return [
            _ActionEvidence(
                episode_id=str(getattr(event, "episode_id", "")),
                step=int(getattr(event, "step", 0)),
                predicate=str(getattr(event, "predicate", "")),
                summary=str(getattr(event, "summary", "")),
            )
            for event in ordered
        ]

    return _to_evidence(observed), _to_evidence(attributed), step


def _format_evidence(evidence: Sequence[_ActionEvidence]) -> str:
    if not evidence:
        return "- (none)"
    return "\n".join(
        f"- [{entry.episode_id}] step {entry.step} ({entry.predicate}): {entry.summary}"
        for entry in evidence
    )


def _build_hypothesis_prompt(
    *,
    observer_id: str,
    actor_id: str,
    actions: Sequence[_ActionEvidence],
    beliefs: Sequence[_ActionEvidence],
    max_hypotheses: int,
    null_hypothesis: str | None,
) -> str:
    lines = [
        "Infer plausible hidden goals, motives, or identities that would explain the actor's observed behavior from the OBSERVER's point of view.",
        "",
        f"Observer: {observer_id}",
        f"Actor: {actor_id}",
        "",
        "Observed actor actions (only events the observer witnessed or learned about):",
        _format_evidence(actions),
        "",
        "What the observer believes the actor knew or believed at those times:",
        _format_evidence(beliefs),
        "",
        "Instructions:",
        f"- Propose up to {max_hypotheses} distinct candidate hypotheses.",
        "- Each hypothesis must be a short, concrete phrase (a hidden goal, motive, loyalty, or identity).",
        "- Do NOT include a routine/no-hidden-agenda baseline; it is added automatically.",
        "- Do not invent events not listed above.",
        "",
        "Return strict JSON:",
        '{"hypotheses": ["<hypothesis>", "..."]}',
    ]
    if null_hypothesis:
        lines.append(f"(The system will separately add the null hypothesis: {null_hypothesis!r}.)")
    return "\n".join(lines)


def _build_likelihood_prompt(
    *,
    observer_id: str,
    actor_id: str,
    actions: Sequence[_ActionEvidence],
    beliefs: Sequence[_ActionEvidence],
    hypotheses: Sequence[str],
) -> str:
    hypothesis_lines = "\n".join(
        f"{index + 1}. {hypothesis}" for index, hypothesis in enumerate(hypotheses)
    )
    return "\n".join(
        [
            "Score how well each candidate hypothesis explains the actor's observed behavior, given what the observer believes the actor knew.",
            "",
            f"Observer: {observer_id}",
            f"Actor: {actor_id}",
            "",
            "Observed actor actions:",
            _format_evidence(actions),
            "",
            "Actor beliefs attributed by the observer:",
            _format_evidence(beliefs),
            "",
            "Candidate hypotheses:",
            hypothesis_lines,
            "",
            "Instructions:",
            "- For each hypothesis return a likelihood in [0, 1]: how probable the observed action pattern is if that hypothesis were true.",
            "- These are relative likelihoods, not guaranteed probabilities; use the full range and keep them calibrated.",
            "- Include every hypothesis exactly once using its exact text.",
            "- Do not invent evidence.",
            "",
            "Return strict JSON:",
            '{"likelihoods": [{"hypothesis": "<exact text>", "likelihood": 0.0, "rationale": "<short>"}]}',
        ]
    )


def _parse_json_payload(raw: Any) -> Any:
    payload = raw
    if isinstance(payload, str):
        cleaned = strip_json_fences(payload)
        if not cleaned:
            return None
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            return None
    return payload


def _parse_hypotheses(raw: Any) -> list[str]:
    payload = _parse_json_payload(raw)
    if isinstance(payload, Mapping):
        items = payload.get("hypotheses")
        if items is None:
            items = payload.get("candidate_hypotheses")
    elif isinstance(payload, list):
        items = payload
    else:
        return []
    if not isinstance(items, list):
        return []
    hypotheses: list[str] = []
    for item in items:
        text: str | None = None
        if isinstance(item, str):
            text = item.strip()
        elif isinstance(item, Mapping):
            candidate = item.get("hypothesis") or item.get("goal") or item.get("label")
            if isinstance(candidate, str):
                text = candidate.strip()
        if text and text not in hypotheses:
            hypotheses.append(text)
    return hypotheses


def _parse_likelihoods(
    raw: Any, hypotheses: Sequence[str]
) -> dict[str, float | None]:
    payload = _parse_json_payload(raw)
    if isinstance(payload, Mapping):
        inner: Any = payload
        for key in ("likelihoods", "scores", "likelihood_scores"):
            if key in payload:
                inner = payload[key]
                break
    elif isinstance(payload, list):
        inner = payload
    else:
        return {hypothesis: None for hypothesis in hypotheses}

    values: dict[str, float] = {}
    if isinstance(inner, Mapping):
        for key, value in inner.items():
            if not isinstance(key, str):
                continue
            numeric = _coerce_likelihood(value)
            if numeric is not None:
                values[key.strip()] = numeric
    elif isinstance(inner, list):
        for item in inner:
            if not isinstance(item, Mapping):
                continue
            hypothesis_text = (
                item.get("hypothesis") or item.get("goal") or item.get("label")
            )
            if not isinstance(hypothesis_text, str):
                continue
            numeric = _coerce_likelihood(
                item.get("likelihood")
                if "likelihood" in item
                else item.get(
                    "score",
                    item.get("probability", item.get("likelihood_score")),
                )
            )
            if numeric is not None:
                values[hypothesis_text.strip()] = numeric

    lowered = {key.lower(): value for key, value in values.items()}
    result: dict[str, float | None] = {}
    for hypothesis in hypotheses:
        if hypothesis in values:
            result[hypothesis] = values[hypothesis]
        else:
            result[hypothesis] = lowered.get(hypothesis.lower())
    return result


def _coerce_likelihood(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or numeric < 0.0:
        return None
    return min(1.0, numeric)


def _invoke_goal_client(
    client: GoalInferenceClient,
    prompt: str,
    *,
    max_tokens: int | None,
    temperature: float | None,
) -> Any:
    if isinstance(client, JsonCompletionClient):
        raw_text, _client_usage = client.call_json_api(
            prompt,
            system_prompt=_GOAL_SYSTEM_PROMPT,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return raw_text
    if callable(client):
        raw = invoke_with_optional_kwargs(
            client,
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        unpacked, _callable_usage = unpack_callable_result(raw)
        return unpacked
    raise TypeError(
        f"client must be a JsonCompletionClient or callable, got {type(client).__name__}"
    )


def _normalize_prior(
    hypotheses: Sequence[str], prior: Mapping[str, float] | None
) -> np.ndarray:
    count = len(hypotheses)
    if prior is None:
        return np.full(count, 1.0 / count, dtype=float)
    values = np.empty(count, dtype=float)
    for index, hypothesis in enumerate(hypotheses):
        if hypothesis in prior:
            raw = float(prior[hypothesis])
        else:
            raw = 1e-6
        if not math.isfinite(raw) or raw < 0.0:
            raise ValueError(
                f"prior value for {hypothesis!r} must be finite and >= 0"
            )
        values[index] = raw
    total = float(values.sum())
    if total <= 0.0:
        raise ValueError("prior must have positive total mass over hypotheses")
    return values / total


def _build_goal_updates(
    *,
    observer_id: str,
    actor_id: str,
    relation_type: str,
    hypotheses: Sequence[str],
    posterior: Mapping[str, float],
    map_hypothesis: str,
    entropy: float,
    normalized_entropy: float,
    evidence_ids: Sequence[str],
    belief_ids: Sequence[str],
    step: int,
) -> EpistemicUpdate:
    payload: dict[str, Any] = {
        "relation_type": relation_type,
        "map_hypothesis": map_hypothesis,
        "posterior": {
            hypothesis: float(posterior.get(hypothesis, 0.0))
            for hypothesis in hypotheses
        },
        "entropy": float(entropy),
        "normalized_entropy": float(normalized_entropy),
    }
    return EpistemicUpdate(
        scope="chain",
        observer_chain=[observer_id],
        target_type="edge",
        target_key=edge_subject_key(observer_id, actor_id, relation_type),
        status="active",
        source="inference",
        as_of_step=step,
        believed_payload=payload,
        metadata={
            "method": "infer_actor_goals",
            "evidence_episode_ids": list(evidence_ids),
            "attributed_belief_episode_ids": list(belief_ids),
            "hypothesis_count": len(hypotheses),
        },
    )


def infer_actor_goals(
    timeline: Timeline,
    *,
    observer_id: str,
    actor_id: str,
    client: GoalInferenceClient,
    candidate_hypotheses: Sequence[str] = (),
    num_generated_hypotheses: int = 4,
    null_hypothesis: str | None = "routine behavior / no hidden agenda",
    max_episodes: int = 20,
    prior: Mapping[str, float] | None = None,
    likelihood_floor: float = 1e-3,
    posterior_temperature: float = 1.0,
    commit_entropy_threshold: float = 0.5,
    min_posterior: float = 0.65,
    relation_type: str = "inferred_goal",
    apply: bool = False,
    max_tokens: int | None = 1024,
    llm_temperature: float | None = 0.0,
) -> GoalInferenceResult:
    """Infers an actor's hidden goal/identity from an observer's POV.

    Closed-set callers pass ``candidate_hypotheses`` and pay **one** JSON LLM
    call.  Open-set callers (no candidates) pay **two** calls: one to propose
    hypotheses and one to score likelihoods.  The Bayesian update itself is
    exact NumPy math.
    """
    if not math.isfinite(float(posterior_temperature)) or float(posterior_temperature) <= 0.0:
        raise ValueError("posterior_temperature must be finite and > 0")
    if not (0.0 < float(likelihood_floor) <= 1.0):
        raise ValueError("likelihood_floor must be in (0, 1]")
    if int(max_episodes) < 1:
        raise ValueError("max_episodes must be >= 1")
    if not math.isfinite(float(commit_entropy_threshold)) or not (
        0.0 <= float(commit_entropy_threshold) <= 1.0
    ):
        raise ValueError("commit_entropy_threshold must be in [0, 1]")

    actions, attributed_beliefs, step = _collect_pov_evidence(
        timeline,
        observer_id=observer_id,
        actor_id=actor_id,
        max_episodes=int(max_episodes),
    )

    open_set = False
    explicit = [
        str(hypothesis).strip()
        for hypothesis in candidate_hypotheses
        if isinstance(hypothesis, str) and str(hypothesis).strip()
    ]
    explicit = list(dict.fromkeys(explicit))
    if not explicit:
        open_set = True
        if not actions:
            return GoalInferenceResult(
                observer_id=observer_id,
                actor_id=actor_id,
                open_set=True,
            )
        generated_raw = _invoke_goal_client(
            client,
            _build_hypothesis_prompt(
                observer_id=observer_id,
                actor_id=actor_id,
                actions=actions,
                beliefs=attributed_beliefs,
                max_hypotheses=max(1, int(num_generated_hypotheses)),
                null_hypothesis=null_hypothesis,
            ),
            max_tokens=max_tokens,
            temperature=llm_temperature,
        )
        generated = _parse_hypotheses(generated_raw)
        explicit = list(
            dict.fromkeys(generated[: max(1, int(num_generated_hypotheses))])
        )

    hypotheses = list(explicit)
    if null_hypothesis and null_hypothesis not in hypotheses:
        hypotheses.append(null_hypothesis)
    hypotheses = list(dict.fromkeys(hypotheses))
    if not hypotheses:
        return GoalInferenceResult(
            observer_id=observer_id,
            actor_id=actor_id,
            open_set=open_set,
        )

    evidence_ids = tuple(entry.episode_id for entry in actions)
    belief_ids = tuple(entry.episode_id for entry in attributed_beliefs)

    if actions:
        raw_likelihoods = _invoke_goal_client(
            client,
            _build_likelihood_prompt(
                observer_id=observer_id,
                actor_id=actor_id,
                actions=actions,
                beliefs=attributed_beliefs,
                hypotheses=hypotheses,
            ),
            max_tokens=max_tokens,
            temperature=llm_temperature,
        )
        parsed_likelihoods = _parse_likelihoods(raw_likelihoods, hypotheses)
        likelihoods = np.array(
            [
                max(float(likelihood_floor), parsed_likelihoods[hypothesis] or 0.0)
                for hypothesis in hypotheses
            ],
            dtype=float,
        )
    else:
        likelihoods = np.ones(len(hypotheses), dtype=float)

    prior_values = _normalize_prior(hypotheses, prior)
    with np.errstate(divide="ignore"):
        log_prior = np.log(prior_values)
        log_likelihood = np.log(np.clip(likelihoods, likelihood_floor, 1.0))
    log_posterior = log_prior + log_likelihood / float(posterior_temperature)
    max_log = float(np.max(log_posterior))
    if not math.isfinite(max_log):
        log_posterior = log_prior
        max_log = float(np.max(log_posterior))
    weights = np.exp(log_posterior - max_log)
    total = float(weights.sum())
    if not math.isfinite(total) or total <= 0.0:
        weights = np.full(len(hypotheses), 1.0 / len(hypotheses), dtype=float)
    else:
        weights = weights / total

    entropy = float(
        -np.sum(weights[weights > 0.0] * np.log(weights[weights > 0.0]))
    )
    normalized_entropy = (
        float(entropy / math.log(len(hypotheses))) if len(hypotheses) > 1 else 0.0
    )
    map_index = int(np.argmax(weights))
    map_hypothesis = hypotheses[map_index]
    posterior = {
        hypothesis: float(weights[index])
        for index, hypothesis in enumerate(hypotheses)
    }
    likelihood_map = {
        hypothesis: float(likelihoods[index])
        for index, hypothesis in enumerate(hypotheses)
    }
    prior_map = {
        hypothesis: float(prior_values[index])
        for index, hypothesis in enumerate(hypotheses)
    }

    confident = (
        normalized_entropy <= float(commit_entropy_threshold)
        or float(weights[map_index]) >= float(min_posterior)
    )
    updates: tuple[EpistemicUpdate, ...] = ()
    if confident:
        updates = (
            _build_goal_updates(
                observer_id=observer_id,
                actor_id=actor_id,
                relation_type=relation_type,
                hypotheses=hypotheses,
                posterior=posterior,
                map_hypothesis=map_hypothesis,
                entropy=entropy,
                normalized_entropy=normalized_entropy,
                evidence_ids=evidence_ids,
                belief_ids=belief_ids,
                step=step,
            ),
        )

    committed = False
    if apply and updates:
        timeline.epistemics.record(step, list(updates))
        committed = True

    return GoalInferenceResult(
        observer_id=observer_id,
        actor_id=actor_id,
        hypotheses=tuple(hypotheses),
        posterior=posterior,
        prior=prior_map,
        likelihoods=likelihood_map,
        entropy=entropy,
        normalized_entropy=normalized_entropy,
        map_hypothesis=map_hypothesis,
        committed=committed,
        updates=updates,
        evidence_episode_ids=evidence_ids,
        attributed_belief_episode_ids=belief_ids,
        open_set=open_set,
    )


def revise_edge_credence(
    timeline: Timeline,
    *,
    observer_id: str,
    target_id: str,
    relation_type: str = "credence",
    likelihood_ratio: float = 1.0,
    default_credence: float | None = None,
    min_credence: float = 0.05,
    max_credence: float = 1.0,
    reason: str = "",
    apply: bool = False,
    at_step: int | None = None,
    step: int | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> float:
    """Revises an observer->target edge credence with a log-odds Bayesian update.

    The current credence is read through the public POV resolver (never the
    storage backend).  A missing edge starts from ``default_credence`` (which
    defaults to 1.0 for ``relation_type="credence"`` speaker-trust edges and
    0.5 otherwise).  The update is::

        logit(new) = logit(current) + log(likelihood_ratio)

    clamped to ``[min_credence, max_credence]``.  When the current credence sits
    at a numerical boundary, a finite odds guard derived from the clamp bounds
    keeps a discount (or boost) meaningful instead of leaving the value stuck
    at 0.0/1.0.
    """
    ratio = float(likelihood_ratio)
    if not math.isfinite(ratio) or ratio <= 0.0:
        raise ValueError("likelihood_ratio must be finite and > 0")
    lower = float(min_credence)
    upper = float(max_credence)
    if not (0.0 <= lower <= upper <= 1.0):
        raise ValueError("credence bounds must satisfy 0 <= min <= max <= 1")
    clean_observer = str(observer_id).strip()
    clean_target = str(target_id).strip()
    if not clean_observer or not clean_target:
        raise ValueError("observer_id and target_id must be non-empty")

    read_step = at_step if at_step is not None else step
    if read_step is None:
        try:
            read_step = int(timeline.info().head_step)
        except Exception:  # noqa: BLE001 - optional diagnostic helper
            read_step = None

    if default_credence is None:
        current = 1.0 if relation_type == "credence" else 0.5
    else:
        current = float(default_credence)

    target_key = edge_subject_key(clean_observer, clean_target, relation_type)
    resolved = timeline.epistemics.resolve_pov(
        [clean_observer], at_step=read_step
    )
    for belief in resolved:
        if (
            belief.target_type == "edge"
            and belief.target_key == target_key
            and isinstance(belief.believed_value, Mapping)
        ):
            raw_credence = belief.believed_value.get("credence")
            if raw_credence is not None:
                try:
                    current = float(raw_credence)
                except (TypeError, ValueError):
                    pass
            break

    current = min(max(current, 0.0), 1.0)
    lo = max(lower, 1e-6)
    hi = min(upper, 1.0)
    current_clamped = min(max(current, lo), hi)
    if math.isclose(ratio, 1.0, rel_tol=0.0, abs_tol=1e-12):
        new_credence = current_clamped
    else:
        # Odds ceiling.  When max_credence is exactly 1.0, derive a finite
        # ceiling from the lower bound so boundary credences can still be
        # discounted.
        if hi < 1.0:
            max_odds = hi / (1.0 - hi)
        else:
            max_odds = max(1.0, (1.0 - lo) / lo) if lo < 1.0 else 1.0
        if current_clamped >= 1.0:
            odds = max_odds
        else:
            odds = current_clamped / (1.0 - current_clamped)
        odds = min(max(odds, 0.0), max_odds)
        new_odds = odds * ratio
        new_credence = new_odds / (1.0 + new_odds)
    new_credence = min(max(new_credence, lower), upper)
    new_credence = round(float(new_credence), 6)

    if apply:
        commit_step = int(read_step) if read_step is not None else int(
            timeline.info().head_step
        )
        update_metadata = dict(metadata) if metadata else {}
        update_metadata.setdefault("method", "credence_revision")
        update_metadata.setdefault("likelihood_ratio", ratio)
        timeline.epistemics.record(
            commit_step,
            [
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=[clean_observer],
                    target_type="edge",
                    target_key=target_key,
                    status="active",
                    source="inference",
                    as_of_step=commit_step,
                    believed_payload={
                        "credence": new_credence,
                        "last_reason": str(reason or ""),
                    },
                    metadata=update_metadata,
                )
            ],
        )
    return float(new_credence)


__all__ = [
    "GoalInferenceClient",
    "GoalInferenceResult",
    "JointAssignmentSpace",
    "SubsetCountConstraint",
    "infer_actor_goals",
    "revise_edge_credence",
]
