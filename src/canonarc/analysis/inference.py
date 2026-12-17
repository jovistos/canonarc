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
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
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
        return sum(1 for entity_id in self.entities if assignment.get(entity_id) in self.target_labels)

    def is_satisfied(self, assignment: Mapping[str, str]) -> bool:
        count = self.count_in(assignment)
        if count < self.min_count:
            return False
        return self.max_count is None or count <= self.max_count

    def violated_mask(
        self,
        label_matrix: np.ndarray,
        entity_positions: Sequence[int] | np.ndarray,
        target_positions: Sequence[int] | np.ndarray,
    ) -> np.ndarray:
        """Vectorized violation mask over a precomputed ``(W, N)`` label matrix.

        ``label_matrix[w, j]`` is the integer label index of entity ``j`` in
        world ``w``.  ``entity_positions`` and ``target_positions`` are the
        integer columns/labels participating in this constraint.
        """
        matrix = np.asarray(label_matrix)
        if matrix.ndim != 2:
            raise ValueError("label_matrix must be a 2-D (worlds, entities) array")
        entity_columns = np.asarray(entity_positions, dtype=np.intp)
        target_columns = np.asarray(target_positions, dtype=np.intp)
        if entity_columns.ndim != 1 or target_columns.ndim != 1:
            raise ValueError("entity_positions and target_positions must be 1-D")
        if entity_columns.size == 0 or target_columns.size == 0:
            raise ValueError("constraint positions must be non-empty")
        if bool(np.any(entity_columns < 0)) or bool(np.any(entity_columns >= matrix.shape[1])):
            raise ValueError("entity_positions contain an out-of-range column")
        counts = np.isin(matrix[:, entity_columns], target_columns).sum(axis=1)
        violated = counts < int(self.min_count)
        if self.max_count is not None:
            violated |= counts > int(self.max_count)
        return violated

    def violated_assignment_indices(
        self,
        assignments: Sequence[Mapping[str, str]] | None = None,
        *,
        label_matrix: np.ndarray | None = None,
        entity_order: Sequence[str] | None = None,
        label_order: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Returns a boolean mask of assignments that violate this constraint.

        When ``label_matrix``/``entity_order``/``label_order`` are supplied this
        is a fully vectorized matrix operation.  The legacy assignment-mapping
        path remains for callers that only have concrete worlds.
        """
        if label_matrix is not None:
            if entity_order is None or label_order is None:
                raise ValueError("entity_order and label_order are required with label_matrix")
            entity_columns = [tuple(entity_order).index(entity) for entity in self.entities]
            target_columns = [tuple(label_order).index(label) for label in self.target_labels]
            return self.violated_mask(label_matrix, entity_columns, target_columns)
        if assignments is None:
            raise ValueError("assignments or label_matrix is required")
        count = len(assignments)
        if count == 0:
            return np.zeros(0, dtype=bool)
        entities = sorted(self.entities)
        # Build a small matrix of target membership once, then reduce in NumPy.
        matrix = np.fromiter(
            (
                1 if assignment.get(entity) in self.target_labels else 0
                for assignment in assignments
                for entity in entities
            ),
            dtype=np.int8,
            count=count * len(entities),
        ).reshape(count, len(entities))
        target_counts = matrix.sum(axis=1)
        violated = target_counts < int(self.min_count)
        if self.max_count is not None:
            violated |= target_counts > int(self.max_count)
        return violated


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
                raise ValueError(f"assignment {index} keys must match entities exactly")
            world = {entity: str(assignment[entity]) for entity in clean_entities}
            unknown = {value for value in world.values() if value not in label_set}
            if unknown:
                raise ValueError(f"assignment {index} uses labels outside labels: {sorted(unknown)}")
            normalized_assignments.append(world)
        if not normalized_assignments:
            raise ValueError("JointAssignmentSpace requires at least one assignment")

        count = len(normalized_assignments)
        if prior_weights is None:
            weights = np.ones(count, dtype=float)
        else:
            weights = np.asarray(list(prior_weights), dtype=float)
            if weights.shape != (count,):
                raise ValueError(f"prior_weights must have length {count}; got {weights.shape}")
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
        self._entity_index: dict[str, int] = {entity: index for index, entity in enumerate(clean_entities)}
        self._label_index: dict[str, int] = {label: index for index, label in enumerate(clean_labels)}
        # Integer role/label matrix: the single source of truth for all exact
        # marginal, subset-count, and constraint queries.  Precomputing it once
        # turns every query into O(W*N) NumPy work with no Python world loops.
        self._label_matrix: np.ndarray = np.fromiter(
            (
                self._label_index[assignment[entity]]
                for assignment in normalized_assignments
                for entity in clean_entities
            ),
            dtype=np.int16,
            count=count * len(clean_entities),
        ).reshape(count, len(clean_entities))
        self._label_matrix.setflags(write=False)
        self._assignment_index: dict[tuple[str, ...], int] | None = None

    @property
    def assignment_index(self) -> dict[tuple[str, ...], int]:
        """Lazily built map from tuple-valued world keys to world indices.

        The assignment tuple is immutable, so this index is shared by every
        temporary :class:`DualEpistemicSpace` that uses this public space as its
        common prior.  Building it lazily keeps unprojected work proportional to
        the focal space rather than the full public world set.
        """
        if self._assignment_index is None:
            entities = self.entities
            index: dict[tuple[str, ...], int] = {}
            for world_index, assignment in enumerate(self.assignments):
                index.setdefault(
                    tuple(str(assignment[entity]) for entity in entities),
                    world_index,
                )
            self._assignment_index = index
        return self._assignment_index

    # -- Constructors -----------------------------------------------------
    @classmethod
    def from_label_counts(
        cls,
        entities: Sequence[str],
        label_counts: Mapping[str, int],
        *,
        pinned_labels: Mapping[str, Collection[str]] | None = None,
        world_predicate: Callable[[Mapping[str, str]], bool] | None = None,
    ) -> JointAssignmentSpace:
        """Enumerates all distinct multiset permutations satisfying global counts.

        ``pinned_labels`` maps an entity id to the collection of labels that the
        observer already knows are possible for that entity (e.g. self-role pins
        or known-side constraints).  Worlds violating a pin are never generated.
        ``world_predicate`` is an optional relational filter evaluated on each
        candidate mapping; it expresses constraints that flat per-entity pins
        cannot, such as "Percival sees exactly Merlin and Morgana" or "Merlin
        does not see Mordred".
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
                    raise ValueError(f"pinned_labels for {entity!r} uses unknown labels: {sorted(unknown)}")
            allowed_by_entity[entity] = allowed

        remaining = dict(counts)
        current: dict[str, str] = {}
        generated: list[dict[str, str]] = []

        def backtrack(position: int) -> None:
            if position == len(clean_entities):
                if all(value == 0 for value in remaining.values()) and (
                    world_predicate is None or world_predicate(dict(current))
                ):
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
            raise ValueError("label_counts, pinned_labels, and world_predicate admit zero valid assignments")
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

    @property
    def label_matrix(self) -> np.ndarray:
        """Read-only ``(W, N)`` matrix of integer label indices."""
        return self._label_matrix

    def entity_label_mask(self, entity_id: str, labels: Collection[str]) -> np.ndarray:
        """Boolean per-world mask for ``label(entity_id) in labels``."""
        if entity_id not in self._entity_index:
            raise ValueError(f"unknown entity {entity_id!r}")
        targets = {str(label) for label in labels}
        known = sorted(targets & set(self._label_index))
        if not known:
            return np.zeros(self.log_weights.shape, dtype=bool)
        target_indices = np.fromiter(
            (self._label_index[label] for label in known),
            dtype=np.int16,
            count=len(known),
        )
        return np.isin(self._label_matrix[:, self._entity_index[entity_id]], target_indices)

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
    def add_constraint(self, constraint: SubsetCountConstraint, *, allow_empty_fallback: bool = True) -> bool:
        """Hard-eliminates violating worlds, preserving the prior on conflict.

        Returns ``True`` when the constraint was applied.  If every world would
        be eliminated and ``allow_empty_fallback`` is true, the pre-conflict
        distribution is preserved and ``conflict_detected`` is set instead of
        collapsing the space to ``NaN``.
        """
        unknown = set(constraint.entities) - set(self.entities)
        if unknown:
            raise ValueError(f"constraint references unknown entities: {sorted(unknown)}")
        # Labels absent from this space's vocabulary can never be assigned, so
        # they contribute zero to the count.  This lets domain specs pass a
        # canonical label set (e.g. all Evil roles) into variant-specific spaces.
        known_targets = [
            label for label in constraint.target_labels if label in self._label_index
        ]
        entity_columns = np.fromiter(
            (self._entity_index[entity] for entity in constraint.entities),
            dtype=np.intp,
            count=len(constraint.entities),
        )
        if not known_targets:
            if int(constraint.min_count) > 0:
                self.conflict_detected = True
                if allow_empty_fallback:
                    return False
                raise ValueError(
                    "Constraint eliminated every world: no target labels exist in this space"
                )
            self.constraints.append(constraint)
            return True
        target_columns = np.fromiter(
            (self._label_index[label] for label in known_targets),
            dtype=np.intp,
            count=len(known_targets),
        )
        violated = constraint.violated_mask(self._label_matrix, entity_columns, target_columns)
        candidate = np.where(violated, -np.inf, self.log_weights)
        self.constraints.append(constraint)
        if not bool(np.isfinite(candidate).any()):
            self.conflict_detected = True
            if allow_empty_fallback:
                return False
            raise ValueError(
                "Constraint eliminated every world" + (f": {constraint.reason}" if constraint.reason else "")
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
            raise ValueError(f"log_likelihoods must have length {self.log_weights.shape[0]}; got {values.shape}")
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
            raise ValueError(f"likelihoods must have length {self.log_weights.shape[0]}; got {values.shape}")
        if bool(np.isnan(values).any()) or bool(np.any(values < 0.0)):
            raise ValueError("likelihoods must be finite, non-negative values")
        surviving = np.isfinite(self.log_weights)
        clamped = np.where(surviving, np.maximum(values, floor), 1.0)
        with np.errstate(divide="ignore"):
            log_likelihoods = np.where(surviving, np.log(clamped), 0.0)
        return self.apply_world_log_likelihoods(log_likelihoods, temperature=temperature)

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
            raise ValueError(f"label_likelihoods references unknown labels: {sorted(unknown)}")
        likelihoods = np.fromiter(
            (float(label_likelihoods.get(assignment[entity_id], 1.0)) for assignment in self.assignments),
            dtype=float,
            count=len(self.assignments),
        )
        return self.apply_world_likelihoods(
            likelihoods,
            likelihood_floor=likelihood_floor,
            temperature=temperature,
        )

    def apply_evidence_log_odds(
        self,
        log_odds: Sequence[float] | np.ndarray,
        *,
        weight: float = 1.0,
        max_abs_delta: float | None = None,
        center: bool = True,
    ) -> bool:
        """Adds centered, weight-damped, optionally bounded log-odds evidence.

        Unlike :meth:`apply_world_log_likelihoods`, this method is safe for
        correlated cues:

        * ``weight`` is validated in ``[0, 1]`` and can only damp, never
          amplify.  A weight of ``0.25`` scales a cue down to a quarter.
        * Log-odds are centered against the current posterior by default, so a
          uniform shift cannot accidentally favor one world.
        * ``max_abs_delta`` applies a smooth ``max_abs_delta * tanh(delta /
          max_abs_delta)`` saturation, bounding the per-world update.

        Finite inputs never eliminate a surviving world.  Hard eliminations
        belong in :meth:`add_constraint` (exact ``-inf``) or in
        :class:`RoundEvidenceAccumulator` constraints.
        """
        bias = float(weight)
        if not math.isfinite(bias) or bias < 0.0 or bias > 1.0:
            raise ValueError("weight must be finite and in [0, 1]")
        if max_abs_delta is not None:
            cap = float(max_abs_delta)
            if not math.isfinite(cap) or cap <= 0.0:
                raise ValueError("max_abs_delta must be finite and > 0")
        else:
            cap = None
        values = np.asarray(list(log_odds), dtype=float)
        if values.shape != self.log_weights.shape:
            raise ValueError(f"log_odds must have length {self.log_weights.shape[0]}; got {values.shape}")
        if bool(np.isnan(values).any()) or bool(np.isposinf(values).any()):
            raise ValueError("log_odds must not contain NaN or +inf")
        if bias == 0.0:
            return True
        centered = values.copy()
        if center:
            finite = np.isfinite(values) & np.isfinite(self.log_weights)
            if not bool(finite.any()):
                self.conflict_detected = True
                return False
            probabilities = self._probabilities()[finite]
            total = float(probabilities.sum())
            if total <= 0.0:
                self.conflict_detected = True
                return False
            mean = float(np.sum(values[finite] * probabilities) / total)
            centered = values - mean
        delta = centered * bias
        if cap is not None:
            delta = cap * np.tanh(delta / cap)
        candidate = self.log_weights + delta
        if not bool(np.isfinite(candidate).any()):
            self.conflict_detected = True
            return False
        return self._set_log_weights(candidate)

    # -- Conditioning / partition slicing ---------------------------------
    def conditioned_on_mask(self, valid_mask: np.ndarray) -> JointAssignmentSpace:
        """Returns the subspace and posterior restricted to ``valid_mask``.

        The returned space keeps the same entities/labels, drops worlds outside
        the mask (including already-dead worlds), and renormalizes the current
        posterior over the survivors.  This is the primitive behind private
        information partitions: condition a public space on one observer's
        information set to obtain that observer's exact posterior space.
        """
        raw_mask = np.asarray(valid_mask)
        if raw_mask.shape != self.log_weights.shape:
            raise ValueError(
                f"valid_mask must have one entry per world; got {raw_mask.shape} vs {self.log_weights.shape}"
            )
        keep = raw_mask.astype(bool, copy=False) & np.isfinite(self.log_weights)
        if not bool(keep.any()):
            raise ValueError("valid_mask selects no surviving worlds")
        indices = np.flatnonzero(keep)
        selected = [self.assignments[int(index)] for index in indices]
        child = JointAssignmentSpace(self.entities, self.labels, selected)
        normalized = _log_normalize(self.log_weights[keep])
        if normalized is None:  # pragma: no cover - guarded by keep.any()
            raise ValueError("valid_mask selects no surviving worlds")
        child.log_weights = normalized
        child.constraints = list(self.constraints)
        child.conflict_detected = self.conflict_detected
        return child

    def partition_posteriors(
        self, partition_ids: Sequence[Hashable] | np.ndarray
    ) -> dict[Hashable, JointAssignmentSpace]:
        """Returns one conditioned posterior space per information partition.

        ``partition_ids`` assigns each world to an equivalence class (e.g. a
        player's private view).  Partitions with no surviving worlds are
        omitted.  The result is keyed by the partition identifier and each
        value is the exact posterior :class:`JointAssignmentSpace` for that
        information set.
        """
        if isinstance(partition_ids, np.ndarray):
            if partition_ids.ndim != 1 or partition_ids.shape[0] != len(self.assignments):
                raise ValueError(f"partition_ids must have one entry per world; got shape {partition_ids.shape}")
            keys = partition_ids.tolist()
        else:
            keys = list(partition_ids)
            if len(keys) != len(self.assignments):
                raise ValueError(
                    f"partition_ids must have one entry per world; got {len(keys)} vs {len(self.assignments)}"
                )
        groups: dict[Hashable, list[int]] = {}
        for index, key in enumerate(keys):
            try:
                hash(key)
            except TypeError as exc:
                raise ValueError("partition identifiers must be hashable") from exc
            groups.setdefault(key, []).append(index)
        surviving = np.isfinite(self.log_weights)
        posteriors: dict[Hashable, JointAssignmentSpace] = {}
        for key, world_indices in groups.items():
            if not bool(surviving[world_indices].any()):
                continue
            mask = np.zeros(self.log_weights.shape, dtype=bool)
            mask[world_indices] = True
            posteriors[key] = self.conditioned_on_mask(mask)
        return posteriors

    # -- Exact marginals and joint queries --------------------------------
    def marginals(self) -> dict[str, dict[str, float]]:
        """Returns ``P(label(e_i) = l)`` for every entity and label."""
        probabilities = self._probabilities()
        result: dict[str, dict[str, float]] = {}
        for column, entity_id in enumerate(self.entities):
            label_mass = np.bincount(
                self._label_matrix[:, column],
                weights=probabilities,
                minlength=len(self.labels),
            )
            result[entity_id] = {label: float(label_mass[label_index]) for label_index, label in enumerate(self.labels)}
        return result

    def group_marginals(self, target_labels: Collection[str]) -> dict[str, float]:
        """Returns ``P(label(e_i) in target_labels)`` for every entity."""
        targets = {str(label) for label in target_labels}
        known = sorted(targets & set(self._label_index))
        if not known:
            return {entity_id: 0.0 for entity_id in self.entities}
        target_indices = np.fromiter(
            (self._label_index[label] for label in known),
            dtype=np.int16,
            count=len(known),
        )
        indicator = np.isin(self._label_matrix, target_indices).astype(float)
        probabilities = self._probabilities()
        masses = probabilities @ indicator
        return {entity_id: float(masses[column]) for column, entity_id in enumerate(self.entities)}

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
        known_targets = sorted(targets & set(self._label_index))
        if not members:
            return np.zeros(self.log_weights.shape, dtype=float)
        if not known_targets:
            return np.zeros(self.log_weights.shape, dtype=float)
        member_set = set(members)
        member_columns = np.fromiter(
            (self._entity_index[entity] for entity in member_set),
            dtype=np.intp,
            count=len(member_set),
        )
        target_indices = np.fromiter(
            (self._label_index[label] for label in known_targets),
            dtype=np.int16,
            count=len(known_targets),
        )
        matches = np.isin(self._label_matrix[:, member_columns], target_indices)
        return matches.sum(axis=1).astype(float)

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
                name: float(sum(probability for label, probability in label_posteriors.items() if label in set(labels)))
                for name, labels in group_names.items()
            }
            payload: dict[str, Any] = {
                "relation_type": relation_type,
                "label_posterior": {label: float(probability) for label, probability in label_posteriors.items()},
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
                    target_key=edge_subject_key(observer_id, entity_id, relation_type),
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
# Per-round evidence accumulation and dual-epistemic exposure
# ---------------------------------------------------------------------------


class RoundEvidenceAccumulator:
    """Accumulates correlated evidence within a round before it hits the prior.

    Speech, proposals, and votes from one round are correlated: applying each
    cue independently lets them stack into a near-degenerate posterior (for
    example, zero-fail collapse).  This helper sums all soft log-odds in a
    round, then applies one damped and capped update through
    :meth:`JointAssignmentSpace.apply_evidence_log_odds`.  Hard
    :class:`SubsetCountConstraint` eliminations are kept separate and remain
    exact ``-inf`` masks.

    A round is any hashable key, conventionally ``(mission_id, round_index)``.
    The accumulator can be bound to a space at construction or resolve one at
    commit time.
    """

    def __init__(
        self,
        space: JointAssignmentSpace | None = None,
        *,
        max_abs_delta: float | None = 1.0,
        weight: float = 1.0,
        center: bool = True,
    ) -> None:
        if space is not None and not isinstance(space, JointAssignmentSpace):
            raise TypeError("space must be a JointAssignmentSpace or None")
        if max_abs_delta is not None:
            cap = float(max_abs_delta)
            if not math.isfinite(cap) or cap <= 0.0:
                raise ValueError("max_abs_delta must be finite and > 0")
        if not math.isfinite(float(weight)) or not 0.0 <= float(weight) <= 1.0:
            raise ValueError("weight must be finite and in [0, 1]")
        self.space = space
        self.max_abs_delta = None if max_abs_delta is None else float(max_abs_delta)
        self.weight = float(weight)
        self.center = bool(center)
        self._evidence: dict[Hashable, np.ndarray] = {}
        self._constraints: dict[Hashable, list[SubsetCountConstraint]] = {}

    @property
    def pending_rounds(self) -> tuple[Hashable, ...]:
        ordered: dict[Hashable, None] = {}
        ordered.update({key: None for key in self._evidence})
        ordered.update({key: None for key in self._constraints})
        return tuple(ordered)

    def _resolve_space(self, space: JointAssignmentSpace | None) -> JointAssignmentSpace | None:
        if space is not None:
            if not isinstance(space, JointAssignmentSpace):
                raise TypeError("space must be a JointAssignmentSpace or None")
            return space
        return self.space

    def add_log_odds(
        self,
        round_key: Hashable,
        log_odds: Sequence[float] | np.ndarray,
        *,
        weight: float = 1.0,
        space: JointAssignmentSpace | None = None,
    ) -> None:
        """Adds one cue's log-odds to ``round_key`` before capping."""
        bias = float(weight)
        if not math.isfinite(bias) or bias < 0.0 or bias > 1.0:
            raise ValueError("weight must be finite and in [0, 1]")
        values = np.asarray(list(log_odds), dtype=float)
        if bool(np.isnan(values).any()) or bool(np.isposinf(values).any()):
            raise ValueError("log_odds must not contain NaN or +inf")
        target = self._resolve_space(space)
        if target is not None and values.shape != target.log_weights.shape:
            raise ValueError(
                f"log_odds must have one entry per world; got {values.shape} vs {target.log_weights.shape}"
            )
        if bias == 0.0:
            values = np.zeros_like(values)
        elif bias != 1.0:
            values = values * bias
        existing = self._evidence.get(round_key)
        if existing is None:
            self._evidence[round_key] = values
        else:
            if existing.shape != values.shape:
                raise ValueError("all cues in one round must share the same world shape")
            self._evidence[round_key] = existing + values

    def add_world_log_likelihoods(
        self,
        round_key: Hashable,
        log_likelihoods: Sequence[float] | np.ndarray,
        *,
        weight: float = 1.0,
        space: JointAssignmentSpace | None = None,
    ) -> None:
        """Alias for :meth:`add_log_odds` with log-likelihood semantics."""
        self.add_log_odds(round_key, log_likelihoods, weight=weight, space=space)

    def add_world_likelihoods(
        self,
        round_key: Hashable,
        likelihoods: Sequence[float] | np.ndarray,
        *,
        likelihood_floor: float = 1e-3,
        weight: float = 1.0,
        space: JointAssignmentSpace | None = None,
    ) -> None:
        """Adds non-negative likelihoods after clamping to a positive floor."""
        floor = float(likelihood_floor)
        if not math.isfinite(floor) or floor <= 0.0 or floor > 1.0:
            raise ValueError("likelihood_floor must be in (0, 1]")
        values = np.asarray(list(likelihoods), dtype=float)
        if bool(np.isnan(values).any()) or bool(np.any(values < 0.0)):
            raise ValueError("likelihoods must be finite, non-negative values")
        with np.errstate(divide="ignore"):
            log_values = np.log(np.maximum(values, floor))
        self.add_log_odds(round_key, log_values, weight=weight, space=space)

    def add_constraint(self, round_key: Hashable, constraint: SubsetCountConstraint) -> None:
        """Queues a hard exact constraint for ``round_key``."""
        if not isinstance(constraint, SubsetCountConstraint):
            raise TypeError("constraint must be a SubsetCountConstraint")
        self._constraints.setdefault(round_key, []).append(constraint)

    def commit(
        self,
        round_key: Hashable,
        *,
        space: JointAssignmentSpace | None = None,
    ) -> bool:
        """Applies one round's constraints and capped soft evidence once."""
        target = self._resolve_space(space)
        if target is None:
            raise ValueError("a target space is required to commit evidence")
        evidence = self._evidence.pop(round_key, None)
        constraints = self._constraints.pop(round_key, None)
        applied = True
        for constraint in constraints or []:
            if not target.add_constraint(constraint):
                applied = False
        if evidence is not None and not target.apply_evidence_log_odds(
            evidence,
            weight=self.weight,
            max_abs_delta=self.max_abs_delta,
            center=self.center,
        ):
            applied = False
        return applied

    def commit_all(self, *, space: JointAssignmentSpace | None = None) -> list[bool]:
        """Commits every pending round in insertion order."""
        keys = list(self.pending_rounds)
        return [self.commit(key, space=space) for key in keys]

    def preview_space(
        self,
        round_key: Hashable | None = None,
        *,
        space: JointAssignmentSpace | None = None,
    ) -> JointAssignmentSpace:
        """Applies pending evidence to a copy without mutating the accumulator.

        This mirrors :meth:`commit` for planning and prompt construction in the
        middle of a round, while the real commit stays deferred to the round
        boundary.  With ``round_key=None`` every pending round is previewed in
        insertion order, exactly as ``commit_all`` would apply it.
        """
        target = self._resolve_space(space)
        if target is None:
            raise ValueError("a target space is required to preview evidence")
        keys = list(self.pending_rounds) if round_key is None else [round_key]
        pending = [
            key
            for key in keys
            if key in self._evidence or key in self._constraints
        ]
        if not pending:
            return target
        preview = target.copy()
        for key in pending:
            for constraint in self._constraints.get(key, ()):
                preview.add_constraint(constraint)
            evidence = self._evidence.get(key)
            if evidence is not None:
                preview.apply_evidence_log_odds(
                    evidence,
                    weight=self.weight,
                    max_abs_delta=self.max_abs_delta,
                    center=self.center,
                )
        return preview

    def discard(self, round_key: Hashable) -> bool:
        """Drops pending evidence and constraints for a round."""
        had_evidence = self._evidence.pop(round_key, None) is not None
        had_constraints = self._constraints.pop(round_key, None) is not None
        return had_evidence or had_constraints

    # Friendly aliases used by planning/evaluation call sites.
    add = add_log_odds
    commit_round = commit
    flush = commit_all


class DualEpistemicSpace:
    """A public-observer space paired with one focal observer's private space.

    ``common_public_space`` models a zero-private-knowledge observer (what the
    table could infer from public events alone).  ``focal_space`` models the
    focal observer's posterior after conditioning on their private partition
    and any private mid-game constraints.  Keeping both explicit makes it
    possible to ask "what would the table think?" and "what would a specific
    observer know?" without constructing a third ad-hoc space.
    """

    def __init__(
        self,
        common_public_space: JointAssignmentSpace,
        focal_space: JointAssignmentSpace,
    ) -> None:
        if not isinstance(common_public_space, JointAssignmentSpace):
            raise TypeError("common_public_space must be a JointAssignmentSpace")
        if not isinstance(focal_space, JointAssignmentSpace):
            raise TypeError("focal_space must be a JointAssignmentSpace")
        if tuple(common_public_space.entities) != tuple(focal_space.entities):
            raise ValueError("public and focal spaces must share entity order")
        if set(common_public_space.labels) != set(focal_space.labels):
            raise ValueError("public and focal spaces must share label vocabulary")
        self.common_public_space = common_public_space
        self.focal_space = focal_space
        self._focal_indices: np.ndarray | None = None
        self._focal_indices_computed = False

    @property
    def focal_indices(self) -> np.ndarray | None:
        """World indices of ``focal_space`` inside ``common_public_space``.

        Computed lazily (and shared through the public space's assignment
        index) so constructing a temporary dual space during planning does not
        rebuild an O(W) lookup table over the full public world set.
        """
        if self._focal_indices_computed:
            return self._focal_indices
        # The focal space is normally a conditioned subset of the public
        # space.  Keep the exact index alignment so public-observation
        # likelihoods can be sliced onto focal worlds without re-running the
        # actor's QBR policy or re-centered public evidence.
        if self.focal_space is self.common_public_space or (
            self.focal_space.assignments is self.common_public_space.assignments
        ):
            self._focal_indices = np.arange(
                len(self.focal_space.assignments), dtype=np.intp
            )
            self._focal_indices_computed = True
            return self._focal_indices
        entities = self.common_public_space.entities
        public_index = self.common_public_space.assignment_index
        indices: list[int] = []
        aligned = True
        for assignment in self.focal_space.assignments:
            key = tuple(str(assignment[entity]) for entity in entities)
            index = public_index.get(key)
            if index is None:
                aligned = False
                break
            indices.append(index)
        self._focal_indices = (
            np.asarray(indices, dtype=np.intp) if aligned else None
        )
        self._focal_indices_computed = True
        return self._focal_indices

    def project_public_log_odds(
        self,
        public_values: Sequence[float] | np.ndarray,
        *,
        center: bool = True,
    ) -> np.ndarray:
        """Slices a public-world vector onto this dual space's focal worlds.

        A world log-likelihood is an actor-perspective quantity computed on the
        common public prior.  The focal observer later interprets it through
        the worlds they consider possible, so we project the *uncentered*
        vector by index and only then center against the focal posterior.  This
        preserves within-focal differences that a prior public ``tanh`` cap
        would otherwise flatten.
        """
        if self.focal_indices is None:
            raise ValueError(
                "focal_space contains worlds absent from common_public_space"
            )
        values = np.asarray(list(public_values), dtype=float)
        if values.shape != self.common_public_space.log_weights.shape:
            raise ValueError(
                "public_values must have one entry per common-public world; "
                f"got {values.shape} vs {self.common_public_space.log_weights.shape}"
            )
        projected = values[self.focal_indices].astype(float, copy=True)
        if not center:
            return projected
        finite = np.isfinite(projected)
        if not bool(finite.any()):
            return projected
        probabilities = self.focal_space._probabilities()
        weights = np.where(finite, probabilities, 0.0)
        total = float(weights.sum())
        if total <= 0.0:
            mean = float(np.mean(projected[finite]))
        else:
            mean = float(np.sum(projected[finite] * weights[finite]) / total)
        finite_indices = np.flatnonzero(finite)
        projected[finite_indices] = projected[finite_indices] - mean
        return projected

    # -- Exposure queries --------------------------------------------------
    def public_exposure(self, entity_id: str, target_labels: Collection[str]) -> float:
        """``P(entity_id in target_labels)`` for an uninformed public observer."""
        return self.common_public_space.prob_entity_label(entity_id, target_labels)

    def focal_exposure(self, entity_id: str, target_labels: Collection[str]) -> float:
        """``P(entity_id in target_labels)`` for the focal observer."""
        return self.focal_space.prob_entity_label(entity_id, target_labels)

    @staticmethod
    def _partition_ids_for(
        space: JointAssignmentSpace,
        observer_partition_fn: Callable[[Mapping[str, str]], Hashable],
    ) -> list[Hashable]:
        if not callable(observer_partition_fn):
            raise TypeError("observer_partition_fn must be callable")
        keys: list[Hashable] = []
        for assignment in space.assignments:
            key = observer_partition_fn(dict(assignment))
            try:
                hash(key)
            except TypeError as exc:
                raise ValueError("observer_partition_fn must return hashable partition ids") from exc
            keys.append(key)
        return keys

    def _exposure_by_partition(
        self,
        space: JointAssignmentSpace,
        observer_partition_fn: Callable[[Mapping[str, str]], Hashable],
        target_entity_id: str,
        target_labels: Collection[str],
    ) -> tuple[list[Hashable], np.ndarray, dict[Hashable, float]]:
        ids = self._partition_ids_for(space, observer_partition_fn)
        indicator = space.entity_label_mask(target_entity_id, target_labels)
        probabilities = space._probabilities()
        mass: dict[Hashable, float] = {}
        hit: dict[Hashable, float] = {}
        for index, key in enumerate(ids):
            probability = float(probabilities[index])
            if probability <= 0.0:
                continue
            mass[key] = mass.get(key, 0.0) + probability
            if indicator[index]:
                hit[key] = hit.get(key, 0.0) + probability
        exposures = {key: hit.get(key, 0.0) / value for key, value in mass.items()}
        return ids, probabilities, exposures

    def _partition_exposure_impl(
        self,
        public: JointAssignmentSpace,
        focal: JointAssignmentSpace,
        observer_partition_fn: Callable[[Mapping[str, str]], Hashable],
        target_entity_id: str,
        target_labels: Collection[str],
        *,
        aggregation: str,
        assignment: Mapping[str, str] | None,
        partition_id: Hashable | None,
    ) -> float:
        public_ids, public_probabilities, exposures = self._exposure_by_partition(
            public,
            observer_partition_fn,
            target_entity_id,
            target_labels,
        )
        if partition_id is not None and assignment is not None:
            raise ValueError("pass at most one of partition_id and assignment")
        if partition_id is not None:
            if partition_id not in exposures:
                raise ValueError(f"unknown partition id {partition_id!r}")
            return float(exposures[partition_id])
        if assignment is not None:
            key = observer_partition_fn(dict(assignment))
            if key not in exposures:
                raise ValueError(f"unknown partition id {key!r}")
            return float(exposures[key])
        if aggregation == "focal_map":
            key = observer_partition_fn(dict(focal.map_assignment()))
            if key not in exposures:
                raise ValueError(f"focal MAP partition {key!r} is not public")
            return float(exposures[key])
        if aggregation == "focal_expected":
            focal_ids = self._partition_ids_for(focal, observer_partition_fn)
            focal_probabilities = focal._probabilities()
            expected = 0.0
            for index, key in enumerate(focal_ids):
                if key not in exposures:
                    raise ValueError(f"focal world falls in unknown public partition {key!r}")
                expected += float(focal_probabilities[index]) * exposures[key]
            return float(expected)
        if aggregation == "public_expected":
            return float(
                sum(float(public_probabilities[index]) * exposures[key] for index, key in enumerate(public_ids))
            )
        if aggregation in {"max", "min"}:
            if not exposures:
                raise ValueError("no surviving public partitions")
            chooser = max if aggregation == "max" else min
            return float(chooser(exposures.values()))
        raise ValueError("aggregation must be one of focal_map, focal_expected, public_expected, max, min")

    def partition_exposure(
        self,
        observer_partition_fn: Callable[[Mapping[str, str]], Hashable],
        target_entity_id: str,
        target_labels: Collection[str],
        *,
        aggregation: str = "focal_expected",
        assignment: Mapping[str, str] | None = None,
        partition_id: Hashable | None = None,
    ) -> float:
        """Exposure of a target given an observer's information partition.

        ``observer_partition_fn`` maps a world to an observer's private
        information-set id.  By default the result is the focal posterior's
        expectation of that observer's conditional exposure:

        ``sum_w P_focal(w) * P(target | partition(w))``

        Pass ``assignment``/``partition_id`` for one exact information set, or
        ``aggregation="focal_map"`` / ``"public_expected"`` / ``"max"`` /
        ``"min"`` for alternatives.  Because the conditional posterior always
        comes from the shared public space, an Assassin-perspective
        ``P(Merlin)`` needs no separately constructed ``public_assassin_space``.
        """
        return self._partition_exposure_impl(
            self.common_public_space,
            self.focal_space,
            observer_partition_fn,
            target_entity_id,
            target_labels,
            aggregation=aggregation,
            assignment=assignment,
            partition_id=partition_id,
        )

    def partition_exposure_by_world(
        self,
        observer_partition_fn: Callable[[Mapping[str, str]], Hashable],
        target_entity_id: str,
        target_labels: Collection[str],
        *,
        space: str = "public",
    ) -> np.ndarray:
        """Per-world conditional exposure for the observer in/world.

        For the public space this is ``P(target | partition(w))``.  For the
        focal space the same public conditional is returned for each focal
        world's partition.
        """
        target = self._resolve_space(space)
        public_ids, _, exposures = self._exposure_by_partition(
            self.common_public_space,
            observer_partition_fn,
            target_entity_id,
            target_labels,
        )
        if target is self.common_public_space:
            return np.asarray([exposures[key] for key in public_ids], dtype=float)
        focal_ids = self._partition_ids_for(target, observer_partition_fn)
        return np.asarray([exposures[key] for key in focal_ids], dtype=float)

    def _resolve_space(self, space: str | JointAssignmentSpace) -> JointAssignmentSpace:
        if isinstance(space, JointAssignmentSpace):
            return space
        if space == "public":
            return self.common_public_space
        if space == "focal":
            return self.focal_space
        raise ValueError("space must be 'public', 'focal', or a space instance")

    # -- Counterfactual auditing ------------------------------------------
    def counterfactual_exposure_delta(
        self,
        hypothetical_log_odds: Sequence[float] | np.ndarray,
        entity_id: str | None = None,
        target_labels: Collection[str] | None = None,
        *,
        target_entity_id: str | None = None,
        perspective: str = "auto",
        view: str | None = None,
        observer_partition_fn: Callable[[Mapping[str, str]], Hashable] | None = None,
        aggregation: str = "focal_expected",
        assignment: Mapping[str, str] | None = None,
        partition_id: Hashable | None = None,
        apply_to: str = "auto",
        weight: float = 1.0,
        max_abs_delta: float | None = None,
        center: bool = True,
    ) -> float:
        """Changes in exposure caused by hypothetical evidence, without mutation.

        ``hypothetical_log_odds`` is a per-world evidence array applied to a
        copy of the chosen space.  ``perspective`` selects the reported view:
        ``"public"`` (table), ``"focal"`` (the focal observer), or
        ``"partition"`` (an observer defined by ``observer_partition_fn``).
        ``"auto"`` uses the partition view when a partition function is given,
        otherwise it picks whichever of the public/focal spaces matches the
        evidence length (focal when both match).  This covers both planning
        ("what if I choose this move?") and pre-broadcast speech auditing
        ("what would listeners believe after this line?").
        """
        if entity_id is None:
            entity_id = target_entity_id
        if entity_id is None or target_labels is None:
            raise ValueError("entity_id (or target_entity_id) and target_labels are required")
        if view is not None:
            perspective = view
        values = np.asarray(list(hypothetical_log_odds), dtype=float)
        public = self.common_public_space
        focal = self.focal_space
        public_matches = values.shape == public.log_weights.shape
        focal_matches = values.shape == focal.log_weights.shape

        def _copy_and_apply(space: JointAssignmentSpace) -> JointAssignmentSpace:
            updated = space.copy()
            if not updated.apply_evidence_log_odds(
                values,
                weight=weight,
                max_abs_delta=max_abs_delta,
                center=center,
            ):
                raise ValueError("hypothetical evidence eliminated every world")
            return updated

        if perspective == "auto":
            if observer_partition_fn is not None:
                perspective = "partition"
            elif focal_matches:
                perspective = "focal"
            elif public_matches:
                perspective = "public"
            else:
                raise ValueError("hypothetical_log_odds must match the public or focal space")
        if perspective == "public":
            if not public_matches:
                raise ValueError("hypothetical_log_odds must match the public space length")
            baseline = public.prob_entity_label(entity_id, target_labels)
            updated = _copy_and_apply(public)
            return float(updated.prob_entity_label(entity_id, target_labels) - baseline)
        if perspective == "focal":
            if not focal_matches:
                raise ValueError("hypothetical_log_odds must match the focal space length")
            baseline = focal.prob_entity_label(entity_id, target_labels)
            updated = _copy_and_apply(focal)
            return float(updated.prob_entity_label(entity_id, target_labels) - baseline)
        if perspective != "partition":
            raise ValueError("perspective must be auto, public, focal, or partition")
        if observer_partition_fn is None:
            raise ValueError("observer_partition_fn is required for partition perspective")
        baseline = self._partition_exposure_impl(
            public,
            focal,
            observer_partition_fn,
            entity_id,
            target_labels,
            aggregation=aggregation,
            assignment=assignment,
            partition_id=partition_id,
        )
        target_space = apply_to
        if target_space == "auto":
            if public_matches and focal_matches:
                target_space = "focal"
            elif public_matches:
                target_space = "public"
            elif focal_matches:
                target_space = "focal"
            else:
                raise ValueError("hypothetical_log_odds must match the public or focal space")
        if target_space == "public":
            if not public_matches:
                raise ValueError("hypothetical_log_odds must match the public space length")
            updated = _copy_and_apply(public)
            revised = self._partition_exposure_impl(
                updated,
                focal,
                observer_partition_fn,
                entity_id,
                target_labels,
                aggregation=aggregation,
                assignment=assignment,
                partition_id=partition_id,
            )
        elif target_space == "focal":
            if not focal_matches:
                raise ValueError("hypothetical_log_odds must match the focal space length")
            updated = _copy_and_apply(focal)
            revised = self._partition_exposure_impl(
                public,
                updated,
                observer_partition_fn,
                entity_id,
                target_labels,
                aggregation=aggregation,
                assignment=assignment,
                partition_id=partition_id,
            )
        else:
            raise ValueError("apply_to must be auto, public, or focal")
        return float(revised - baseline)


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
        f"- [{entry.episode_id}] step {entry.step} ({entry.predicate}): {entry.summary}" for entry in evidence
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
    hypothesis_lines = "\n".join(f"{index + 1}. {hypothesis}" for index, hypothesis in enumerate(hypotheses))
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


def _parse_likelihoods(raw: Any, hypotheses: Sequence[str]) -> dict[str, float | None]:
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
            hypothesis_text = item.get("hypothesis") or item.get("goal") or item.get("label")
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
    raise TypeError(f"client must be a JsonCompletionClient or callable, got {type(client).__name__}")


def _normalize_prior(hypotheses: Sequence[str], prior: Mapping[str, float] | None) -> np.ndarray:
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
            raise ValueError(f"prior value for {hypothesis!r} must be finite and >= 0")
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
        "posterior": {hypothesis: float(posterior.get(hypothesis, 0.0)) for hypothesis in hypotheses},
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
    if not math.isfinite(float(commit_entropy_threshold)) or not (0.0 <= float(commit_entropy_threshold) <= 1.0):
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
        explicit = list(dict.fromkeys(generated[: max(1, int(num_generated_hypotheses))]))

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
            [max(float(likelihood_floor), parsed_likelihoods[hypothesis] or 0.0) for hypothesis in hypotheses],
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

    entropy = float(-np.sum(weights[weights > 0.0] * np.log(weights[weights > 0.0])))
    normalized_entropy = float(entropy / math.log(len(hypotheses))) if len(hypotheses) > 1 else 0.0
    map_index = int(np.argmax(weights))
    map_hypothesis = hypotheses[map_index]
    posterior = {hypothesis: float(weights[index]) for index, hypothesis in enumerate(hypotheses)}
    likelihood_map = {hypothesis: float(likelihoods[index]) for index, hypothesis in enumerate(hypotheses)}
    prior_map = {hypothesis: float(prior_values[index]) for index, hypothesis in enumerate(hypotheses)}

    confident = normalized_entropy <= float(commit_entropy_threshold) or float(weights[map_index]) >= float(
        min_posterior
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
    resolved = timeline.epistemics.resolve_pov([clean_observer], at_step=read_step)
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
        commit_step = int(read_step) if read_step is not None else int(timeline.info().head_step)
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
    "DualEpistemicSpace",
    "GoalInferenceClient",
    "GoalInferenceResult",
    "JointAssignmentSpace",
    "RoundEvidenceAccumulator",
    "SubsetCountConstraint",
    "infer_actor_goals",
    "revise_edge_credence",
]
