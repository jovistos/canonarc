"""Exact finite constrained-assignment inference and edge credence revision (Layer 3).

This Layer 3 toolkit provides domain-general abductive primitives:

* :class:`ConstraintSpace` — a small, exact NumPy factor engine over finite
  hidden-assignment spaces.  It supports hard N-ary hyperedge elimination,
  numerically stable log-space Bayesian updates, exact joint subset queries,
  and native ``target_type="edge"`` epistemic write-back.
* :func:`revise_edge_credence` — a log-odds Bayesian credence update read through
  the public POV resolver and optionally committed back to the timeline.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from ..keys import edge_subject_key
from ..models import EpistemicUpdate

if TYPE_CHECKING:
    from ..engine.timeline import Timeline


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


@runtime_checkable
class BeliefSpace(Protocol):
    """Structural protocol for exact and factored finite belief spaces."""

    entities: tuple[str, ...]
    labels: tuple[str, ...]
    conflict_detected: bool

    def marginals(self) -> dict[str, dict[str, float]]: ...

    def group_marginals(self, target_labels: Collection[str]) -> dict[str, float]: ...

    def prob_subset_count(
        self,
        subset: Collection[str],
        target_labels: Collection[str],
        *,
        min_count: int = 0,
        max_count: int | None = None,
    ) -> float: ...

    def entropy(self, normalized: bool = True) -> float: ...

    def apply_log_likelihood(
        self,
        log_likelihoods: Sequence[float] | np.ndarray,
        *,
        temperature: float = 1.0,
    ) -> bool: ...

    def apply_markov_transition(
        self,
        transition_matrix: (
            Sequence[Sequence[float]] | np.ndarray | Mapping[str, Mapping[str, float]] | None
        ) = None,
        *,
        drift_rate: float = 0.0,
        entity_transitions: (
            Mapping[
                str,
                Sequence[Sequence[float]]
                | np.ndarray
                | Mapping[str, Mapping[str, float]],
            ]
            | None
        ) = None,
        stationary_entities: Collection[str] = (),
        preserve_eliminated: bool = True,
    ) -> bool: ...

    def add_constraint(
        self,
        constraint: SubsetCountConstraint,
        *,
        allow_empty_fallback: bool = True,
    ) -> bool: ...

    def copy(self) -> BeliefSpace: ...


class ConstraintSpace:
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
        normalized_assignments: list[Mapping[str, str]] = []
        for index, assignment in enumerate(assignments):
            if set(assignment.keys()) != entity_set:
                raise ValueError(f"assignment {index} keys must match entities exactly")
            world = {entity: str(assignment[entity]) for entity in clean_entities}
            unknown = {value for value in world.values() if value not in label_set}
            if unknown:
                raise ValueError(f"assignment {index} uses labels outside labels: {sorted(unknown)}")
            normalized_assignments.append(MappingProxyType(world))
        if not normalized_assignments:
            raise ValueError("ConstraintSpace requires at least one assignment")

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
        self.assignments: tuple[Mapping[str, str], ...] = tuple(normalized_assignments)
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

        The assignment tuple is immutable, so this index can be shared by every
        posterior space conditioned on this prior. Building it lazily keeps
        unprojected work proportional to the current support.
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
    ) -> ConstraintSpace:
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
    def from_cartesian_product(
        cls,
        entities: Sequence[str],
        labels: Sequence[str],
        *,
        pinned_labels: Mapping[str, Collection[str]] | None = None,
        world_predicate: Callable[[Mapping[str, str]], bool] | None = None,
        label_priors: Mapping[str, float] | None = None,
    ) -> ConstraintSpace:
        """Enumerates independent Cartesian-product worlds ``labels ** len(entities)``.

        Unlike :meth:`from_label_counts` (sampling without replacement from a
        fixed deck/role multiset), each entity independently takes any label in
        ``labels`` allowed by ``pinned_labels`` and ``world_predicate``.  Optional
        ``label_priors`` assigns per-label prior weights multiplied across
        entities in each world.
        """
        clean_entities = tuple(str(entity) for entity in entities)
        if not clean_entities or len(set(clean_entities)) != len(clean_entities):
            raise ValueError("entities must be non-empty and unique")
        clean_labels = tuple(str(label) for label in labels)
        if not clean_labels or len(set(clean_labels)) != len(clean_labels):
            raise ValueError("labels must be non-empty and unique")

        label_weight_map: dict[str, float] = {label: 1.0 for label in clean_labels}
        if label_priors is not None:
            unknown_priors = {str(k) for k in label_priors} - set(clean_labels)
            if unknown_priors:
                raise ValueError(
                    f"label_priors references unknown labels: {sorted(unknown_priors)}"
                )
            for label in clean_labels:
                if label in label_priors:
                    w = float(label_priors[label])
                    if not math.isfinite(w) or w <= 0.0:
                        raise ValueError("label_priors values must be finite and > 0")
                    label_weight_map[label] = w

        allowed_by_entity: list[tuple[str, ...]] = []
        for entity in clean_entities:
            if pinned_labels is not None and entity in pinned_labels:
                allowed_set = {str(label) for label in pinned_labels[entity]}
                if not allowed_set:
                    raise ValueError(f"pinned_labels for {entity!r} is empty")
                unknown = allowed_set - set(clean_labels)
                if unknown:
                    raise ValueError(
                        f"pinned_labels for {entity!r} uses unknown labels: {sorted(unknown)}"
                    )
                ordered_allowed = tuple(lbl for lbl in clean_labels if lbl in allowed_set)
            else:
                ordered_allowed = clean_labels
            allowed_by_entity.append(ordered_allowed)

        current: dict[str, str] = {}
        generated: list[dict[str, str]] = []
        weights: list[float] = []

        def backtrack(position: int, running_weight: float) -> None:
            if position == len(clean_entities):
                candidate = dict(current)
                if world_predicate is None or world_predicate(candidate):
                    generated.append(candidate)
                    weights.append(running_weight)
                return
            entity = clean_entities[position]
            for label in allowed_by_entity[position]:
                current[entity] = label
                backtrack(position + 1, running_weight * label_weight_map[label])
                del current[entity]

        backtrack(0, 1.0)
        if not generated:
            raise ValueError(
                "labels, pinned_labels, and world_predicate admit zero valid assignments"
            )
        return cls(
            clean_entities,
            clean_labels,
            generated,
            prior_weights=weights if label_priors is not None else None,
        )

    @classmethod
    def from_assignments(
        cls,
        entities: Sequence[str],
        assignments: Sequence[Mapping[str, str]],
        *,
        prior_weights: Sequence[float] | None = None,
    ) -> ConstraintSpace:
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
    def copy(self) -> ConstraintSpace:
        clone = object.__new__(ConstraintSpace)
        clone.entities = self.entities
        clone.labels = self.labels
        clone.assignments = self.assignments
        clone.log_weights = self.log_weights.copy()
        clone.constraints = list(self.constraints)
        clone.conflict_detected = self.conflict_detected
        clone._entity_index = self._entity_index
        clone._label_index = self._label_index
        clone._label_matrix = self._label_matrix
        clone._assignment_index = self._assignment_index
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
            raise ValueError("ConstraintSpace has no surviving worlds")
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
    def apply_log_likelihood(
        self,
        log_likelihoods: Sequence[float] | np.ndarray,
        *,
        temperature: float = 1.0,
    ) -> bool:
        """BeliefSpace protocol entrypoint delegating to :meth:`apply_world_log_likelihoods`."""
        return self.apply_world_log_likelihoods(log_likelihoods, temperature=temperature)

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
        belong in :meth:`add_constraint` (exact ``-inf``).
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

    def _coerce_transition_kernel(
        self,
        spec: Sequence[Sequence[float]] | np.ndarray | Mapping[str, Mapping[str, float]] | None,
        *,
        drift_rate: float = 0.0,
    ) -> np.ndarray:
        """Validates or constructs a row-stochastic ``(L, L)`` label transition matrix."""
        num_labels = len(self.labels)
        if spec is None:
            rate = float(drift_rate)
            if not math.isfinite(rate) or rate < 0.0 or rate > 1.0:
                raise ValueError("drift_rate must be finite and in [0, 1]")
            if num_labels == 1:
                return np.ones((1, 1), dtype=float)
            uniform = np.full((num_labels, num_labels), rate / float(num_labels), dtype=float)
            return uniform + (1.0 - rate) * np.eye(num_labels, dtype=float)

        if isinstance(spec, Mapping):
            unknown_rows = {str(k) for k in spec} - set(self.labels)
            if unknown_rows:
                raise ValueError(
                    f"transition mapping references unknown source labels: {sorted(unknown_rows)}"
                )
            kernel = np.zeros((num_labels, num_labels), dtype=float)
            for src_idx, src_label in enumerate(self.labels):
                row_map = spec.get(src_label)
                if row_map is None:
                    kernel[src_idx, src_idx] = 1.0
                    continue
                unknown_cols = {str(k) for k in row_map} - set(self.labels)
                if unknown_cols:
                    raise ValueError(
                        f"transition mapping for {src_label!r} references unknown target labels: "
                        f"{sorted(unknown_cols)}"
                    )
                for dst_idx, dst_label in enumerate(self.labels):
                    val = float(row_map.get(dst_label, 0.0))
                    if not math.isfinite(val) or val < 0.0:
                        raise ValueError("transition probabilities must be finite and >= 0")
                    kernel[src_idx, dst_idx] = val
        else:
            kernel = np.asarray(spec, dtype=float)
            if kernel.shape != (num_labels, num_labels):
                raise ValueError(
                    f"transition_matrix must have shape ({num_labels}, {num_labels}); "
                    f"got {kernel.shape}"
                )
            if not bool(np.all(np.isfinite(kernel))) or bool(np.any(kernel < 0.0)):
                raise ValueError("transition_matrix entries must be finite and >= 0")

        row_sums = kernel.sum(axis=1)
        if bool(np.any(row_sums <= 0.0)):
            raise ValueError("every row of a transition matrix must have positive mass")
        return kernel / row_sums[:, None]

    def apply_markov_transition(
        self,
        transition_matrix: (
            Sequence[Sequence[float]] | np.ndarray | Mapping[str, Mapping[str, float]] | None
        ) = None,
        *,
        drift_rate: float = 0.0,
        entity_transitions: (
            Mapping[
                str,
                Sequence[Sequence[float]]
                | np.ndarray
                | Mapping[str, Mapping[str, float]],
            ]
            | None
        ) = None,
        stationary_entities: Collection[str] = (),
        preserve_eliminated: bool = True,
    ) -> bool:
        """Applies a factored Markov transition step across hidden entity labels.

        Implements the exact forward Chapman-Kolmogorov prediction step
        ``P_t(w') = sum_w P_{t-1}(w) * prod_j K^(j)[w_j, w'_j]`` over finite
        worlds, enabling dynamic hidden-state tracking (e.g. shifting alliances,
        latent diplomatic stances, or regime changes) without losing hard
        eliminations when ``preserve_eliminated=True``.
        """
        surviving = np.isfinite(self.log_weights)
        if not bool(surviving.any()):
            self.conflict_detected = True
            return False

        stationary_set = {str(entity) for entity in stationary_entities}
        unknown_stationary = stationary_set - set(self.entities)
        if unknown_stationary:
            raise ValueError(
                f"stationary_entities references unknown entities: {sorted(unknown_stationary)}"
            )
        if entity_transitions is not None:
            unknown_entities = {str(entity) for entity in entity_transitions} - set(self.entities)
            if unknown_entities:
                raise ValueError(
                    f"entity_transitions references unknown entities: {sorted(unknown_entities)}"
                )

        default_kernel = self._coerce_transition_kernel(
            transition_matrix, drift_rate=drift_rate
        )
        identity_kernel = np.eye(len(self.labels), dtype=float)
        kernels: list[np.ndarray] = []
        for entity in self.entities:
            if entity in stationary_set:
                kernels.append(identity_kernel)
            elif entity_transitions is not None and entity in entity_transitions:
                kernels.append(self._coerce_transition_kernel(entity_transitions[entity]))
            else:
                kernels.append(default_kernel)

        if all(np.allclose(kernel, identity_kernel, atol=1e-12, rtol=0.0) for kernel in kernels):
            return True

        probs = self._probabilities()
        src_indices = np.flatnonzero(surviving)
        dst_indices = (
            src_indices
            if preserve_eliminated
            else np.arange(len(self.assignments), dtype=np.intp)
        )
        joint_kernel = np.ones((src_indices.size, dst_indices.size), dtype=float)
        for col, kernel in enumerate(kernels):
            src_labels = self._label_matrix[src_indices, col]
            dst_labels = self._label_matrix[dst_indices, col]
            joint_kernel *= kernel[src_labels[:, None], dst_labels[None, :]]

        next_mass = probs[src_indices] @ joint_kernel
        candidate = np.full(self.log_weights.shape, -np.inf, dtype=float)
        positive = next_mass > 0.0
        if not bool(positive.any()):
            self.conflict_detected = True
            return False
        with np.errstate(divide="ignore"):
            candidate[dst_indices[positive]] = np.log(next_mass[positive])
        return self._set_log_weights(candidate)

    # -- Conditioning / partition slicing ---------------------------------
    def conditioned_on_mask(self, valid_mask: np.ndarray) -> ConstraintSpace:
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
        child = ConstraintSpace(self.entities, self.labels, selected)
        normalized = _log_normalize(self.log_weights[keep])
        if normalized is None:  # pragma: no cover - guarded by keep.any()
            raise ValueError("valid_mask selects no surviving worlds")
        child.log_weights = normalized
        child.constraints = list(self.constraints)
        child.conflict_detected = self.conflict_detected
        return child

    def partition_posteriors(
        self, partition_ids: Sequence[Hashable] | np.ndarray
    ) -> dict[Hashable, ConstraintSpace]:
        """Returns one conditioned posterior space per information partition.

        ``partition_ids`` assigns each world to an equivalence class (e.g. a
        player's private view).  Partitions with no surviving worlds are
        omitted.  The result is keyed by the partition identifier and each
        value is the exact posterior :class:`ConstraintSpace` for that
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
        posteriors: dict[Hashable, ConstraintSpace] = {}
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


# Clean rename retained for source compatibility with older callers.
JointAssignmentSpace = ConstraintSpace


__all__ = [
    "BeliefSpace",
    "ConstraintSpace",
    "JointAssignmentSpace",
    "SubsetCountConstraint",
    "revise_edge_credence",
]
