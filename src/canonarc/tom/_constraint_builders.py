"""Constraint definitions, protocol, log-normalization, and world enumeration builders (Layer 3)."""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np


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
            1 for entity_id in self.entities if assignment.get(entity_id) in self.target_labels
        )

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
        """Vectorized violation mask over a precomputed ``(W, N)`` label matrix."""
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
        """Returns a boolean mask of assignments that violate this constraint."""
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


def log_normalize(log_weights: np.ndarray) -> np.ndarray | None:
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


def build_label_count_assignments(
    entities: Sequence[str],
    label_counts: Mapping[str, int],
    *,
    pinned_labels: Mapping[str, Collection[str]] | None = None,
    world_predicate: Callable[[Mapping[str, str]], bool] | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...], list[dict[str, str]]]:
    """Enumerates all distinct multiset permutations satisfying global counts."""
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
        raise ValueError(
            "label_counts, pinned_labels, and world_predicate admit zero valid assignments"
        )
    return clean_entities, labels, generated


def build_cartesian_product_assignments(
    entities: Sequence[str],
    labels: Sequence[str],
    *,
    pinned_labels: Mapping[str, Collection[str]] | None = None,
    world_predicate: Callable[[Mapping[str, str]], bool] | None = None,
    label_priors: Mapping[str, float] | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...], list[dict[str, str]], list[float] | None]:
    """Enumerates independent Cartesian-product worlds ``labels ** len(entities)``."""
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
    return (
        clean_entities,
        clean_labels,
        generated,
        weights if label_priors is not None else None,
    )


__all__ = [
    "BeliefSpace",
    "SubsetCountConstraint",
    "build_cartesian_product_assignments",
    "build_label_count_assignments",
    "log_normalize",
]
