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
from types import MappingProxyType
from typing import Any

import numpy as np

from ..keys import edge_subject_key
from ..models import EpistemicUpdate
from ._constraint_builders import (
    BeliefSpace,
    SubsetCountConstraint,
    build_cartesian_product_assignments,
    build_label_count_assignments,
)
from ._constraint_builders import (
    log_normalize as _log_normalize,
)
from ._markov import (
    coerce_transition_kernel,
    compute_evidence_log_odds_candidate,
    compute_markov_transition_weights,
)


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
        """Enumerates all distinct multiset permutations satisfying global counts."""
        clean_entities, labels, generated = build_label_count_assignments(
            entities,
            label_counts,
            pinned_labels=pinned_labels,
            world_predicate=world_predicate,
        )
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
        """Enumerates independent Cartesian-product worlds ``labels ** len(entities)``."""
        clean_entities, clean_labels, generated, prior_weights = (
            build_cartesian_product_assignments(
                entities,
                labels,
                pinned_labels=pinned_labels,
                world_predicate=world_predicate,
                label_priors=label_priors,
            )
        )
        return cls(
            clean_entities,
            clean_labels,
            generated,
            prior_weights=prior_weights,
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
        """Adds centered, weight-damped, optionally bounded log-odds evidence."""
        ok, candidate = compute_evidence_log_odds_candidate(
            self.log_weights,
            self._probabilities(),
            log_odds,
            weight=weight,
            max_abs_delta=max_abs_delta,
            center=center,
        )
        if not ok:
            self.conflict_detected = True
            return False
        if candidate is None:
            return True
        return self._set_log_weights(candidate)

    def _coerce_transition_kernel(
        self,
        spec: Sequence[Sequence[float]] | np.ndarray | Mapping[str, Mapping[str, float]] | None,
        *,
        drift_rate: float = 0.0,
    ) -> np.ndarray:
        """Validates or constructs a row-stochastic ``(L, L)`` label transition matrix."""
        return coerce_transition_kernel(self.labels, spec, drift_rate=drift_rate)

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
        """Applies a factored Markov transition step across hidden entity labels."""
        ok, candidate = compute_markov_transition_weights(
            self.entities,
            self.labels,
            self._label_matrix,
            self.log_weights,
            self._probabilities(),
            transition_matrix=transition_matrix,
            drift_rate=drift_rate,
            entity_transitions=entity_transitions,
            stationary_entities=stationary_entities,
            preserve_eliminated=preserve_eliminated,
        )
        if not ok:
            self.conflict_detected = True
            return False
        if candidate is None:
            return True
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


__all__ = [
    "BeliefSpace",
    "ConstraintSpace",
    "SubsetCountConstraint",
]
