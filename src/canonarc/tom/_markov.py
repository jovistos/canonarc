"""Factored Markov transition and damped log-odds evidence kernels for ConstraintSpace (Layer 3)."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence

import numpy as np

TransitionSpec = (
    Sequence[Sequence[float]] | np.ndarray | Mapping[str, Mapping[str, float]] | None
)


def compute_evidence_log_odds_candidate(
    log_weights: np.ndarray,
    probabilities: np.ndarray,
    log_odds: Sequence[float] | np.ndarray,
    *,
    weight: float = 1.0,
    max_abs_delta: float | None = None,
    center: bool = True,
) -> tuple[bool, np.ndarray | None]:
    """Computes centered, weight-damped, optionally bounded log-odds candidate weights.

    Returns ``(ok, candidate_log_weights)``. When ``weight == 0.0``, returns ``(True, None)``.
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
    if values.shape != log_weights.shape:
        raise ValueError(
            f"log_odds must have length {log_weights.shape[0]}; got {values.shape}"
        )
    if bool(np.isnan(values).any()) or bool(np.isposinf(values).any()):
        raise ValueError("log_odds must not contain NaN or +inf")
    if bias == 0.0:
        return True, None
    centered = values.copy()
    if center:
        finite = np.isfinite(values) & np.isfinite(log_weights)
        if not bool(finite.any()):
            return False, None
        probs = probabilities[finite]
        total = float(probs.sum())
        if total <= 0.0:
            return False, None
        mean = float(np.sum(values[finite] * probs) / total)
        centered = values - mean
    delta = centered * bias
    if cap is not None:
        delta = cap * np.tanh(delta / cap)
    candidate = log_weights + delta
    if not bool(np.isfinite(candidate).any()):
        return False, None
    return True, candidate


def coerce_transition_kernel(
    labels: Sequence[str],
    spec: TransitionSpec,
    *,
    drift_rate: float = 0.0,
) -> np.ndarray:
    """Validates or constructs a row-stochastic ``(L, L)`` label transition matrix."""
    num_labels = len(labels)
    if spec is None:
        rate = float(drift_rate)
        if not math.isfinite(rate) or rate < 0.0 or rate > 1.0:
            raise ValueError("drift_rate must be finite and in [0, 1]")
        if num_labels == 1:
            return np.ones((1, 1), dtype=float)
        uniform = np.full(
            (num_labels, num_labels), rate / float(num_labels), dtype=float
        )
        return uniform + (1.0 - rate) * np.eye(num_labels, dtype=float)

    if isinstance(spec, Mapping):
        unknown_rows = {str(k) for k in spec} - set(labels)
        if unknown_rows:
            raise ValueError(
                f"transition mapping references unknown source labels: {sorted(unknown_rows)}"
            )
        kernel = np.zeros((num_labels, num_labels), dtype=float)
        for src_idx, src_label in enumerate(labels):
            row_map = spec.get(src_label)
            if row_map is None:
                kernel[src_idx, src_idx] = 1.0
                continue
            unknown_cols = {str(k) for k in row_map} - set(labels)
            if unknown_cols:
                raise ValueError(
                    f"transition mapping for {src_label!r} references unknown target labels: "
                    f"{sorted(unknown_cols)}"
                )
            for dst_idx, dst_label in enumerate(labels):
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


def compute_markov_transition_weights(
    entities: tuple[str, ...],
    labels: tuple[str, ...],
    label_matrix: np.ndarray,
    log_weights: np.ndarray,
    probabilities: np.ndarray,
    *,
    transition_matrix: TransitionSpec = None,
    drift_rate: float = 0.0,
    entity_transitions: Mapping[str, TransitionSpec] | None = None,
    stationary_entities: Collection[str] = (),
    preserve_eliminated: bool = True,
) -> tuple[bool, np.ndarray | None]:
    """Computes the Chapman-Kolmogorov forward prediction step over finite worlds.

    Returns ``(ok, candidate_log_weights)``. When all kernels are identity, returns ``(True, None)``.
    """
    surviving = np.isfinite(log_weights)
    if not bool(surviving.any()):
        return False, None

    stationary_set = {str(entity) for entity in stationary_entities}
    unknown_stationary = stationary_set - set(entities)
    if unknown_stationary:
        raise ValueError(
            f"stationary_entities references unknown entities: {sorted(unknown_stationary)}"
        )
    if entity_transitions is not None:
        unknown_entities = {str(entity) for entity in entity_transitions} - set(entities)
        if unknown_entities:
            raise ValueError(
                f"entity_transitions references unknown entities: {sorted(unknown_entities)}"
            )

    default_kernel = coerce_transition_kernel(
        labels, transition_matrix, drift_rate=drift_rate
    )
    identity_kernel = np.eye(len(labels), dtype=float)
    kernels: list[np.ndarray] = []
    for entity in entities:
        if entity in stationary_set:
            kernels.append(identity_kernel)
        elif entity_transitions is not None and entity in entity_transitions:
            kernels.append(coerce_transition_kernel(labels, entity_transitions[entity]))
        else:
            kernels.append(default_kernel)

    if all(
        np.allclose(kernel, identity_kernel, atol=1e-12, rtol=0.0)
        for kernel in kernels
    ):
        return True, None

    src_indices = np.flatnonzero(surviving)
    dst_indices = (
        src_indices
        if preserve_eliminated
        else np.arange(label_matrix.shape[0], dtype=np.intp)
    )
    joint_kernel = np.ones((src_indices.size, dst_indices.size), dtype=float)
    for col, kernel in enumerate(kernels):
        src_labels = label_matrix[src_indices, col]
        dst_labels = label_matrix[dst_indices, col]
        joint_kernel *= kernel[src_labels[:, None], dst_labels[None, :]]

    next_mass = probabilities[src_indices] @ joint_kernel
    candidate = np.full(log_weights.shape, -np.inf, dtype=float)
    positive = next_mass > 0.0
    if not bool(positive.any()):
        return False, None
    with np.errstate(divide="ignore"):
        candidate[dst_indices[positive]] = np.log(next_mass[positive])
    return True, candidate


__all__ = [
    "TransitionSpec",
    "coerce_transition_kernel",
    "compute_evidence_log_odds_candidate",
    "compute_markov_transition_weights",
]
