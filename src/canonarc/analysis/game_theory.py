"""Domain-general game-mechanics specification and level-k QBR engine (Layer 3).

This module is the single behavioural bridge between action selection and
Bayesian belief updates for finite hidden-state games:

* :class:`GameMechanicsSpec` is the declarative game-rules protocol.  It knows
  the entities, role/label inventory, exact Step-0 observation partitions,
  exact hard constraints, legal actions, and primitive payoffs.
* :class:`QuantalBestResponseEngine` adds level-k quantal best-response (QBR)
  policy construction, level-2 counterfactual exposure rent and same-round
  commitment consistency, plus a self-consistent Bayesian observation updater
  that evaluates observed actions and :class:`SpeechAct`s with the *same* Q
  function over all worlds.

Nothing in this module mentions Avalon or any other specific game; domain
plugins supply a :class:`GameMechanicsSpec`.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from copy import copy
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .inference import (
    DualEpistemicSpace,
    JointAssignmentSpace,
    RoundEvidenceAccumulator,
    SubsetCountConstraint,
)
from .speech_acts import SpeechAct

# ---------------------------------------------------------------------------
# Value types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActionValuation:
    """The complete Q-value of one action under the shared behavioural model.

    ``mechanical_value`` is the expected immediate game payoff,
    ``continuation_value`` the expected future game value, and
    ``terminal_exposure_value`` the terminal survival/assassination adjustment.
    ``exposure_rent`` and ``breach_penalty`` are the level-2 terms.  Callers
    should normally read :attr:`total_value` (aliased as :attr:`value`).
    """

    action: Any
    decision_kind: str = ""
    mechanical_value: float = 0.0
    continuation_value: float = 0.0
    terminal_exposure_value: float = 0.0
    exposure_delta: float = 0.0
    exposure_rent: float = 0.0
    breach_penalty: float = 0.0
    payoff_adjustment: float = 0.0
    total_value: float = 0.0
    breach: bool = False
    breakdown: Mapping[str, Any] = field(default_factory=dict)

    @property
    def value(self) -> float:
        return self.total_value

    @property
    def total(self) -> float:
        return self.total_value

    @property
    def q_value(self) -> float:
        return self.total_value

    @property
    def exposure_value(self) -> float:
        return self.terminal_exposure_value

    @property
    def future_exposure_value(self) -> float:
        return self.terminal_exposure_value

    @property
    def base_value(self) -> float:
        return (
            float(self.mechanical_value)
            + float(self.continuation_value)
            + float(self.terminal_exposure_value)
            + float(self.payoff_adjustment)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "decision_kind": self.decision_kind,
            "mechanical_value": float(self.mechanical_value),
            "continuation_value": float(self.continuation_value),
            "terminal_exposure_value": float(self.terminal_exposure_value),
            "exposure_delta": float(self.exposure_delta),
            "exposure_rent": float(self.exposure_rent),
            "breach_penalty": float(self.breach_penalty),
            "payoff_adjustment": float(self.payoff_adjustment),
            "total_value": float(self.total_value),
            "breach": bool(self.breach),
            "breakdown": dict(self.breakdown),
        }


@dataclass(frozen=True)
class PolicyDistribution:
    """Softmax-with-tremble distribution ``P(a | c)`` over legal actions."""

    decision_kind: str
    actor_id: str
    actions: tuple[Any, ...]
    valuations: tuple[ActionValuation, ...]
    probabilities: tuple[float, ...]
    beta: float = 1.0
    epsilon: float = 0.0

    def _index(self, action: Any) -> int | None:
        for index, candidate in enumerate(self.actions):
            try:
                if candidate == action:
                    return index
            except Exception:  # noqa: BLE001, S112 - exotic equality must not crash
                continue
        return None

    def probability(self, action: Any) -> float:
        index = self._index(action)
        return 0.0 if index is None else float(self.probabilities[index])

    def value(self, action: Any) -> float:
        index = self._index(action)
        return float("-inf") if index is None else float(self.valuations[index].total_value)

    def ranked(self) -> tuple[ActionValuation, ...]:
        return tuple(
            sorted(
                self.valuations,
                key=lambda valuation: (-float(valuation.total_value),),
            )
        )

    @property
    def values(self) -> tuple[float, ...]:
        return tuple(float(valuation.total_value) for valuation in self.valuations)

    @property
    def probs(self) -> tuple[float, ...]:
        return tuple(float(probability) for probability in self.probabilities)

    def __len__(self) -> int:
        return len(self.actions)


def _round_float(value: float, digits: int = 4) -> float:
    if math.isinf(value) or math.isnan(value):
        return float(value)
    return round(float(value), digits)


@dataclass(frozen=True)
class PolicyDecision:
    """Result of :meth:`QuantalBestResponseEngine.decide_or_escalate`."""

    action: Any
    margin: float
    confident: bool
    ranked_valuations: tuple[ActionValuation, ...] = ()
    near_tied_valuations: tuple[ActionValuation, ...] = ()
    distribution: PolicyDistribution | None = None

    @property
    def best_action(self) -> Any:
        return self.action

    @property
    def needs_escalation(self) -> bool:
        return not self.confident

    @property
    def near_ties(self) -> tuple[ActionValuation, ...]:
        return self.near_tied_valuations

    def to_dict(self) -> dict[str, Any]:
        def _summary(valuation: ActionValuation) -> dict[str, Any]:
            return {
                "action": valuation.action,
                "value": _round_float(float(valuation.total_value)),
                "mechanical": _round_float(float(valuation.mechanical_value)),
                "continuation": _round_float(float(valuation.continuation_value)),
                "terminal_exposure": _round_float(float(valuation.terminal_exposure_value)),
                "exposure_rent": _round_float(float(valuation.exposure_rent)),
                "breach_penalty": _round_float(float(valuation.breach_penalty)),
                "breach": bool(valuation.breach),
            }

        return {
            "confident": bool(self.confident),
            "margin": _round_float(float(self.margin)),
            "action": self.action,
            "ranked": [_summary(item) for item in self.ranked_valuations],
            "near_ties": [_summary(item) for item in self.near_tied_valuations],
        }


# ---------------------------------------------------------------------------
# Game mechanics protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class GameMechanicsSpec(Protocol):
    """Declarative rules for one finite hidden-state game."""

    def entities(self, config: Any) -> tuple[str, ...]:
        """Returns the canonical entity ids in stable order."""

    def label_counts(self, config: Any) -> Mapping[str, int]:
        """Returns the exact global count of each hidden label/role."""

    def initial_observation(
        self,
        assignment: Mapping[str, str],
        entity_id: str,
        config: Any,
    ) -> Hashable:
        """Returns the exact Step-0 information-set id for ``entity_id`` in ``assignment``."""

    def hard_constraints(
        self,
        event: Any,
        config: Any,
    ) -> Sequence[SubsetCountConstraint]:
        """Returns exact rule eliminations implied by one public event."""

    def legal_actions(
        self,
        decision_kind: str,
        public_state: Any,
        actor_id: str,
    ) -> Sequence[Any]:
        """Returns every legal action for ``actor_id`` at this decision point."""

    def evaluate_primitive_payoff(
        self,
        decision_kind: str,
        action: Any,
        public_state: Any,
        actor_id: str,
        world_beliefs: JointAssignmentSpace,
        exposure_view: DualEpistemicSpace,
    ) -> ActionValuation:
        """Returns mechanical + continuation + terminal exposure payoff."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def exposure_weight(
    urgency: float,
    *,
    base: float = 1.0,
    slope: float = 2.0,
    cap: float = 6.0,
) -> float:
    """Default counterfactual exposure weight as a function of urgency in [0, 1].

    Cover matters most early and tapers linearly to zero at match point
    (``urgency == 1.0``), when the immediate quest outcome dominates.  The
    ``slope`` argument is accepted for backwards compatibility; the schedule
    is now ``base * (1 - urgency)``.
    """

    value = float(urgency)
    if not math.isfinite(value):
        value = 0.0
    value = max(0.0, min(1.0, value))
    del slope  # retained in the signature for compatibility with older callers
    weight = max(0.0, float(base) * (1.0 - value))
    return min(float(cap), weight) if cap is not None else weight


def _state_get(public_state: Any, names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        if isinstance(public_state, Mapping):
            if name in public_state and public_state[name] is not None:
                return public_state[name]
        elif hasattr(public_state, name):
            value = getattr(public_state, name)
            if value is not None:
                return value
    return default


def _state_urgencies(public_state: Any) -> float | None:
    raw = _state_get(public_state, ("urgency", "qbr_urgency"), None)
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(result):
        return default
    return result


def _normalize_decision_kind(decision_kind: str) -> str:
    text = str(decision_kind or "").strip().lower()
    aliases = {
        "team": "propose_team",
        "proposal": "propose_team",
        "propose": "propose_team",
        "propose_team": "propose_team",
        "vote": "vote_on_team",
        "team_vote": "vote_on_team",
        "vote_team": "vote_on_team",
        "vote_on_team": "vote_on_team",
        "mission_vote": "vote_on_mission",
        "quest_vote": "vote_on_mission",
        "vote_mission": "vote_on_mission",
        "vote_on_mission": "vote_on_mission",
        "assassination": "assassinate",
        "assassinate": "assassinate",
        "speech": "speech_act",
        "speech_act": "speech_act",
        "discussion": "speech_act",
    }
    return aliases.get(text, text)


def _coerce_speech_act(value: Any, *, actor_id: str = "") -> SpeechAct | None:
    if isinstance(value, SpeechAct):
        if actor_id and not value.actor_id:
            return replace(value, actor_id=actor_id)
        return value
    if isinstance(value, (Mapping, str)):
        try:
            return SpeechAct.coerce(value, actor_id=actor_id)
        except Exception:  # noqa: BLE001 - malformed structured act is simply ignored
            return None
    return None


# ---------------------------------------------------------------------------
# Level-k quantal best response engine
# ---------------------------------------------------------------------------


class QuantalBestResponseEngine:
    """Level-k quantal best response plus self-consistent observation updates.

    Parameters
    ----------
    spec:
        Domain mechanics implementing :class:`GameMechanicsSpec`.
    config:
        Opaque config passed to ``spec``.
    beta, epsilon:
        Softmax inverse temperature and uniform tremble floor.  The policy is
        ``(1 - epsilon) * pi_beta(a) + epsilon / |A|``.
    level:
        ``1`` scores primitive payoff only; ``>= 2`` adds counterfactual
        exposure rent and same-round commitment consistency.
    world_beliefs, exposure_view:
        Default belief space and dual public/focal space.  Per-call overrides
        are supported.
    exposure_weight:
        Either a constant or ``callable(urgency) -> float``.
    breach_cost:
        Penalty for violating an actor's own same-round ``SpeechAct``.
    """

    def __init__(
        self,
        spec: GameMechanicsSpec,
        config: Any = None,
        *,
        beta: float = 4.0,
        epsilon: float = 0.05,
        level: int = 2,
        world_beliefs: JointAssignmentSpace | None = None,
        exposure_view: DualEpistemicSpace | None = None,
        exposure_weight: float | Callable[[float], float] = exposure_weight,
        breach_cost: float = 1.0,
        urgency_fn: Callable[[Any], float] | None = None,
        commitment_provider: Callable[[Any, str], Sequence[Any]] | None = None,
        intervening_evidence_predicate: Callable[[Any, str, Any], bool] | None = None,
        likelihood_level: int | None = None,
        illegal_likelihood: float = 1e-4,
        entity_id_for_index: Callable[[int], str] | None = None,
        max_ranked: int | None = None,
    ) -> None:
        if not isinstance(spec, GameMechanicsSpec):
            # Runtime-checkable protocols only verify method presence; a more
            # precise error here would reject duck-typed test doubles.
            required = (
                "entities",
                "label_counts",
                "initial_observation",
                "hard_constraints",
                "legal_actions",
                "evaluate_primitive_payoff",
            )
            missing = [name for name in required if not callable(getattr(spec, name, None))]
            if missing:
                raise TypeError(
                    "spec does not implement GameMechanicsSpec: missing " + ", ".join(missing)
                )
        if not math.isfinite(float(beta)) or float(beta) <= 0.0:
            raise ValueError("beta must be finite and > 0")
        if not math.isfinite(float(epsilon)) or not 0.0 <= float(epsilon) <= 1.0:
            raise ValueError("epsilon must be finite and in [0, 1]")
        if int(level) < 1:
            raise ValueError("level must be >= 1")
        if likelihood_level is not None and int(likelihood_level) < 1:
            raise ValueError("likelihood_level must be >= 1")
        if not (0.0 < float(illegal_likelihood) <= 1.0):
            raise ValueError("illegal_likelihood must be in (0, 1]")
        self.spec = spec
        self.config = config
        self.beta = float(beta)
        self.epsilon = float(epsilon)
        self.level = int(level)
        self.world_beliefs = world_beliefs
        self.exposure_view = exposure_view
        self._exposure_weight = exposure_weight
        self.breach_cost = float(breach_cost)
        self.urgency_fn = urgency_fn
        self.commitment_provider = commitment_provider
        self.intervening_evidence_predicate = intervening_evidence_predicate
        self.likelihood_level = (
            None if likelihood_level is None else int(likelihood_level)
        )
        self._in_likelihood = False
        self.illegal_likelihood = float(illegal_likelihood)
        self.entity_id_for_index = entity_id_for_index or (lambda index: f"player_{int(index)}")
        self.max_ranked = max_ranked
        # Observation partitions depend only on the immutable assignment tuple
        # and the observed actor, never on the current posterior weights.  Keep
        # a strong reference to the assignments object so a recycled ``id()``
        # can never alias a different space's partition index.
        self._partition_cache: OrderedDict[
            tuple[int, str],
            tuple[Any, OrderedDict[Hashable, list[int]]],
        ] = OrderedDict()
        self._partition_cache_limit = 128

    # -- Public inspection / configuration --------------------------------
    def bind(
        self,
        *,
        world_beliefs: JointAssignmentSpace | None = None,
        exposure_view: DualEpistemicSpace | None = None,
    ) -> QuantalBestResponseEngine:
        """Returns a shallow clone bound to new belief/exposure spaces."""

        clone = copy(self)
        if world_beliefs is not None:
            clone.world_beliefs = world_beliefs
        if exposure_view is not None:
            clone.exposure_view = exposure_view
        return clone

    def _effective_likelihood_level(self, override: int | None = None) -> int:
        if override is not None:
            return int(override)
        if self.likelihood_level is not None:
            return int(self.likelihood_level)
        return int(self.level)

    # -- State / observation helpers --------------------------------------
    @staticmethod
    def _space(space: JointAssignmentSpace | None, fallback: JointAssignmentSpace | None) -> JointAssignmentSpace:
        target = space if space is not None else fallback
        if not isinstance(target, JointAssignmentSpace):
            raise ValueError("a JointAssignmentSpace is required")
        return target

    def _observation(self, assignment: Mapping[str, str], actor_id: str) -> Hashable:
        value = self.spec.initial_observation(dict(assignment), actor_id, self.config)
        try:
            hash(value)
        except TypeError as exc:
            raise ValueError(
                "GameMechanicsSpec.initial_observation must return a hashable partition id"
            ) from exc
        return value

    def _state_for_observation(self, observation: Any, public_state: Any) -> Any:
        hook = getattr(self.spec, "public_state_for_observation", None)
        if callable(hook):
            try:
                return hook(observation, public_state)
            except TypeError:
                try:
                    return hook(public_state, observation)
                except Exception:  # noqa: BLE001
                    return public_state
            except Exception:  # noqa: BLE001
                return public_state
        return public_state

    def _action_is_public(self, decision_kind: str, public_state: Any) -> bool:
        hook = getattr(self.spec, "action_is_public", None)
        if callable(hook):
            try:
                return bool(hook(decision_kind, public_state))
            except Exception:  # noqa: BLE001
                return True
        return True

    def _partition_groups(
        self, space: JointAssignmentSpace, actor_id: str
    ) -> OrderedDict[Hashable, list[int]]:
        assignments = space.assignments
        cache_key = (id(assignments), str(actor_id))
        cached = self._partition_cache.get(cache_key)
        if cached is not None and cached[0] is assignments:
            self._partition_cache.move_to_end(cache_key)
            return cached[1]
        groups: OrderedDict[Hashable, list[int]] = OrderedDict()
        for index, assignment in enumerate(assignments):
            key = self._observation(assignment, actor_id)
            groups.setdefault(key, []).append(index)
        self._partition_cache[cache_key] = (assignments, groups)
        if len(self._partition_cache) > self._partition_cache_limit:
            self._partition_cache.popitem(last=False)
        return groups

    @staticmethod
    def _probabilities(space: JointAssignmentSpace) -> np.ndarray:
        log_weights = np.asarray(space.log_weights, dtype=float)
        finite = np.isfinite(log_weights)
        if not bool(finite.any()):
            raise ValueError("JointAssignmentSpace has no surviving worlds")
        max_value = float(np.max(log_weights[finite]))
        weights = np.where(finite, np.exp(log_weights - max_value), 0.0)
        total = float(weights.sum())
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError("JointAssignmentSpace has no surviving worlds")
        return weights / total

    @staticmethod
    def _centered(values: np.ndarray, space: JointAssignmentSpace) -> np.ndarray:
        result = np.asarray(values, dtype=float)
        finite = np.isfinite(result)
        if not bool(finite.any()):
            return result
        probabilities = QuantalBestResponseEngine._probabilities(space)
        weights = np.where(finite, probabilities, 0.0)
        total = float(weights.sum())
        if total <= 0.0:
            mean = float(np.mean(result[finite]))
        else:
            mean = float(np.sum(result[finite] * weights[finite]) / total)
        centered = result.copy()
        centered[finite] = result[finite] - mean
        return centered

    # -- Softmax -----------------------------------------------------------
    def _softmax(
        self,
        values: Sequence[float],
        *,
        beta: float | None = None,
        epsilon: float | None = None,
    ) -> np.ndarray:
        q_values = np.asarray(list(values), dtype=float)
        if q_values.ndim != 1 or q_values.size == 0:
            raise ValueError("softmax requires at least one action value")
        inv_temperature = self.beta if beta is None else float(beta)
        tremble = self.epsilon if epsilon is None else float(epsilon)
        finite = np.isfinite(q_values)
        if not bool(finite.any()):
            raise ValueError("all action values are non-finite")
        max_value = float(np.max(q_values[finite]))
        utilities = np.where(finite, np.exp(inv_temperature * (q_values - max_value)), 0.0)
        total = float(utilities.sum())
        if not math.isfinite(total) or total <= 0.0:
            probabilities = np.where(finite, 1.0 / int(finite.sum()), 0.0)
        else:
            probabilities = utilities / total
        return (1.0 - tremble) * probabilities + tremble / q_values.size

    # -- Primitive + level-2 valuation ------------------------------------
    def _primitive(
        self,
        decision_kind: str,
        action: Any,
        public_state: Any,
        actor_id: str,
        world_beliefs: JointAssignmentSpace,
        exposure_view: DualEpistemicSpace,
    ) -> ActionValuation:
        result = self.spec.evaluate_primitive_payoff(
            decision_kind,
            action,
            public_state,
            actor_id,
            world_beliefs,
            exposure_view,
        )
        if isinstance(result, ActionValuation):
            if result.action is action and result.decision_kind == decision_kind:
                return result
            return replace(result, action=action, decision_kind=decision_kind)
        if isinstance(result, Mapping):
            values = dict(result)
            values.setdefault("action", action)
            values.setdefault("decision_kind", decision_kind)
            return ActionValuation(**values)
        if isinstance(result, (int, float, np.floating, np.integer)):
            value = float(result)
            return ActionValuation(
                action=action,
                decision_kind=decision_kind,
                mechanical_value=value,
                total_value=value,
            )
        raise TypeError(
            "GameMechanicsSpec.evaluate_primitive_payoff must return an ActionValuation"
        )

    def _urgency(self, public_state: Any) -> float:
        if self.urgency_fn is not None:
            try:
                return float(self.urgency_fn(public_state))
            except Exception:  # noqa: BLE001 - optional urgency provider
                return 0.0
        state_urgency = _state_urgencies(public_state)
        return 0.0 if state_urgency is None else state_urgency

    def _weight(self, urgency: float) -> float:
        weight = self._exposure_weight
        if callable(weight):
            try:
                return float(weight(float(urgency)))
            except Exception:  # noqa: BLE001
                return 0.0
        return float(weight)

    def _secret_targets(
        self,
        actor_id: str,
        public_state: Any,
        space: JointAssignmentSpace,
    ) -> list[tuple[str, frozenset[str]]]:
        for name in ("actor_secret", "secret_for_actor", "exposure_targets"):
            hook = getattr(self.spec, name, None)
            if not callable(hook):
                continue
            try:
                raw = hook(actor_id, public_state, space)
            except TypeError:
                try:
                    raw = hook(actor_id, public_state)
                except Exception:  # noqa: BLE001, S112
                    continue
            except Exception:  # noqa: BLE001, S112
                continue
            parsed: list[tuple[str, frozenset[str]]] = []
            if raw is None:
                return []
            if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], str):
                entity, labels = raw
                if isinstance(labels, str):
                    labels = (labels,)
                parsed.append((str(entity), frozenset(str(label) for label in labels)))
                return parsed
            for item in raw:
                if isinstance(item, tuple) and len(item) == 2:
                    entity, labels = item
                    if isinstance(labels, str):
                        labels = (labels,)
                    parsed.append((str(entity), frozenset(str(label) for label in labels)))
            return parsed
        return []

    def _exposure_delta(
        self,
        decision_kind: str,
        action: Any,
        public_state: Any,
        actor_id: str,
        targets: Sequence[tuple[str, frozenset[str]]],
        space: JointAssignmentSpace,
    ) -> float:
        if not targets or self._in_likelihood:
            return 0.0
        public_space = (
            self.exposure_view.common_public_space
            if self.exposure_view is not None
            else space
        )
        vector = self._action_log_likelihoods(
            actor_id,
            decision_kind,
            [action],
            public_state=public_state,
            space=public_space,
            level=self._effective_likelihood_level(),
            commitments=self._commitments(public_state, actor_id, None),
            include_exposure=False,
        )[0]
        centered = self._centered(vector, public_space)
        total_delta = 0.0
        for entity_id, labels in targets:
            if entity_id not in public_space.entities:
                continue
            if not labels:
                continue
            unknown = set(labels) - set(public_space.labels)
            if unknown:
                continue
            baseline = float(public_space.prob_entity_label(entity_id, labels))
            candidate = public_space.copy()
            if not candidate.apply_evidence_log_odds(centered, weight=1.0, center=True):
                continue
            revised = float(candidate.prob_entity_label(entity_id, labels))
            total_delta += revised - baseline
        return float(total_delta)

    def _commitments(
        self,
        public_state: Any,
        actor_id: str,
        explicit: Sequence[Any] | None,
    ) -> tuple[SpeechAct, ...]:
        raw: Any = explicit
        if raw is None and self.commitment_provider is not None:
            try:
                raw = self.commitment_provider(public_state, actor_id)
            except Exception:  # noqa: BLE001
                raw = None
        if raw is None:
            raw = _state_get(
                public_state,
                (
                    "current_round_speech_acts",
                    "round_speech_acts",
                    "round_commitments",
                    "commitments",
                ),
                (),
            )
        if raw is None:
            return ()
        if isinstance(raw, (SpeechAct, Mapping, str)) or not isinstance(raw, Iterable):
            raw = [raw]
        acts: list[SpeechAct] = []
        for item in raw:
            act = _coerce_speech_act(item, actor_id=actor_id)
            if act is None:
                continue
            if act.actor_id and act.actor_id != actor_id:
                continue
            if not act.actor_id:
                act = replace(act, actor_id=actor_id)
            acts.append(act)
        return tuple(acts)

    def _normalize_id(self, value: Any) -> str | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, np.integer)):
            return str(self.entity_id_for_index(int(value)))
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            if text.isdigit():
                return str(self.entity_id_for_index(int(text)))
            lowered = text.lower()
            if lowered.startswith(("player_", "player", "p")) and lowered[1:].lstrip("layer_").isdigit():
                digits = "".join(ch for ch in text if ch.isdigit())
                if digits:
                    return str(self.entity_id_for_index(int(digits)))
            return text
        return None

    def _normalize_ids(self, value: Any) -> frozenset[str]:
        if value is None:
            return frozenset()
        if isinstance(value, (str, int, np.integer)) and not isinstance(value, bool):
            single = self._normalize_id(value)
            return frozenset({single}) if single else frozenset()
        if isinstance(value, Mapping):
            for key in ("team", "players", "members", "targets", "selected", "roster"):
                if key in value and value[key] is not None:
                    return self._normalize_ids(value[key])
            return frozenset()
        if isinstance(value, Iterable):
            result: set[str] = set()
            for item in value:
                normalized = self._normalize_id(item)
                if normalized:
                    result.add(normalized)
            return frozenset(result)
        return frozenset()

    def _state_team_ids(self, public_state: Any) -> frozenset[str]:
        raw = _state_get(
            public_state,
            ("team", "current_team", "proposed_team", "approved_team", "quest_team"),
            None,
        )
        return self._normalize_ids(raw)

    def _action_selection(
        self,
        decision_kind: str,
        action: Any,
        public_state: Any,
        actor_id: str,
    ) -> tuple[frozenset[str], str | None]:
        kind = _normalize_decision_kind(decision_kind)
        if kind == "propose_team":
            return self._normalize_ids(action), "select"
        if kind == "vote_on_team":
            if isinstance(action, str):
                approved = action.strip().lower() in {"yes", "y", "true", "approve", "approved", "1"}
            else:
                approved = bool(action)
            team = self._state_team_ids(public_state)
            return team, "support" if approved else "oppose"
        # Domain-generic fallback: an action that is itself a roster/selection
        # is treated as a selection action for same-round commitment checks.
        selected = self._normalize_ids(action)
        if selected:
            return selected, "select"
        return frozenset(), None

    def _breach(
        self,
        decision_kind: str,
        action: Any,
        public_state: Any,
        actor_id: str,
        commitments: Sequence[SpeechAct],
    ) -> bool:
        if not commitments:
            return False
        intervening = _state_get(
            public_state,
            (
                "intervening_evidence",
                "has_intervening_evidence",
                "intervening_since_commitment",
            ),
            False,
        )
        if isinstance(intervening, (list, tuple, set, frozenset, Mapping)):
            intervening = bool(intervening)
        if bool(intervening):
            return False
        if self.intervening_evidence_predicate is not None:
            try:
                if self.intervening_evidence_predicate(public_state, actor_id, action):
                    return False
            except Exception:  # noqa: BLE001, S110
                pass
        selection_ids, polarity = self._action_selection(
            decision_kind, action, public_state, actor_id
        )
        if polarity is None:
            return False
        kind = _normalize_decision_kind(decision_kind)
        # Roster commitments bind a *selection*: the actor promised to submit
        # a roster containing/omitting certain seats.  A later team vote is a
        # different speech act on an already-submitted roster.  Treating
        # Approve as a fresh selection made the engine enforce every stale
        # intend_include/intend_exclude conjunctively (including third-party
        # discussion language) and penalize a leader for approving their own
        # team.  On a team vote, only the vote-specific commitments matter:
        # approving an accused seat or rejecting an endorsed team.
        selection_action = polarity == "select"
        team_vote = kind == "vote_on_team"
        for act in commitments:
            candidate_sets = [set(group) for group in act.candidate_target_sets if group]
            if not candidate_sets and act.targets:
                candidate_sets = [set(act.targets)]
            if not candidate_sets:
                continue
            if act.kind == "intend_include" and selection_action:
                if not any(candidate.issubset(selection_ids) for candidate in candidate_sets):
                    return True
            elif act.kind == "intend_exclude" and selection_action:
                if any(candidate & selection_ids for candidate in candidate_sets):
                    return True
            elif team_vote and act.kind == "endorse" and polarity == "oppose":
                targets = set().union(*candidate_sets)
                required = selection_ids - {actor_id}
                if required and required.issubset(targets):
                    return True
            elif team_vote and act.kind == "accuse" and polarity == "support":
                targets = set().union(*candidate_sets)
                if targets & selection_ids:
                    return True
        return False

    def _evaluate_action(
        self,
        decision_kind: str,
        action: Any,
        public_state: Any,
        actor_id: str,
        *,
        space: JointAssignmentSpace,
        exposure_view: DualEpistemicSpace,
        level: int,
        commitments: Sequence[SpeechAct],
        include_exposure: bool,
        exposure_delta: float | None = None,
    ) -> ActionValuation:
        primitive = self._primitive(
            decision_kind, action, public_state, actor_id, space, exposure_view
        )
        component_base = (
            float(primitive.mechanical_value)
            + float(primitive.continuation_value)
            + float(primitive.terminal_exposure_value)
            + float(getattr(primitive, "payoff_adjustment", 0.0))
        )
        spec_total = float(primitive.total_value)
        if abs(spec_total) > 1e-12 and abs(spec_total - component_base) > 1e-12:
            # A spec may return only ``total_value``; trust an explicit total
            # that differs from the component sum.
            base = spec_total
        else:
            base = component_base
        explicit_delta = exposure_delta is not None
        delta = float(primitive.exposure_delta) if exposure_delta is None else float(exposure_delta)
        rent = 0.0
        breach_penalty = 0.0
        breach = False
        if level >= 2 and include_exposure and self._action_is_public(decision_kind, public_state):
            delta_resolved = explicit_delta or abs(delta) > 1e-12
            if not delta_resolved:
                hook = getattr(self.spec, "action_exposure_delta", None)
                if callable(hook):
                    try:
                        hooked = hook(
                            decision_kind,
                            action,
                            public_state,
                            actor_id,
                            exposure_view,
                            space,
                        )
                        if isinstance(hooked, Mapping):
                            hooked = hooked.get(
                                "exposure_delta", hooked.get("delta")
                            )
                        if hooked is not None:
                            delta = float(hooked)
                            delta_resolved = True
                    except Exception:  # noqa: BLE001, S110
                        pass
            if not delta_resolved:
                targets = self._secret_targets(actor_id, public_state, space)
                if targets:
                    delta = self._exposure_delta(
                        decision_kind,
                        action,
                        public_state,
                        actor_id,
                        targets,
                        space,
                    )
            rent = -self._weight(self._urgency(public_state)) * delta
            breach = self._breach(decision_kind, action, public_state, actor_id, commitments)
            breach_penalty = self.breach_cost if breach else 0.0
        total = base + rent - breach_penalty
        return replace(
            primitive,
            action=action,
            decision_kind=decision_kind,
            exposure_delta=delta,
            exposure_rent=rent,
            breach_penalty=breach_penalty,
            total_value=total,
            breach=breach,
        )

    # -- Top-level policy --------------------------------------------------
    def policy(
        self,
        decision_kind: str,
        public_state: Any,
        actor_id: str,
        *,
        space: JointAssignmentSpace | None = None,
        exposure_view: DualEpistemicSpace | None = None,
        commitments: Sequence[Any] | None = None,
        level: int | None = None,
        include_exposure: bool = True,
        exposure_deltas: Mapping[int, float] | None = None,
    ) -> PolicyDistribution:
        """Builds the QBR policy over the legal actions at a decision point."""

        kind = _normalize_decision_kind(decision_kind)
        world = self._space(space, self.world_beliefs)
        dual = exposure_view if exposure_view is not None else self.exposure_view
        if dual is None:
            dual = DualEpistemicSpace(world, world)
        effective_level = self.level if level is None else int(level)
        raw_actions = list(self.spec.legal_actions(kind, public_state, actor_id))
        actions = [action for action in raw_actions if action is not None]
        if not actions:
            raise ValueError(
                f"GameMechanicsSpec.legal_actions returned no action for {kind!r} and {actor_id!r}"
            )
        acts = self._commitments(public_state, actor_id, commitments)
        deltas = dict(exposure_deltas or {})
        if (
            effective_level >= 2
            and include_exposure
            and not deltas
            and self._action_is_public(kind, public_state)
        ):
            hook = getattr(self.spec, "action_exposure_delta", None)
            if callable(hook):
                hook_deltas: dict[int, float] = {}
                try:
                    for index, action in enumerate(actions):
                        hooked = hook(
                            kind,
                            action,
                            public_state,
                            actor_id,
                            dual,
                            world,
                        )
                        if isinstance(hooked, Mapping):
                            hooked = hooked.get(
                                "exposure_delta", hooked.get("delta")
                            )
                        if hooked is None:
                            raise ValueError("exposure hook returned None")
                        hook_deltas[index] = float(hooked)
                except Exception:  # noqa: BLE001 - fall back to exact likelihood
                    hook_deltas = {}
                if hook_deltas:
                    deltas = hook_deltas
            if not deltas:
                # Respect caller-supplied primitive exposure deltas; only fall
                # back to the exact counterfactual likelihood when none exist.
                primitive_deltas: dict[int, float] = {}
                for index, action in enumerate(actions):
                    try:
                        primitive = self._primitive(
                            kind,
                            action,
                            public_state,
                            actor_id,
                            world,
                            dual,
                        )
                        value = float(getattr(primitive, "exposure_delta", 0.0))
                    except Exception:  # noqa: BLE001, S112
                        continue
                    if abs(value) > 1e-12:
                        primitive_deltas[index] = value
                if primitive_deltas:
                    deltas = primitive_deltas
            targets = self._secret_targets(actor_id, public_state, world)
            if targets and not deltas:
                # Batch the likelihood computation once for all actions.
                vectors = self._action_log_likelihoods(
                    actor_id,
                    kind,
                    actions,
                    public_state=public_state,
                    space=dual.common_public_space,
                    level=self._effective_likelihood_level(),
                    commitments=acts,
                    include_exposure=False,
                )
                for index, vector in enumerate(vectors):
                    centered = self._centered(vector, dual.common_public_space)
                    total_delta = 0.0
                    for entity_id, labels in targets:
                        if entity_id not in dual.common_public_space.entities:
                            continue
                        if not labels or set(labels) - set(dual.common_public_space.labels):
                            continue
                        baseline = float(
                            dual.common_public_space.prob_entity_label(entity_id, labels)
                        )
                        candidate = dual.common_public_space.copy()
                        if not candidate.apply_evidence_log_odds(
                            centered, weight=1.0, center=True
                        ):
                            continue
                        revised = float(candidate.prob_entity_label(entity_id, labels))
                        total_delta += revised - baseline
                    deltas[index] = float(total_delta)
        valuations = [
            self._evaluate_action(
                kind,
                action,
                public_state,
                actor_id,
                space=world,
                exposure_view=dual,
                level=effective_level,
                commitments=acts,
                include_exposure=include_exposure,
                exposure_delta=deltas.get(index),
            )
            for index, action in enumerate(actions)
        ]
        probabilities = self._softmax(
            [valuation.total_value for valuation in valuations]
        )
        return PolicyDistribution(
            decision_kind=kind,
            actor_id=actor_id,
            actions=tuple(actions),
            valuations=tuple(valuations),
            probabilities=tuple(float(value) for value in probabilities),
            beta=self.beta,
            epsilon=self.epsilon,
        )

    def choose_action(
        self,
        decision_kind: str,
        public_state: Any,
        actor_id: str,
        **kwargs: Any,
    ) -> Any:
        distribution = self.policy(decision_kind, public_state, actor_id, **kwargs)
        order = sorted(
            range(len(distribution.actions)),
            key=lambda index: (
                -float(distribution.probabilities[index]),
                -float(distribution.valuations[index].total_value),
                index,
            ),
        )
        return distribution.actions[order[0]]

    def action_valuations(
        self,
        decision_kind: str,
        public_state: Any,
        actor_id: str,
        **kwargs: Any,
    ) -> tuple[ActionValuation, ...]:
        policy = self.policy(decision_kind, public_state, actor_id, **kwargs)
        return tuple(policy.ranked())

    def valuate_action(
        self,
        decision_kind: str,
        action: Any,
        public_state: Any,
        actor_id: str,
        *,
        space: JointAssignmentSpace | None = None,
        exposure_view: DualEpistemicSpace | None = None,
        commitments: Sequence[Any] | None = None,
        level: int | None = None,
        include_exposure: bool = True,
    ) -> ActionValuation:
        kind = _normalize_decision_kind(decision_kind)
        world = self._space(space, self.world_beliefs)
        dual = exposure_view if exposure_view is not None else self.exposure_view
        if dual is None:
            dual = DualEpistemicSpace(world, world)
        acts = self._commitments(public_state, actor_id, commitments)
        effective_level = self.level if level is None else int(level)
        return self._evaluate_action(
            kind,
            action,
            public_state,
            actor_id,
            space=world,
            exposure_view=dual,
            level=effective_level,
            commitments=acts,
            include_exposure=include_exposure,
        )

    def decide_or_escalate(
        self,
        decision_kind: str,
        public_state: Any,
        actor_id: str,
        margin_threshold: float,
        **kwargs: Any,
    ) -> PolicyDecision:
        distribution = self.policy(decision_kind, public_state, actor_id, **kwargs)
        ranked = distribution.ranked()
        # Keep a deterministic order when values tie.
        ordered = tuple(
            sorted(
                enumerate(ranked),
                key=lambda item: (-float(item[1].total_value), item[0]),
            )
        )
        ranked = tuple(item[1] for item in ordered)
        if self.max_ranked is not None:
            ranked = ranked[: max(1, int(self.max_ranked))]
        best = ranked[0]
        margin = float("inf") if len(ranked) < 2 else float(
            best.total_value - ranked[1].total_value
        )
        threshold = float(margin_threshold)
        confident = len(ranked) == 1 or margin >= threshold
        near = tuple(
            valuation
            for valuation in ranked
            if valuation is best or float(best.total_value - valuation.total_value) < threshold
        )
        if confident:
            near = near[:1]
        return PolicyDecision(
            action=best.action,
            margin=margin,
            confident=confident,
            ranked_valuations=ranked,
            near_tied_valuations=near,
            distribution=distribution,
        )

    # -- Self-consistent observation likelihoods --------------------------
    def _action_log_likelihoods(
        self,
        actor_id: str,
        decision_kind: str,
        actions: Sequence[Any],
        *,
        public_state: Any,
        space: JointAssignmentSpace,
        level: int,
        commitments: Sequence[SpeechAct],
        include_exposure: bool = False,
    ) -> list[np.ndarray]:
        kind = _normalize_decision_kind(decision_kind)
        world_count = int(space.log_weights.shape[0])
        log_probabilities = [
            np.full(world_count, -math.inf, dtype=float) for _ in actions
        ]
        groups = self._partition_groups(space, actor_id)
        for observation, indices in groups.items():
            mask = np.zeros(world_count, dtype=bool)
            mask[indices] = True
            try:
                posterior = space.conditioned_on_mask(mask)
            except ValueError:
                continue
            state_for_observation = self._state_for_observation(observation, public_state)
            legal = list(self.spec.legal_actions(kind, state_for_observation, actor_id))
            candidates: list[Any] = []
            for action in legal:
                if action is not None and not any(action == existing for existing in candidates):
                    candidates.append(action)
            requested_extra: list[int] = []
            for index, observed_action in enumerate(actions):
                if any(observed_action == existing for existing in candidates):
                    continue
                if kind == "speech_act":
                    candidates.append(observed_action)
                    requested_extra.append(index)
                else:
                    requested_extra.append(-1)
            if not candidates:
                # No legal action: every response is an illegal-noise event.
                for index in range(len(actions)):
                    log_probabilities[index][indices] = math.log(self.illegal_likelihood)
                continue
            fast_values = None
            fast_evaluator = getattr(self.spec, "evaluate_action_values", None)
            if callable(fast_evaluator) and level <= 1 and not include_exposure:
                try:
                    raw_values = fast_evaluator(
                        kind,
                        candidates,
                        state_for_observation,
                        actor_id,
                        posterior,
                        DualEpistemicSpace(space, posterior),
                    )
                    if raw_values is not None:
                        values = [float(value) for value in raw_values]
                        if len(values) == len(candidates) and all(
                            math.isfinite(value) for value in values
                        ):
                            fast_values = values
                except Exception:  # noqa: BLE001 - optional performance hook
                    fast_values = None
            if fast_values is not None:
                distribution = self._softmax(fast_values)
            else:
                previous_in_likelihood = self._in_likelihood
                self._in_likelihood = True
                try:
                    valuations = [
                        self._evaluate_action(
                            kind,
                            candidate,
                            state_for_observation,
                            actor_id,
                            space=posterior,
                            exposure_view=DualEpistemicSpace(space, posterior),
                            level=level,
                            commitments=commitments,
                            include_exposure=include_exposure,
                        )
                        for candidate in candidates
                    ]
                finally:
                    self._in_likelihood = previous_in_likelihood
                distribution = self._softmax(
                    [valuation.total_value for valuation in valuations]
                )
            for index, observed_action in enumerate(actions):
                match = None
                for j, candidate in enumerate(candidates):
                    if candidate == observed_action:
                        match = j
                        break
                if match is None:
                    probability = self.illegal_likelihood
                else:
                    probability = float(distribution[match])
                log_probabilities[index][indices] = math.log(
                    max(float(probability), float(self.illegal_likelihood))
                )
        # Any world not covered (should be impossible) receives the noise floor.
        floor = math.log(self.illegal_likelihood)
        for vector in log_probabilities:
            vector[~np.isfinite(vector)] = floor
        return log_probabilities

    def observation_log_odds(
        self,
        actor_id: str | tuple[str, str, Any] | SpeechAct,
        decision_kind: str | None = None,
        chosen_action: Any = None,
        *,
        space: JointAssignmentSpace | None = None,
        public_state: Any = None,
        commitments: Sequence[Any] | None = None,
        center: bool = True,
        level: int | None = None,
    ) -> np.ndarray:
        """Centered log-odds of an observed action across every world.

        Accepts either ``(actor_id, decision_kind, chosen_action)`` or a
        three-tuple / :class:`SpeechAct` as the first argument.  The likelihood
        is evaluated with the engine's shared Q function:
        ``P(chosen_action | C(O_init(w, actor)))`` for each world ``w``.
        """

        if isinstance(actor_id, SpeechAct):
            act = actor_id
            decision_kind = "speech_act"
            chosen_action = act
            actor_id = act.actor_id
        elif (
            decision_kind is None
            and isinstance(actor_id, tuple)
            and len(actor_id) == 3
        ):
            actor_id, decision_kind, chosen_action = actor_id
        if not actor_id:
            raise ValueError("actor_id is required for an observation update")
        if decision_kind is None:
            raise ValueError("decision_kind is required for an observation update")
        target = self._space(space, self.world_beliefs)
        kind = _normalize_decision_kind(decision_kind)
        if kind == "speech_act":
            parsed_act = _coerce_speech_act(chosen_action, actor_id=str(actor_id))
            if parsed_act is None:
                raise ValueError("speech_act observation requires a SpeechAct or mapping")
            chosen_action = parsed_act
        if public_state is None:
            public_state = _state_get(self.world_beliefs, ("public_state",), None)
        acts = self._commitments(
            public_state,
            str(actor_id),
            commitments,
        )
        effective_level = self._effective_likelihood_level(level)
        vector = self._action_log_likelihoods(
            str(actor_id),
            kind,
            [chosen_action],
            public_state=public_state,
            space=target,
            level=effective_level,
            commitments=acts,
            include_exposure=effective_level >= 2,
        )[0]
        if center:
            vector = self._centered(vector, target)
        return vector

    # Friendly aliases used by callers.
    likelihood_log_odds = observation_log_odds
    action_log_odds = observation_log_odds
    action_policy = policy
    score_actions = action_valuations

    def speech_act_log_odds(
        self,
        speech_act: Any,
        *,
        actor_id: str | None = None,
        space: JointAssignmentSpace | None = None,
        public_state: Any = None,
        center: bool = True,
        level: int | None = None,
    ) -> np.ndarray:
        act = _coerce_speech_act(speech_act, actor_id=actor_id or "")
        if act is None:
            raise ValueError("speech_act must be a SpeechAct or mapping")
        effective_actor = actor_id or act.actor_id
        if not effective_actor:
            raise ValueError("speech act has no actor_id and none was supplied")
        return self.observation_log_odds(
            effective_actor,
            "speech_act",
            act,
            space=space,
            public_state=public_state,
            center=center,
            level=level,
        )

    def observe_action(
        self,
        accumulator: RoundEvidenceAccumulator,
        round_key: Hashable,
        actor_id: str | tuple[str, str, Any],
        decision_kind: str | None = None,
        chosen_action: Any = None,
        *,
        space: JointAssignmentSpace | None = None,
        public_state: Any = None,
        commitments: Sequence[Any] | None = None,
        weight: float = 1.0,
        center: bool = True,
        level: int | None = None,
        update_space: bool = False,
    ) -> np.ndarray:
        """Feeds the centered observation log-odds into ``accumulator``."""

        if (
            decision_kind is None
            and isinstance(actor_id, tuple)
            and len(actor_id) == 3
            and not isinstance(actor_id, str)
        ):
            actor_id, decision_kind, chosen_action = actor_id
        target = space if space is not None else accumulator.space
        if target is None:
            target = self.world_beliefs
        if target is None:
            raise ValueError("an observation space is required")
        vector = self.observation_log_odds(
            str(actor_id),
            decision_kind,
            chosen_action,
            space=target,
            public_state=public_state,
            commitments=commitments,
            center=center,
            level=level,
        )
        accumulator.add_log_odds(round_key, vector, weight=weight, space=target)
        if update_space:
            accumulator.commit(round_key, space=target)
        return vector

    update_beliefs = observe_action
    add_observation_evidence = observe_action

    def observe_speech_acts(
        self,
        accumulator: RoundEvidenceAccumulator,
        round_key: Hashable,
        speech_acts: Sequence[Any],
        *,
        actor_id: str | None = None,
        space: JointAssignmentSpace | None = None,
        public_state: Any = None,
        commitments: Sequence[Any] | None = None,
        weight: float = 1.0,
        center: bool = True,
        update_space: bool = False,
    ) -> list[np.ndarray]:
        """Batched speech-act observation update (one policy pass per turn).

        Computes the actor's QBR policy once per observation partition and
        reads the likelihood of every observed act from that same policy.
        """

        acts: list[SpeechAct] = []
        for raw in speech_acts:
            act = _coerce_speech_act(raw, actor_id=actor_id or "")
            if act is not None:
                acts.append(act)
        if not acts:
            return []
        effective_actor = actor_id or acts[0].actor_id
        if not effective_actor:
            raise ValueError("speech acts have no actor_id and none was supplied")
        target = space if space is not None else accumulator.space
        if target is None:
            target = self.world_beliefs
        if target is None:
            raise ValueError("an observation space is required")
        if public_state is None:
            public_state = _state_get(self.world_beliefs, ("public_state",), None)
        token_commitments = self._commitments(
            public_state, str(effective_actor), commitments
        )
        effective_level = self._effective_likelihood_level()
        vectors = self._action_log_likelihoods(
            str(effective_actor),
            "speech_act",
            acts,
            public_state=public_state,
            space=target,
            level=effective_level,
            commitments=token_commitments,
            include_exposure=effective_level >= 2,
        )
        if center:
            vectors = [self._centered(vector, target) for vector in vectors]
        for vector in vectors:
            accumulator.add_log_odds(round_key, vector, weight=weight, space=target)
        if update_space:
            accumulator.commit(round_key, space=target)
        return vectors

    def observe_speech_act(
        self,
        accumulator: RoundEvidenceAccumulator,
        round_key: Hashable,
        speech_act: Any,
        *,
        actor_id: str | None = None,
        space: JointAssignmentSpace | None = None,
        public_state: Any = None,
        commitments: Sequence[Any] | None = None,
        weight: float = 1.0,
        center: bool = True,
        update_space: bool = False,
    ) -> np.ndarray:
        act = _coerce_speech_act(speech_act, actor_id=actor_id or "")
        if act is None:
            raise ValueError("speech_act must be a SpeechAct or mapping")
        effective_actor = actor_id or act.actor_id
        if not effective_actor:
            raise ValueError("speech act has no actor_id and none was supplied")
        return self.observe_action(
            accumulator,
            round_key,
            effective_actor,
            "speech_act",
            act,
            space=space,
            public_state=public_state,
            commitments=commitments,
            weight=weight,
            center=center,
            update_space=update_space,
        )


__all__ = [
    "ActionValuation",
    "GameMechanicsSpec",
    "PolicyDecision",
    "PolicyDistribution",
    "QuantalBestResponseEngine",
    "exposure_weight",
]
