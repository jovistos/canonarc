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
from typing import Any, Literal, Protocol, runtime_checkable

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
class CollectiveMechanism:
    """A same-round collective approval mechanism for one public action.

    ``mode == "proposal"`` describes a leader's proposal that the listed
    ``voters`` subsequently ratify; ``mode == "ratification"`` describes the
    focal actor's own ballot on an already-submitted proposal.  The engine uses
    the mechanism only to predict *other* actors' Level-1 ballots and to mix
    accepted/rejected outcomes; all exposure, breach and mimicry terms remain
    paid by the focal action itself.

    ``proposal_state`` is the public state with the proposal bound (for example
    its ``team`` field).  ``forced_approval`` models a hammer/auto-approve rule:
    the table passes the proposal regardless of its ballots.
    """

    mode: Literal["proposal", "ratification"]
    voters: tuple[str, ...]
    approval_threshold: int
    ratify_decision_kind: str = "vote_on_team"
    approve_action: Any = True
    reject_action: Any = False
    forced_approval: bool = False
    proposal_state: Any = None


@dataclass(frozen=True)
class ActionValuation:
    """The complete Q-value of one action under the shared behavioural model.

    ``mechanical_value`` is the expected immediate game payoff,
    ``continuation_value`` the expected future game value, and
    ``terminal_exposure_value`` the terminal survival/assassination adjustment.
    ``exposure_rent``, ``mimicry_penalty`` and ``breach_penalty`` are the
    level-2 terms.  ``approval_probability`` records the endogenous probability
    that a collective mechanism accepts the action, and ``pivotality`` records
    the probability that the actor's ballot decides a ratification.  Callers
    should normally read :attr:`total_value` (aliased as :attr:`value`).
    """

    action: Any
    decision_kind: str = ""
    mechanical_value: float = 0.0
    continuation_value: float = 0.0
    terminal_exposure_value: float = 0.0
    exposure_delta: float = 0.0
    exposure_rent: float = 0.0
    mimicry_penalty: float = 0.0
    breach_penalty: float = 0.0
    payoff_adjustment: float = 0.0
    approval_probability: float = 1.0
    pivotality: float = 1.0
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
        values: dict[str, Any] = {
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
        if abs(float(self.mimicry_penalty)) > 1e-12:
            values["mimicry_penalty"] = float(self.mimicry_penalty)
        if abs(float(self.approval_probability) - 1.0) > 1e-12:
            values["approval_probability"] = float(self.approval_probability)
        if abs(float(self.pivotality) - 1.0) > 1e-12:
            values["pivotality"] = float(self.pivotality)
        return values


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

    def admissible_valuations(
        self,
        max_regret: float,
        *,
        relative_regret: float | None = None,
        min_regret: float = 0.004,
    ) -> tuple[ActionValuation, ...]:
        """Returns ranked actions within the effective regret budget of best Q.

        When ``relative_regret`` is provided, the budget adapts to the decision's
        Q-value spread ``Q_max - Q_min`` so compressed pivotal decisions cannot
        admit their worst option, while genuinely flat ties (``spread <= min_regret``)
        remain open.
        """

        if not self.ranked_valuations:
            return ()
        best_value = float(self.ranked_valuations[0].total_value)
        abs_budget = max(0.0, float(max_regret))
        if relative_regret is None:
            budget = abs_budget
        else:
            worst_value = float(self.ranked_valuations[-1].total_value)
            spread = max(0.0, best_value - worst_value)
            floor = max(0.0, float(min_regret))
            rel = max(0.0, float(relative_regret))
            if spread <= floor:
                budget = abs_budget
            else:
                budget = min(abs_budget, max(floor, rel * spread))
        return tuple(
            item
            for item in self.ranked_valuations
            if best_value - float(item.total_value) <= budget + 1e-12
        )

    def to_dict(self) -> dict[str, Any]:
        def _summary(valuation: ActionValuation) -> dict[str, Any]:
            summary: dict[str, Any] = {
                "action": valuation.action,
                "value": _round_float(float(valuation.total_value)),
                "mechanical": _round_float(float(valuation.mechanical_value)),
                "continuation": _round_float(float(valuation.continuation_value)),
                "terminal_exposure": _round_float(float(valuation.terminal_exposure_value)),
                "exposure_rent": _round_float(float(valuation.exposure_rent)),
                "breach_penalty": _round_float(float(valuation.breach_penalty)),
                "breach": bool(valuation.breach),
            }
            if abs(float(valuation.mimicry_penalty)) > 1e-12:
                summary["mimicry_penalty"] = _round_float(
                    float(valuation.mimicry_penalty)
                )
            if abs(float(valuation.approval_probability) - 1.0) > 1e-12:
                summary["approval_probability"] = _round_float(
                    float(valuation.approval_probability)
                )
            if abs(float(valuation.pivotality) - 1.0) > 1e-12:
                summary["pivotality"] = _round_float(float(valuation.pivotality))
            return summary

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
    """Declarative rules for one finite hidden-state game.

    Two optional duck-typed hooks let a domain opt into multi-agent planning
    without adding rules to this module:

    ``collective_mechanism(decision_kind, action, public_state, actor_id)``
        Returns a :class:`CollectiveMechanism` when the action is subject to a
        same-round approval vote, otherwise ``None``.

    ``actor_cover_observation(actor_id, public_state, space)``
        Returns the observation an informed actor is trying to imitate (for
        example a Seer's ``("Villager",)`` cover view), or ``None`` when the
        actor has no information advantage to hide.

    ``action_has_future_observers(decision_kind, public_state)``
        Returns ``False`` when the game terminates immediately after the
        action resolves, or when no future opponent decision depends on the
        public belief state updated by it.  Terminal decisions therefore carry
        no cover or exposure rent.  Defaults to ``True`` when omitted.

    ``actor_cover_scale(actor_id, decision_kind, public_state, world_beliefs,
    exposure_view)``
        Returns an actor- and state-conditioned multiplier in ``[0.0, 1.0]``
        for the continuation value of hiding ``actor_id``'s private
        information after this turn.  When ``None`` or omitted, the engine
        falls back to the legacy ``urgency``-based schedule.

    ``outcome_likelihoods(event, space, config)``
        Optional domain hook for anonymous collective outcomes (for example a
        secret card tally) that carry soft probabilistic information beyond
        :meth:`hard_constraints`.  It returns one non-negative likelihood per
        world in ``space``, or ``None`` when the event has no soft component.
        It is intentionally documented rather than declared as a protocol
        method so existing domain specs remain structurally compatible.
    """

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
    likelihood_beta:
        Optional inverse temperature used only when evaluating action
        likelihoods for Bayesian updates.  ``None`` reuses ``beta``.  This lets
        callers calibrate the observed-action likelihood independently from
        action-selection trembling.
    speech_likelihood_beta:
        Optional inverse temperature used only for cheap-talk speech-act
        likelihoods.  ``None`` reuses ``beta`` rather than ``likelihood_beta``
        because speech utilities live on ``[-1, +1]`` while mechanical
        win-probability deltas are much smaller.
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
    committee_beta:
        Inverse temperature used to predict other actors' Level-1 ballots.
        ``None`` reuses ``beta``.  The uninformed cover policy used by mimicry
        follows ``likelihood_beta`` because it is the observer baseline.
    mimicry_weight:
        Weight on the cover-surprisal mimicry penalty.  A float is
        tapered by :func:`exposure_weight` as a function of urgency; a callable
        receives urgency directly.  Zero disables mimicry.
    speech_evidence_weight:
        Multiplier applied to caller-supplied speech evidence weights.  Cheap
        talk is damped relative to costly public ballots (``0`` disables it,
        ``1`` leaves it unchanged).
    """

    def __init__(
        self,
        spec: GameMechanicsSpec,
        config: Any = None,
        *,
        beta: float = 4.0,
        likelihood_beta: float | None = None,
        speech_likelihood_beta: float | None = None,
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
        committee_beta: float | None = None,
        mimicry_weight: float | Callable[[float], float] = 0.0,
        speech_evidence_weight: float = 0.20,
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
        if likelihood_beta is not None and (
            not math.isfinite(float(likelihood_beta))
            or float(likelihood_beta) <= 0.0
        ):
            raise ValueError("likelihood_beta must be finite and > 0")
        if speech_likelihood_beta is not None and (
            not math.isfinite(float(speech_likelihood_beta))
            or float(speech_likelihood_beta) <= 0.0
        ):
            raise ValueError("speech_likelihood_beta must be finite and > 0")
        if not math.isfinite(float(epsilon)) or not 0.0 <= float(epsilon) <= 1.0:
            raise ValueError("epsilon must be finite and in [0, 1]")
        if int(level) < 1:
            raise ValueError("level must be >= 1")
        if likelihood_level is not None and int(likelihood_level) < 1:
            raise ValueError("likelihood_level must be >= 1")
        if not (0.0 < float(illegal_likelihood) <= 1.0):
            raise ValueError("illegal_likelihood must be in (0, 1]")
        if committee_beta is not None and (
            not math.isfinite(float(committee_beta)) or float(committee_beta) <= 0.0
        ):
            raise ValueError("committee_beta must be finite and > 0")
        if not callable(mimicry_weight) and (
            not math.isfinite(float(mimicry_weight)) or float(mimicry_weight) < 0.0
        ):
            raise ValueError("mimicry_weight must be finite and >= 0")
        if not (0.0 <= float(speech_evidence_weight) <= 1.0):
            raise ValueError("speech_evidence_weight must be in [0, 1]")
        self.spec = spec
        self.config = config
        self.beta = float(beta)
        self.likelihood_beta = (
            None if likelihood_beta is None else float(likelihood_beta)
        )
        self.speech_likelihood_beta = (
            None
            if speech_likelihood_beta is None
            else float(speech_likelihood_beta)
        )
        self.epsilon = float(epsilon)
        self.level = int(level)
        self.world_beliefs = world_beliefs
        self.exposure_view = exposure_view
        self._exposure_weight = exposure_weight
        self.breach_cost = float(breach_cost)
        self.urgency_fn = urgency_fn
        self.commitment_provider = commitment_provider
        self.intervening_evidence_predicate = intervening_evidence_predicate
        self.committee_beta = (
            None if committee_beta is None else float(committee_beta)
        )
        self.mimicry_weight = mimicry_weight
        self.speech_evidence_weight = float(speech_evidence_weight)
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
        # Cache only the immutable observation mask.  The conditioned space is
        # rebuilt on every lookup because ``common_space.log_weights`` mutates
        # in place as public evidence is committed, so a cached subspace would
        # freeze the cover belief at the round it was first requested.
        self._cover_space_cache: OrderedDict[
            tuple[int, str, Hashable],
            tuple[Any, np.ndarray],
        ] = OrderedDict()
        self._cover_space_cache_limit = 64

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

    # -- Counterfactual outcomes and per-world Level-1 policies -----------
    def counterfactual_outcome_space(
        self,
        space: JointAssignmentSpace,
        event: Any,
        *,
        weight: float = 1.0,
        likelihood_floor: float = 1e-3,
    ) -> JointAssignmentSpace:
        """Returns a non-mutating copy of ``space`` updated by ``event``.

        The hypothetical event applies the same exact ``hard_constraints`` and
        optional soft ``outcome_likelihoods`` used by live belief updates.  An
        impossible hard branch leaves the input distribution unchanged rather
        than collapsing the space to an invalid zero-mass state.  This is a
        pure belief-transition primitive; it carries no domain policy.
        """

        if not isinstance(space, JointAssignmentSpace):
            raise ValueError("a JointAssignmentSpace is required")
        bias = float(weight)
        if not math.isfinite(bias) or not (0.0 <= bias <= 1.0):
            raise ValueError("weight must be finite and in [0, 1]")
        floor = float(likelihood_floor)
        if not math.isfinite(floor) or not (0.0 < floor <= 1.0):
            raise ValueError("likelihood_floor must be finite and in (0, 1]")
        candidate = space.copy()
        for constraint in self.spec.hard_constraints(event, self.config):
            try:
                candidate.add_constraint(constraint, allow_empty_fallback=False)
            except ValueError:
                # The hypothetical branch is ruled out.  Returning the
                # unmodified copy keeps every surviving world valid; callers
                # can compare supports to detect an impossible counterfactual.
                return space.copy()
        hook = getattr(self.spec, "outcome_likelihoods", None)
        if callable(hook):
            likelihoods = hook(event, candidate, self.config)
            if likelihoods is not None:
                values = np.asarray(likelihoods, dtype=float)
                if values.shape != candidate.log_weights.shape:
                    raise ValueError(
                        "outcome likelihoods must have one entry per surviving world; "
                        f"got {values.shape} vs {candidate.log_weights.shape}"
                    )
                if (
                    bool(np.isnan(values).any())
                    or bool(np.isinf(values).any())
                    or bool((values < 0.0).any())
                ):
                    raise ValueError(
                        "outcome likelihoods must be finite, non-negative values"
                    )
                with np.errstate(divide="ignore"):
                    log_odds = np.log(np.maximum(values, floor))
                candidate.apply_evidence_log_odds(
                    log_odds, weight=bias, center=True
                )
        return candidate

    def expected_action_distribution_by_world(
        self,
        actor_id: str,
        decision_kind: str,
        public_state: Any,
        *,
        target_space: JointAssignmentSpace,
        public_space: JointAssignmentSpace,
        actions: Sequence[Any] | None = None,
        policy_beta: float | None = None,
    ) -> tuple[tuple[Any, ...], np.ndarray]:
        """Returns ``(legal_actions, probs_matrix)`` for ``actor_id``'s Level-1 QBR.

        ``probs_matrix`` has shape ``(len(target_space), len(actions))`` and
        gives, for every world in ``target_space``, the action distribution
        induced by the actor conditioning the shared ``public_space`` on that
        world's Step-0 observation partition.  Each row is normalized.
        """

        if not isinstance(target_space, JointAssignmentSpace):
            raise ValueError("target_space must be a JointAssignmentSpace")
        if not isinstance(public_space, JointAssignmentSpace):
            raise ValueError("public_space must be a JointAssignmentSpace")
        kind = _normalize_decision_kind(decision_kind)
        if actions is None:
            raw_actions = self.spec.legal_actions(kind, public_state, actor_id)
        else:
            raw_actions = actions
        action_list = [action for action in raw_actions if action is not None]
        world_count = int(target_space.log_weights.shape[0])
        if not action_list:
            return (), np.zeros((world_count, 0), dtype=float)
        beta = (
            self._committee_beta_value()
            if policy_beta is None
            else float(policy_beta)
        )
        if not math.isfinite(beta) or beta <= 0.0:
            raise ValueError("policy_beta must be finite and > 0")
        log_likelihoods = self._action_log_likelihoods(
            str(actor_id),
            kind,
            action_list,
            public_state=public_state,
            space=target_space,
            level=1,
            commitments=(),
            include_exposure=False,
            actor_prior_space=public_space,
            policy_beta=beta,
        )
        matrix = np.full(
            (world_count, len(action_list)), -math.inf, dtype=float
        )
        for column, vector in enumerate(log_likelihoods):
            values = np.asarray(vector, dtype=float)
            if values.shape != (world_count,):
                raise ValueError(
                    "action likelihood vector does not match target_space"
                )
            matrix[:, column] = values
        if world_count == 0:
            return tuple(action_list), np.zeros(
                (0, len(action_list)), dtype=float
            )
        finite = np.isfinite(matrix)
        row_max = np.max(np.where(finite, matrix, -math.inf), axis=1)
        stable = np.where(
            finite, np.exp(matrix - row_max[:, None]), 0.0
        )
        totals = stable.sum(axis=1)
        probabilities = np.empty_like(stable)
        valid = totals > 0.0
        if bool(valid.any()):
            probabilities[valid] = stable[valid] / totals[valid, None]
        if bool((~valid).any()):
            probabilities[~valid] = 1.0 / float(len(action_list))
        return tuple(action_list), probabilities

    def _effective_likelihood_level(self, override: int | None = None) -> int:
        if override is not None:
            return int(override)
        if self.likelihood_level is not None:
            return int(self.likelihood_level)
        return int(self.level)

    def _likelihood_beta_value(self) -> float:
        return self.beta if self.likelihood_beta is None else float(self.likelihood_beta)

    def _speech_likelihood_beta_value(self) -> float:
        return (
            self.beta
            if self.speech_likelihood_beta is None
            else float(self.speech_likelihood_beta)
        )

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

    def _action_needs_cover(self, decision_kind: str, public_state: Any) -> bool:
        """Returns whether hiding the actor's information still has value.

        A private action, or one with no future observer, cannot move any
        later opponent's belief, so the engine must charge it no cover or
        exposure rent.
        """

        if not self._action_is_public(decision_kind, public_state):
            return False
        hook = getattr(self.spec, "action_has_future_observers", None)
        if callable(hook):
            try:
                return bool(hook(decision_kind, public_state))
            except Exception:  # noqa: BLE001 - optional hook must stay safe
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

    # -- Collective approval / information mimicry ------------------------
    def _committee_beta_value(self) -> float:
        return self.beta if self.committee_beta is None else float(self.committee_beta)

    def _mimicry_weight_value(self, urgency: float) -> float:
        weight = self.mimicry_weight
        if callable(weight):
            try:
                return max(0.0, float(weight(float(urgency))))
            except Exception:  # noqa: BLE001 - advisory penalty must stay safe
                return 0.0
        try:
            return max(
                0.0,
                exposure_weight(float(urgency), base=float(weight)),
            )
        except Exception:  # noqa: BLE001
            return 0.0

    def _cover_scale(
        self,
        actor_id: str,
        decision_kind: str,
        public_state: Any,
        space: JointAssignmentSpace,
        exposure_view: DualEpistemicSpace,
    ) -> float | None:
        """Returns the actor/state secrecy multiplier, or ``None`` if absent."""

        hook = getattr(self.spec, "actor_cover_scale", None)
        if not callable(hook):
            return None
        try:
            raw = hook(
                actor_id,
                decision_kind,
                public_state,
                space,
                exposure_view,
            )
        except Exception:  # noqa: BLE001 - optional hook must stay safe
            return None
        if raw is None:
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value):
            return None
        return max(0.0, min(1.0, value))

    def _effective_exposure_weight(
        self,
        actor_id: str,
        decision_kind: str,
        public_state: Any,
        space: JointAssignmentSpace,
        exposure_view: DualEpistemicSpace,
    ) -> float:
        if not self._action_needs_cover(decision_kind, public_state):
            return 0.0
        scale = self._cover_scale(
            actor_id, decision_kind, public_state, space, exposure_view
        )
        if scale is not None:
            return max(0.0, self._weight(0.0) * scale)
        return self._weight(self._urgency(public_state))

    def _effective_mimicry_weight(
        self,
        actor_id: str,
        decision_kind: str,
        public_state: Any,
        space: JointAssignmentSpace,
        exposure_view: DualEpistemicSpace,
    ) -> float:
        if not self._action_needs_cover(decision_kind, public_state):
            return 0.0
        scale = self._cover_scale(
            actor_id, decision_kind, public_state, space, exposure_view
        )
        if scale is not None:
            return max(0.0, self._mimicry_weight_value(0.0) * scale)
        return self._mimicry_weight_value(self._urgency(public_state))

    @staticmethod
    def _primitive_base(primitive: ActionValuation) -> float:
        component_base = (
            float(primitive.mechanical_value)
            + float(primitive.continuation_value)
            + float(primitive.terminal_exposure_value)
            + float(getattr(primitive, "payoff_adjustment", 0.0))
        )
        spec_total = float(primitive.total_value)
        if abs(spec_total) > 1e-12 and abs(spec_total - component_base) > 1e-12:
            return spec_total
        return component_base

    def _collective_mechanism(
        self,
        decision_kind: str,
        action: Any,
        public_state: Any,
        actor_id: str,
    ) -> CollectiveMechanism | None:
        hook = getattr(self.spec, "collective_mechanism", None)
        if not callable(hook):
            return None
        try:
            raw = hook(decision_kind, action, public_state, actor_id)
        except Exception:  # noqa: BLE001 - optional hook must not break planning
            return None
        if raw is None:
            return None
        if isinstance(raw, CollectiveMechanism):
            mechanism = raw
        elif isinstance(raw, Mapping):
            try:
                mechanism = CollectiveMechanism(**raw)
            except Exception:  # noqa: BLE001
                return None
        else:
            try:
                mechanism = CollectiveMechanism(
                    mode=raw.mode,
                    voters=tuple(raw.voters),
                    approval_threshold=int(raw.approval_threshold),
                    ratify_decision_kind=str(
                        getattr(raw, "ratify_decision_kind", "vote_on_team")
                    ),
                    approve_action=getattr(raw, "approve_action", True),
                    reject_action=getattr(raw, "reject_action", False),
                    forced_approval=bool(
                        getattr(raw, "forced_approval", False)
                    ),
                    proposal_state=getattr(raw, "proposal_state", None),
                )
            except Exception:  # noqa: BLE001
                return None
        if mechanism.mode not in {"proposal", "ratification"}:
            return None
        if not mechanism.voters:
            return None
        return mechanism

    @staticmethod
    def _poisson_binomial_dp(probs: np.ndarray) -> np.ndarray:
        """Exact Poisson-binomial PMF for a ``(worlds, voters)`` matrix."""

        matrix = np.asarray(probs, dtype=float)
        if matrix.ndim != 2:
            raise ValueError("probs must be a (worlds, voters) matrix")
        world_count, voter_count = matrix.shape
        if voter_count == 0:
            return np.ones((world_count, 1), dtype=float)
        matrix = np.clip(matrix, 0.0, 1.0)
        pmf = np.zeros((world_count, voter_count + 1), dtype=float)
        pmf[:, 0] = 1.0
        for column in range(voter_count):
            previous = pmf[:, : column + 1].copy()
            probability = matrix[:, column][:, None]
            pmf[:, : column + 1] = previous * (1.0 - probability)
            pmf[:, 1 : column + 2] += previous * probability
        return pmf

    def _voter_approval_probability_for_observation(
        self,
        mechanism: CollectiveMechanism,
        observation: Any,
        public_space: JointAssignmentSpace,
        posterior: JointAssignmentSpace,
        voter: str,
        proposer_id: str | None,
        ratify_kind: str,
        beta: float,
    ) -> float:
        state = self._state_for_observation(observation, mechanism.proposal_state)
        try:
            legal = list(self.spec.legal_actions(ratify_kind, state, voter))
        except Exception:  # noqa: BLE001
            legal = []
        legal = [action for action in legal if action is not None]
        if not legal:
            return 0.5
        commitments = self._commitments(state, voter, None)
        approval_index: int | None = None
        for index, action in enumerate(legal):
            try:
                if action == mechanism.approve_action:
                    approval_index = index
                    break
            except Exception:  # noqa: BLE001, S112
                continue
        if approval_index is None:
            return 0.0
        dual = DualEpistemicSpace(public_space, posterior)
        values: list[float] = []
        fast_values: list[float] | None = None
        fast_evaluator = getattr(self.spec, "evaluate_action_values", None)
        if callable(fast_evaluator):
            try:
                raw_values = fast_evaluator(
                    ratify_kind,
                    legal,
                    state,
                    voter,
                    posterior,
                    dual,
                )
                if raw_values is not None:
                    candidate_values = [float(value) for value in raw_values]
                    if len(candidate_values) == len(legal) and all(
                        math.isfinite(value) for value in candidate_values
                    ):
                        fast_values = candidate_values
            except Exception:  # noqa: BLE001 - optional performance hook
                fast_values = None
        if fast_values is not None:
            values = fast_values
        else:
            for action in legal:
                primitive = self._primitive(
                    ratify_kind,
                    action,
                    state,
                    voter,
                    posterior,
                    dual,
                )
                values.append(self._primitive_base(primitive))
        for index, action in enumerate(legal):
            if self._breach(ratify_kind, action, state, voter, commitments):
                values[index] -= self.breach_cost
        probabilities = self._softmax(values, beta=beta)
        probability = float(probabilities[approval_index])
        if proposer_id is not None and str(proposer_id) == str(voter):
            team = self._state_team_ids(mechanism.proposal_state)
            if team and not self._breach(
                "propose_team", team, state, voter, commitments
            ):
                probability = 1.0 - 0.5 * self.epsilon
        return probability

    def _voter_approval_probabilities(
        self,
        mechanism: CollectiveMechanism,
        *,
        target_space: JointAssignmentSpace,
        public_space: JointAssignmentSpace,
        proposer_id: str | None = None,
        posterior_cache: dict[
            tuple[JointAssignmentSpace, str, Hashable], JointAssignmentSpace
        ]
        | None = None,
    ) -> np.ndarray:
        """Predicts each voter's Level-1 ballot, world by world."""

        voters = tuple(str(voter) for voter in mechanism.voters)
        target_count = len(target_space.assignments)
        if not voters:
            return np.zeros((target_count, 0), dtype=float)
        if mechanism.forced_approval:
            return np.ones((target_count, len(voters)), dtype=float)
        beta = self._committee_beta_value()
        ratify_kind = _normalize_decision_kind(mechanism.ratify_decision_kind)
        result = np.zeros((target_count, len(voters)), dtype=float)
        for column, voter in enumerate(voters):
            observations = [
                self._observation(assignment, voter)
                for assignment in target_space.assignments
            ]
            needed_observations = set(observations)
            observation_probabilities: dict[Hashable, float] = {}
            groups: Mapping[Hashable, list[int]]
            try:
                groups = self._partition_groups(public_space, voter)
            except Exception:  # noqa: BLE001
                groups = {}
            for observation, indices in groups.items():
                if observation not in needed_observations:
                    continue
                cache_key = (public_space, voter, observation)
                posterior = (
                    posterior_cache.get(cache_key)
                    if posterior_cache is not None
                    else None
                )
                if posterior is None:
                    mask = np.zeros(len(public_space.assignments), dtype=bool)
                    mask[indices] = True
                    try:
                        posterior = public_space.conditioned_on_mask(mask)
                    except ValueError:
                        continue
                    if posterior_cache is not None:
                        posterior_cache[cache_key] = posterior
                observation_probabilities[observation] = (
                    self._voter_approval_probability_for_observation(
                        mechanism,
                        observation,
                        public_space,
                        posterior,
                        voter,
                        proposer_id,
                        ratify_kind,
                        beta,
                    )
                )
            missing = {
                observation
                for observation in observations
                if observation not in observation_probabilities
            }
            for observation in missing:
                cache_key = (target_space, voter, observation)
                posterior = (
                    posterior_cache.get(cache_key)
                    if posterior_cache is not None
                    else None
                )
                if posterior is None:
                    mask = np.asarray(
                        [
                            self._observation(assignment, voter) == observation
                            for assignment in target_space.assignments
                        ],
                        dtype=bool,
                    )
                    if not bool(mask.any()):
                        continue
                    try:
                        posterior = target_space.conditioned_on_mask(mask)
                    except ValueError:
                        continue
                    if posterior_cache is not None:
                        posterior_cache[cache_key] = posterior
                observation_probabilities[observation] = (
                    self._voter_approval_probability_for_observation(
                        mechanism,
                        observation,
                        public_space,
                        posterior,
                        voter,
                        proposer_id,
                        ratify_kind,
                        beta,
                    )
                )
            for row, observation in enumerate(observations):
                result[row, column] = observation_probabilities.get(
                    observation, 0.5
                )
        return result

    @staticmethod
    def _tail_probability(pmf: np.ndarray, threshold: int) -> np.ndarray:
        voter_count = int(pmf.shape[1]) - 1
        if threshold <= 0:
            return np.ones(pmf.shape[0], dtype=float)
        if threshold > voter_count:
            return np.zeros(pmf.shape[0], dtype=float)
        return pmf[:, threshold:].sum(axis=1)

    def _collective_outcome_branches(
        self,
        mechanism: CollectiveMechanism,
        actor_id: str,
        space: JointAssignmentSpace,
        exposure_view: DualEpistemicSpace,
    ) -> tuple[np.ndarray, ...] | None:
        world_count = len(space.assignments)
        hook = getattr(self.spec, "evaluate_outcome_branches_by_world", None)
        if callable(hook):
            try:
                raw = hook(
                    mechanism.proposal_state,
                    actor_id,
                    space,
                    exposure_view,
                )
            except Exception:  # noqa: BLE001 - optional fast path
                raw = None
            if raw is not None:
                if isinstance(raw, Mapping):
                    keys = (
                        "accept_mechanical",
                        "accept_continuation",
                        "accept_terminal",
                        "reject_mechanical",
                        "reject_continuation",
                        "reject_terminal",
                    )
                    if all(key in raw for key in keys):
                        arrays = tuple(raw[key] for key in keys)
                    else:
                        arrays = ()
                else:
                    arrays = tuple(raw)
                if len(arrays) == 6:
                    try:
                        vectors = tuple(
                            np.asarray(array, dtype=float).reshape(-1)
                            for array in arrays
                        )
                        if all(vector.shape[0] == world_count for vector in vectors):
                            return vectors
                    except Exception:  # noqa: BLE001, S110
                        pass
        ratify_kind = _normalize_decision_kind(mechanism.ratify_decision_kind)
        accept = self._evaluate_action(
            ratify_kind,
            mechanism.approve_action,
            mechanism.proposal_state,
            actor_id,
            space=space,
            exposure_view=exposure_view,
            level=1,
            commitments=(),
            include_exposure=False,
        )
        reject = self._evaluate_action(
            ratify_kind,
            mechanism.reject_action,
            mechanism.proposal_state,
            actor_id,
            space=space,
            exposure_view=exposure_view,
            level=1,
            commitments=(),
            include_exposure=False,
        )
        return (
            np.full(world_count, float(accept.mechanical_value), dtype=float),
            np.full(world_count, float(accept.continuation_value), dtype=float),
            np.full(
                world_count, float(accept.terminal_exposure_value), dtype=float
            ),
            np.full(world_count, float(reject.mechanical_value), dtype=float),
            np.full(world_count, float(reject.continuation_value), dtype=float),
            np.full(
                world_count, float(reject.terminal_exposure_value), dtype=float
            ),
        )

    def _cover_space(
        self,
        common_space: JointAssignmentSpace,
        actor_id: str,
        cover_observation: Hashable,
    ) -> JointAssignmentSpace:
        try:
            hash(cover_observation)
        except TypeError:
            return common_space
        key = (id(common_space.assignments), str(actor_id), cover_observation)
        cached = self._cover_space_cache.get(key)
        if cached is not None and cached[0] is common_space.assignments:
            self._cover_space_cache.move_to_end(key)
            mask = cached[1]
        else:
            mask = np.asarray(
                [
                    self._observation(assignment, actor_id) == cover_observation
                    for assignment in common_space.assignments
                ],
                dtype=bool,
            )
            self._cover_space_cache[key] = (common_space.assignments, mask)
            if len(self._cover_space_cache) > self._cover_space_cache_limit:
                self._cover_space_cache.popitem(last=False)
        if not bool(mask.any()):
            return common_space
        try:
            return common_space.conditioned_on_mask(mask)
        except ValueError:
            return common_space

    def _level1_action_distribution(
        self,
        decision_kind: str,
        actions: Sequence[Any],
        public_state: Any,
        actor_id: str,
        *,
        space: JointAssignmentSpace,
        prior_space: JointAssignmentSpace | None,
        commitments: Sequence[SpeechAct],
        observation_override: Hashable | None = None,
        policy_beta: float | None = None,
    ) -> np.ndarray:
        action_list = list(actions)
        if not action_list:
            return np.zeros(0, dtype=float)
        log_probabilities = self._action_log_likelihoods(
            actor_id,
            decision_kind,
            action_list,
            public_state=public_state,
            space=space,
            level=1,
            commitments=commitments,
            include_exposure=False,
            actor_prior_space=prior_space,
            policy_beta=(
                self._committee_beta_value()
                if policy_beta is None
                else float(policy_beta)
            ),
            observation_override=observation_override,
        )
        weights = self._probabilities(space)
        columns = np.column_stack(
            [
                np.exp(np.clip(np.asarray(vector, dtype=float), -745.0, 0.0))
                for vector in log_probabilities
            ]
        )
        probabilities = weights @ columns
        floor = max(self.epsilon, 1e-3) / float(len(action_list))
        probabilities = np.maximum(probabilities, floor)
        total = float(probabilities.sum())
        if total <= 0.0 or not math.isfinite(total):
            return np.full(len(action_list), 1.0 / len(action_list), dtype=float)
        return probabilities / total

    def _mimicry_penalties(
        self,
        decision_kind: str,
        actions: Sequence[Any],
        public_state: Any,
        actor_id: str,
        world: JointAssignmentSpace,
        dual: DualEpistemicSpace,
        *,
        level: int | None = None,
    ) -> dict[int, float]:
        effective_level = self.level if level is None else int(level)
        if (
            effective_level < 2
            or self._in_likelihood
            or not actions
            or not self._action_needs_cover(decision_kind, public_state)
        ):
            return {}
        weight = self._effective_mimicry_weight(
            actor_id, decision_kind, public_state, world, dual
        )
        if weight <= 0.0:
            return {}
        hook = getattr(self.spec, "actor_cover_observation", None)
        if not callable(hook):
            return {}
        try:
            cover_observation = hook(
                actor_id, public_state, dual.common_public_space
            )
        except Exception:  # noqa: BLE001
            return {}
        if cover_observation is None:
            return {}
        try:
            cover = self._cover_space(
                dual.common_public_space, actor_id, cover_observation
            )
            # Cover mimicry charges actions that an uninformed cover would
            # find surprising, measured relative to the cover policy's own
            # mode.  The actor's own same-round cheap talk is deliberately
            # excluded from this baseline so regex noise on exploratory speech
            # cannot lock focal planning into echoing itself.  Comparing
            # against the cover mode (rather than pointwise focal/cover
            # ratios) keeps the most cover-plausible action at zero penalty
            # even when the focal actor concentrates more sharply than the
            # uncertain cover.
            cover_policy = self._level1_action_distribution(
                decision_kind,
                actions,
                public_state,
                actor_id,
                space=cover,
                prior_space=cover,
                commitments=(),
                observation_override=cover_observation,
                policy_beta=self._likelihood_beta_value(),
            )
        except Exception:  # noqa: BLE001 - optional regularizer must stay safe
            return {}
        if cover_policy.shape[0] != len(actions):
            return {}
        floor = max(self.epsilon, 1e-3) / max(len(actions), 1)
        cover_mode = max(float(probability) for probability in cover_policy)
        cover_reference = max(cover_mode, floor)
        penalties: dict[int, float] = {}
        for index, cover_probability in enumerate(cover_policy):
            penalties[index] = weight * max(
                0.0,
                math.log(
                    cover_reference / max(float(cover_probability), floor)
                ),
            )
        return penalties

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
        mimicry_penalty: float | None = None,
        voter_posterior_cache: dict[
            tuple[JointAssignmentSpace, str, Hashable], JointAssignmentSpace
        ]
        | None = None,
    ) -> ActionValuation:
        primitive = self._primitive(
            decision_kind, action, public_state, actor_id, space, exposure_view
        )
        approval_probability = float(primitive.approval_probability)
        pivotality = float(primitive.pivotality)
        collective_applied = False
        mechanism = None
        if level >= 2 and not self._in_likelihood:
            mechanism = self._collective_mechanism(
                decision_kind, action, public_state, actor_id
            )
        if mechanism is not None:
            branches = self._collective_outcome_branches(
                mechanism, actor_id, space, exposure_view
            )
            if branches is not None:
                (
                    accept_mechanical,
                    accept_continuation,
                    accept_terminal,
                    reject_mechanical,
                    reject_continuation,
                    reject_terminal,
                ) = branches
                world_count = len(space.assignments)
                weights = self._probabilities(space)
                pivotal_by_world: np.ndarray | None = None
                if mechanism.mode == "proposal":
                    if mechanism.forced_approval:
                        pass_probability = np.ones(world_count, dtype=float)
                    else:
                        voter_probs = self._voter_approval_probabilities(
                            mechanism,
                            target_space=space,
                            public_space=exposure_view.common_public_space,
                            proposer_id=actor_id,
                            posterior_cache=voter_posterior_cache,
                        )
                        pmf = self._poisson_binomial_dp(voter_probs)
                        pass_probability = self._tail_probability(
                            pmf, int(mechanism.approval_threshold)
                        )
                else:
                    if mechanism.forced_approval:
                        pass_probability = np.ones(world_count, dtype=float)
                        pivotal_by_world = np.zeros(world_count, dtype=float)
                    else:
                        raw_proposer = _state_get(
                            mechanism.proposal_state,
                            ("leader_id", "proposer_id", "leader"),
                            None,
                        )
                        proposer_id = (
                            self._normalize_id(raw_proposer)
                            if raw_proposer is not None
                            else None
                        )
                        voter_probs = self._voter_approval_probabilities(
                            mechanism,
                            target_space=space,
                            public_space=exposure_view.common_public_space,
                            proposer_id=proposer_id,
                            posterior_cache=voter_posterior_cache,
                        )
                        voters = tuple(str(voter) for voter in mechanism.voters)
                        actor_is_voter = any(
                            voter == str(actor_id) for voter in voters
                        )
                        other_columns = [
                            index
                            for index, voter in enumerate(voters)
                            if not (
                                actor_is_voter and voter == str(actor_id)
                            )
                        ]
                        others = (
                            voter_probs[:, other_columns]
                            if other_columns
                            else np.zeros((world_count, 0), dtype=float)
                        )
                        pmf = self._poisson_binomial_dp(others)
                        threshold = int(mechanism.approval_threshold)
                        pivotal_index = threshold - 1
                        if 0 <= pivotal_index < pmf.shape[1]:
                            pivotal_by_world = pmf[:, pivotal_index]
                        else:
                            pivotal_by_world = np.zeros(
                                world_count, dtype=float
                            )
                        is_approve = action == mechanism.approve_action
                        if not actor_is_voter:
                            pass_threshold = threshold
                        else:
                            pass_threshold = threshold - 1 if is_approve else threshold
                        pass_probability = self._tail_probability(
                            pmf, int(pass_threshold)
                        )
                approval_probability = float(
                    np.dot(weights, pass_probability)
                )
                if pivotal_by_world is not None:
                    pivotality = float(np.dot(weights, pivotal_by_world))
                mixed_mechanical = weights @ (
                    pass_probability * accept_mechanical
                    + (1.0 - pass_probability) * reject_mechanical
                )
                mixed_continuation = weights @ (
                    pass_probability * accept_continuation
                    + (1.0 - pass_probability) * reject_continuation
                )
                mixed_terminal = weights @ (
                    pass_probability * accept_terminal
                    + (1.0 - pass_probability) * reject_terminal
                )
                breakdown = dict(primitive.breakdown)
                breakdown.update(
                    {
                        "collective_mode": mechanism.mode,
                        "approval_threshold": int(
                            mechanism.approval_threshold
                        ),
                        "approval_probability": round(
                            approval_probability, 6
                        ),
                    }
                )
                if mechanism.mode == "ratification":
                    breakdown["pivotality"] = round(pivotality, 6)
                primitive = replace(
                    primitive,
                    mechanical_value=float(mixed_mechanical),
                    continuation_value=float(mixed_continuation),
                    terminal_exposure_value=float(mixed_terminal),
                    approval_probability=approval_probability,
                    pivotality=pivotality,
                    breakdown=breakdown,
                )
                collective_applied = True
        if collective_applied:
            base = (
                float(primitive.mechanical_value)
                + float(primitive.continuation_value)
                + float(primitive.terminal_exposure_value)
                + float(getattr(primitive, "payoff_adjustment", 0.0))
            )
        else:
            base = self._primitive_base(primitive)
        explicit_delta = exposure_delta is not None
        delta = float(primitive.exposure_delta) if exposure_delta is None else float(exposure_delta)
        rent = 0.0
        breach_penalty = 0.0
        breach = False
        if level >= 2 and include_exposure:
            if self._action_needs_cover(decision_kind, public_state):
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
                exposure_weight = self._effective_exposure_weight(
                    actor_id,
                    decision_kind,
                    public_state,
                    space,
                    exposure_view,
                )
                # Only an action that *raises* the public posterior on the
                # actor's secret is a cost.  A delta below zero is already
                # rewarded by the symmetric mimicry term, and paying bonus
                # rent for it rewarded payoff-destructive cover actions.
                effective_delta = max(0.0, float(delta))
                rent = -exposure_weight * effective_delta
            if self._action_is_public(decision_kind, public_state):
                breach = self._breach(
                    decision_kind, action, public_state, actor_id, commitments
                )
                breach_penalty = self.breach_cost if breach else 0.0
        if mimicry_penalty is None:
            mimicry_penalty = 0.0
            if (
                level >= 2
                and include_exposure
                and not self._in_likelihood
            ):
                try:
                    legal_actions = [
                        candidate
                        for candidate in self.spec.legal_actions(
                            decision_kind, public_state, actor_id
                        )
                        if candidate is not None
                    ]
                    target_index = next(
                        (
                            index
                            for index, candidate in enumerate(legal_actions)
                            if candidate == action
                        ),
                        None,
                    )
                    if target_index is None:
                        legal_actions = [action]
                        target_index = 0
                    penalties = self._mimicry_penalties(
                        decision_kind,
                        legal_actions,
                        public_state,
                        actor_id,
                        space,
                        exposure_view,
                        level=level,
                    )
                    mimicry_penalty = float(penalties.get(target_index, 0.0))
                except Exception:  # noqa: BLE001
                    mimicry_penalty = 0.0
        if (
            collective_applied
            and mechanism is not None
            and mechanism.mode == "ratification"
            and not mechanism.forced_approval
        ):
            # A ballot only changes the outcome when it is pivotal.  The
            # mechanism's payoffs already carry that probability, so cover
            # terms must be scaled by the same pivotality; otherwise an
            # unpivoted cover rent overwhelms the pivotal win-rate difference.
            pivotal_scale = max(
                max(float(self.epsilon), 0.10), min(1.0, float(pivotality))
            )
            rent *= pivotal_scale
            mimicry_penalty *= pivotal_scale
            if pivotal_scale < 1.0:
                breakdown = dict(primitive.breakdown)
                breakdown["cover_pivotal_scale"] = round(pivotal_scale, 6)
                primitive = replace(primitive, breakdown=breakdown)
        total = base + rent - breach_penalty - float(mimicry_penalty)
        return replace(
            primitive,
            action=action,
            decision_kind=decision_kind,
            exposure_delta=delta,
            exposure_rent=rent,
            mimicry_penalty=float(mimicry_penalty),
            breach_penalty=breach_penalty,
            approval_probability=approval_probability,
            pivotality=pivotality,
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
        mimicry_penalties: dict[int, float] = {}
        if (
            effective_level >= 2
            and include_exposure
            and not self._in_likelihood
            and self._action_needs_cover(kind, public_state)
        ):
            try:
                mimicry_penalties = self._mimicry_penalties(
                    kind,
                    actions,
                    public_state,
                    actor_id,
                    world,
                    dual,
                    level=effective_level,
                )
            except Exception:  # noqa: BLE001 - optional regularizer
                mimicry_penalties = {}
        deltas = dict(exposure_deltas or {})
        if (
            effective_level >= 2
            and include_exposure
            and not deltas
            and self._action_needs_cover(kind, public_state)
            and self._effective_exposure_weight(
                actor_id, kind, public_state, world, dual
            )
            > 0.0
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
        voter_posterior_cache: dict[
            tuple[JointAssignmentSpace, str, Hashable], JointAssignmentSpace
        ] = {}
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
                mimicry_penalty=mimicry_penalties.get(index, 0.0),
                voter_posterior_cache=voter_posterior_cache,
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
    def _resolve_actor_prior_space(
        self,
        target: JointAssignmentSpace,
        actor_prior_space: JointAssignmentSpace | None = None,
    ) -> JointAssignmentSpace:
        """Resolves the common prior an observed actor's update is based on.

        QBR likelihoods must condition the *actor's* observation of the shared
        public prior, not the observer's already-pruned focal space.  Condition
        on the focal private partition would make every hypothetical actor
        inherit the observer's secrets (false-consensus collapse).  An
        explicit ``actor_prior_space`` wins; otherwise the dual exposure view's
        common public space is the Harsanyi common prior when it is compatible
        with the target.
        """
        if actor_prior_space is not None:
            if not isinstance(actor_prior_space, JointAssignmentSpace):
                raise TypeError("actor_prior_space must be a JointAssignmentSpace or None")
            return actor_prior_space
        if self.exposure_view is not None:
            prior = self.exposure_view.common_public_space
            if (
                prior is not target
                and tuple(prior.entities) == tuple(target.entities)
                and set(prior.labels) == set(target.labels)
            ):
                return prior
        return target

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
        actor_prior_space: JointAssignmentSpace | None = None,
        policy_beta: float | None = None,
        observation_override: Hashable | None = None,
    ) -> list[np.ndarray]:
        kind = _normalize_decision_kind(decision_kind)
        world_count = int(space.log_weights.shape[0])
        log_probabilities = [
            np.full(world_count, -math.inf, dtype=float) for _ in actions
        ]
        prior_space = self._resolve_actor_prior_space(space, actor_prior_space)
        if observation_override is None:
            groups = self._partition_groups(space, actor_id)
            prior_groups = self._partition_groups(prior_space, actor_id)
        else:
            # The caller is computing a counterfactual policy under a
            # hypothetical observation (for example an informed player's
            # "pretend to be an uninformed ally" cover persona).  Treat the
            # whole supplied posterior as one information set instead of
            # re-partitioning it by the actor's true private information.
            groups = OrderedDict(
                [(observation_override, list(range(world_count)))]
            )
            prior_groups = OrderedDict(
                [
                    (
                        observation_override,
                        list(range(len(prior_space.assignments))),
                    )
                ]
            )
        if policy_beta is not None:
            likelihood_beta = float(policy_beta)
        elif kind == "speech_act":
            likelihood_beta = self._speech_likelihood_beta_value()
        else:
            likelihood_beta = self._likelihood_beta_value()

        # Speech acts are matched through their metadata-free semantic key and
        # pure self-volunteering ("put me on the team") is neutral evidence.
        speech_actions: list[SpeechAct | None] | None = None
        neutral_speech: np.ndarray | None = None
        if kind == "speech_act":
            collected: list[SpeechAct | None] = []
            neutral_flags = np.zeros(len(actions), dtype=bool)
            for index, raw_action in enumerate(actions):
                act = _coerce_speech_act(raw_action, actor_id=actor_id)
                normalized = act.without_self_targets() if act is not None else None
                collected.append(normalized)
                if normalized is None:
                    neutral_flags[index] = True
            speech_actions = collected
            neutral_speech = neutral_flags

        floor = math.log(self.illegal_likelihood)
        for observation, indices in groups.items():
            # The actor conditions the shared public prior on their own
            # observation partition.  The target space only tells us which
            # observations are reachable and where to write the result.
            posterior: JointAssignmentSpace | None = None
            public_for_dual = prior_space
            prior_indices = prior_groups.get(observation)
            if prior_indices:
                prior_mask = np.zeros(
                    prior_space.log_weights.shape[0], dtype=bool
                )
                prior_mask[prior_indices] = True
                try:
                    posterior = prior_space.conditioned_on_mask(prior_mask)
                except ValueError:
                    posterior = None
            if posterior is None:
                mask = np.zeros(world_count, dtype=bool)
                mask[indices] = True
                try:
                    posterior = space.conditioned_on_mask(mask)
                except ValueError:
                    continue
                public_for_dual = space
            state_for_observation = self._state_for_observation(
                observation, public_state
            )
            legal = list(
                self.spec.legal_actions(
                    kind, state_for_observation, actor_id
                )
            )
            candidates: list[Any] = []
            candidate_keys: dict[tuple[Any, ...], int] = {}
            if kind == "speech_act":
                assert speech_actions is not None
                for action in legal:
                    if action is None:
                        continue
                    act = _coerce_speech_act(action, actor_id=actor_id)
                    if act is None:
                        continue
                    normalized = act.without_self_targets()
                    if normalized is None:
                        continue
                    key = normalized.semantic_key()
                    if key in candidate_keys:
                        continue
                    candidate_keys[key] = len(candidates)
                    candidates.append(normalized)
                for observed in speech_actions:
                    if observed is None:
                        continue
                    key = observed.semantic_key()
                    if key in candidate_keys:
                        continue
                    candidate_keys[key] = len(candidates)
                    candidates.append(observed)
            else:
                for action in legal:
                    if action is not None and not any(
                        action == existing for existing in candidates
                    ):
                        candidates.append(action)
            if not candidates:
                # No legal action: every response is an illegal-noise event.
                for index in range(len(actions)):
                    if neutral_speech is None or not neutral_speech[index]:
                        log_probabilities[index][indices] = floor
                continue
            actor_dual = DualEpistemicSpace(public_for_dual, posterior)
            fast_values = None
            fast_evaluator = getattr(self.spec, "evaluate_action_values", None)
            # Likelihood evaluation always disables collective mechanisms,
            # cover rent and mimicry, so the vectorized level-1 primitive
            # values are exact for every level here.
            if callable(fast_evaluator) and not include_exposure:
                try:
                    raw_values = fast_evaluator(
                        kind,
                        candidates,
                        state_for_observation,
                        actor_id,
                        posterior,
                        actor_dual,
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
                distribution = self._softmax(
                    fast_values, beta=likelihood_beta
                )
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
                            exposure_view=actor_dual,
                            level=level,
                            commitments=commitments,
                            include_exposure=include_exposure,
                        )
                        for candidate in candidates
                    ]
                finally:
                    self._in_likelihood = previous_in_likelihood
                distribution = self._softmax(
                    [valuation.total_value for valuation in valuations],
                    beta=likelihood_beta,
                )
            for index in range(len(actions)):
                if neutral_speech is not None and neutral_speech[index]:
                    continue
                if speech_actions is not None:
                    observed = speech_actions[index]
                    if observed is None:
                        continue
                    match = candidate_keys.get(observed.semantic_key())
                else:
                    observed = actions[index]
                    match = None
                    for candidate_index, candidate in enumerate(candidates):
                        if candidate == observed:
                            match = candidate_index
                            break
                if match is None:
                    probability = self.illegal_likelihood
                else:
                    probability = float(distribution[match])
                log_probabilities[index][indices] = math.log(
                    max(float(probability), float(self.illegal_likelihood))
                )
        # Any world not covered (should be impossible) receives the noise floor.
        for index, vector in enumerate(log_probabilities):
            if neutral_speech is not None and neutral_speech[index]:
                vector[:] = 0.0
                continue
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
        actor_prior_space: JointAssignmentSpace | None = None,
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
            actor_prior_space=actor_prior_space,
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
        actor_prior_space: JointAssignmentSpace | None = None,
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
            actor_prior_space=actor_prior_space,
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
        actor_prior_space: JointAssignmentSpace | None = None,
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
            actor_prior_space=actor_prior_space,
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
        actor_prior_space: JointAssignmentSpace | None = None,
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
            actor_prior_space=actor_prior_space,
        )
        if center:
            vectors = [self._centered(vector, target) for vector in vectors]
        damped_weight = float(weight) * self.speech_evidence_weight
        for vector in vectors:
            accumulator.add_log_odds(
                round_key, vector, weight=damped_weight, space=target
            )
        if update_space:
            accumulator.commit(round_key, space=target)
        return vectors

    def observe_dual_action(
        self,
        public_accumulator: RoundEvidenceAccumulator,
        focal_accumulator: RoundEvidenceAccumulator | None,
        dual_space: DualEpistemicSpace,
        round_key: Hashable,
        actor_id: str,
        decision_kind: str,
        chosen_action: Any,
        *,
        public_state: Any = None,
        commitments: Sequence[Any] | None = None,
        weight: float = 1.0,
        level: int | None = None,
        skip_focal_if_actor: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Updates public and focal accumulators from one world-likelihood pass.

        The actor's likelihood is computed once over the shared public prior.
        The public observer receives the public-centered log-odds, while the
        focal observer receives the same *uncentered* values sliced by
        :meth:`DualEpistemicSpace.project_public_log_odds` and then centered on
        the focal posterior.  This ordering avoids applying the public
        accumulator's ``tanh`` cap before focal within-world differences are
        extracted.

        Returns ``(public_vector, focal_vector)``.  ``focal_vector`` is
        ``None`` when the focal update is skipped (including when the observed
        actor is the focal observer).
        """
        actor = str(actor_id)
        if public_state is None:
            public_state = _state_get(
                self.world_beliefs, ("public_state",), None
            )
        acts = self._commitments(public_state, actor, commitments)
        effective_level = self._effective_likelihood_level(level)
        public_space = dual_space.common_public_space
        raw_vector = self._action_log_likelihoods(
            actor,
            decision_kind,
            [chosen_action],
            public_state=public_state,
            space=public_space,
            level=effective_level,
            commitments=acts,
            include_exposure=effective_level >= 2,
            actor_prior_space=public_space,
        )[0]
        public_vector = self._centered(raw_vector, public_space)
        public_accumulator.add_log_odds(
            round_key, public_vector, weight=weight, space=public_space
        )
        focal_vector: np.ndarray | None = None
        should_update_focal = focal_accumulator is not None and (
            skip_focal_if_actor is None or actor != str(skip_focal_if_actor)
        )
        if should_update_focal:
            assert focal_accumulator is not None
            focal_vector = dual_space.project_public_log_odds(
                raw_vector, center=True
            )
            focal_accumulator.add_log_odds(
                round_key,
                focal_vector,
                weight=weight,
                space=dual_space.focal_space,
            )
        return public_vector, focal_vector

    def observe_dual_outcome(
        self,
        public_accumulator: RoundEvidenceAccumulator,
        focal_accumulator: RoundEvidenceAccumulator | None,
        dual_space: DualEpistemicSpace,
        round_key: Hashable,
        event: Any,
        *,
        weight: float = 1.0,
        likelihood_floor: float = 1e-3,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Updates public and focal evidence from one collective outcome.

        Exact rule eliminations come from ``spec.hard_constraints``.  When the
        optional ``spec.outcome_likelihoods`` hook is present, its per-world
        likelihoods are converted to log-odds on the common public prior,
        centered for the public accumulator, and projected (without the public
        centering step) onto the focal accumulator.
        """

        floor = float(likelihood_floor)
        if not math.isfinite(floor) or not (0.0 < floor <= 1.0):
            raise ValueError("likelihood_floor must be finite and in (0, 1]")
        for constraint in self.spec.hard_constraints(event, self.config):
            public_accumulator.add_constraint(round_key, constraint)
            if focal_accumulator is not None:
                focal_accumulator.add_constraint(round_key, constraint)
        hook = getattr(self.spec, "outcome_likelihoods", None)
        if not callable(hook):
            return None, None
        public_space = dual_space.common_public_space
        likelihoods = hook(event, public_space, self.config)
        if likelihoods is None:
            return None, None
        values = np.asarray(likelihoods, dtype=float)
        if values.shape != public_space.log_weights.shape:
            raise ValueError(
                "outcome likelihoods must have one entry per common-public world; "
                f"got {values.shape} vs {public_space.log_weights.shape}"
            )
        if (
            bool(np.isnan(values).any())
            or bool(np.isinf(values).any())
            or bool((values < 0.0).any())
        ):
            raise ValueError(
                "outcome likelihoods must be finite, non-negative values"
            )
        with np.errstate(divide="ignore"):
            raw_vector = np.log(np.maximum(values, floor))
        public_vector = self._centered(raw_vector, public_space)
        public_accumulator.add_log_odds(
            round_key, public_vector, weight=weight, space=public_space
        )
        focal_vector: np.ndarray | None = None
        if focal_accumulator is not None:
            focal_vector = dual_space.project_public_log_odds(
                raw_vector, center=True
            )
            focal_accumulator.add_log_odds(
                round_key,
                focal_vector,
                weight=weight,
                space=dual_space.focal_space,
            )
        return public_vector, focal_vector

    def observe_dual_speech_acts(
        self,
        public_accumulator: RoundEvidenceAccumulator,
        focal_accumulator: RoundEvidenceAccumulator | None,
        dual_space: DualEpistemicSpace,
        round_key: Hashable,
        speech_acts: Sequence[Any],
        *,
        actor_id: str | None = None,
        public_state: Any = None,
        commitments: Sequence[Any] | None = None,
        weight: float = 1.0,
        skip_focal_if_actor: str | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Batched dual speech-act update (one QBR policy pass per turn).

        Returns ``(public_vectors, focal_vectors)``.  ``focal_vectors`` is an
        empty list when the focal update is skipped; otherwise it aligns
        one-to-one with ``public_vectors``.
        """
        acts: list[SpeechAct] = []
        for raw in speech_acts:
            act = _coerce_speech_act(raw, actor_id=actor_id or "")
            if act is not None:
                acts.append(act)
        if not acts:
            return [], []
        effective_actor = actor_id or acts[0].actor_id
        if not effective_actor:
            raise ValueError("speech acts have no actor_id and none was supplied")
        actor = str(effective_actor)
        if public_state is None:
            public_state = _state_get(
                self.world_beliefs, ("public_state",), None
            )
        token_commitments = self._commitments(public_state, actor, commitments)
        effective_level = self._effective_likelihood_level()
        public_space = dual_space.common_public_space
        raw_vectors = self._action_log_likelihoods(
            actor,
            "speech_act",
            acts,
            public_state=public_state,
            space=public_space,
            level=effective_level,
            commitments=token_commitments,
            include_exposure=effective_level >= 2,
            actor_prior_space=public_space,
        )
        should_update_focal = focal_accumulator is not None and (
            skip_focal_if_actor is None or actor != str(skip_focal_if_actor)
        )
        public_vectors: list[np.ndarray] = []
        focal_vectors: list[np.ndarray] = []
        damped_weight = float(weight) * self.speech_evidence_weight
        for raw_vector in raw_vectors:
            public_vector = self._centered(raw_vector, public_space)
            public_accumulator.add_log_odds(
                round_key,
                public_vector,
                weight=damped_weight,
                space=public_space,
            )
            public_vectors.append(public_vector)
            if should_update_focal:
                assert focal_accumulator is not None
                focal_vector = dual_space.project_public_log_odds(
                    raw_vector, center=True
                )
                focal_accumulator.add_log_odds(
                    round_key,
                    focal_vector,
                    weight=damped_weight,
                    space=dual_space.focal_space,
                )
                focal_vectors.append(focal_vector)
        return public_vectors, focal_vectors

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
        actor_prior_space: JointAssignmentSpace | None = None,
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
            weight=float(weight) * self.speech_evidence_weight,
            center=center,
            update_space=update_space,
            actor_prior_space=actor_prior_space,
        )


__all__ = [
    "ActionValuation",
    "CollectiveMechanism",
    "GameMechanicsSpec",
    "PolicyDecision",
    "PolicyDistribution",
    "QuantalBestResponseEngine",
    "exposure_weight",
]
