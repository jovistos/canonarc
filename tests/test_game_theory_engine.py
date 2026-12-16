"""Tests for the domain-general QBR engine."""

from __future__ import annotations

import pytest

from canonarc.analysis import (
    ActionValuation,
    DualEpistemicSpace,
    GameMechanicsSpec,
    JointAssignmentSpace,
    QuantalBestResponseEngine,
    RoundEvidenceAccumulator,
    SpeechAct,
)


class _ToySpec:
    def entities(self, config=None):
        return ("a", "b")

    def label_counts(self, config=None):
        return {"X": 1, "Y": 1}

    def initial_observation(self, assignment, entity_id, config=None):
        return ("obs", assignment[entity_id])

    def hard_constraints(self, event, config=None):
        return ()

    def legal_actions(self, decision_kind, public_state, actor_id):
        return ("L", "R")

    def evaluate_primitive_payoff(
        self,
        decision_kind,
        action,
        public_state,
        actor_id,
        world_beliefs,
        exposure_view,
    ):
        value = {"L": 1.0, "R": 0.0}[action]
        return ActionValuation(
            action=action,
            decision_kind=decision_kind,
            mechanical_value=value,
            total_value=value,
        )


def _space() -> JointAssignmentSpace:
    return JointAssignmentSpace(
        ("a", "b"),
        ("X", "Y"),
        [{"a": "X", "b": "Y"}, {"a": "Y", "b": "X"}],
    )


def test_protocol_is_runtime_checkable_and_engine_uses_it() -> None:
    spec = _ToySpec()
    assert isinstance(spec, GameMechanicsSpec)
    space = _space()
    engine = QuantalBestResponseEngine(
        spec,
        None,
        beta=2.0,
        epsilon=0.25,
        level=1,
        world_beliefs=space,
        exposure_view=DualEpistemicSpace(space, space),
    )
    policy = engine.policy("choice", {}, "a")
    assert policy.probability("L") == pytest.approx(
        (1.0 - 0.25) * (1.0 / (1.0 + 2.718281828459045 ** -2.0)) + 0.25 / 2.0
    )
    decision = engine.decide_or_escalate("choice", {}, "a", 0.1)
    assert decision.confident is True
    assert decision.action == "L"


def test_observation_update_adds_centered_log_odds_to_accumulator() -> None:
    spec = _ToySpec()
    space = _space()
    engine = QuantalBestResponseEngine(
        spec,
        None,
        beta=2.0,
        epsilon=0.2,
        level=1,
        world_beliefs=space,
        exposure_view=DualEpistemicSpace(space, space),
    )
    accumulator = RoundEvidenceAccumulator(space.copy())
    vector = engine.observe_action(
        accumulator,
        "round-1",
        "a",
        "choice",
        "L",
        space=accumulator.space,
    )
    assert vector.shape == (len(space.assignments),)
    assert float(vector.mean()) == pytest.approx(0.0, abs=1e-9)
    assert "round-1" in accumulator.pending_rounds
    assert accumulator.commit("round-1", space=accumulator.space)


def test_level2_commitment_breach_and_exposure_rent() -> None:
    class _TeamSpec(_ToySpec):
        def legal_actions(self, decision_kind, public_state, actor_id):
            return (frozenset({"a"}), frozenset({"b"}))

        def evaluate_primitive_payoff(
            self,
            decision_kind,
            action,
            public_state,
            actor_id,
            world_beliefs,
            exposure_view,
        ):
            return ActionValuation(
                action=action,
                decision_kind=decision_kind,
                mechanical_value=1.0,
                exposure_delta=0.5,
                total_value=1.0,
            )

        def action_is_public(self, decision_kind, public_state):
            return True

        def actor_secret(self, actor_id, public_state, space):
            return actor_id, ("X",)

    spec = _TeamSpec()
    space = _space()
    engine = QuantalBestResponseEngine(
        spec,
        None,
        beta=2.0,
        epsilon=0.0,
        level=2,
        world_beliefs=space,
        exposure_view=DualEpistemicSpace(space, space),
        exposure_weight=2.0,
        breach_cost=3.0,
    )
    commitment = SpeechAct(
        kind="intend_include",
        actor_id="a",
        candidate_target_sets=(("b",),),
    )
    breach = engine.valuate_action(
        "choose",
        frozenset({"a"}),
        {"team": ["a"]},
        "a",
        commitments=[commitment],
    )
    compliant = engine.valuate_action(
        "choose",
        frozenset({"b"}),
        {"team": ["b"]},
        "a",
        commitments=[commitment],
    )
    assert breach.breach is True and breach.breach_penalty == pytest.approx(3.0)
    assert compliant.breach is False
    assert breach.exposure_rent == pytest.approx(-1.0)  # -weight 2 * delta 0.5
    assert breach.total_value == pytest.approx(1.0 - 1.0 - 3.0)

    # Approving a team is a vote, not a fresh roster selection: it must not
    # enforce a stale intend_include commitment against the submitted team.
    approve = engine.valuate_action(
        "vote_on_team",
        True,
        {"team": ["a"]},
        "a",
        commitments=[commitment],
    )
    assert approve.breach is False

    accuse = SpeechAct(
        kind="accuse",
        actor_id="a",
        candidate_target_sets=(("b",),),
    )
    assert engine.valuate_action(
        "vote_on_team",
        True,
        {"team": ["a", "b"]},
        "a",
        commitments=[accuse],
    ).breach is True
    assert engine.valuate_action(
        "vote_on_team",
        False,
        {"team": ["a", "b"]},
        "a",
        commitments=[accuse],
    ).breach is False
