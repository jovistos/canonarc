"""Tests for the domain-general QBR engine."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from canonarc.analysis import (
    ActionValuation,
    DualEpistemicSpace,
    GameMechanicsSpec,
    JointAssignmentSpace,
    QuantalBestResponseEngine,
    RoundEvidenceAccumulator,
    SpeechAct,
    SubsetCountConstraint,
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


# ---------------------------------------------------------------------------
# Canonical speech matching and self-reference neutrality
# ---------------------------------------------------------------------------


class _SpeechSpec(_ToySpec):
    def legal_actions(self, decision_kind, public_state, actor_id):
        if decision_kind == "speech_act":
            return (
                SpeechAct(
                    kind="accuse",
                    actor_id=actor_id,
                    candidate_target_sets=(("b",),),
                ),
                SpeechAct(
                    kind="endorse",
                    actor_id=actor_id,
                    candidate_target_sets=(("b",),),
                ),
            )
        return super().legal_actions(decision_kind, public_state, actor_id)

    def evaluate_primitive_payoff(
        self,
        decision_kind,
        action,
        public_state,
        actor_id,
        world_beliefs,
        exposure_view,
    ):
        if decision_kind == "speech_act":
            probabilities = world_beliefs._probabilities()
            actor_x = world_beliefs.entity_label_mask(actor_id, ("X",)).astype(float)
            p_actor_x = float(probabilities @ actor_x)
            value = p_actor_x if action.kind == "accuse" else 1.0 - p_actor_x
            return ActionValuation(
                action=action,
                decision_kind=decision_kind,
                mechanical_value=value,
                total_value=value,
            )
        if decision_kind == "choice":
            probabilities = world_beliefs._probabilities()
            actor_x = world_beliefs.entity_label_mask(actor_id, ("X",)).astype(float)
            p_actor_x = float(probabilities @ actor_x)
            value = p_actor_x if action == "L" else 1.0 - p_actor_x
            return ActionValuation(
                action=action,
                decision_kind=decision_kind,
                mechanical_value=value,
                total_value=value,
            )
        return super().evaluate_primitive_payoff(
            decision_kind,
            action,
            public_state,
            actor_id,
            world_beliefs,
            exposure_view,
        )


def test_speech_act_semantic_matching_avoids_duplicate_softmax_candidates() -> None:
    spec = _SpeechSpec()
    space = _space()
    engine = QuantalBestResponseEngine(
        spec,
        None,
        beta=2.0,
        epsilon=0.0,
        level=1,
        world_beliefs=space,
        exposure_view=DualEpistemicSpace(space, space),
    )
    canonical = SpeechAct(
        kind="accuse",
        actor_id="a",
        candidate_target_sets=(("b",),),
    )
    decorated = replace(
        canonical,
        source_text="I accuse Player B.",
        scope_ref="mission_1",
        metadata={"surface": "parsed"},
        confidence=0.5,
    )
    assert canonical.semantic_key() == decorated.semantic_key()

    canonical_vector = engine.observation_log_odds(
        "a", "speech_act", canonical, space=space, center=False
    )
    decorated_vector = engine.observation_log_odds(
        "a", "speech_act", decorated, space=space, center=False
    )
    # Matching by semantic key means surface metadata cannot append a second
    # candidate and split the softmax denominator.
    assert all(
        abs(float(left) - float(right)) < 1e-12
        for left, right in zip(canonical_vector, decorated_vector)
    )


def test_pure_self_target_speech_act_is_neutral_across_partitions() -> None:
    spec = _SpeechSpec()
    space = _space()
    engine = QuantalBestResponseEngine(
        spec,
        None,
        beta=2.0,
        epsilon=0.0,
        level=1,
        world_beliefs=space,
        exposure_view=DualEpistemicSpace(space, space),
    )
    self_act = SpeechAct(
        kind="intend_include",
        actor_id="a",
        candidate_target_sets=(("a",),),
    )
    assert self_act.without_self_targets() is None
    public_vector = engine.observation_log_odds(
        "a", "speech_act", self_act, space=space, center=False
    )
    assert all(abs(float(value)) < 1e-12 for value in public_vector)

    focal = space.conditioned_on_mask(
        [assignment["a"] == "X" for assignment in space.assignments]
    )
    focal_engine = QuantalBestResponseEngine(
        spec,
        None,
        beta=2.0,
        epsilon=0.0,
        level=1,
        world_beliefs=focal,
        exposure_view=DualEpistemicSpace(space, focal),
    )
    focal_vector = focal_engine.observation_log_odds(
        "a", "speech_act", self_act, space=focal, center=False
    )
    assert all(abs(float(value)) < 1e-12 for value in focal_vector)


def test_without_self_targets_preserves_third_parties_and_history_claims() -> None:
    mixed = SpeechAct(
        kind="endorse",
        actor_id="a",
        candidate_target_sets=(("a", "b"),),
    )
    filtered = mixed.without_self_targets()
    assert filtered is not None
    assert filtered.targets == ("b",)

    history = SpeechAct(
        kind="claim_action_history",
        actor_id="a",
        claimed_actor_id="a",
        action="vote_on_team",
        candidate_target_sets=(("a",),),
    )
    assert history.without_self_targets() is history


def test_likelihood_beta_calibrates_observation_softmax_only() -> None:
    spec = _SpeechSpec()
    space = _space()
    base = QuantalBestResponseEngine(
        spec,
        None,
        beta=2.0,
        epsilon=0.0,
        level=1,
        world_beliefs=space,
        exposure_view=DualEpistemicSpace(space, space),
    )
    steeper = QuantalBestResponseEngine(
        spec,
        None,
        beta=2.0,
        likelihood_beta=8.0,
        epsilon=0.0,
        level=1,
        world_beliefs=space,
        exposure_view=DualEpistemicSpace(space, space),
    )
    base_vector = base.observation_log_odds(
        "a", "choice", "L", space=space, center=True
    )
    steeper_vector = steeper.observation_log_odds(
        "a", "choice", "L", space=space, center=True
    )
    assert float(steeper_vector.max() - steeper_vector.min()) > float(
        base_vector.max() - base_vector.min()
    )
    # Action selection still uses ``beta``, not the likelihood calibration.
    assert base.policy("choice", {}, "a").probability("L") == pytest.approx(
        steeper.policy("choice", {}, "a").probability("L")
    )

    with pytest.raises(ValueError):
        QuantalBestResponseEngine(
            spec,
            None,
            beta=2.0,
            likelihood_beta=0.0,
            world_beliefs=space,
            exposure_view=DualEpistemicSpace(space, space),
        )


def test_speech_likelihood_beta_defaults_to_beta_not_mechanical_beta() -> None:
    spec = _SpeechSpec()
    space = _space()
    act = SpeechAct(
        kind="accuse",
        actor_id="a",
        candidate_target_sets=(("b",),),
    )
    base = QuantalBestResponseEngine(
        spec,
        None,
        beta=2.0,
        epsilon=0.0,
        level=1,
        world_beliefs=space,
        exposure_view=DualEpistemicSpace(space, space),
    )
    mechanical_steeper = QuantalBestResponseEngine(
        spec,
        None,
        beta=2.0,
        likelihood_beta=8.0,
        epsilon=0.0,
        level=1,
        world_beliefs=space,
        exposure_view=DualEpistemicSpace(space, space),
    )
    speech_steeper = QuantalBestResponseEngine(
        spec,
        None,
        beta=2.0,
        likelihood_beta=8.0,
        speech_likelihood_beta=8.0,
        epsilon=0.0,
        level=1,
        world_beliefs=space,
        exposure_view=DualEpistemicSpace(space, space),
    )
    base_vector = base.observation_log_odds(
        "a", "speech_act", act, space=space, center=True
    )
    mechanical_vector = mechanical_steeper.observation_log_odds(
        "a", "speech_act", act, space=space, center=True
    )
    speech_vector = speech_steeper.observation_log_odds(
        "a", "speech_act", act, space=space, center=True
    )
    assert np.allclose(mechanical_vector, base_vector)
    assert float(speech_vector.max() - speech_vector.min()) > float(
        base_vector.max() - base_vector.min()
    )
    with pytest.raises(ValueError):
        QuantalBestResponseEngine(
            spec,
            None,
            beta=2.0,
            speech_likelihood_beta=0.0,
            world_beliefs=space,
            exposure_view=DualEpistemicSpace(space, space),
        )


class _OutcomeSpec(_ToySpec):
    def entities(self, config=None):
        return ("a", "b", "c", "d")

    def label_counts(self, config=None):
        return {"X": 2, "Y": 2}

    def hard_constraints(self, event, config=None):
        if event.get("predicate") != "audit":
            return ()
        return (
            SubsetCountConstraint(
                entities=frozenset({"b", "c"}),
                target_labels=frozenset({"X"}),
                min_count=1,
            ),
        )

    def outcome_likelihoods(self, event, space, config=None):
        if event.get("predicate") != "audit":
            return None
        return np.where(
            space.entity_label_mask("b", ("X",)), 0.9, 0.1
        )


def test_observe_dual_outcome_applies_constraints_and_likelihoods() -> None:
    spec = _OutcomeSpec()
    space = JointAssignmentSpace.from_label_counts(
        ("a", "b", "c", "d"), {"X": 2, "Y": 2}
    )
    focal = space.conditioned_on_mask(
        [world["a"] == "X" for world in space.assignments]
    )
    dual = DualEpistemicSpace(space, focal)
    engine = QuantalBestResponseEngine(
        spec,
        None,
        beta=2.0,
        epsilon=0.0,
        level=1,
        world_beliefs=focal,
        exposure_view=dual,
    )
    event = {"predicate": "audit"}
    raw = np.log(
        np.maximum(spec.outcome_likelihoods(event, space), 1e-3)
    )
    expected_public = engine._centered(raw, space)
    expected_focal = dual.project_public_log_odds(raw, center=True)

    public_accumulator = RoundEvidenceAccumulator(space.copy())
    focal_accumulator = RoundEvidenceAccumulator(focal.copy())
    public_vector, focal_vector = engine.observe_dual_outcome(
        public_accumulator,
        focal_accumulator,
        dual,
        "round-1",
        event,
    )
    assert np.allclose(public_vector, expected_public)
    assert focal_vector is not None
    assert np.allclose(focal_vector, expected_focal)
    # The hard constraint leaves five public worlds and two focal worlds.
    assert public_accumulator.preview_space().support_size() == 5
    assert focal_accumulator.preview_space().support_size() == 2
    # The soft component was added alongside the constraint.
    expected_public_space = space.copy()
    for constraint in spec.hard_constraints(event):
        expected_public_space.add_constraint(constraint)
    expected_public_space.apply_evidence_log_odds(
        expected_public, weight=1.0, max_abs_delta=1.0, center=True
    )
    assert np.allclose(
        public_accumulator.preview_space().log_weights,
        expected_public_space.log_weights,
    )


def test_poisson_binomial_dp_matches_brute_force_enumeration() -> None:
    probs = np.asarray(
        [
            [0.1, 0.8, 0.3, 0.6],
            [0.9, 0.2, 0.7, 0.4],
            [0.4, 0.5, 0.5, 0.5],
        ],
        dtype=float,
    )
    pmf = QuantalBestResponseEngine._poisson_binomial_dp(probs)
    assert pmf.shape == (3, 5)
    for row in range(probs.shape[0]):
        expected = np.zeros(probs.shape[1] + 1, dtype=float)
        for mask in range(1 << probs.shape[1]):
            probability = 1.0
            count = 0
            for column in range(probs.shape[1]):
                if mask & (1 << column):
                    probability *= probs[row, column]
                    count += 1
                else:
                    probability *= 1.0 - probs[row, column]
            expected[count] += probability
        assert np.allclose(pmf[row], expected, atol=1e-12)


def test_speech_evidence_weight_damps_observation_updates() -> None:
    spec = _SpeechSpec()
    space = _space()
    act = SpeechAct(
        kind="accuse",
        actor_id="a",
        candidate_target_sets=(("b",),),
    )
    damped = QuantalBestResponseEngine(
        spec,
        None,
        beta=2.0,
        epsilon=0.0,
        level=1,
        world_beliefs=space,
        exposure_view=DualEpistemicSpace(space, space),
    )
    undamped = QuantalBestResponseEngine(
        spec,
        None,
        beta=2.0,
        epsilon=0.0,
        level=1,
        world_beliefs=space,
        exposure_view=DualEpistemicSpace(space, space),
        speech_evidence_weight=1.0,
    )
    assert damped.speech_evidence_weight == pytest.approx(0.20)

    damped_accumulator = RoundEvidenceAccumulator(space.copy())
    undamped_accumulator = RoundEvidenceAccumulator(space.copy())
    damped_vector = damped.observe_speech_acts(
        damped_accumulator,
        "round-1",
        [act],
        space=damped_accumulator.space,
        weight=1.0,
    )[0]
    undamped_vector = undamped.observe_speech_acts(
        undamped_accumulator,
        "round-1",
        [act],
        space=undamped_accumulator.space,
        weight=1.0,
    )[0]
    assert np.allclose(
        damped_accumulator._evidence["round-1"],
        damped_vector * 0.20,
    )
    assert np.allclose(
        undamped_accumulator._evidence["round-1"],
        undamped_vector,
    )

    single_accumulator = RoundEvidenceAccumulator(space.copy())
    single_vector = damped.observe_speech_act(
        single_accumulator,
        "round-1",
        act,
        space=single_accumulator.space,
        weight=1.0,
    )
    assert np.allclose(
        single_accumulator._evidence["round-1"],
        single_vector * 0.20,
    )
