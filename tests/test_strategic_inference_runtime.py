"""Tests for the vectorized joint-assignment runtime (Phase 1).

Covers exact matrix queries, relational world predicates, information-set
conditioning, dual-epistemic exposure, safe evidence damping, and per-round
evidence accumulation.
"""

from __future__ import annotations

import numpy as np
import pytest

from canonarc.analysis import (
    DualEpistemicSpace,
    JointAssignmentSpace,
    RoundEvidenceAccumulator,
    SubsetCountConstraint,
)

ROLE_COUNTS = {"Merlin": 1, "Servant": 2, "Assassin": 1, "Minion": 1}
GOOD = {"Merlin", "Servant"}
EVIL = {"Assassin", "Minion"}
PLAYERS = [f"player_{index}" for index in range(5)]

# The classic 7-player layout: 7! / 2! = 2,520 worlds.
SEVEN_COUNTS = {
    "Merlin": 1,
    "Percival": 1,
    "Servant": 2,
    "Assassin": 1,
    "Morgana": 1,
    "Mordred": 1,
}
SEVEN_PLAYERS = [f"player_{index}" for index in range(7)]


def _base_space() -> JointAssignmentSpace:
    return JointAssignmentSpace.from_label_counts(PLAYERS, ROLE_COUNTS)


def _seven_space() -> JointAssignmentSpace:
    return JointAssignmentSpace.from_label_counts(SEVEN_PLAYERS, SEVEN_COUNTS)


def _brute_marginals(
    space: JointAssignmentSpace,
) -> dict[str, dict[str, float]]:
    probabilities = (
        np.exp(space.log_weights - np.max(space.log_weights))
        / np.exp(space.log_weights - np.max(space.log_weights)).sum()
    )
    result: dict[str, dict[str, float]] = {}
    for entity in space.entities:
        mass = {label: 0.0 for label in space.labels}
        for index, assignment in enumerate(space.assignments):
            mass[assignment[entity]] += float(probabilities[index])
        result[entity] = mass
    return result


def test_label_matrix_and_all_exact_queries_match_brute_force() -> None:
    space = _base_space()
    assert space.label_matrix.shape == (60, 5)
    assert space.label_matrix.dtype == np.int16

    expected = _brute_marginals(space)
    actual = space.marginals()
    for entity, label_probs in expected.items():
        assert actual[entity] == pytest.approx(label_probs)

    brute_group = {entity: sum(probs[label] for label in GOOD) for entity, probs in expected.items()}
    assert space.group_marginals(GOOD) == pytest.approx(brute_group)

    team = ["player_1", "player_2", "player_3"]
    brute_clean = sum(
        (sum(1 for member in team if assignment[member] in EVIL) == 0) for assignment in space.assignments
    ) / len(space.assignments)
    assert space.prob_subset_count(team, EVIL, max_count=0) == pytest.approx(brute_clean)
    assert space.prob_subset_count(team, EVIL, min_count=1) == pytest.approx(1.0 - brute_clean)
    assert space.subset_count_bounds(team, EVIL) == (0, 2)


def test_constraint_mask_matches_legacy_and_space_update() -> None:
    space = _base_space()
    constraint = SubsetCountConstraint(
        entities=frozenset({"player_1", "player_2"}),
        target_labels=frozenset(EVIL),
        min_count=1,
        reason="failed quest",
    )
    legacy = constraint.violated_assignment_indices(space.assignments)
    vectorized = constraint.violated_assignment_indices(
        label_matrix=space.label_matrix,
        entity_order=space.entities,
        label_order=space.labels,
    )
    assert vectorized.dtype == np.bool_
    assert np.array_equal(legacy, vectorized)

    assert space.add_constraint(constraint) is True
    assert space.support_size() == 42
    assert all(
        constraint.is_satisfied(assignment)
        for assignment in space.assignments
        if np.isfinite(space.log_weights[space.assignments.index(assignment)])
    )


def test_from_label_counts_applies_relational_world_predicate() -> None:
    # If player_0 is the Assassin then player_1 must be the Minion.
    def predicate(world: dict[str, str]) -> bool:
        return world["player_0"] != "Assassin" or world["player_1"] == "Minion"

    filtered = JointAssignmentSpace.from_label_counts(PLAYERS, ROLE_COUNTS, world_predicate=predicate)
    assert len(filtered.assignments) == 51
    assert all(predicate(world) for world in filtered.assignments)

    with pytest.raises(ValueError):
        JointAssignmentSpace.from_label_counts(PLAYERS, ROLE_COUNTS, world_predicate=lambda _world: False)


def test_relational_predicate_scales_to_seven_player_partition() -> None:
    space = _seven_space()
    assert len(space.assignments) == 2520
    assert space.support_size() == 2520

    # Fix Percival at seat 0 and require the Merlin/Morgana pair to be seats
    # 1 and 2: a relational Step-0 reveal, not a flat per-entity pin.
    def predicate(world: dict[str, str]) -> bool:
        if world["player_0"] != "Percival":
            return False
        return {entity for entity, role in world.items() if role in {"Merlin", "Morgana"}} == {"player_1", "player_2"}

    filtered = JointAssignmentSpace.from_label_counts(SEVEN_PLAYERS, SEVEN_COUNTS, world_predicate=predicate)
    assert 0 < len(filtered.assignments) < len(space.assignments)
    assert all(predicate(world) for world in filtered.assignments)


def test_conditioned_on_mask_returns_renormalized_posterior() -> None:
    space = _base_space()
    space.apply_entity_likelihoods("player_1", {"Merlin": 0.2, "Servant": 0.9})
    mask = np.asarray(
        [assignment["player_0"] == "Servant" for assignment in space.assignments],
        dtype=bool,
    )
    child = space.conditioned_on_mask(mask)
    assert len(child.assignments) == 24
    assert child.support_size() == 24
    assert all(world["player_0"] == "Servant" for world in child.assignments)
    assert np.sum(np.exp(child.log_weights)) == pytest.approx(1.0)

    prior = space.marginals()
    conditioned = child.marginals()
    total = sum(
        float(np.exp(space.log_weights[index]))
        for index, world in enumerate(space.assignments)
        if world["player_0"] == "Servant"
    )
    # P(Merlin | player_0=Servant) = joint / marginal of the conditioning event.
    for entity in PLAYERS:
        for label in ROLE_COUNTS:
            joint = sum(
                float(np.exp(space.log_weights[index]))
                for index, world in enumerate(space.assignments)
                if world["player_0"] == "Servant" and world[entity] == label
            )
            assert conditioned[entity][label] == pytest.approx(joint / total)
    assert prior != conditioned

    with pytest.raises(ValueError):
        space.conditioned_on_mask(np.zeros(len(space.assignments), dtype=bool))
    with pytest.raises(ValueError):
        space.conditioned_on_mask(np.ones(3, dtype=bool))


def test_partition_posteriors_partition_public_space() -> None:
    space = _base_space()
    space.add_constraint(
        SubsetCountConstraint(
            entities=frozenset({"player_1", "player_2"}),
            target_labels=frozenset(EVIL),
            min_count=1,
        )
    )
    partition_ids = np.asarray([world["player_0"] for world in space.assignments])
    posteriors = space.partition_posteriors(partition_ids)
    assert set(posteriors) == set(space.labels)
    support_total = 0
    for key, child in posteriors.items():
        support_total += child.support_size()
        assert all(world["player_0"] == key for world in child.assignments)
    assert support_total == space.support_size()

    with pytest.raises(ValueError):
        space.partition_posteriors([["unhashable"] for _ in space.assignments])
    with pytest.raises(ValueError):
        space.partition_posteriors([0, 1, 2])


def _focal_space() -> JointAssignmentSpace:
    return JointAssignmentSpace.from_label_counts(
        PLAYERS,
        ROLE_COUNTS,
        pinned_labels={
            "player_0": {"Servant"},
            "player_3": {"Assassin"},
            "player_4": {"Minion"},
        },
    )


def _evil_team_partition(world: dict[str, str]) -> tuple[str, ...]:
    return tuple(sorted(entity for entity, role in world.items() if role in EVIL))


def test_dual_epistemic_exposure_and_partition_conditioning() -> None:
    public = _base_space()
    focal = _focal_space()
    dual = DualEpistemicSpace(public, focal)

    assert dual.public_exposure("player_2", {"Merlin"}) == pytest.approx(0.2)
    assert dual.focal_exposure("player_2", {"Merlin"}) == pytest.approx(0.5)

    partition_ids = [_evil_team_partition(world) for world in public.assignments]
    by_partition = public.partition_posteriors(partition_ids)
    evil_set = ("player_3", "player_4")
    expected = by_partition[evil_set].prob_entity_label("player_2", {"Merlin"})
    assert dual.partition_exposure(
        _evil_team_partition, "player_2", {"Merlin"}, partition_id=evil_set
    ) == pytest.approx(expected)
    assert dual.partition_exposure(
        _evil_team_partition,
        "player_2",
        {"Merlin"},
        aggregation="focal_map",
    ) == pytest.approx(expected)
    # Every focal world has the same private evil-team partition here, so the
    # focal expectation is that exact Assassin-perspective posterior.
    assert dual.partition_exposure(_evil_team_partition, "player_2", {"Merlin"}) == pytest.approx(expected)

    per_world = dual.partition_exposure_by_world(_evil_team_partition, "player_2", {"Merlin"})
    assert per_world.shape == (len(public.assignments),)
    assert dual.partition_exposure_by_world(_evil_team_partition, "player_2", {"Merlin"}, space="focal").shape == (
        len(focal.assignments),
    )


def test_counterfactual_exposure_delta_is_non_mutating_and_exact() -> None:
    public = _base_space()
    focal = _focal_space()
    dual = DualEpistemicSpace(public, focal)
    evidence = np.zeros(len(focal.assignments))
    evidence[focal.assignments.index(next(w for w in focal.assignments if w["player_2"] == "Merlin"))] = 2.0
    before_public = public.marginals()
    before_focal = focal.marginals()

    delta_focal = dual.counterfactual_exposure_delta(evidence, "player_2", {"Merlin"})
    expected_space = focal.copy()
    assert expected_space.apply_evidence_log_odds(evidence) is True
    expected_delta = expected_space.prob_entity_label("player_2", {"Merlin"}) - focal.prob_entity_label(
        "player_2", {"Merlin"}
    )
    assert delta_focal == pytest.approx(expected_delta)

    assert public.marginals() == before_public
    assert focal.marginals() == before_focal

    public_evidence = np.zeros(len(public.assignments))
    public_evidence[0] = 1.0
    delta_public = dual.counterfactual_exposure_delta(
        public_evidence,
        "player_2",
        {"Merlin"},
        perspective="public",
    )
    expected_public_space = public.copy()
    expected_public_space.apply_evidence_log_odds(public_evidence)
    assert delta_public == pytest.approx(
        expected_public_space.prob_entity_label("player_2", {"Merlin"})
        - public.prob_entity_label("player_2", {"Merlin"})
    )

    delta_partition = dual.counterfactual_exposure_delta(
        evidence,
        "player_2",
        {"Merlin"},
        observer_partition_fn=_evil_team_partition,
    )
    updated_focal = focal.copy()
    updated_focal.apply_evidence_log_odds(evidence)
    assert delta_partition == pytest.approx(
        dual._partition_exposure_impl(
            public,
            updated_focal,
            _evil_team_partition,
            "player_2",
            {"Merlin"},
            aggregation="focal_expected",
            assignment=None,
            partition_id=None,
        )
        - dual.partition_exposure(_evil_team_partition, "player_2", {"Merlin"})
    )


def test_safe_evidence_is_centered_damped_and_bounded() -> None:
    space = _base_space()
    original = space.marginals()

    # A uniform shift is a no-op after centering.
    uniform = np.ones(len(space.assignments))
    assert space.apply_evidence_log_odds(uniform) is True
    assert space.marginals() == original

    # Weight zero is a strict no-op, and weights outside [0, 1] are rejected.
    assert space.apply_evidence_log_odds(uniform * 5.0, weight=0.0) is True
    assert space.marginals() == original
    with pytest.raises(ValueError):
        space.apply_evidence_log_odds(uniform, weight=1.1)
    with pytest.raises(ValueError):
        space.apply_evidence_log_odds(uniform, weight=-0.1)

    pattern = np.linspace(-3.0, 3.0, len(space.assignments))
    damped = space.copy()
    full = space.copy()
    assert damped.apply_evidence_log_odds(pattern, weight=0.25) is True
    assert full.apply_evidence_log_odds(pattern, weight=1.0) is True

    def probabilities(candidate: JointAssignmentSpace) -> np.ndarray:
        return (
            np.exp(candidate.log_weights - np.max(candidate.log_weights))
            / np.exp(candidate.log_weights - np.max(candidate.log_weights)).sum()
        )

    prior_probabilities = (
        np.exp(-np.max(space.log_weights) + space.log_weights)
        / np.exp(-np.max(space.log_weights) + space.log_weights).sum()
    )
    damped_change = np.abs(probabilities(damped) - prior_probabilities).sum()
    full_change = np.abs(probabilities(full) - prior_probabilities).sum()
    assert damped_change <= full_change + 1e-12

    bounded = space.copy()
    extreme = np.where(np.arange(len(space.assignments)) % 2 == 0, 100.0, -100.0)
    assert bounded.apply_evidence_log_odds(extreme, max_abs_delta=0.25) is True
    assert bounded.support_size() == len(space.assignments)
    assert np.all(np.isfinite(bounded.log_weights))
    # Saturated evidence still moves the posterior, but less than unbounded.
    unbounded = space.copy()
    unbounded.apply_evidence_log_odds(extreme)
    top_bounded = max(max(row.values()) for row in bounded.marginals().values())
    top_unbounded = max(max(row.values()) for row in unbounded.marginals().values())
    assert top_bounded < top_unbounded


def test_round_accumulator_caps_correlated_cues_together() -> None:
    space = _base_space()
    cue_one = np.linspace(-2.0, 2.0, len(space.assignments))
    cue_two = np.linspace(-1.0, 1.0, len(space.assignments))

    combined = space.copy()
    accumulator = RoundEvidenceAccumulator(combined, max_abs_delta=0.75, weight=0.8)
    accumulator.add_log_odds(("quest", 1), cue_one)
    accumulator.add_log_odds(("quest", 1), cue_two)
    assert accumulator.pending_rounds == (("quest", 1),)
    assert accumulator.commit(("quest", 1)) is True
    assert accumulator.pending_rounds == ()

    expected = space.copy()
    expected.apply_evidence_log_odds(cue_one + cue_two, weight=0.8, max_abs_delta=0.75)
    assert combined.marginals() == expected.marginals()

    # Sequential uncapped-in-round updates can stack; committing together must
    # produce a distribution no more extreme (lower max marginal swing).
    sequential = space.copy()
    sequential.apply_evidence_log_odds(cue_one, weight=0.8, max_abs_delta=0.75)
    sequential.apply_evidence_log_odds(cue_two, weight=0.8, max_abs_delta=0.75)
    combined_swing = max(
        abs(combined.marginals()[entity][label] - space.marginals()[entity][label])
        for entity in PLAYERS
        for label in ROLE_COUNTS
    )
    sequential_swing = max(
        abs(sequential.marginals()[entity][label] - space.marginals()[entity][label])
        for entity in PLAYERS
        for label in ROLE_COUNTS
    )
    assert combined_swing <= sequential_swing + 1e-12


def test_round_accumulator_keeps_hard_constraints_exact() -> None:
    space = _base_space()
    constraint = SubsetCountConstraint(
        entities=frozenset({"player_1", "player_2"}),
        target_labels=frozenset(EVIL),
        min_count=1,
    )
    accumulator = RoundEvidenceAccumulator(space, max_abs_delta=0.5)
    accumulator.add_log_odds(("quest", 1), np.arange(len(space.assignments), dtype=float))
    accumulator.add_constraint(("quest", 1), constraint)
    assert accumulator.commit(("quest", 1)) is True
    support = space.support_size()
    assert support == 42
    surviving = [
        assignment
        for assignment in space.assignments
        if bool(np.isfinite(space.log_weights[space.assignments.index(assignment)]))
    ]
    assert all(constraint.is_satisfied(world) for world in surviving)

    # A conflicting hard constraint is reported without collapsing the space.
    impossible = SubsetCountConstraint(
        entities=frozenset({"player_1", "player_2"}),
        target_labels=frozenset(EVIL),
        min_count=3,
    )
    accumulator.add_constraint(("quest", 2), impossible)
    assert accumulator.commit(("quest", 2)) is False
    assert space.support_size() == support


def test_round_accumulator_likelihoods_aliases_and_discard() -> None:
    space = _base_space()
    accumulator = RoundEvidenceAccumulator(space)
    accumulator.add_world_likelihoods(
        "round",
        [1.0] * len(space.assignments),
    )
    accumulator.add_constraint(
        "round",
        SubsetCountConstraint(
            entities=frozenset({"player_0"}),
            target_labels=frozenset(GOOD),
            min_count=1,
        ),
    )
    assert accumulator.pending_rounds == ("round",)
    assert accumulator.commit_all() == [True]
    assert accumulator.pending_rounds == ()

    accumulator.add_world_log_likelihoods("discard-me", [0.0] * len(space.assignments))
    assert accumulator.discard("discard-me") is True
    assert accumulator.pending_rounds == ()
    assert accumulator.discard("discard-me") is False
