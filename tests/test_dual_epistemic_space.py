"""Gate-1 unit tests for the exact joint-assignment / dual-epistemic runtime.

These tests pin down four properties that the Avalon-LLM and other social
deduction harnesses rely on:

* an evidence ``weight`` in ``[0, 1]`` can only damp, never amplify (the old
  reciprocal-weight bug turned ``0.25`` into a 4x update);
* correlated same-round cues are summed and capped by
  :class:`RoundEvidenceAccumulator` so a zero-fail (all-pass) round cannot
  collapse the posterior onto the clean-team hypothesis;
* vectorized marginals over a 7-player, 2,520-world partition match exact
  enumeration in under a millisecond; and
* conditioning on an observer information partition resolves relational
  private reveals (e.g. Percival's ``{Merlin, Morgana}`` ambiguity).
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from canonarc.analysis import (
    DualEpistemicSpace,
    JointAssignmentSpace,
    RoundEvidenceAccumulator,
)

PLAYERS = [f"player_{index}" for index in range(5)]
ROLE_COUNTS = {"Merlin": 1, "Servant": 2, "Assassin": 1, "Minion": 1}
EVIL = {"Assassin", "Minion"}

SEVEN_PLAYERS = [f"player_{index}" for index in range(7)]
SEVEN_COUNTS = {
    "Merlin": 1,
    "Percival": 1,
    "Servant": 2,
    "Assassin": 1,
    "Morgana": 1,
    "Mordred": 1,
}
MAGIC_ROLES = {"Merlin", "Morgana"}


def _base_space() -> JointAssignmentSpace:
    return JointAssignmentSpace.from_label_counts(PLAYERS, ROLE_COUNTS)


def _seven_space() -> JointAssignmentSpace:
    return JointAssignmentSpace.from_label_counts(SEVEN_PLAYERS, SEVEN_COUNTS)


def _brute_force_marginals(
    space: JointAssignmentSpace,
) -> dict[str, dict[str, float]]:
    """Exact O(W*N) enumeration used as the reference implementation."""

    weights = np.exp(space.log_weights - np.max(space.log_weights))
    probabilities = weights / weights.sum()
    result: dict[str, dict[str, float]] = {}
    for entity in space.entities:
        mass = {label: 0.0 for label in space.labels}
        for index, assignment in enumerate(space.assignments):
            mass[assignment[entity]] += float(probabilities[index])
        result[entity] = mass
    return result


# ---------------------------------------------------------------------------
# Evidence weight semantics
# ---------------------------------------------------------------------------


def test_weight_quarter_damps_and_never_amplifies() -> None:
    space = _base_space()
    baseline = space.log_weights.copy()
    # A cue that favours world 0 relative to every other world.
    values = np.zeros(len(space.assignments))
    values[0] = 1.0

    damped = space.copy()
    full = space.copy()
    assert damped.apply_evidence_log_odds(values, weight=0.25) is True
    assert full.apply_evidence_log_odds(values, weight=1.0) is True

    # The relative log-odds move must scale linearly with weight.  In
    # particular, weight=0.25 gives one quarter of the full move, never four
    # times the full move (the reciprocal-weight regression).
    damped_gap = float(damped.log_weights[0] - damped.log_weights[1])
    full_gap = float(full.log_weights[0] - full.log_weights[1])
    assert damped_gap == pytest.approx(0.25 * full_gap, rel=0, abs=1e-12)
    assert abs(damped_gap) < abs(full_gap)
    assert damped_gap != pytest.approx(4.0 * full_gap, rel=0, abs=1e-12)

    # Posterior movement is monotone in the weight as well.
    def total_variation(candidate: JointAssignmentSpace) -> float:
        prior = np.exp(baseline - np.max(baseline))
        prior = prior / prior.sum()
        posterior = np.exp(candidate.log_weights - np.max(candidate.log_weights))
        posterior = posterior / posterior.sum()
        return float(np.abs(posterior - prior).sum())

    assert total_variation(damped) <= total_variation(full) + 1e-12
    assert total_variation(damped) > 0.0


def test_weight_zero_is_an_exact_noop_and_centering_removes_uniform_bias() -> None:
    space = _base_space()
    original = space.marginals()

    assert space.apply_evidence_log_odds(np.ones(len(space.assignments)), weight=0.0) is True
    assert space.marginals() == original

    # A uniform (uncentered) shift carries no information; centering makes it a
    # no-op even at full weight.
    assert space.apply_evidence_log_odds(np.full(len(space.assignments), 7.0), weight=1.0) is True
    assert space.marginals() == original

    with pytest.raises(ValueError):
        space.apply_evidence_log_odds(np.ones(len(space.assignments)), weight=1.01)
    with pytest.raises(ValueError):
        space.apply_evidence_log_odds(np.ones(len(space.assignments)), weight=-0.01)


# ---------------------------------------------------------------------------
# Correlated round evidence: zero-fail collapse
# ---------------------------------------------------------------------------


def test_round_accumulator_prevents_zero_fail_collapse() -> None:
    space = _base_space()
    team = ["player_0", "player_1"]

    # A zero-fail (all-pass) successful quest is correlated evidence: a naive
    # filter applies each clean-member cue independently and stacks ten copies
    # into near-certainty that the team is all Good.
    cue = np.asarray(
        [
            1.0
            if not any(assignment[member] in EVIL for member in team)
            else -1.0
            for assignment in space.assignments
        ],
        dtype=float,
    )
    naive = space.copy()
    for _ in range(10):
        naive.apply_evidence_log_odds(cue, weight=1.0, center=True)
    naive_clean = naive.prob_subset_count(team, EVIL, max_count=0)
    assert naive_clean > 0.999  # the collapse we are guarding against

    stable = space.copy()
    accumulator = RoundEvidenceAccumulator(
        stable, max_abs_delta=0.75, weight=0.8
    )
    for _ in range(10):
        accumulator.add_log_odds(("quest", 1), cue)
    assert accumulator.commit(("quest", 1)) is True

    stable_clean = stable.prob_subset_count(team, EVIL, max_count=0)
    assert 0.0 < stable_clean < 0.9
    assert stable_clean < naive_clean - 0.2
    # Soft evidence must never hard-eliminate a surviving world.
    assert stable.support_size() == space.support_size()
    assert int(np.isfinite(stable.log_weights).sum()) == len(space.assignments)
    assert all(
        probability > 0.0
        for row in stable.marginals().values()
        for probability in row.values()
    )


def test_round_accumulator_commits_correlated_cues_once() -> None:
    space = _base_space()
    cue_one = np.linspace(-2.0, 2.0, len(space.assignments))
    cue_two = np.linspace(1.0, -1.0, len(space.assignments))

    combined = space.copy()
    accumulator = RoundEvidenceAccumulator(
        combined, max_abs_delta=0.5, weight=0.75
    )
    accumulator.add_log_odds(("round", 0), cue_one)
    accumulator.add_log_odds(("round", 0), cue_two)
    assert accumulator.pending_rounds == (("round", 0),)
    assert accumulator.commit(("round", 0)) is True
    assert accumulator.pending_rounds == ()

    expected = space.copy()
    expected.apply_evidence_log_odds(
        cue_one + cue_two, weight=0.75, max_abs_delta=0.5
    )
    assert combined.marginals() == expected.marginals()


# ---------------------------------------------------------------------------
# Vectorized 7-player marginals
# ---------------------------------------------------------------------------


def test_vectorized_2520_world_marginals_match_enumeration_in_under_1ms() -> None:
    space = _seven_space()
    assert len(space.assignments) == 2520
    assert space.label_matrix.shape == (2520, 7)

    expected = _brute_force_marginals(space)
    space.marginals()  # warm the allocation path

    durations: list[float] = []
    actual: dict[str, dict[str, float]] = {}
    for _ in range(5):
        start = time.perf_counter()
        actual = space.marginals()
        durations.append(time.perf_counter() - start)

    assert min(durations) < 0.001
    for entity, label_probs in expected.items():
        assert actual[entity] == pytest.approx(label_probs, abs=1e-12)

    # The vectorized group query must agree with the enumerated sum too.
    good = {"Merlin", "Percival", "Servant"}
    expected_good = {
        entity: sum(probs[label] for label in good)
        for entity, probs in expected.items()
    }
    assert space.group_marginals(good) == pytest.approx(expected_good, abs=1e-12)


# ---------------------------------------------------------------------------
# Partition conditioning and relational reveals
# ---------------------------------------------------------------------------


def _percival_partition(world: dict[str, str]) -> tuple:
    role = world["player_0"]
    if role != "Percival":
        return ("other", role)
    magic = tuple(
        sorted(entity for entity, value in world.items() if value in MAGIC_ROLES)
    )
    return ("percival", magic)


def test_partition_conditioning_resolves_relational_percival_reveal() -> None:
    public = _seven_space()
    partition_ids = [_percival_partition(world) for world in public.assignments]
    posteriors = public.partition_posteriors(partition_ids)

    key = ("percival", ("player_1", "player_2"))
    assert key in posteriors
    focal = posteriors[key]

    # Conditioning on Percival's information set fixes the *relation*
    # {player_1, player_2} = {Merlin, Morgana} while leaving the orientation
    # ambiguous, exactly as a Percival reveal should.
    assert len(focal.assignments) == 24
    assert all(world["player_0"] == "Percival" for world in focal.assignments)
    assert all(
        {
            entity for entity, value in world.items() if value in MAGIC_ROLES
        }
        == {"player_1", "player_2"}
        for world in focal.assignments
    )
    assert focal.prob_entity_label("player_1", {"Merlin"}) == pytest.approx(0.5)
    assert focal.prob_entity_label("player_2", {"Merlin"}) == pytest.approx(0.5)
    for entity in SEVEN_PLAYERS[3:]:
        assert focal.prob_entity_label(entity, {"Merlin"}) == pytest.approx(0.0)

    # A further public reveal ("player_1 is not Merlin") resolves the relation:
    # player_2 must be Merlin and player_1 becomes Morgana.
    resolved = focal.conditioned_on_mask(
        np.asarray(
            [world["player_1"] != "Merlin" for world in focal.assignments],
            dtype=bool,
        )
    )
    assert len(resolved.assignments) < len(focal.assignments)
    assert resolved.prob_entity_label("player_2", {"Merlin"}) == pytest.approx(1.0)
    assert resolved.prob_entity_label("player_1", {"Morgana"}) == pytest.approx(1.0)
    assert resolved.prob_entity_label("player_1", {"Merlin"}) == pytest.approx(0.0)


def test_dual_partition_exposure_uses_the_observer_posterior() -> None:
    public = _seven_space()
    focal = public.conditioned_on_mask(
        np.asarray(
            [
                _percival_partition(world)
                == ("percival", ("player_1", "player_2"))
                for world in public.assignments
            ],
            dtype=bool,
        )
    )
    dual = DualEpistemicSpace(public, focal)

    # A public observer assigns 1/7 to player_1 being Merlin; Percival's
    # partition conditions that to exactly 1/2.
    assert dual.public_exposure("player_1", {"Merlin"}) == pytest.approx(1.0 / 7.0)
    assert dual.focal_exposure("player_1", {"Merlin"}) == pytest.approx(0.5)
    assert dual.partition_exposure(
        _percival_partition,
        "player_1",
        {"Merlin"},
        partition_id=("percival", ("player_1", "player_2")),
    ) == pytest.approx(0.5)

    # Conditioning on the observer's partition also updates relational targets
    # that were not named directly (players 3-6 cannot be Merlin).
    for entity in SEVEN_PLAYERS[3:]:
        assert dual.focal_exposure(entity, {"Merlin"}) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Focal/public index projection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "players, counts, public_size",
    [
        (PLAYERS, ROLE_COUNTS, 60),
        (SEVEN_PLAYERS, SEVEN_COUNTS, 2520),
    ],
)
def test_project_public_log_odds_aligns_focal_indices(
    players: list[str],
    counts: dict[str, int],
    public_size: int,
) -> None:
    public = JointAssignmentSpace.from_label_counts(players, counts)
    assert len(public.assignments) == public_size
    focal = public.conditioned_on_mask(
        [assignment["player_0"] == "Merlin" for assignment in public.assignments]
    )
    dual = DualEpistemicSpace(public, focal)
    assert dual.focal_indices is not None
    assert len(dual.focal_indices) == len(focal.assignments)

    entities = tuple(public.entities)
    public_lookup = {
        tuple(assignment[entity] for entity in entities): index
        for index, assignment in enumerate(public.assignments)
    }
    expected_indices = [
        public_lookup[tuple(assignment[entity] for entity in entities)]
        for assignment in focal.assignments
    ]
    values = np.linspace(-4.0, 6.0, len(public.assignments))
    projected = dual.project_public_log_odds(values, center=False)
    assert np.allclose(projected, values[expected_indices], atol=1e-12)

    centered = dual.project_public_log_odds(values, center=True)
    probabilities = focal._probabilities()
    expected = values[expected_indices].astype(float)
    expected -= float(np.dot(probabilities, expected))
    assert np.allclose(centered, expected, atol=1e-12)
