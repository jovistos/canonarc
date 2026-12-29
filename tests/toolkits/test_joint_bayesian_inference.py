from __future__ import annotations

import json
from typing import Any

import pytest

from canonarc import (
    EpisodeRecord,
    EpistemicUpdate,
    StepDelta,
    Timeline,
    World,
)
from canonarc.extractors import TokenUsage
from canonarc.models import EntityDelta
from canonarc.presets import conversational_config
from canonarc.tom import (
    ConstraintSpace,
    GoalInferenceResult,
    SubsetCountConstraint,
    infer_actor_goals,
)

ROLE_COUNTS = {"Merlin": 1, "Servant": 2, "Assassin": 1, "Minion": 1}
GOOD = {"Merlin", "Servant"}
EVIL = {"Assassin", "Minion"}
PLAYERS = [f"player_{index}" for index in range(5)]


class _StubJsonClient:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def call_json_api(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> tuple[str, TokenUsage]:
        self.calls.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        response = self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]
        return json.dumps(response), TokenUsage(prompt_tokens=10, completion_tokens=5)


def _servant_space() -> ConstraintSpace:
    return ConstraintSpace.from_label_counts(
        PLAYERS,
        ROLE_COUNTS,
        pinned_labels={"player_0": {"Servant"}},
    )


def _seed_goal_timeline() -> Timeline:
    world = World(":memory:", policy=conversational_config())
    timeline = world.timeline("main")
    timeline.commit_step(
        1,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="alice",
                    canonical_name="Alice",
                    kind="character",
                    state={"location_id": "room"},
                ),
                EntityDelta(
                    entity_id="bob",
                    canonical_name="Bob",
                    kind="character",
                    state={"location_id": "room"},
                ),
                EntityDelta(
                    entity_id="carol",
                    canonical_name="Carol",
                    kind="character",
                    state={"location_id": "room"},
                ),
            ]
        ),
    )
    timeline.commit_step(
        2,
        delta=StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_bob_takes_key",
                    step=2,
                    predicate="action",
                    summary="Bob pockets the vault key during the tour.",
                    participants={"bob": "actor"},
                    witnesses=["alice", "bob"],
                    location_id="room",
                ),
                EpisodeRecord(
                    episode_id="ep_secret_carol_plan",
                    step=2,
                    predicate="action",
                    summary="SECRET: Carol plans to sell the estate.",
                    participants={"carol": "actor"},
                    witnesses=["carol"],
                    location_id="room",
                ),
                EpisodeRecord(
                    episode_id="ep_bob_studied_map",
                    step=2,
                    predicate="observation",
                    summary="Bob studied the vault floor plan earlier.",
                    participants={"bob": "observer"},
                    witnesses=["alice", "bob"],
                    location_id="room",
                ),
            ]
        ),
    )
    return timeline


# ---------------------------------------------------------------------------
# ConstraintSpace
# ---------------------------------------------------------------------------


def test_from_label_counts_enumerates_and_pins_roles() -> None:
    base = ConstraintSpace.from_label_counts(PLAYERS, ROLE_COUNTS)
    assert len(base.assignments) == 60
    assert base.support_size() == 60

    servant = _servant_space()
    assert len(servant.assignments) == 24
    assert all(world["player_0"] == "Servant" for world in servant.assignments)

    merlin_pins = {
        "player_0": {"Merlin"},
        "player_1": {"Assassin", "Minion"},
        "player_2": {"Assassin", "Minion"},
    }
    merlin = ConstraintSpace.from_label_counts(
        PLAYERS, ROLE_COUNTS, pinned_labels=merlin_pins
    )
    assert len(merlin.assignments) == 2

    evil_pins = {
        "player_0": {"Assassin"},
        "player_1": {"Minion"},
        "player_2": GOOD,
        "player_3": GOOD,
        "player_4": GOOD,
    }
    evil = ConstraintSpace.from_label_counts(
        PLAYERS, ROLE_COUNTS, pinned_labels=evil_pins
    )
    # Self Assassin, teammate Minion, and Merlin among the three Good players.
    assert len(evil.assignments) == 3


def test_exact_marginals_and_pigeonhole_joint_queries() -> None:
    space = _servant_space()
    good = space.group_marginals(GOOD)
    merlin = space.group_marginals({"Merlin"})
    evil = space.group_marginals(EVIL)

    assert sum(good.values()) == pytest.approx(3.0)
    assert sum(merlin.values()) == pytest.approx(1.0)
    assert sum(evil.values()) == pytest.approx(2.0)
    assert good["player_0"] == pytest.approx(1.0)
    assert good["player_1"] == pytest.approx(2.0 / 4.0)

    # Any three players other than the known-good Servant must contain an Evil
    # because only two Good players remain outside player_0.
    others = ["player_1", "player_2", "player_3"]
    assert space.prob_subset_count(others, EVIL, max_count=0) == pytest.approx(0.0)
    assert space.prob_subset_count(others, GOOD, min_count=3) == pytest.approx(0.0)
    # A two-player team chosen from the four unknown players has exact analytic mass.
    assert space.prob_subset_count(
        ["player_1", "player_2"], EVIL, max_count=0
    ) == pytest.approx(1.0 / 6.0)
    assert space.subset_count_bounds(others, EVIL) == (1, 2)


def test_hard_hyperedge_elimination_and_empty_fallback() -> None:
    space = _servant_space()
    before = space.group_marginals(EVIL)
    constraint = SubsetCountConstraint(
        entities=frozenset({"player_1", "player_2"}),
        target_labels=frozenset(EVIL),
        min_count=1,
        reason="failed quest on [1, 2]",
    )
    assert space.add_constraint(constraint) is True
    assert space.support_size() == 20
    assert space.group_marginals(EVIL)["player_1"] >= before["player_1"]
    assert space.group_marginals(EVIL)["player_2"] >= before["player_2"]
    # Global population counts still hold exactly after elimination.
    assert sum(space.group_marginals(EVIL).values()) == pytest.approx(2.0)

    distribution_before = space.group_marginals(GOOD)
    impossible = SubsetCountConstraint(
        entities=frozenset({"player_1", "player_2"}),
        target_labels=frozenset(EVIL),
        min_count=3,
    )
    assert space.add_constraint(impossible) is False
    assert space.conflict_detected is True
    assert space.support_size() == 20
    assert space.group_marginals(GOOD) == pytest.approx(distribution_before)

    with pytest.raises(ValueError):
        space.add_constraint(impossible, allow_empty_fallback=False)


def test_soft_likelihood_floor_prevents_zero_lock() -> None:
    space = _servant_space()
    evil_mass = [sum(1 for e in PLAYERS if w[e] in EVIL) for w in space.assignments]
    # A fully clean quest with two Evil members is unlikely (0.3^2), so weight it
    # down but keep it representable through the likelihood floor.
    likelihoods = [0.3 ** count for count in evil_mass]
    assert space.apply_world_likelihoods(likelihoods) is True
    marginals = space.group_marginals(EVIL)
    assert sum(marginals.values()) == pytest.approx(2.0)
    assert all(0.0 < marginals[f"player_{index}"] < 1.0 for index in range(1, 5))
    # No surviving world was hard-zeroed.
    assert space.support_size() == 24
    assert space.entropy(normalized=False) > 0.0

    # A contradictory likelihood vector (all zero) is clamped by the floor.
    assert space.apply_world_likelihoods([0.0] * 24) is True
    assert space.support_size() == 24


def test_from_assignments_and_entity_likelihoods() -> None:
    space = ConstraintSpace.from_assignments(
        ["a", "b"],
        [
            {"a": "x", "b": "y"},
            {"a": "y", "b": "x"},
        ],
        prior_weights=[3.0, 1.0],
    )
    assert space.marginals()["a"] == pytest.approx({"x": 0.75, "y": 0.25})
    assert space.map_assignment() == {"a": "x", "b": "y"}
    assert space.apply_entity_likelihoods("b", {"x": 0.2, "y": 0.8}) is True
    assert space.marginals()["a"]["x"] == pytest.approx(12.0 / 13.0)


def test_cartesian_product_and_markov_transition_drift() -> None:
    powers = ["FRANCE", "GERMANY", "ITALY"]
    stances = ["cooperative", "defensive", "exploitative"]
    space = ConstraintSpace.from_cartesian_product(
        powers,
        stances,
        pinned_labels={"FRANCE": {"cooperative"}},
    )
    # 1 pinned label for FRANCE * 3 * 3 for GERMANY & ITALY = 9 worlds.
    assert len(space.assignments) == 9
    assert space.marginals()["FRANCE"]["cooperative"] == pytest.approx(1.0)
    assert space.marginals()["GERMANY"]["exploitative"] == pytest.approx(1.0 / 3.0)

    # Concentrate belief on GERMANY being cooperative, then apply Markov stance drift.
    assert space.apply_entity_likelihoods(
        "GERMANY",
        {"cooperative": 0.90, "defensive": 0.05, "exploitative": 0.05},
    )
    coop_before = space.marginals()["GERMANY"]["cooperative"]
    assert coop_before == pytest.approx(0.90)

    assert space.apply_markov_transition(
        drift_rate=0.30,
        stationary_entities={"FRANCE"},
    )
    after = space.marginals()
    # FRANCE stays pinned at cooperative=1.0; GERMANY relaxes toward 1/3 by exact Chapman-Kolmogorov:
    # 0.90 * (1 - 0.30 + 0.10) + 0.10 * 0.10 = 0.90 * 0.80 + 0.01 = 0.73.
    assert after["FRANCE"]["cooperative"] == pytest.approx(1.0)
    assert after["GERMANY"]["cooperative"] == pytest.approx(0.73)
    assert after["GERMANY"]["exploitative"] == pytest.approx(0.135)

    # Custom asymmetric transition mapping (e.g. end-game pivot toward exploitative/demilitarizing).
    assert space.apply_markov_transition(
        entity_transitions={
            "ITALY": {
                "cooperative": {"cooperative": 0.5, "defensive": 0.2, "exploitative": 0.3},
                "defensive": {"cooperative": 0.2, "defensive": 0.5, "exploitative": 0.3},
                "exploitative": {"cooperative": 0.1, "defensive": 0.1, "exploitative": 0.8},
            }
        },
        stationary_entities={"FRANCE", "GERMANY"},
    )
    # Uniform prior [1/3, 1/3, 1/3] multiplied by column [0.3, 0.3, 0.8] -> (0.3+0.3+0.8)/3 = 1.4/3.
    assert space.marginals()["ITALY"]["exploitative"] == pytest.approx(1.4 / 3.0)
    assert space.marginals()["GERMANY"]["cooperative"] == pytest.approx(0.73)



def test_epistemic_writeback_targets_edges_not_entities() -> None:
    space = _servant_space()
    updates = space.to_epistemic_updates(
        "player_0", relation_type="inferred_role", group_labels={"Good": GOOD, "Evil": EVIL}
    )
    assert len(updates) == 4
    assert all(update.target_type == "edge" for update in updates)
    assert all(update.source == "inference" for update in updates)
    assert all(update.scope == "chain" for update in updates)
    assert all(update.observer_chain == ["player_0"] for update in updates)
    keys = {update.target_key for update in updates}
    assert "player_0:inferred_role->player_1" in keys
    assert not any("player_0:inferred_role->player_0" == key for key in keys)
    payload = next(u for u in updates if u.target_key.endswith("player_1")).believed_payload
    assert payload is not None
    assert payload["group_posterior"]["Evil"] == pytest.approx(0.5)
    assert set(payload["label_posterior"]) == set(ROLE_COUNTS)


# ---------------------------------------------------------------------------
# infer_actor_goals
# ---------------------------------------------------------------------------


def test_closed_set_goal_inference_commits_edge_and_hides_secrets() -> None:
    timeline = _seed_goal_timeline()
    client = _StubJsonClient(
        [
            {
                "likelihoods": [
                    {"hypothesis": "Bob wants to steal the vault contents", "likelihood": 0.9},
                    {"hypothesis": "routine behavior / no hidden agenda", "likelihood": 0.1},
                ]
            }
        ]
    )
    result = infer_actor_goals(
        timeline,
        observer_id="alice",
        actor_id="bob",
        client=client,
        candidate_hypotheses=["Bob wants to steal the vault contents"],
        apply=True,
    )
    assert len(client.calls) == 1
    assert result.open_set is False
    assert result.map_hypothesis == "Bob wants to steal the vault contents"
    assert result.posterior["Bob wants to steal the vault contents"] == pytest.approx(0.9)
    assert result.committed is True
    assert len(result.updates) == 1
    update = result.updates[0]
    assert isinstance(update, EpistemicUpdate)
    assert update.target_type == "edge"
    assert update.source == "inference"
    assert update.target_key == "alice:inferred_goal->bob"
    assert update.believed_payload is not None
    assert update.believed_payload["map_hypothesis"] == "Bob wants to steal the vault contents"

    prompt = client.calls[0]["prompt"]
    assert "Bob pockets the vault key" in prompt
    assert "SECRET: Carol plans to sell the estate" not in prompt
    # The nested POV evidence is included when the observer knows Bob knew it.
    assert "Bob studied the vault floor plan earlier" in prompt

    beliefs = timeline.epistemics.resolve_pov(["alice"])
    inferred = [
        belief
        for belief in beliefs
        if belief.target_type == "edge"
        and belief.target_key == "alice:inferred_goal->bob"
        and belief.source == "inference"
    ]
    assert inferred
    assert inferred[0].believed_value["map_hypothesis"] == "Bob wants to steal the vault contents"  # type: ignore[index]


def test_open_set_goal_inference_uses_two_calls_and_null_hypothesis() -> None:
    timeline = _seed_goal_timeline()
    client = _StubJsonClient(
        [
            {"hypotheses": ["Bob is protecting a secret", "Bob is testing Alice"]},
            {
                "likelihoods": [
                    {"hypothesis": "Bob is protecting a secret", "likelihood": 0.8},
                    {"hypothesis": "Bob is testing Alice", "likelihood": 0.2},
                    {"hypothesis": "routine behavior / no hidden agenda", "likelihood": 0.1},
                ]
            },
        ]
    )
    result = infer_actor_goals(
        timeline,
        observer_id="alice",
        actor_id="bob",
        client=client,
        apply=False,
    )
    assert len(client.calls) == 2
    assert result.open_set is True
    assert "routine behavior / no hidden agenda" in result.hypotheses
    assert result.map_hypothesis == "Bob is protecting a secret"
    assert result.committed is False
    assert result.updates
    # apply=False must not record the edge.
    assert not [
        belief
        for belief in timeline.epistemics.resolve_pov(["alice"])
        if belief.target_key == "alice:inferred_goal->bob"
    ]


def test_goal_inference_signature_and_no_evidence() -> None:
    world = World(":memory:", policy=conversational_config())
    timeline = world.timeline("main")
    timeline.commit_step(
        1,
        delta=StepDelta(
            entities=[
                EntityDelta(entity_id="alice", canonical_name="Alice", kind="character"),
                EntityDelta(entity_id="bob", canonical_name="Bob", kind="character"),
            ]
        ),
    )
    client = _StubJsonClient([{"likelihoods": []}])
    result = infer_actor_goals(
        timeline,
        observer_id="alice",
        actor_id="bob",
        client=client,
        candidate_hypotheses=["Bob has a goal"],
    )
    assert isinstance(result, GoalInferenceResult)
    assert result.posterior["Bob has a goal"] == pytest.approx(0.5)
    assert len(client.calls) == 0
