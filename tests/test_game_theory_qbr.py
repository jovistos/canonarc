"""Non-Avalon generalization contract for the domain-general QBR engine.

This file deliberately implements a complete albeit tiny hidden-role game —
**Mini-Werewolf** (4 players: 1 Seer, 2 Villagers, 1 Wolf) — without importing
or reusing a single line of Avalon game code.  It then exercises the public
``GameMechanicsSpec`` / ``QuantalBestResponseEngine`` surface end to end:

* exact Step-0 information partitions (the Seer privately knows the Wolf);
* QBR planning from those partitions;
* level-2 camouflage: the Wolf mimics the table's public suspicion;
* self-consistent Bayesian observation updates using the same Q function; and
* hard public evidence (a revealed elimination) flowing through the belief
  space via ``hard_constraints``.

If the engine ever leaks social-deduction domain assumptions, these tests fail
even though no Avalon mechanics exist in this file.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pytest

from canonarc.analysis import (
    ActionValuation,
    DualEpistemicSpace,
    GameMechanicsSpec,
    JointAssignmentSpace,
    QuantalBestResponseEngine,
    RoundEvidenceAccumulator,
    SubsetCountConstraint,
    exposure_weight,
)

PLAYERS = ("player_0", "player_1", "player_2", "player_3")
TRUE_WORLD = {
    "player_0": "Villager",
    "player_1": "Villager",
    "player_2": "Seer",
    "player_3": "Wolf",
}
NOMINATION_STATE = {
    "alive": ["player_1", "player_0", "player_2", "player_3"],
    "nominee": "player_0",
}


class MiniWerewolfSpec:
    """A 4-player social deduction game with no Avalon-specific mechanics."""

    def entities(self, config: Any = None) -> tuple[str, ...]:
        return PLAYERS

    def label_counts(self, config: Any = None) -> Mapping[str, int]:
        return {"Seer": 1, "Villager": 2, "Wolf": 1}

    def initial_observation(
        self,
        assignment: Mapping[str, str],
        entity_id: str,
        config: Any = None,
    ) -> Any:
        role = assignment[entity_id]
        if role == "Seer":
            # The Seer's night vision is a relational private reveal: it knows
            # the Wolf's identity but learns nothing else about the layout.
            wolf = next(
                entity
                for entity, value in assignment.items()
                if value == "Wolf"
            )
            return ("Seer", wolf)
        return (role,)

    def hard_constraints(
        self, event: Any, config: Any = None
    ) -> Sequence[SubsetCountConstraint]:
        if str(event.get("predicate", "")) != "elimination":
            return ()
        metadata = event["metadata"]
        target = str(metadata["target"])
        role = str(metadata["role"])
        return (
            SubsetCountConstraint(
                entities=frozenset({target}),
                target_labels=frozenset({role}),
                min_count=1,
                max_count=1,
                reason="eliminated player's role was publicly revealed",
            ),
        )

    def legal_actions(
        self,
        decision_kind: str,
        public_state: Any,
        actor_id: str,
    ) -> Sequence[Any]:
        kind = str(decision_kind)
        state = public_state or {}
        if kind in {"nominate", "nomination"}:
            alive = list(state.get("alive", PLAYERS))
            return tuple(entity for entity in alive if entity != actor_id)
        if kind in {"vote_eliminate", "vote"}:
            return (True, False)
        return ()

    @staticmethod
    def _probabilities(space: JointAssignmentSpace) -> np.ndarray:
        log_weights = np.asarray(space.log_weights, dtype=float)
        finite = np.isfinite(log_weights)
        weights = np.where(
            finite, np.exp(log_weights - float(np.max(log_weights[finite]))), 0.0
        )
        return weights / float(weights.sum())

    def _target_utility(
        self,
        action: Any,
        public_state: Any,
        actor_id: str,
        world_beliefs: JointAssignmentSpace,
    ) -> float:
        target = action
        if isinstance(action, bool):
            target = (public_state or {}).get("nominee")
            if not action or not target:
                return 0.0
        if not isinstance(target, str) or target not in world_beliefs.entities:
            return 0.0
        target_wolf = world_beliefs.entity_label_mask(
            target, ("Wolf",)
        ).astype(float)
        actor_wolf = world_beliefs.entity_label_mask(
            actor_id, ("Wolf",)
        ).astype(float)
        # Good players want to remove the Wolf; the Wolf wants to remove any
        # non-Wolf.  This is a pure hidden-role payoff, not a team label.
        utility = np.where(actor_wolf > 0.5, 1.0 - target_wolf, target_wolf)
        return float(np.dot(self._probabilities(world_beliefs), utility))

    def evaluate_primitive_payoff(
        self,
        decision_kind: str,
        action: Any,
        public_state: Any,
        actor_id: str,
        world_beliefs: JointAssignmentSpace,
        exposure_view: DualEpistemicSpace,
    ) -> ActionValuation:
        del exposure_view
        value = self._target_utility(
            action, public_state, actor_id, world_beliefs
        )
        target = (
            (public_state or {}).get("nominee")
            if isinstance(action, bool)
            else action
        )
        return ActionValuation(
            action=action,
            decision_kind=decision_kind,
            mechanical_value=value,
            total_value=value,
            breakdown={"target": target},
        )

    def actor_secret(
        self,
        actor_id: str,
        public_state: Any,
        space: JointAssignmentSpace,
    ) -> tuple[str, tuple[str, ...]]:
        del public_state, space
        # Every player would rather not be publicly identified as the Wolf.
        return actor_id, ("Wolf",)


def _public_space() -> JointAssignmentSpace:
    spec = MiniWerewolfSpec()
    return JointAssignmentSpace.from_label_counts(
        spec.entities(), spec.label_counts()
    )


def _focal_space(
    public: JointAssignmentSpace,
    actor_id: str,
    world: Mapping[str, str] = TRUE_WORLD,
) -> JointAssignmentSpace:
    spec = MiniWerewolfSpec()
    observation = spec.initial_observation(world, actor_id)
    return public.conditioned_on_mask(
        np.asarray(
            [
                spec.initial_observation(assignment, actor_id) == observation
                for assignment in public.assignments
            ],
            dtype=bool,
        )
    )


def _engine(
    spec: MiniWerewolfSpec,
    *,
    level: int,
    world_beliefs: JointAssignmentSpace,
    exposure_view: DualEpistemicSpace,
) -> QuantalBestResponseEngine:
    return QuantalBestResponseEngine(
        spec,
        None,
        beta=4.0,
        epsilon=0.0,
        level=level,
        world_beliefs=world_beliefs,
        exposure_view=exposure_view,
        exposure_weight=1.0,
    )


# ---------------------------------------------------------------------------
# Contract + planning
# ---------------------------------------------------------------------------


def test_mini_werewolf_spec_satisfies_protocol_without_avalon_code() -> None:
    spec = MiniWerewolfSpec()
    assert isinstance(spec, GameMechanicsSpec)
    assert spec.entities() == PLAYERS
    assert spec.label_counts() == {"Seer": 1, "Villager": 2, "Wolf": 1}

    public = _public_space()
    assert len(public.assignments) == 12

    # Information partitions are genuinely private and relational.
    seer_focal = _focal_space(public, "player_2")
    wolf_focal = _focal_space(public, "player_3")
    villager_focal = _focal_space(public, "player_0")
    assert len(seer_focal.assignments) == 1
    assert seer_focal.prob_entity_label("player_3", {"Wolf"}) == pytest.approx(1.0)
    assert len(wolf_focal.assignments) == 3
    assert len(villager_focal.assignments) == 6



def test_seer_qbr_planning_targets_the_known_wolf() -> None:
    spec = MiniWerewolfSpec()
    public = _public_space()
    seer_focal = _focal_space(public, "player_2")
    dual = DualEpistemicSpace(public, seer_focal)

    for level in (1, 2):
        engine = _engine(
            spec, level=level, world_beliefs=seer_focal, exposure_view=dual
        )
        policy = engine.policy(
            "nominate",
            NOMINATION_STATE,
            "player_2",
            space=seer_focal,
            exposure_view=dual,
        )
        assert policy.ranked()[0].action == "player_3"
        assert policy.probability("player_3") > 0.9
        assert policy.probability("player_3") > policy.probability("player_0")
        assert policy.probability("player_0") < 0.05
        assert engine.choose_action(
            "nominate",
            NOMINATION_STATE,
            "player_2",
            space=seer_focal,
            exposure_view=dual,
        ) == "player_3"

        wolf_value = engine.valuate_action(
            "nominate",
            "player_3",
            NOMINATION_STATE,
            "player_2",
            space=seer_focal,
            exposure_view=dual,
        )
        innocent_value = engine.valuate_action(
            "nominate",
            "player_0",
            NOMINATION_STATE,
            "player_2",
            space=seer_focal,
            exposure_view=dual,
        )
        assert wolf_value.mechanical_value == pytest.approx(1.0)
        assert innocent_value.mechanical_value == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Camouflage
# ---------------------------------------------------------------------------


def test_wolf_level2_camouflage_prefers_publicly_suspected_target() -> None:
    spec = MiniWerewolfSpec()
    public = _public_space()
    # The table has been fed a soft public suspicion that player_0 is the Wolf.
    public.apply_entity_likelihoods(
        "player_0", {"Wolf": 3.0, "Villager": 1.0, "Seer": 1.0}
    )
    assert public.prob_entity_label("player_0", {"Wolf"}) > public.prob_entity_label(
        "player_1", {"Wolf"}
    )

    wolf_focal = _focal_space(public, "player_3")
    dual = DualEpistemicSpace(public, wolf_focal)
    # Put player_1 first in the legal-action order so a level-1 tie is not
    # accidentally broken in favour of player_0.
    state = dict(NOMINATION_STATE)

    level_one = _engine(
        spec, level=1, world_beliefs=wolf_focal, exposure_view=dual
    )
    level_two = _engine(
        spec, level=2, world_beliefs=wolf_focal, exposure_view=dual
    )
    policy_one = level_one.policy(
        "nominate", state, "player_3", space=wolf_focal, exposure_view=dual
    )
    policy_two = level_two.policy(
        "nominate", state, "player_3", space=wolf_focal, exposure_view=dual
    )

    # Mechanically every non-Wolf target is equally good for the Wolf.
    assert {valuation.mechanical_value for valuation in policy_one.valuations} == {
        1.0
    }
    # Level 1 has no cover motive: all three targets tie.
    assert policy_one.probability("player_0") == pytest.approx(1.0 / 3.0)
    assert level_one.choose_action(
        "nominate", state, "player_3", space=wolf_focal, exposure_view=dual
    ) == "player_1"

    # Level 2 adds the exposure rent, so the Wolf nominates the player the
    # table already suspects (player_0), not the clean player_1.
    assert policy_two.probability("player_0") > policy_one.probability("player_0")
    assert level_two.choose_action(
        "nominate", state, "player_3", space=wolf_focal, exposure_view=dual
    ) == "player_0"
    valuations = {valuation.action: valuation for valuation in policy_two.valuations}
    assert valuations["player_0"].exposure_rent > 0.0
    assert valuations["player_0"].total_value > valuations["player_1"].total_value
    assert valuations["player_1"].exposure_rent < 0.0


# ---------------------------------------------------------------------------
# Self-consistent likelihood + Bayesian inference
# ---------------------------------------------------------------------------


def _centered_policy_log_likelihood(
    spec: MiniWerewolfSpec,
    engine: QuantalBestResponseEngine,
    space: JointAssignmentSpace,
    *,
    actor_id: str,
    decision_kind: str,
    action: Any,
    public_state: Any,
) -> np.ndarray:
    """Reference centered log-likelihood built explicitly from QBR policies."""

    probabilities = engine._probabilities(space)
    partitions: dict[Any, list[int]] = defaultdict(list)
    for index, assignment in enumerate(space.assignments):
        key = spec.initial_observation(assignment, actor_id)
        partitions[key].append(index)
    log_likelihood = np.empty(len(space.assignments), dtype=float)
    for indices in partitions.values():
        mask = np.zeros(len(space.assignments), dtype=bool)
        mask[indices] = True
        posterior = space.conditioned_on_mask(mask)
        partition_engine = QuantalBestResponseEngine(
            spec,
            None,
            beta=engine.beta,
            epsilon=engine.epsilon,
            level=1,
            world_beliefs=posterior,
            exposure_view=DualEpistemicSpace(space, posterior),
        )
        distribution = partition_engine.policy(
            decision_kind,
            public_state,
            actor_id,
            space=posterior,
            exposure_view=DualEpistemicSpace(space, posterior),
        )
        probability = max(float(distribution.probability(action)), 1e-4)
        log_likelihood[indices] = np.log(probability)
    return log_likelihood - float(np.dot(probabilities, log_likelihood))


def test_observation_log_odds_is_self_consistent_with_the_shared_q_policy() -> None:
    spec = MiniWerewolfSpec()
    public = _public_space()
    engine = _engine(
        spec,
        level=1,
        world_beliefs=public,
        exposure_view=DualEpistemicSpace(public, public),
    )
    observed = engine.observation_log_odds(
        "player_2",
        "nominate",
        "player_3",
        space=public,
        public_state=NOMINATION_STATE,
    )
    expected = _centered_policy_log_likelihood(
        spec,
        engine,
        public,
        actor_id="player_2",
        decision_kind="nominate",
        action="player_3",
        public_state=NOMINATION_STATE,
    )
    assert observed.shape == (len(public.assignments),)
    assert np.allclose(observed, expected, atol=1e-12)
    assert float(observed.max() - observed.min()) > 1e-6

    # The action the Seer would actually take is strongest in the exact world
    # where player_2 is the Seer and player_3 is the Wolf.
    true_index = public.assignments.index(TRUE_WORLD)
    assert observed[true_index] == pytest.approx(float(observed.max()))

    # Feeding the same observation through the round accumulator is a proper
    # Bayesian update: P(Wolf=player_3) rises, while the space stays intact.
    updated = public.copy()
    accumulator = RoundEvidenceAccumulator(updated)
    before = updated.prob_entity_label("player_3", {"Wolf"})
    engine.observe_action(
        accumulator,
        "day-1",
        "player_2",
        "nominate",
        "player_3",
        space=accumulator.space,
        public_state=NOMINATION_STATE,
    )
    assert accumulator.commit("day-1", space=accumulator.space) is True
    after = updated.prob_entity_label("player_3", {"Wolf"})
    assert after > before
    assert updated.support_size() == public.support_size()
    assert sum(
        updated.marginals()[entity]["Wolf"] for entity in PLAYERS
    ) == pytest.approx(1.0)


def test_bayesian_role_inference_and_hard_revealed_evidence_end_to_end() -> None:
    spec = MiniWerewolfSpec()
    public = _public_space()

    # 1. Soft evidence from a public nomination: the Seer naming the true Wolf
    #    shifts the public posterior toward that Wolf.
    engine = _engine(
        spec,
        level=1,
        world_beliefs=public,
        exposure_view=DualEpistemicSpace(public, public),
    )
    accumulator = RoundEvidenceAccumulator(public.copy())
    engine.observe_action(
        accumulator,
        "day-1",
        "player_2",
        "nominate",
        "player_3",
        space=accumulator.space,
        public_state=NOMINATION_STATE,
    )
    assert accumulator.commit("day-1", space=accumulator.space) is True
    soft = accumulator.space
    assert soft.prob_entity_label("player_3", {"Wolf"}) > 0.25
    assert soft.support_size() == 12

    # 2. Hard public evidence: player_0 is eliminated and revealed as a
    #    Villager.  The exact constraint from the spec removes every world in
    #    which player_0 was the Wolf, without touching the surviving priors.
    villager_constraints = spec.hard_constraints(
        {
            "predicate": "elimination",
            "metadata": {"target": "player_0", "role": "Villager"},
        }
    )
    assert len(villager_constraints) == 1
    for constraint in villager_constraints:
        assert soft.add_constraint(constraint) is True
    assert soft.support_size() == 6
    assert soft.prob_entity_label("player_0", {"Villager"}) == pytest.approx(1.0)
    assert soft.prob_entity_label("player_0", {"Wolf"}) == pytest.approx(0.0)

    # 3. A second revealed elimination pins the Wolf and leaves only the
    #    Seer/Villager assignment of the two remaining players unresolved.
    wolf_constraints = spec.hard_constraints(
        {
            "predicate": "elimination",
            "metadata": {"target": "player_3", "role": "Wolf"},
        }
    )
    for constraint in wolf_constraints:
        assert soft.add_constraint(constraint) is True
    assert soft.support_size() == 2
    assert soft.prob_entity_label("player_3", {"Wolf"}) == pytest.approx(1.0)
    assert soft.prob_entity_label("player_2", {"Seer", "Villager"}) == pytest.approx(
        1.0
    )
    # The remaining ambiguity is exactly the two good roles, and the earlier
    # soft evidence still tilts the Seer assignment toward player_2 (who made
    # the nomination that pointed at the Wolf).
    seer_p2 = soft.prob_entity_label("player_2", {"Seer"})
    seer_p1 = soft.prob_entity_label("player_1", {"Seer"})
    assert seer_p2 + seer_p1 == pytest.approx(1.0)
    assert seer_p2 > 0.5
    assert seer_p1 > 0.0


# ---------------------------------------------------------------------------
# Regression tests for the QBR fix pass
# ---------------------------------------------------------------------------


def test_exposure_weight_tapers_to_zero_at_match_point() -> None:
    assert exposure_weight(0.0) == pytest.approx(1.0)
    assert exposure_weight(1.0) == pytest.approx(0.0)
    assert exposure_weight(0.25) > exposure_weight(0.6) > exposure_weight(1.0)


def test_engine_bind_returns_a_working_shallow_clone() -> None:
    spec = MiniWerewolfSpec()
    public = _public_space()
    focal = _focal_space(public, "player_2")
    dual = DualEpistemicSpace(public, focal)
    engine = _engine(
        spec,
        level=1,
        world_beliefs=public,
        exposure_view=DualEpistemicSpace(public, public),
    )
    clone = engine.bind(world_beliefs=focal, exposure_view=dual)
    assert clone is not engine
    assert clone.world_beliefs is focal
    assert clone.exposure_view is dual
    assert engine.world_beliefs is public


def test_round_accumulator_preview_is_non_mutating_and_matches_commit() -> None:
    space = _public_space()
    accumulator = RoundEvidenceAccumulator(space)
    log_odds = np.zeros(len(space.assignments), dtype=float)
    log_odds[0] = 1.0
    before = space.log_weights.copy()
    accumulator.add_log_odds("round", log_odds)
    preview = accumulator.preview_space()
    assert not np.allclose(preview.log_weights, before)
    assert np.array_equal(space.log_weights, before)
    accumulator.commit("round")
    assert np.allclose(space.log_weights, preview.log_weights)
