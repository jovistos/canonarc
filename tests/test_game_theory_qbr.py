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
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from canonarc.analysis import (
    ActionValuation,
    CollectiveMechanism,
    DualEpistemicSpace,
    GameMechanicsSpec,
    JointAssignmentSpace,
    PolicyDecision,
    QuantalBestResponseEngine,
    RoundEvidenceAccumulator,
    SpeechAct,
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
    beta: float = 4.0,
) -> QuantalBestResponseEngine:
    return QuantalBestResponseEngine(
        spec,
        None,
        beta=beta,
        epsilon=0.0,
        level=level,
        world_beliefs=world_beliefs,
        exposure_view=exposure_view,
        exposure_weight=1.0,
    )


class _CommitteeMiniWerewolfSpec(MiniWerewolfSpec):
    """Mini-Werewolf with a generic same-round approval vote.

    The domain supplies ballots and a cover persona; all committee math stays
    in :mod:`canonarc.analysis.game_theory`.
    """

    def __init__(self, *, committee_enabled: bool = True) -> None:
        self.committee_enabled = committee_enabled

    def legal_actions(
        self,
        decision_kind: str,
        public_state: Any,
        actor_id: str,
    ) -> Sequence[Any]:
        if str(decision_kind) in {"vote_on_team", "vote_eliminate", "vote"}:
            return (True, False)
        return super().legal_actions(decision_kind, public_state, actor_id)

    def collective_mechanism(
        self,
        decision_kind: str,
        action: Any,
        public_state: Any,
        actor_id: str,
    ) -> CollectiveMechanism | None:
        if not self.committee_enabled:
            return None
        kind = str(decision_kind or "").lower()
        if kind in {"nominate", "nomination"}:
            state = dict(public_state or {})
            state["nominee"] = action
            state["team"] = (action,)
            voters = tuple(voter for voter in PLAYERS if voter != actor_id)
            return CollectiveMechanism(
                mode="proposal",
                voters=voters,
                approval_threshold=len(voters) // 2 + 1,
                proposal_state=state,
            )
        if kind in {"vote_on_team", "vote_eliminate", "vote"}:
            return CollectiveMechanism(
                mode="ratification",
                voters=PLAYERS,
                approval_threshold=len(PLAYERS) // 2 + 1,
                forced_approval=bool(
                    (public_state or {}).get("forced_approval", False)
                ),
                proposal_state=public_state,
            )
        return None

    def actor_cover_observation(
        self,
        actor_id: str,
        public_state: Any,
        space: JointAssignmentSpace,
    ) -> Any:
        del public_state, space
        if actor_id == "player_2":  # the Seer pretends to be a Villager
            return ("Villager",)
        return None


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
    # Exposure rent is one-sided: a nomination that lowers public suspicion of
    # the Wolf earns no bonus, while one that raises it is charged.  The Wolf
    # still prefers the publicly suspected target because it avoids the rent.
    assert valuations["player_0"].exposure_rent == pytest.approx(0.0)
    assert valuations["player_0"].exposure_delta < 0.0
    assert valuations["player_1"].total_value < valuations["player_0"].total_value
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


# ---------------------------------------------------------------------------
# Harsanyi common-prior factoring
# ---------------------------------------------------------------------------


def test_wolf_identifies_seer_from_public_prior_inference() -> None:
    spec = MiniWerewolfSpec()
    public = _public_space()
    wolf_focal = _focal_space(public, "player_3")
    dual = DualEpistemicSpace(public, wolf_focal)
    engine = _engine(
        spec, level=1, world_beliefs=wolf_focal, exposure_view=dual
    )
    before = wolf_focal.prob_entity_label("player_2", {"Seer"})
    assert before == pytest.approx(1.0 / 3.0)

    public_accumulator = RoundEvidenceAccumulator(public.copy())
    focal_accumulator = RoundEvidenceAccumulator(wolf_focal.copy())
    engine.observe_dual_action(
        public_accumulator,
        focal_accumulator,
        dual,
        "day-1",
        "player_2",
        "nominate",
        "player_3",
        public_state=NOMINATION_STATE,
    )
    assert focal_accumulator.commit("day-1") is True

    after = focal_accumulator.space.prob_entity_label("player_2", {"Seer"})
    assert after > before
    assert after > 1.0 / 3.0
    # The wolf should also learn that the nominator is more likely the Seer
    # than the remaining Villager candidate.
    assert after > focal_accumulator.space.prob_entity_label(
        "player_0", {"Seer"}
    )


def test_villager_observation_matches_common_prior_bayes() -> None:
    spec = MiniWerewolfSpec()
    public = _public_space()
    villager_focal = _focal_space(public, "player_0")
    dual = DualEpistemicSpace(public, villager_focal)
    engine = _engine(
        spec, level=1, world_beliefs=villager_focal, exposure_view=dual
    )

    observed = engine.observation_log_odds(
        "player_1",
        "nominate",
        "player_0",
        space=villager_focal,
        public_state=NOMINATION_STATE,
    )
    public_raw = engine.observation_log_odds(
        "player_1",
        "nominate",
        "player_0",
        space=public,
        public_state=NOMINATION_STATE,
        center=False,
        actor_prior_space=public,
    )
    expected = dual.project_public_log_odds(public_raw, center=True)
    assert np.allclose(observed, expected, atol=1e-12)

    # The old false-consensus path conditioned the actor on the observer's
    # focal partition, making the actor's accusation far too informative.
    legacy = engine.observation_log_odds(
        "player_1",
        "nominate",
        "player_0",
        space=villager_focal,
        public_state=NOMINATION_STATE,
        actor_prior_space=villager_focal,
    )
    assert not np.allclose(observed, legacy, atol=1e-6)

    common = villager_focal.copy()
    common.apply_evidence_log_odds(observed, center=True)
    collapsed = villager_focal.copy()
    collapsed.apply_evidence_log_odds(legacy, center=True)
    assert common.prob_entity_label("player_1", {"Wolf"}) < 0.6
    assert collapsed.prob_entity_label("player_1", {"Wolf"}) > 0.75


def test_own_action_is_uninformative_to_the_informed_actor() -> None:
    spec = MiniWerewolfSpec()
    public = _public_space()
    wolf_focal = _focal_space(public, "player_3")
    dual = DualEpistemicSpace(public, wolf_focal)
    engine = _engine(
        spec, level=1, world_beliefs=wolf_focal, exposure_view=dual
    )
    vector = engine.observation_log_odds(
        "player_3",
        "nominate",
        "player_0",
        space=wolf_focal,
        public_state=NOMINATION_STATE,
    )
    assert float(vector.max() - vector.min()) < 1e-9


def test_dual_update_preserves_focal_differences_through_public_tanh_cap() -> None:
    spec = MiniWerewolfSpec()
    public = _public_space()
    wolf_focal = _focal_space(public, "player_3")
    dual = DualEpistemicSpace(public, wolf_focal)
    # A steep inverse temperature produces a > 3 nat public shift that the
    # public accumulator's 1.0-nat tanh cap nearly saturates.
    engine = _engine(
        spec,
        level=1,
        world_beliefs=wolf_focal,
        exposure_view=dual,
        beta=8.0,
    )
    public_accumulator = RoundEvidenceAccumulator(public.copy(), max_abs_delta=1.0)
    focal_accumulator = RoundEvidenceAccumulator(wolf_focal.copy(), max_abs_delta=1.0)
    public_vector, focal_vector = engine.observe_dual_action(
        public_accumulator,
        focal_accumulator,
        dual,
        "day-1",
        "player_2",
        "nominate",
        "player_0",
        public_state=NOMINATION_STATE,
    )
    assert focal_vector is not None
    assert float(public_vector.max() - public_vector.min()) > 3.0
    assert float(np.max(np.abs(np.tanh(public_vector)))) > 0.9999

    # The wrong order (cap public then project) crushes the within-focal
    # spread.  Slicing the uncentered public likelihood before focal centering
    # preserves it.
    naive_focal = dual.project_public_log_odds(
        np.tanh(public_vector), center=True
    )
    assert float(focal_vector.max() - focal_vector.min()) > float(
        naive_focal.max() - naive_focal.min()
    )
    committed_focal_spread = float(
        np.tanh(focal_vector).max() - np.tanh(focal_vector).min()
    )
    assert committed_focal_spread > float(naive_focal.max() - naive_focal.min())


# ---------------------------------------------------------------------------
# Committee approval and information mimicry
# ---------------------------------------------------------------------------


def test_proposal_approval_uses_majority_speech_commitments() -> None:
    spec = _CommitteeMiniWerewolfSpec()
    public = _public_space()
    wolf_focal = _focal_space(public, "player_3")
    dual = DualEpistemicSpace(public, wolf_focal)
    commitments = [
        SpeechAct(
            kind="accuse",
            actor_id=voter,
            candidate_target_sets=(("player_1",),),
        )
        for voter in ("player_0", "player_2")
    ]
    state = dict(NOMINATION_STATE)
    state["current_round_speech_acts"] = commitments
    engine = _engine(
        spec,
        level=2,
        world_beliefs=wolf_focal,
        exposure_view=dual,
    )
    policy = engine.policy(
        "nominate",
        state,
        "player_3",
        space=wolf_focal,
        exposure_view=dual,
    )
    valuations = {valuation.action: valuation for valuation in policy.valuations}
    # Two of the three voters have publicly accused player_1.  The endogenous
    # approval prediction must read those table commitments, without any
    # Avalon-specific rule in the engine.
    assert valuations["player_1"].approval_probability < 0.2
    assert valuations["player_1"].approval_probability < valuations[
        "player_0"
    ].approval_probability
    assert valuations["player_1"].approval_probability < valuations[
        "player_2"
    ].approval_probability
    # With equal mechanical payoffs across the three non-self targets, the
    # Wolf proposer avoids the candidate the table has committed against.
    assert policy.ranked()[-1].action == "player_1"


def test_doomed_vote_has_near_zero_pivotality_and_forced_vote_is_certain() -> None:
    spec = _CommitteeMiniWerewolfSpec()
    public = _public_space()
    wolf_focal = _focal_space(public, "player_3")
    dual = DualEpistemicSpace(public, wolf_focal)
    commitments = [
        SpeechAct(
            kind="accuse",
            actor_id=voter,
            candidate_target_sets=(("player_0",),),
        )
        for voter in ("player_0", "player_1", "player_2")
    ]
    base_state = dict(NOMINATION_STATE)
    base_state.update(
        {
            "nominee": "player_0",
            "team": ("player_0",),
            "current_round_speech_acts": commitments,
        }
    )
    engine = QuantalBestResponseEngine(
        spec,
        None,
        beta=4.0,
        epsilon=0.0,
        level=2,
        world_beliefs=wolf_focal,
        exposure_view=dual,
        exposure_weight=1.0,
        breach_cost=50.0,
        committee_beta=20.0,
    )
    doomed = engine.policy(
        "vote_on_team",
        base_state,
        "player_3",
        space=wolf_focal,
        exposure_view=dual,
    )
    by_action = {valuation.action: valuation for valuation in doomed.valuations}
    assert by_action[True].pivotality < 1e-9
    assert by_action[False].pivotality < 1e-9
    assert by_action[True].approval_probability < 1e-6
    # A doomed ballot is decided by the exposition it creates, not by the
    # vanishing chance of changing the outcome.  Rejection reduces public
    # suspicion (so it pays no rent), while approval raises it and is charged.
    assert by_action[False].exposure_delta < 0.0
    assert by_action[False].exposure_rent == pytest.approx(0.0)
    assert by_action[True].exposure_rent < 0.0
    assert by_action[False].total_value > by_action[True].total_value

    forced_state = dict(base_state)
    forced_state["forced_approval"] = True
    forced = engine.policy(
        "vote_on_team",
        forced_state,
        "player_3",
        space=wolf_focal,
        exposure_view=dual,
    )
    for valuation in forced.valuations:
        assert valuation.pivotality == 0.0
        assert valuation.approval_probability == 1.0


def test_seer_mimicry_prefers_the_uninformed_cover_action_and_tapers() -> None:
    spec = _CommitteeMiniWerewolfSpec(committee_enabled=False)
    public = _public_space()
    public.apply_entity_likelihoods(
        "player_0", {"Wolf": 3.0, "Villager": 1.0, "Seer": 1.0}
    )
    seer_focal = _focal_space(public, "player_2")
    dual = DualEpistemicSpace(public, seer_focal)
    for urgency, expected_mimicry in ((0.0, True), (1.0, False)):
        state = dict(NOMINATION_STATE)
        state.update(
            {
                "nominee": "player_0",
                "team": ("player_0",),
                "urgency": urgency,
            }
        )
        engine = QuantalBestResponseEngine(
            spec,
            None,
            beta=4.0,
            epsilon=0.0,
            level=2,
            world_beliefs=seer_focal,
            exposure_view=dual,
            exposure_weight=0.0,
            mimicry_weight=0.5,
            committee_beta=4.0,
        )
        policy = engine.policy(
            "vote_on_team",
            state,
            "player_2",
            space=seer_focal,
            exposure_view=dual,
        )
        by_action = {valuation.action: valuation for valuation in policy.valuations}
        assert by_action[True].mechanical_value == pytest.approx(0.0)
        assert by_action[False].mechanical_value == pytest.approx(0.0)
        if expected_mimicry:
            assert by_action[False].mimicry_penalty > 0.0
            assert by_action[True].mimicry_penalty == pytest.approx(0.0)
            # The Villager cover policy approves the publicly suspected
            # nominee; the Seer's KL penalty must not push them off that
            # action just because the Seer privately knows the nominee is clean.
            assert by_action[True].total_value > by_action[False].total_value
        else:
            assert by_action[True].mimicry_penalty == pytest.approx(0.0)
            assert by_action[False].mimicry_penalty == pytest.approx(0.0)
            assert by_action[True].total_value == pytest.approx(
                by_action[False].total_value
            )


def test_seer_mimicry_never_penalizes_the_cover_mode_action() -> None:
    spec = _CommitteeMiniWerewolfSpec(committee_enabled=False)
    public = _public_space()
    seer_focal = _focal_space(public, "player_2")
    dual = DualEpistemicSpace(public, seer_focal)
    state = dict(NOMINATION_STATE)
    state.update({"nominee": "player_3", "team": ("player_3",), "urgency": 0.0})
    engine = QuantalBestResponseEngine(
        spec,
        None,
        beta=4.0,
        epsilon=0.0,
        level=2,
        world_beliefs=seer_focal,
        exposure_view=dual,
        exposure_weight=0.0,
        mimicry_weight=0.5,
        committee_beta=4.0,
    )
    policy = engine.policy(
        "vote_on_team",
        state,
        "player_2",
        space=seer_focal,
        exposure_view=dual,
    )
    by_action = {valuation.action: valuation for valuation in policy.valuations}
    # The Seer knows player_3 is the Wolf, so its Level-1 approval is sharper
    # than the uninformed Villager cover's.  Approval is still the cover
    # policy's mode, so the Seer must not be taxed for taking the most
    # cover-plausible action.
    assert by_action[True].mimicry_penalty == pytest.approx(0.0)
    assert by_action[False].mimicry_penalty > 0.0


def test_mimicry_penalties_use_likelihood_beta_not_committee_beta() -> None:
    spec = _CommitteeMiniWerewolfSpec(committee_enabled=False)
    public = _public_space()
    public.apply_entity_likelihoods(
        "player_0", {"Wolf": 3.0, "Villager": 1.0, "Seer": 1.0}
    )
    seer_focal = _focal_space(public, "player_2")
    dual = DualEpistemicSpace(public, seer_focal)
    state = dict(NOMINATION_STATE)
    state.update({"nominee": "player_0", "team": ("player_0",)})

    def penalties(
        committee_beta: float, *, likelihood_beta: float | None = None
    ) -> dict[int, float]:
        engine = QuantalBestResponseEngine(
            spec,
            None,
            beta=4.0,
            likelihood_beta=likelihood_beta,
            epsilon=0.0,
            level=2,
            world_beliefs=seer_focal,
            exposure_view=dual,
            exposure_weight=0.0,
            mimicry_weight=0.5,
            committee_beta=committee_beta,
        )
        return engine._mimicry_penalties(
            "vote_on_team",
            (True, False),
            state,
            "player_2",
            seer_focal,
            dual,
        )

    low_committee = penalties(4.0)
    high_committee = penalties(12.0)
    assert low_committee
    assert low_committee[1] > 0.0
    assert high_committee.keys() == low_committee.keys()
    for index, value in low_committee.items():
        assert high_committee[index] == pytest.approx(value)
    # The observer likelihood temperature is what actually drives the cover
    # baseline, so setting it explicitly still changes the penalty.
    sharper_likelihood = penalties(4.0, likelihood_beta=8.0)
    assert sharper_likelihood[1] > low_committee[1]


class _LowPivotalityRatificationSpec(_CommitteeMiniWerewolfSpec):
    """Mini-Werewolf whose ratification threshold makes low pivotality reachable."""

    def collective_mechanism(
        self,
        decision_kind: str,
        action: Any,
        public_state: Any,
        actor_id: str,
    ) -> CollectiveMechanism | None:
        mechanism = super().collective_mechanism(
            decision_kind, action, public_state, actor_id
        )
        if mechanism is not None and mechanism.mode == "ratification":
            return replace(mechanism, approval_threshold=2)
        return mechanism


class _SeatCostMiniWerewolfSpec(_LowPivotalityRatificationSpec):
    """Rejecting an elimination preserves a seat worth 0.3 utility."""

    def _target_utility(
        self,
        action: Any,
        public_state: Any,
        actor_id: str,
        world_beliefs: JointAssignmentSpace,
    ) -> float:
        utility = super()._target_utility(
            action, public_state, actor_id, world_beliefs
        )
        if action is False:
            return utility + 0.3
        return utility


def test_ratification_scales_cover_penalties_by_pivotality() -> None:
    spec = _SeatCostMiniWerewolfSpec(committee_enabled=True)
    public = _public_space()
    public.apply_entity_likelihoods(
        "player_0", {"Wolf": 2.0, "Villager": 1.0, "Seer": 1.0}
    )
    seer_focal = _focal_space(public, "player_2")
    dual = DualEpistemicSpace(public, seer_focal)
    state = dict(NOMINATION_STATE)
    state.update({"nominee": "player_0", "team": ("player_0",)})
    engine = QuantalBestResponseEngine(
        spec,
        None,
        beta=4.0,
        epsilon=0.0,
        level=2,
        world_beliefs=seer_focal,
        exposure_view=dual,
        exposure_weight=0.0,
        mimicry_weight=0.1,
        committee_beta=4.0,
    )
    policy = engine.policy(
        "vote_on_team",
        state,
        "player_2",
        space=seer_focal,
        exposure_view=dual,
    )
    by_action = {valuation.action: valuation for valuation in policy.valuations}
    approve = by_action[True]
    reject = by_action[False]
    # At about 0.26 pivotality the Seer's cover persona prefers Approving a
    # clean nominee, while the Seer knows the nominee is clean and mechanically
    # prefers Rejecting to preserve the seat.
    assert 0.20 < approve.pivotality < 0.32
    assert reject.mechanical_value > approve.mechanical_value
    raw_penalties = engine._mimicry_penalties(
        "vote_on_team",
        (True, False),
        state,
        "player_2",
        seer_focal,
        dual,
    )
    scale = max(
        max(float(engine.epsilon), 0.10), min(1.0, float(approve.pivotality))
    )
    assert reject.mimicry_penalty == pytest.approx(
        raw_penalties[1] * scale
    )
    assert reject.breakdown["cover_pivotal_scale"] == pytest.approx(
        round(scale, 6)
    )
    assert reject.total_value > approve.total_value
    assert policy.ranked()[0].action is False
    # Without the pivotality scaling the raw cover penalty would have made the
    # mechanically dominated Approve ballot win.
    unscaled_reject = reject.mechanical_value - raw_penalties[1]
    assert unscaled_reject < approve.total_value


def test_policy_decision_admissible_valuations_prunes_dominated_actions() -> None:
    valuations = (
        ActionValuation(action="a", total_value=0.55),
        ActionValuation(action="b", total_value=0.51),
        ActionValuation(action="c", total_value=0.40),
    )
    decision = PolicyDecision(
        action="a",
        margin=0.04,
        confident=False,
        ranked_valuations=valuations,
    )
    admissible = decision.admissible_valuations(0.06)
    assert tuple(item.action for item in admissible) == ("a", "b")
    assert decision.admissible_valuations(0.0) == (valuations[0],)
    # A negative budget clamps to zero rather than admitting worse actions.
    assert decision.admissible_valuations(-1.0) == (valuations[0],)
    assert (
        PolicyDecision(
            action="a", margin=0.0, confident=True
        ).admissible_valuations(0.06)
        == ()
    )


def test_admissible_valuations_spread_relative_prunes_worst_option_on_compressed_turn() -> None:
    compressed = tuple(
        ActionValuation(
            action=f"team_{index}",
            total_value=0.586 - 0.030 * index / 9.0,
        )
        for index in range(10)
    )
    decision = PolicyDecision(
        action=compressed[0].action,
        margin=0.003,
        confident=False,
        ranked_valuations=compressed,
    )
    # Spread 0.030 gives a relative budget of 0.25 * 0.030 = 0.0075, well
    # below the fixed 0.06 budget that admitted all ten options.
    admissible = decision.admissible_valuations(
        0.06, relative_regret=0.25, min_regret=0.004
    )
    assert tuple(item.action for item in admissible) == (
        "team_0",
        "team_1",
        "team_2",
    )
    assert len(decision.admissible_valuations(0.06)) == 10

    flat = (
        ActionValuation(action="approve", total_value=0.500),
        ActionValuation(action="reject", total_value=0.498),
    )
    flat_decision = PolicyDecision(
        action="approve",
        margin=0.002,
        confident=False,
        ranked_valuations=flat,
    )
    # A spread at or below the floor is a genuine tie, not a compressed
    # decision, so the absolute budget keeps both options open.
    assert tuple(
        item.action
        for item in flat_decision.admissible_valuations(
            0.06, relative_regret=0.25, min_regret=0.004
        )
    ) == ("approve", "reject")


def test_mimicry_baseline_ignores_actor_self_commitments() -> None:
    spec = _CommitteeMiniWerewolfSpec(committee_enabled=False)
    public = _public_space()
    public.apply_entity_likelihoods(
        "player_0", {"Wolf": 3.0, "Villager": 1.0, "Seer": 1.0}
    )
    seer_focal = _focal_space(public, "player_2")
    dual = DualEpistemicSpace(public, seer_focal)
    base_state = dict(NOMINATION_STATE)
    base_state.update({"nominee": "player_0", "team": ("player_0",), "urgency": 0.0})
    engine = QuantalBestResponseEngine(
        spec,
        None,
        beta=4.0,
        epsilon=0.0,
        level=2,
        world_beliefs=seer_focal,
        exposure_view=dual,
        exposure_weight=0.0,
        mimicry_weight=0.5,
        committee_beta=4.0,
    )
    baseline = engine.policy(
        "vote_on_team",
        base_state,
        "player_2",
        space=seer_focal,
        exposure_view=dual,
    )
    committed_state = dict(base_state)
    committed_state["current_round_speech_acts"] = [
        SpeechAct(
            kind="endorse",
            actor_id="player_2",
            candidate_target_sets=(("player_0",),),
        )
    ]
    committed = engine.policy(
        "vote_on_team",
        committed_state,
        "player_2",
        space=seer_focal,
        exposure_view=dual,
    )
    baseline_penalties = {
        valuation.action: valuation.mimicry_penalty
        for valuation in baseline.valuations
    }
    committed_penalties = {
        valuation.action: valuation.mimicry_penalty
        for valuation in committed.valuations
    }
    assert baseline_penalties == committed_penalties


def test_cover_space_recomputes_from_mutated_public_weights() -> None:
    spec = _CommitteeMiniWerewolfSpec(committee_enabled=False)
    public = _public_space()
    seer_focal = _focal_space(public, "player_2")
    dual = DualEpistemicSpace(public, seer_focal)
    engine = QuantalBestResponseEngine(
        spec,
        None,
        beta=4.0,
        epsilon=0.0,
        level=2,
        world_beliefs=seer_focal,
        exposure_view=dual,
        mimicry_weight=0.5,
        committee_beta=4.0,
    )
    observation = ("Villager",)
    before = engine._cover_space(public, "player_2", observation)
    assert len(before.assignments) < len(public.assignments)
    # Public evidence mutates the common space's log-weights in place.
    public.apply_evidence_log_odds(
        np.linspace(-2.0, 2.0, len(public.assignments)), weight=1.0
    )
    after = engine._cover_space(public, "player_2", observation)
    assert after is not before
    assert not np.allclose(before.log_weights, after.log_weights)
    expected = public.conditioned_on_mask(
        np.asarray(
            [
                spec.initial_observation(assignment, "player_2") == observation
                for assignment in public.assignments
            ],
            dtype=bool,
        )
    )
    assert np.allclose(after.log_weights, expected.log_weights)


def test_direct_valuation_matches_policy_mimicry_penalty() -> None:
    spec = _CommitteeMiniWerewolfSpec(committee_enabled=False)
    public = _public_space()
    public.apply_entity_likelihoods(
        "player_0", {"Wolf": 3.0, "Villager": 1.0, "Seer": 1.0}
    )
    seer_focal = _focal_space(public, "player_2")
    dual = DualEpistemicSpace(public, seer_focal)
    state = dict(NOMINATION_STATE)
    state.update({"nominee": "player_0", "team": ("player_0",), "urgency": 0.0})
    engine = QuantalBestResponseEngine(
        spec,
        None,
        beta=4.0,
        epsilon=0.0,
        level=2,
        world_beliefs=seer_focal,
        exposure_view=dual,
        exposure_weight=0.0,
        mimicry_weight=0.5,
        committee_beta=4.0,
    )
    policy = engine.policy(
        "vote_on_team",
        state,
        "player_2",
        space=seer_focal,
        exposure_view=dual,
    )
    by_action = {valuation.action: valuation for valuation in policy.valuations}
    direct = engine.valuate_action(
        "vote_on_team",
        False,
        state,
        "player_2",
        space=seer_focal,
        exposure_view=dual,
    )
    assert direct.mimicry_penalty > 0.0
    assert direct.mimicry_penalty == pytest.approx(
        by_action[False].mimicry_penalty
    )
    assert direct.total_value == pytest.approx(by_action[False].total_value)


class _SpeechMiniWerewolfSpec(MiniWerewolfSpec):
    """Mini-Werewolf plus a public accuse/endorse speech action."""

    def legal_actions(
        self,
        decision_kind: str,
        public_state: Any,
        actor_id: str,
    ) -> Sequence[Any]:
        if str(decision_kind) == "speech_act":
            return (
                SpeechAct(
                    kind="accuse",
                    actor_id=actor_id,
                    candidate_target_sets=(("player_0",),),
                ),
                SpeechAct(
                    kind="endorse",
                    actor_id=actor_id,
                    candidate_target_sets=(("player_0",),),
                ),
            )
        return super().legal_actions(decision_kind, public_state, actor_id)

    def evaluate_primitive_payoff(
        self,
        decision_kind: str,
        action: Any,
        public_state: Any,
        actor_id: str,
        world_beliefs: JointAssignmentSpace,
        exposure_view: DualEpistemicSpace,
    ) -> ActionValuation:
        if str(decision_kind) == "speech_act":
            target = action.targets[0]
            target_wolf = world_beliefs.entity_label_mask(
                target, ("Wolf",)
            ).astype(float)
            probability = float(
                np.dot(self._probabilities(world_beliefs), target_wolf)
            )
            value = probability if action.kind == "accuse" else 1.0 - probability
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


def test_speech_likelihood_beta_defaults_to_beta_not_mechanical_beta() -> None:
    spec = _SpeechMiniWerewolfSpec()
    public = _public_space()
    focal = _focal_space(public, "player_2")
    dual = DualEpistemicSpace(public, focal)
    act = SpeechAct(
        kind="accuse",
        actor_id="player_2",
        candidate_target_sets=(("player_0",),),
    )
    base = QuantalBestResponseEngine(
        spec,
        None,
        beta=4.0,
        epsilon=0.0,
        level=1,
        world_beliefs=focal,
        exposure_view=dual,
    )
    mechanical_steeper = QuantalBestResponseEngine(
        spec,
        None,
        beta=4.0,
        likelihood_beta=12.0,
        epsilon=0.0,
        level=1,
        world_beliefs=focal,
        exposure_view=dual,
    )
    speech_steeper = QuantalBestResponseEngine(
        spec,
        None,
        beta=4.0,
        likelihood_beta=12.0,
        speech_likelihood_beta=12.0,
        epsilon=0.0,
        level=1,
        world_beliefs=focal,
        exposure_view=dual,
    )
    base_vector = base.observation_log_odds(
        "player_2", "speech_act", act, space=public, center=True
    )
    mechanical_vector = mechanical_steeper.observation_log_odds(
        "player_2", "speech_act", act, space=public, center=True
    )
    speech_vector = speech_steeper.observation_log_odds(
        "player_2", "speech_act", act, space=public, center=True
    )
    assert np.allclose(mechanical_vector, base_vector)
    assert float(speech_vector.max() - speech_vector.min()) > float(
        base_vector.max() - base_vector.min()
    )
    with pytest.raises(ValueError):
        QuantalBestResponseEngine(
            spec,
            None,
            beta=4.0,
            speech_likelihood_beta=0.0,
            world_beliefs=focal,
            exposure_view=dual,
        )


class _OutcomeMiniWerewolfSpec(MiniWerewolfSpec):
    """Mini-Werewolf plus an anonymous outcome with soft likelihoods."""

    def hard_constraints(
        self, event: Any, config: Any = None
    ) -> Sequence[SubsetCountConstraint]:
        if str(event.get("predicate", "")) != "audit":
            return super().hard_constraints(event, config)
        return (
            SubsetCountConstraint(
                entities=frozenset({"player_1", "player_2"}),
                target_labels=frozenset({"Villager"}),
                min_count=1,
            ),
        )

    def outcome_likelihoods(
        self,
        event: Any,
        space: JointAssignmentSpace,
        config: Any = None,
    ) -> np.ndarray | None:
        if str(event.get("predicate", "")) != "audit":
            return None
        return np.where(
            space.entity_label_mask("player_1", ("Wolf",)), 0.9, 0.1
        )


def test_observe_dual_outcome_applies_constraints_and_likelihoods() -> None:
    spec = _OutcomeMiniWerewolfSpec()
    public = _public_space()
    focal = _focal_space(public, "player_0")
    dual = DualEpistemicSpace(public, focal)
    engine = QuantalBestResponseEngine(
        spec,
        None,
        beta=4.0,
        epsilon=0.0,
        level=1,
        world_beliefs=focal,
        exposure_view=dual,
    )
    event = {"predicate": "audit"}
    raw = np.log(
        np.maximum(spec.outcome_likelihoods(event, public), 1e-3)
    )
    expected_public = engine._centered(raw, public)
    expected_focal = dual.project_public_log_odds(raw, center=True)

    public_accumulator = RoundEvidenceAccumulator(public.copy())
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
    # The hard constraint leaves ten public worlds and four focal worlds.
    assert public_accumulator.preview_space().support_size() == 10
    assert focal_accumulator.preview_space().support_size() == 4
    expected_public_space = public.copy()
    for constraint in spec.hard_constraints(event):
        expected_public_space.add_constraint(constraint)
    expected_public_space.apply_evidence_log_odds(
        expected_public, weight=1.0, max_abs_delta=1.0, center=True
    )
    assert np.allclose(
        public_accumulator.preview_space().log_weights,
        expected_public_space.log_weights,
    )


# ---------------------------------------------------------------------------
# Terminal-decision and actor-conditioned secrecy
# ---------------------------------------------------------------------------


class _TerminalMiniWerewolfSpec(_CommitteeMiniWerewolfSpec):
    """Mini-Werewolf whose final guess directly ends the game."""

    def __init__(self) -> None:
        super().__init__(committee_enabled=False)

    def legal_actions(
        self,
        decision_kind: str,
        public_state: Any,
        actor_id: str,
    ) -> Sequence[Any]:
        if str(decision_kind) == "terminal_guess":
            return PLAYERS
        return super().legal_actions(decision_kind, public_state, actor_id)

    def action_has_future_observers(
        self, decision_kind: str, public_state: Any
    ) -> bool:
        return str(decision_kind) != "terminal_guess"

    def action_exposure_delta(
        self,
        decision_kind: str,
        action: Any,
        public_state: Any,
        actor_id: str,
        exposure_view: DualEpistemicSpace,
        world_beliefs: JointAssignmentSpace,
    ) -> float:
        del action, public_state, actor_id, exposure_view, world_beliefs
        return 0.2 if str(decision_kind) == "terminal_guess" else 0.0


def test_terminal_decision_charges_no_cover_or_exposure_rent() -> None:
    spec = _TerminalMiniWerewolfSpec()
    public = _public_space()
    # The table publicly suspects player_0, so a Villager cover would guess
    # player_0 while the informed Seer knows the Wolf is player_3.
    public.apply_entity_likelihoods(
        "player_0", {"Wolf": 3.0, "Villager": 1.0, "Seer": 1.0}
    )
    seer_focal = _focal_space(public, "player_2")
    dual = DualEpistemicSpace(public, seer_focal)
    state = {"terminal": True}
    engine = QuantalBestResponseEngine(
        spec,
        None,
        beta=4.0,
        epsilon=0.0,
        level=2,
        world_beliefs=seer_focal,
        exposure_view=dual,
        exposure_weight=1.0,
        mimicry_weight=0.5,
        committee_beta=4.0,
    )
    assert engine._action_needs_cover("terminal_guess", state) is False
    # The same cover machinery is live for a non-terminal informed action.
    assert engine._action_needs_cover("nominate", NOMINATION_STATE) is True

    decision = engine.decide_or_escalate(
        "terminal_guess",
        state,
        "player_2",
        0.01,
        space=seer_focal,
        exposure_view=dual,
    )
    assert decision.action == "player_3"
    best = decision.ranked_valuations[0]
    assert best.action == "player_3"
    assert best.mimicry_penalty == pytest.approx(0.0)
    assert best.exposure_rent == pytest.approx(0.0)
    assert best.total_value == pytest.approx(best.mechanical_value)
    assert best.mechanical_value == pytest.approx(1.0)


class _CoverScaleMiniWerewolfSpec(_CommitteeMiniWerewolfSpec):
    """Mini-Werewolf with an actor-conditioned cover multiplier."""

    def __init__(self) -> None:
        super().__init__(committee_enabled=False)

    def actor_cover_observation(
        self,
        actor_id: str,
        public_state: Any,
        space: JointAssignmentSpace,
    ) -> Any:
        del public_state, space
        if actor_id in {"player_2", "player_3"}:
            return ("Villager",)
        return None

    def actor_cover_scale(
        self,
        actor_id: str,
        decision_kind: str,
        public_state: Any,
        world_beliefs: JointAssignmentSpace,
        exposure_view: DualEpistemicSpace,
    ) -> float:
        del decision_kind, public_state, world_beliefs, exposure_view
        return 1.0 if actor_id == "player_2" else 0.0

    def action_exposure_delta(
        self,
        decision_kind: str,
        action: Any,
        public_state: Any,
        actor_id: str,
        exposure_view: DualEpistemicSpace,
        world_beliefs: JointAssignmentSpace,
    ) -> float:
        del decision_kind, action, public_state, actor_id
        del exposure_view, world_beliefs
        return 0.15


def _actor_conditioned_valuations(actor_id: str) -> dict[Any, ActionValuation]:
    spec = _CoverScaleMiniWerewolfSpec()
    public = _public_space()
    public.apply_entity_likelihoods(
        "player_0", {"Wolf": 3.0, "Villager": 1.0, "Seer": 1.0}
    )
    focal = _focal_space(public, actor_id)
    dual = DualEpistemicSpace(public, focal)
    state = dict(NOMINATION_STATE)
    state.update(
        {
            "nominee": "player_0",
            "team": ("player_0",),
            "urgency": 0.0,
        }
    )
    engine = QuantalBestResponseEngine(
        spec,
        None,
        beta=4.0,
        epsilon=0.0,
        level=2,
        world_beliefs=focal,
        exposure_view=dual,
        exposure_weight=1.0,
        mimicry_weight=0.5,
        committee_beta=4.0,
    )
    policy = engine.policy(
        "vote_on_team",
        state,
        actor_id,
        space=focal,
        exposure_view=dual,
    )
    return {valuation.action: valuation for valuation in policy.valuations}


def test_actor_cover_scale_conditions_both_exposure_and_mimicry() -> None:
    seer_valuations = _actor_conditioned_valuations("player_2")
    wolf_valuations = _actor_conditioned_valuations("player_3")

    # Same public state and action: scale 1.0 pays exposure rent and mimicry,
    # while scale 0.0 drops both to zero.
    assert seer_valuations[False].exposure_rent == pytest.approx(-0.15)
    assert seer_valuations[False].mimicry_penalty > 0.0
    assert wolf_valuations[False].exposure_rent == pytest.approx(0.0)
    assert wolf_valuations[False].mimicry_penalty == pytest.approx(0.0)


def test_negative_exposure_delta_never_earns_positive_rent() -> None:
    spec = _CommitteeMiniWerewolfSpec(committee_enabled=False)
    public = _public_space()
    seer_focal = _focal_space(public, "player_2")
    dual = DualEpistemicSpace(public, seer_focal)
    state = dict(NOMINATION_STATE)
    state.update({"urgency": 0.0})
    engine = QuantalBestResponseEngine(
        spec,
        None,
        beta=4.0,
        epsilon=0.0,
        level=2,
        world_beliefs=seer_focal,
        exposure_view=dual,
        exposure_weight=1.0,
    )
    policy = engine.policy(
        "nominate",
        state,
        "player_2",
        space=seer_focal,
        exposure_view=dual,
        # legal_actions order for actor player_2: player_1, player_0, player_3
        exposure_deltas={1: -0.15, 2: 0.15},
    )
    by_action = {valuation.action: valuation for valuation in policy.valuations}
    assert by_action["player_0"].exposure_delta == pytest.approx(-0.15)
    assert by_action["player_0"].exposure_rent == pytest.approx(0.0)
    assert by_action["player_3"].exposure_delta == pytest.approx(0.15)
    assert by_action["player_3"].exposure_rent == pytest.approx(-0.15)


def test_counterfactual_outcome_space_applies_hard_and_soft_evidence_without_mutation() -> None:
    spec = _OutcomeMiniWerewolfSpec()
    public = _public_space()
    engine = QuantalBestResponseEngine(
        spec,
        None,
        beta=4.0,
        epsilon=0.0,
        level=1,
        world_beliefs=public,
        exposure_view=DualEpistemicSpace(public, public),
    )
    event = {"predicate": "audit"}
    original_log_weights = public.log_weights.copy()
    original_support = public.support_size()
    original_marginals = public.marginals()

    result = engine.counterfactual_outcome_space(public, event)
    assert result is not public
    assert np.array_equal(public.log_weights, original_log_weights)
    assert public.support_size() == original_support
    assert public.marginals() == original_marginals

    expected = public.copy()
    for constraint in spec.hard_constraints(event):
        expected.add_constraint(constraint)
    expected_likelihoods = spec.outcome_likelihoods(event, expected)
    assert expected_likelihoods is not None
    expected.apply_evidence_log_odds(
        np.log(np.maximum(expected_likelihoods, 1e-3)),
        weight=1.0,
        center=True,
    )
    assert result.support_size() == expected.support_size() == 10
    assert np.allclose(result.log_weights, expected.log_weights)


def test_expected_action_distribution_by_world_matches_per_partition_policies() -> None:
    spec = MiniWerewolfSpec()
    public = _public_space()
    engine = QuantalBestResponseEngine(
        spec,
        None,
        beta=4.0,
        epsilon=0.05,
        level=1,
        world_beliefs=public,
        exposure_view=DualEpistemicSpace(public, public),
    )
    actor = "player_0"
    actions, probabilities = engine.expected_action_distribution_by_world(
        actor,
        "nominate",
        NOMINATION_STATE,
        target_space=public,
        public_space=public,
    )
    assert probabilities.shape == (len(public.assignments), len(actions))
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert set(actions) == {"player_1", "player_2", "player_3"}

    for row, assignment in enumerate(public.assignments):
        observation = spec.initial_observation(assignment, actor)
        mask = np.asarray(
            [
                spec.initial_observation(world, actor) == observation
                for world in public.assignments
            ],
            dtype=bool,
        )
        posterior = public.conditioned_on_mask(mask)
        dual = DualEpistemicSpace(public, posterior)
        policy = engine.policy(
            "nominate",
            NOMINATION_STATE,
            actor,
            space=posterior,
            exposure_view=dual,
            level=1,
            include_exposure=False,
        )
        by_action = {
            action: probability
            for action, probability in zip(
                policy.actions, policy.probabilities
            )
        }
        expected = np.asarray(
            [by_action[action] for action in actions], dtype=float
        )
        assert np.allclose(probabilities[row], expected)
