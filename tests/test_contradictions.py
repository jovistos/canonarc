from __future__ import annotations

from typing import Any

from canonarc import EpisodeInput, StepDelta, World
from canonarc.models import (
    CommitmentRecord,
    DirectedEdgeRecord,
    EdgeDelta,
    EntityDelta,
    ObservedBehavior,
)
from canonarc.tom import ConstraintSpace, ContradictionDetector, ToMService


def _commitment(**overrides: Any) -> CommitmentRecord:
    values: dict[str, Any] = {
        "commitment_id": "commit_1",
        "actor_id": "alice",
        "predicate": "trust",
        "polarity": "affirm",
        "target_ids": ("bob",),
        "step": 1,
        "episode_id": "ep_commit",
    }
    values.update(overrides)
    return CommitmentRecord(**values)


def _behavior(**overrides: Any) -> ObservedBehavior:
    values: dict[str, Any] = {
        "actor_id": "alice",
        "predicate": "vote",
        "polarity": "deny",
        "target_ids": ("bob",),
        "step": 2,
        "episode_id": "ep_behavior",
    }
    values.update(overrides)
    return ObservedBehavior(**values)


def test_commitment_vs_later_behavior_breach() -> None:
    commitment = _commitment()
    behavior = _behavior()
    records = ContradictionDetector().detect([commitment], [behavior])
    assert len(records) == 1
    record = records[0]
    assert record.actor_id == "alice"
    assert record.kind == "commitment_breach"
    assert record.prior_step == 1
    assert record.step == 2
    assert record.target_ids == ("bob",)
    assert record.commitment == commitment
    assert record.behavior == behavior
    assert record.intervening_episode_ids == ()
    assert "commitment" in record.summary

    assert ContradictionDetector().detect(
        [commitment], [_behavior(polarity="affirm")]
    ) == []
    assert ContradictionDetector().detect(
        [commitment], [_behavior(step=0, episode_id="ep_earlier")]
    ) == []
    assert ContradictionDetector().detect(
        [commitment], [_behavior(actor_id="carol")]
    ) == []
    assert ContradictionDetector().detect(
        [commitment], [_behavior(step=1, episode_id="ep_commit")]
    ) == []
    assert ContradictionDetector().detect(
        [commitment], [_behavior(target_ids=("carol",))]
    ) == []


def test_polarity_pairs_and_target_overlap() -> None:
    for commitment_polarity, behavior_polarity in (
        ("affirm", "deny"),
        ("deny", "affirm"),
        ("include", "exclude"),
        ("exclude", "include"),
        ("promise", "deny"),
    ):
        records = ContradictionDetector().detect(
            [_commitment(polarity=commitment_polarity)],
            [_behavior(polarity=behavior_polarity)],
        )
        assert [record.kind for record in records] == ["commitment_breach"]

    records = ContradictionDetector().detect(
        [_commitment(target_ids=("bob", "carol"))],
        [_behavior(target_ids=("bob", "dave"))],
    )
    assert [record.target_ids for record in records] == [("bob",)]

    records = ContradictionDetector(
        require_same_predicate=True
    ).detect(
        [_commitment(predicate="trust")],
        [_behavior(predicate="vote")],
    )
    assert records == []


def test_facade_reversal_from_tier_two_edge() -> None:
    edge = DirectedEdgeRecord(
        source_id="alice",
        target_id="bob",
        relation_type="facade",
        state={"stated_stance": 0.8},
        prior_state={"stated_stance": -0.8},
        prior_step=2,
        valid_from_step=5,
    )
    records = ContradictionDetector().detect([], [], [edge])
    assert [record.kind for record in records] == ["facade_reversal"]
    assert records[0].prior_step == 2
    assert records[0].step == 5
    assert records[0].target_ids == ("bob",)
    assert records[0].commitment is None
    assert records[0].behavior is None

    same_sign = edge.model_copy(
        update={"prior_state": {"stated_stance": 0.2}}
    )
    assert ContradictionDetector().detect([], [], [same_sign]) == []
    below_threshold = edge.model_copy(
        update={"prior_state": {"stated_stance": -0.2}}
    )
    assert (
        ContradictionDetector(flip_threshold=1.2).detect(
            [], [], [below_threshold]
        )
        == []
    )

    polarity_edge = DirectedEdgeRecord(
        source_id="alice",
        target_id="bob",
        relation_type="facade",
        state={"polarity": "affirm"},
        prior_state={"polarity": "deny"},
        prior_step=1,
        valid_from_step=3,
    )
    assert [
        record.kind
        for record in ContradictionDetector().detect([], [], [polarity_edge])
    ] == ["facade_reversal"]


def _seed_timeline() -> World:
    world = World(":memory:")
    timeline = world.timeline("main")
    timeline.commit_step(
        1,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="alice", canonical_name="Alice", kind="character"
                ),
                EntityDelta(
                    entity_id="bob", canonical_name="Bob", kind="character"
                ),
                EntityDelta(
                    entity_id="carol", canonical_name="Carol", kind="character"
                ),
                EntityDelta(
                    entity_id="dave", canonical_name="Dave", kind="character"
                ),
            ],
            episodes=[
                EpisodeInput(
                    episode_id="ep_commit",
                    predicate="statement",
                    summary="Alice promised to support Bob.",
                    participants={"alice": "speaker", "bob": "target"},
                    witnesses=["alice"],
                )
            ],
        ),
    )
    timeline.commit_step(
        2,
        delta=StepDelta(
            episodes=[
                EpisodeInput(
                    episode_id="ep_direct",
                    predicate="revelation",
                    summary="Bob was seen meeting a rival.",
                    participants={"bob": "actor"},
                    witnesses=["alice"],
                ),
                EpisodeInput(
                    episode_id="ep_testimony",
                    predicate="revelation",
                    summary="Carol was seen meeting a stranger.",
                    participants={"carol": "actor"},
                    witnesses=["bob"],
                ),
            ]
        ),
    )
    # Alice never witnessed ep_testimony, but she is told about it.
    timeline.epistemics.record_belief(
        2,
        observer_chain=["alice"],
        target_type="episode",
        target_key="ep_testimony",
        source="testimony",
        believed_payload={"summary": "Bob told Alice about Carol's stranger."},
    )
    return world


def test_pov_grounded_intervening_evidence_suppresses_only_what_actor_knows() -> None:
    world = _seed_timeline()
    try:
        timeline = world.timeline("main")
        service = ToMService(timeline)
        commitments = [
            _commitment(
                commitment_id="commit_bob",
                target_ids=("bob",),
                episode_id="ep_commit",
            ),
            _commitment(
                commitment_id="commit_carol",
                target_ids=("carol",),
                episode_id="ep_commit",
            ),
            _commitment(
                commitment_id="commit_dave",
                target_ids=("dave",),
                episode_id="ep_commit",
            ),
        ]
        behaviors = [
            _behavior(
                target_ids=("bob",), step=4, episode_id="ep_action_bob"
            ),
            _behavior(
                target_ids=("carol",), step=4, episode_id="ep_action_carol"
            ),
            _behavior(
                target_ids=("dave",), step=4, episode_id="ep_action_dave"
            ),
        ]
        records = service.detect_contradictions(
            commitments, behaviors, at_step=4
        )
        # Bob: Alice witnessed ep_direct. Carol: Alice received ep_testimony.
        # Dave: no visible intervening episode, so the breach stands.
        assert [record.target_ids for record in records] == [("dave",)]

        # The same records without a timeline cannot see intervening evidence.
        assert len(
            ContradictionDetector().detect(commitments, behaviors)
        ) == 3
        # The actor's POV, not the omniscient store, determines suppression.
        assert len(timeline.snapshot(4, include_episodes=True).episodes) >= 2
    finally:
        world.close()


def test_tom_service_detects_facade_reversal_on_timeline() -> None:
    world = World(":memory:")
    try:
        timeline = world.timeline("main")
        timeline.commit_step(
            1,
            delta=StepDelta(
                entities=[
                    EntityDelta(
                        entity_id="alice", canonical_name="Alice", kind="character"
                    ),
                    EntityDelta(
                        entity_id="bob", canonical_name="Bob", kind="character"
                    ),
                ]
            ),
        )
        timeline.commit_step(
            2,
            delta=StepDelta(
                edges=[
                    EdgeDelta(
                        source_id="alice",
                        target_id="bob",
                        relation_type="facade",
                        state={"stated_stance": 0.8},
                    )
                ]
            ),
        )
        timeline.commit_step(
            5,
            delta=StepDelta(
                edges=[
                    EdgeDelta(
                        source_id="alice",
                        target_id="bob",
                        relation_type="facade",
                        state={"stated_stance": -0.8},
                    )
                ]
            ),
        )
        records = ToMService(timeline).detect_facade_reversals(at_step=5)
        assert [record.kind for record in records] == ["facade_reversal"]
        assert records[0].actor_id == "alice"
        assert records[0].target_ids == ("bob",)
    finally:
        world.close()


def test_tom_service_writes_constraint_space_edges_to_epistemics() -> None:
    world = World(":memory:")
    try:
        timeline = world.timeline("main")
        timeline.commit_step(
            1,
            delta=StepDelta(
                entities=[
                    EntityDelta(
                        entity_id="alice", canonical_name="Alice", kind="character"
                    ),
                    EntityDelta(
                        entity_id="bob", canonical_name="Bob", kind="character"
                    ),
                ]
            ),
        )
        space = ConstraintSpace.from_label_counts(
            ["alice", "bob"],
            {"loyal": 1, "traitor": 1},
            pinned_labels={"alice": {"loyal"}},
        )
        updates = ToMService(timeline).record_constraint_edges(
            space, "alice", at_step=2
        )
        assert updates
        assert all(update.target_type == "edge" for update in updates)
        beliefs = timeline.epistemics.resolve_pov(["alice"], at_step=2)
        keys = {belief.target_key for belief in beliefs if belief.target_type == "edge"}
        assert "alice:inferred_role->bob" in keys
    finally:
        world.close()
