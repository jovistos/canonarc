from __future__ import annotations

import pytest

from canonarc import (
    EpisodeInput,
    POVSpec,
    RetrievalQuery,
    SpeculativeTimeline,
    StepDelta,
    VoiceExemplar,
    World,
)
from canonarc.engine import Timeline
from canonarc.models import (
    EdgeDelta,
    EntityDelta,
    EpistemicUpdate,
    POVView,
)
from canonarc.store import TimelineBranchConflictError


def _history_world() -> tuple[World, Timeline]:
    world = World(":memory:")
    tl = world.timeline("main")
    tl.commit_step(
        1,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="alice",
                    canonical_name="Alice",
                    kind="character",
                    state={"location": "hall"},
                ),
                EntityDelta(
                    entity_id="bob",
                    canonical_name="Bob",
                    kind="character",
                    state={"location": "hall"},
                ),
            ],
            edges=[
                EdgeDelta(
                    source_id="alice",
                    target_id="bob",
                    relation_type="stance",
                    state={"trust": 0.5},
                )
            ],
        ),
    )
    tl.commit_step(
        2,
        delta=StepDelta(
            entities=[
                EntityDelta(entity_id="alice", state={"mood": "tense"}),
            ],
            episodes=[
                EpisodeInput(
                    episode_id="ep_secret",
                    predicate="event",
                    summary="Alice hid the iron key in the cellar.",
                    participants={"alice": "actor"},
                    salience=9.0,
                )
            ],
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["alice"],
                    target_type="episode",
                    target_key="ep_secret",
                    source="perception",
                )
            ],
        ),
        exemplars=[
            VoiceExemplar(
                step=2,
                speaker_id="alice",
                addressee_id="bob",
                text="I will not tell anyone where the iron key is hidden, not even you.",
                metadata={"register": "formal"},
                quality_score=9.5,
            )
        ],
    )
    return world, tl


def test_speculative_retrieval_and_write_isolation() -> None:
    world, tl = _history_world()
    spec = tl.speculate(label="branch")
    assert isinstance(spec, SpeculativeTimeline)
    assert spec.info().parent_id == "main"
    assert spec.info().head_step == 2

    ctx = spec.retrieve_context(
        3,
        RetrievalQuery(
            text="Alice and Bob",
            pov=POVSpec.single("alice"),
            top_k_voice=1,
            top_k_episodes=5,
        ),
    )
    assert isinstance(ctx.view, POVView)
    entity_by_id = {entity.entity_id: entity for entity in ctx.entities}
    assert entity_by_id["alice"].state == {"location": "hall", "mood": "tense"}
    assert "bob" in entity_by_id
    assert any(
        edge.source_id == "alice" and edge.target_id == "bob"
        for edge in ctx.active_edges
    )
    assert [episode.episode_id for episode in ctx.episodes] == ["ep_secret"]
    assert [exemplar.speaker_id for exemplar in ctx.voice_exemplars] == ["alice"]

    spec.commit_step(
        3,
        delta=StepDelta(
            entities=[
                EntityDelta(entity_id="alice", state={"mood": "afraid"}),
            ],
            episodes=[
                EpisodeInput(
                    episode_id="ep_spec",
                    predicate="event",
                    summary="Alice found a map beneath the floor.",
                    participants={"alice": "actor"},
                    salience=9.0,
                )
            ],
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["alice"],
                    target_type="episode",
                    target_key="ep_spec",
                    source="perception",
                )
            ],
        ),
    )

    # Parent is untouched; the speculative branch sees the mutation.
    assert tl.info().head_step == 2
    parent_snapshot = tl.snapshot(3)
    assert {e.entity_id: e.state for e in parent_snapshot.entities}["alice"] == {
        "location": "hall",
        "mood": "tense",
    }
    spec_snapshot = spec.snapshot(3)
    assert {e.entity_id: e.state for e in spec_snapshot.entities}["alice"] == {
        "location": "hall",
        "mood": "afraid",
    }

    spec_ctx = spec.retrieve_context(
        4,
        RetrievalQuery(
            text="Alice and Bob",
            pov=POVSpec.single("alice"),
            top_k_episodes=5,
        ),
    )
    spec_episode_ids = {episode.episode_id for episode in spec_ctx.episodes}
    assert {"ep_secret", "ep_spec"} <= spec_episode_ids

    # Epistemic diffing is fully supported on the speculative branch.
    spec_diff = spec.epistemics.diff("alice", "bob", at_step=3)
    assert {
        (gap.target_type, gap.target_key) for gap in spec_diff.gaps
    } >= {("episode", "ep_spec")}
    parent_diff = tl.epistemics.diff("alice", "bob", at_step=3)
    assert all(gap.target_key != "ep_spec" for gap in parent_diff.gaps)

    # Public scope is usable on the speculative branch too.
    public_diff = spec.epistemics.diff("alice", POVSpec.public(), at_step=3)
    assert public_diff.observer_b == "public"
    world.close()


def test_speculative_voice_harvest_stays_isolated() -> None:
    world, tl = _history_world()
    spec = tl.speculate()
    ctx = spec.retrieve_context(
        3,
        RetrievalQuery(text="Alice speaks to Bob", pov=POVSpec.single("alice")),
    )
    result = spec.voice.harvest_utterance(
        "I absolutely refuse to reveal where the ancient iron key is hidden, "
        "and you cannot force me to speak of it.",
        speaker_id="alice",
        addressee_id="bob",
        step=3,
        context=ctx,
    )
    assert len(result.exemplars) == 1
    spec.voice.index(3, result.exemplars)

    from canonarc.voice import VoiceTarget

    assert len(
        spec.voice.rank_for_targets("alice", [VoiceTarget()], at_step=3)
    ) == 2
    assert len(
        tl.voice.rank_for_targets("alice", [VoiceTarget()], at_step=3)
    ) == 1
    world.close()


def test_nested_speculation_promote_and_exception_rollback() -> None:
    world, tl = _history_world()
    spec = tl.speculate()
    spec.commit_step(
        3,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="alice", state={"location": "outer"})]
        ),
    )

    inner = spec.speculate()
    inner.commit_step(
        4,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="alice", state={"location": "inner"})]
        ),
    )
    assert {e.entity_id: e.state for e in inner.snapshot(4).entities}["alice"] == {
        "location": "inner",
        "mood": "tense",
    }
    assert {e.entity_id: e.state for e in spec.snapshot(4).entities}["alice"][
        "location"
    ] == "outer"
    assert {e.entity_id: e.state for e in tl.snapshot(4).entities}["alice"][
        "location"
    ] == "hall"

    inner.promote()
    assert {e.entity_id: e.state for e in spec.snapshot(4).entities}["alice"][
        "location"
    ] == "inner"
    assert {e.entity_id: e.state for e in tl.snapshot(4).entities}["alice"][
        "location"
    ] == "hall"

    spec.promote()
    assert {e.entity_id: e.state for e in tl.snapshot(4).entities}["alice"][
        "location"
    ] == "inner"

    # A raised exception inside a speculative step transaction leaves no state.
    with pytest.raises(RuntimeError), spec.step(5) as tx:
        tx.stage_delta(
            StepDelta(
                entities=[
                    EntityDelta(entity_id="alice", state={"location": "tx"})
                ]
            )
        )
        raise RuntimeError("boom")
    assert {e.entity_id: e.state for e in spec.snapshot(5).entities}["alice"][
        "location"
    ] == "inner"
    assert spec.info().head_step == 4

    # An exception leaving the speculate context discards the overlay entirely.
    with pytest.raises(RuntimeError), tl.speculate() as discarded:
        discarded.commit_step(
            5,
            delta=StepDelta(
                entities=[
                    EntityDelta(entity_id="alice", state={"location": "lost"})
                ]
            ),
        )
        raise RuntimeError("discard me")
    assert tl.info().head_step == 4
    assert {e.entity_id: e.state for e in tl.snapshot(5).entities}["alice"][
        "location"
    ] == "inner"
    world.close()


def test_discard_never_mutates_sqlite_and_persist_creates_child() -> None:
    world, tl = _history_world()
    conn = world.store.conn  # type: ignore[attr-defined]
    changes_before = conn.total_changes

    spec = tl.speculate()
    spec.commit_step(
        3,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="alice", state={"location": "spec"})],
            episodes=[
                EpisodeInput(
                    episode_id="ep_discard",
                    predicate="event",
                    summary="A discarded event.",
                    participants={"alice": "actor"},
                )
            ],
        ),
    )
    spec.discard()
    assert conn.total_changes == changes_before
    assert tl.info().head_step == 2
    assert {e.entity_id: e.state for e in tl.snapshot(3).entities}["alice"] == {
        "location": "hall",
        "mood": "tense",
    }

    persist_spec = tl.speculate()
    persist_spec.commit_step(
        3,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="alice", state={"location": "saved"})],
            episodes=[
                EpisodeInput(
                    episode_id="ep_saved",
                    predicate="event",
                    summary="A saved branch event.",
                    participants={"alice": "actor"},
                )
            ],
        ),
    )
    child = persist_spec.persist("saved_branch", metadata={"source": "phase2"})
    child_info = child.info()
    assert child_info.timeline_id == "saved_branch"
    assert child_info.parent_id == "main"
    assert child_info.fork_step == 2
    assert child_info.head_step == 3
    assert {e.entity_id: e.state for e in child.snapshot(3).entities}["alice"] == {
        "location": "saved",
        "mood": "tense",
    }
    child_episode_ids = {
        episode.episode_id
        for episode in child.snapshot(3, include_episodes=True).episodes
    }
    assert {"ep_secret", "ep_saved"} <= child_episode_ids
    # The original parent still has no speculative writes.
    assert tl.info().head_step == 2
    world.close()


def test_speculative_normal_exit_discards_unless_promoted() -> None:
    world, tl = _history_world()
    try:
        with tl.speculate() as spec:
            spec.commit_step(
                3,
                delta=StepDelta(
                    entities=[EntityDelta(entity_id="alice", state={"mood": "lost"})]
                ),
            )
            assert spec.info().head_step == 3
        assert spec.info().head_step == 2
        assert tl.info().head_step == 2

        with tl.speculate() as promoted:
            promoted.commit_step(
                3,
                delta=StepDelta(
                    entities=[
                        EntityDelta(entity_id="alice", state={"mood": "saved"})
                    ]
                ),
            )
            promoted.promote()
        assert tl.info().head_step == 3
        assert {e.entity_id: e.state for e in tl.snapshot(3).entities}["alice"][
            "mood"
        ] == "saved"
    finally:
        world.close()


def test_promote_rolls_back_only_when_fork_precedes_parent_head_and_needs_force_for_branch_conflict() -> None:
    world, tl = _history_world()
    try:
        # A child branch forked after the speculative fork point would be
        # invalidated by promoting the earlier branch.
        tl.branch(2, "sibling")
        spec = tl.speculate(at_step=1)
        spec.commit_step(
            2,
            delta=StepDelta(
                entities=[EntityDelta(entity_id="alice", state={"mood": "forked"})]
            ),
        )
        with pytest.raises(TimelineBranchConflictError):
            spec.promote()
        assert tl.info().head_step == 2
        assert {e.entity_id: e.state for e in tl.snapshot(2).entities}["alice"][
            "mood"
        ] == "tense"

        spec.promote(force=True)
        assert {e.entity_id: e.state for e in tl.snapshot(2).entities}["alice"][
            "mood"
        ] == "forked"
    finally:
        world.close()
