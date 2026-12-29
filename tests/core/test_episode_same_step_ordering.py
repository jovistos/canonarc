from __future__ import annotations

from pathlib import Path

from canonarc import EpisodeRecord, StepDelta, World
from canonarc.engine import RetrievalQuery
from canonarc.models import EntityDelta
from canonarc.presets import NarrativeToMAdapter, narrative_tom_config
from canonarc.presets.formatting import _order_episodes
from canonarc.workflows.extraction import (
    build_extraction_schema,
    normalize_delta_for_timeline,
)


def test_same_step_insertion_order_preserved_over_alphabetical_ids() -> None:
    world = World(":memory:", policy=narrative_tom_config())
    tl = world.timeline("main")
    tl.commit_step(
        1,
        delta=StepDelta(
            entities=[
                EntityDelta(entity_id="alice", canonical_name="Alice", kind="character"),
                EntityDelta(entity_id="bob", canonical_name="Bob", kind="character"),
            ]
        ),
    )

    # Reverse-alphabetical episode_ids, and ascending salience so score order
    # would also invert chronological order.
    committed = tl.commit_step(2, delta=StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_z_put_tomato",
                    predicate="action",
                    summary="Alice puts the tomato in the basket.",
                    participants={"alice": "actor"},
                    witnesses=["bob"],
                    salience=3.0,
                ),
                EpisodeRecord(
                    episode_id="ep_m_alice_leaves",
                    predicate="movement",
                    summary="Alice leaves the kitchen.",
                    participants={"alice": "actor"},
                    witnesses=["bob"],
                    salience=5.0,
                ),
                EpisodeRecord(
                    episode_id="ep_a_bob_moves_tomato",
                    predicate="action",
                    summary="Bob moves the tomato from the basket to the drawer.",
                    participants={"bob": "actor"},
                    witnesses=[],
                    salience=9.0,
                ),
            ]
        ), record_checkpoint=False).episodes
    assert [ep.seq for ep in committed] == [1, 2, 3]

    # query_episodes should return chronological (step, seq) order
    queried = tl.episodes.query(cutoff_step=2)
    assert [ep.episode_id for ep in queried] == [
        "ep_z_put_tomato",
        "ep_m_alice_leaves",
        "ep_a_bob_moves_tomato",
    ]

    # Retrieval in score order may scramble same-step episodes, but step ordering
    # in formatting must restore exact insertion order.
    ctx = tl.retrieve_context(
        3,
        RetrievalQuery(
            text="Where is the tomato?",
            top_k_episodes=10,
        ),
    )
    ordered = _order_episodes(ctx.episodes, "step")
    assert [ep.episode_id for ep in ordered] == [
        "ep_z_put_tomato",
        "ep_m_alice_leaves",
        "ep_a_bob_moves_tomato",
    ]

    prompt = NarrativeToMAdapter(order_episodes_by="step").render(ctx)
    pos1 = prompt.index("Alice puts the tomato in the basket.")
    pos2 = prompt.index("Alice leaves the kitchen.")
    pos3 = prompt.index("Bob moves the tomato from the basket to the drawer.")
    assert pos1 < pos2 < pos3


def test_same_step_omitted_ids_via_normalize_delta_preserve_extraction_order() -> None:
    world = World(":memory:", policy=narrative_tom_config())
    tl = world.timeline("main")
    raw_delta = StepDelta(
        episodes=[
            EpisodeRecord(summary="First event in step 1."),
            EpisodeRecord(summary="Second event in step 1."),
            EpisodeRecord(summary="Third event in step 1."),
            EpisodeRecord(summary="Fourth event in step 1."),
        ]
    )
    norm = normalize_delta_for_timeline(tl, raw_delta, step=1)
    committed = tl.commit_step(1, delta=norm, record_checkpoint=False).episodes
    assert [ep.seq for ep in committed] == [1, 2, 3, 4]

    ctx = tl.retrieve_context(2, RetrievalQuery(text="event", top_k_episodes=10))
    ordered = _order_episodes(ctx.episodes, "step")
    assert [ep.summary for ep in ordered] == [
        "First event in step 1.",
        "Second event in step 1.",
        "Third event in step 1.",
        "Fourth event in step 1.",
    ]


def test_multiple_writes_to_same_step_increment_seq_and_upsert_preserves_seq() -> None:
    world = World(":memory:")
    tl = world.timeline("main")
    first_batch = tl.commit_step(1, delta=StepDelta(
            episodes=[
                EpisodeRecord(episode_id="ep_z", summary="First"),
                EpisodeRecord(episode_id="ep_m", summary="Second"),
            ]
        ), record_checkpoint=False).episodes
    second_batch = tl.commit_step(1, delta=StepDelta(
            episodes=[
                EpisodeRecord(episode_id="ep_a", summary="Third"),
            ]
        ), record_checkpoint=False).episodes
    assert [ep.seq for ep in first_batch] == [1, 2]
    assert [ep.seq for ep in second_batch] == [3]

    # Updating ep_z via INSERT OR REPLACE should keep seq=1
    updated = tl.commit_step(1, delta=StepDelta(
            episodes=[
                EpisodeRecord(episode_id="ep_z", summary="First (edited)"),
            ]
        ), record_checkpoint=False).episodes
    assert updated[0].seq == 1

    queried = tl.episodes.query(cutoff_step=1)
    assert [(ep.episode_id, ep.seq, ep.summary) for ep in queried] == [
        ("ep_z", 1, "First (edited)"),
        ("ep_m", 2, "Second"),
        ("ep_a", 3, "Third"),
    ]


def test_export_snapshot_preserves_episode_seq(tmp_path: Path) -> None:
    world = World(":memory:")
    tl = world.timeline("main")
    tl.commit_step(1, delta=StepDelta(
            episodes=[
                EpisodeRecord(episode_id="ep_z", summary="First"),
                EpisodeRecord(episode_id="ep_a", summary="Second"),
            ]
        ), record_checkpoint=False)
    snap_path = tmp_path / "snap.db"
    tl.export_snapshot(snap_path, at_step=1)

    exported = World(snap_path)
    try:
        queried = exported.timeline("main").episodes.query(cutoff_step=1)
        assert [(ep.episode_id, ep.seq) for ep in queried] == [("ep_z", 1), ("ep_a", 2)]
    finally:
        exported.close()


def test_build_extraction_schema_strips_seq() -> None:
    schema = build_extraction_schema()
    ep_props = schema["$defs"]["EpisodeInput"]["properties"]
    assert "seq" not in ep_props
