from __future__ import annotations

from pathlib import Path

from canonarc import (
    CanonArcEngine,
    EntityDelta,
    EpisodeRecord,
    NarrativeToMPreset,
    StepDelta,
    build_extraction_schema,
)
from canonarc.presets.formatting import _order_episodes


def test_same_step_insertion_order_preserved_over_alphabetical_ids() -> None:
    engine = CanonArcEngine(":memory:", preset=NarrativeToMPreset(order_episodes_by="step"))
    engine.commit_step(
        1,
        StepDelta(
            entities=[
                EntityDelta(entity_id="alice", canonical_name="Alice", kind="character"),
                EntityDelta(entity_id="bob", canonical_name="Bob", kind="character"),
            ]
        ),
    )

    # Reverse-alphabetical episode_ids, and ascending salience so score order
    # would also invert chronological order.
    committed = engine.apply_delta(
        2,
        StepDelta(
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
        ),
    )
    assert [ep.seq for ep in committed] == [1, 2, 3]

    # query_episodes should return chronological (step, seq) order
    queried = engine.store.query_episodes(timeline_id="main", cutoff_step=2)
    assert [ep.episode_id for ep in queried] == [
        "ep_z_put_tomato",
        "ep_m_alice_leaves",
        "ep_a_bob_moves_tomato",
    ]

    # Retrieval in score order may scramble same-step episodes, but step ordering
    # in formatting must restore exact insertion order.
    ctx = engine.retrieve_context(
        3,
        text="Where is the tomato?",
        top_k_episodes=10,
    )
    ordered = _order_episodes(ctx.episodes, "step")
    assert [ep.episode_id for ep in ordered] == [
        "ep_z_put_tomato",
        "ep_m_alice_leaves",
        "ep_a_bob_moves_tomato",
    ]

    prompt = engine.preset.format_prompt_context(ctx)
    pos1 = prompt.index("Alice puts the tomato in the basket.")
    pos2 = prompt.index("Alice leaves the kitchen.")
    pos3 = prompt.index("Bob moves the tomato from the basket to the drawer.")
    assert pos1 < pos2 < pos3


def test_same_step_omitted_ids_via_normalize_delta_preserve_extraction_order() -> None:
    engine = CanonArcEngine(":memory:", preset=NarrativeToMPreset(order_episodes_by="step"))
    raw_delta = StepDelta(
        episodes=[
            EpisodeRecord(summary="First event in step 1."),
            EpisodeRecord(summary="Second event in step 1."),
            EpisodeRecord(summary="Third event in step 1."),
            EpisodeRecord(summary="Fourth event in step 1."),
        ]
    )
    norm = engine.normalize_delta(raw_delta, step=1)
    committed = engine.apply_delta(1, norm)
    assert [ep.seq for ep in committed] == [1, 2, 3, 4]

    ctx = engine.retrieve_context(2, text="event", top_k_episodes=10)
    ordered = _order_episodes(ctx.episodes, "step")
    assert [ep.summary for ep in ordered] == [
        "First event in step 1.",
        "Second event in step 1.",
        "Third event in step 1.",
        "Fourth event in step 1.",
    ]


def test_multiple_writes_to_same_step_increment_seq_and_upsert_preserves_seq() -> None:
    engine = CanonArcEngine(":memory:")
    first_batch = engine.apply_delta(
        1,
        StepDelta(
            episodes=[
                EpisodeRecord(episode_id="ep_z", summary="First"),
                EpisodeRecord(episode_id="ep_m", summary="Second"),
            ]
        ),
    )
    second_batch = engine.apply_delta(
        1,
        StepDelta(
            episodes=[
                EpisodeRecord(episode_id="ep_a", summary="Third"),
            ]
        ),
    )
    assert [ep.seq for ep in first_batch] == [1, 2]
    assert [ep.seq for ep in second_batch] == [3]

    # Updating ep_z via INSERT OR REPLACE should keep seq=1
    updated = engine.apply_delta(
        1,
        StepDelta(
            episodes=[
                EpisodeRecord(episode_id="ep_z", summary="First (edited)"),
            ]
        ),
    )
    assert updated[0].seq == 1

    queried = engine.store.query_episodes(timeline_id="main", cutoff_step=1)
    assert [(ep.episode_id, ep.seq, ep.summary) for ep in queried] == [
        ("ep_z", 1, "First (edited)"),
        ("ep_m", 2, "Second"),
        ("ep_a", 3, "Third"),
    ]


def test_export_snapshot_preserves_episode_seq(tmp_path: Path) -> None:
    engine = CanonArcEngine(":memory:")
    engine.apply_delta(
        1,
        StepDelta(
            episodes=[
                EpisodeRecord(episode_id="ep_z", summary="First"),
                EpisodeRecord(episode_id="ep_a", summary="Second"),
            ]
        ),
    )
    snap_path = tmp_path / "snap.db"
    engine.store.export_snapshot(snap_path, timeline_id="main", at_step=1)

    exported = CanonArcEngine(snap_path)
    try:
        queried = exported.store.query_episodes(timeline_id="main", cutoff_step=1)
        assert [(ep.episode_id, ep.seq) for ep in queried] == [("ep_z", 1), ("ep_a", 2)]
    finally:
        exported.close()


def test_build_extraction_schema_strips_seq() -> None:
    schema = build_extraction_schema()
    ep_props = schema["$defs"]["EpisodeRecord"]["properties"]
    assert "seq" not in ep_props
