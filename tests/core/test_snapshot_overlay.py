from __future__ import annotations

from canonarc import EpisodeInput, StepDelta, World
from canonarc.models import EdgeDelta, EntityDelta


def _timeline():
    world = World(":memory:")
    timeline = world.timeline("main")
    timeline.commit_step(
        1,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="player_0",
                    canonical_name="Player 0",
                    kind="character",
                    state={"location_id": "room", "mood": "calm"},
                ),
                EntityDelta(
                    entity_id="player_1",
                    canonical_name="Player 1",
                    kind="character",
                    state={"location_id": "room"},
                ),
            ],
            edges=[
                EdgeDelta(
                    source_id="player_0",
                    target_id="player_1",
                    relation_type="stance",
                    state={"suspicion": 0.4},
                )
            ],
        ),
    )
    return timeline


def test_overlay_forks_apply_delta_in_memory_and_never_touch_sqlite() -> None:
    timeline = _timeline()
    overlay = timeline.overlay(include_edges=True, include_episodes=True)
    assert overlay.step == 1
    assert overlay.edge_state("player_0", "player_1", "stance") == {
        "suspicion": 0.4
    }

    forked = overlay.apply_delta(
        StepDelta(
            entities=[
                EntityDelta(
                    entity_id="player_0",
                    state={"mood": "angry"},
                    merge_state=True,
                )
            ],
            edges=[
                EdgeDelta(
                    source_id="player_0",
                    target_id="player_1",
                    relation_type="stance",
                    state={"suspicion": 0.9},
                )
            ],
            episodes=[
                EpisodeInput(
                    episode_id="ep_b4_rollout",
                    predicate="team_proposal",
                    summary="Hypothetical B4 team proposal.",
                    metadata={"leader": 0, "team": [0, 1]},
                )
            ],
        )
    )

    assert forked.step == 2
    assert overlay.step == 1
    assert overlay.edge_state("player_0", "player_1", "stance") == {
        "suspicion": 0.4
    }
    assert forked.edge_state("player_0", "player_1", "stance") == {
        "suspicion": 0.9
    }
    edge = forked.edges[("player_0", "player_1", "stance")]
    assert edge.prior_state == {"suspicion": 0.4}
    assert edge.prior_step == 1
    assert edge.valid_from_step == 2
    entity = forked.entities["player_0"]
    assert entity.state == {"location_id": "room", "mood": "angry"}
    assert entity.prior_state == {"location_id": "room", "mood": "calm"}
    assert entity.prior_step == 1
    assert forked.episodes_by_predicate("team_proposal")[0].episode_id == (
        "ep_b4_rollout"
    )
    assert forked.episodes_by_predicate("team_proposal")[0].step == 2

    # The real timeline was never mutated by the overlay rollout.
    assert timeline.info().head_step == 1
    assert timeline.snapshot(1).edges[0].state == {"suspicion": 0.4}
    assert [
        episode.episode_id
        for episode in timeline.snapshot(1, include_episodes=True).episodes
    ] == []


def test_overlay_fork_is_isolated_and_to_snapshot_round_trips() -> None:
    timeline = _timeline()
    base = timeline.overlay()
    branch_a = base.fork().apply_delta(
        StepDelta(
            edges=[
                EdgeDelta(
                    source_id="player_0",
                    target_id="player_1",
                    relation_type="stance",
                    state={"suspicion": 0.8},
                )
            ]
        )
    )
    branch_b = base.fork().apply_delta(
        StepDelta(
            edges=[
                EdgeDelta(
                    source_id="player_0",
                    target_id="player_1",
                    relation_type="stance",
                    state={"suspicion": 0.2},
                )
            ]
        )
    )
    assert base.edge_state("player_0", "player_1", "stance") == {
        "suspicion": 0.4
    }
    assert branch_a.edge_state("player_0", "player_1", "stance") == {
        "suspicion": 0.8
    }
    assert branch_b.edge_state("player_0", "player_1", "stance") == {
        "suspicion": 0.2
    }
    snapshot = branch_a.to_snapshot()
    assert snapshot.step == 2
    rebuilt = type(base).from_snapshot(snapshot)
    assert rebuilt.edge_state("player_0", "player_1", "stance") == {
        "suspicion": 0.8
    }
