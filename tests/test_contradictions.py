from __future__ import annotations

from canonarc import EpisodeInput, EpisodeRecord, StepDelta, World
from canonarc.analysis import (
    ContradictionDetector,
    ContradictionRecord,
    ConversationalAnalysisService,
    contradictions_to_edge_deltas,
    contradictions_to_epistemic_updates,
    detect_contradictions,
)
from canonarc.models import DirectedEdgeRecord


def _commitment_episode(
    *,
    episode_id: str = "ep_commit",
    step: int = 1,
    metadata: dict | None = None,
) -> EpisodeRecord:
    return EpisodeRecord(
        episode_id=episode_id,
        predicate="statement",
        summary="Player A states a public commitment.",
        step=step,
        metadata=metadata or {},
    )


def _action_episode(
    *,
    episode_id: str = "ep_action",
    step: int = 2,
    predicate: str = "proposal",
    metadata: dict | None = None,
) -> EpisodeRecord:
    return EpisodeRecord(
        episode_id=episode_id,
        predicate=predicate,
        summary="Player A takes a public action.",
        step=step,
        metadata=metadata or {},
    )


def test_commitment_breach_and_disjunctive_guard() -> None:
    commitment = _commitment_episode(
        metadata={
            "actor_id": "char_a",
            "committed_targets": [
                ["char_b", "char_c"],
                ["char_b", "char_d"],
            ],
            "commitment_kind": "intend_include",
            "scope_key": "round-1",
        }
    )
    fulfilled = _action_episode(
        metadata={
            "actor_id": "char_a",
            "selected_targets": ["char_b", "char_d"],
            "scope_key": "round-1",
        }
    )
    assert detect_contradictions([commitment, fulfilled]) == []

    breached = _action_episode(
        episode_id="ep_action_breach",
        metadata={
            "actor_id": "char_a",
            "selected_targets": ["char_b", "char_e"],
            "scope_key": "round-1",
        },
    )
    records = detect_contradictions([commitment, breached])
    assert [record.kind for record in records] == ["commitment_breach"]
    record = records[0]
    assert record.actor_id == "char_a"
    assert record.target_ids == frozenset({"char_b", "char_e"})
    assert record.metadata["commitment_target_sets"] == [
        ["char_b", "char_c"],
        ["char_b", "char_d"],
    ]


def test_endorse_then_oppose() -> None:
    commitment = _commitment_episode(
        metadata={
            "actor_id": "char_a",
            "committed_targets": ["char_b", "char_c"],
            "commitment_kind": "endorse",
            "scope_key": "r1",
        }
    )
    action = _action_episode(
        predicate="team_vote",
        metadata={
            "actor_id": "char_a",
            "opposed_targets": ["char_a", "char_b", "char_c"],
            "action_kind": "team_vote",
            "scope_key": "r1",
        },
    )
    records = detect_contradictions([commitment, action])
    assert [record.kind for record in records] == ["endorse_then_oppose"]
    assert records[0].target_ids == frozenset({"char_a", "char_b", "char_c"})


def test_endorse_then_oppose_requires_full_non_self_team_coverage() -> None:
    """Opposing a larger team that still contains an endorsed player is not a contradiction."""
    commitment = _commitment_episode(
        metadata={
            "actor_id": "player_0",
            "committed_targets": ["player_1"],
            "commitment_kind": "endorse",
            "scope_key": "r1",
        }
    )
    larger_team = _action_episode(
        predicate="team_vote",
        metadata={
            "actor_id": "player_0",
            "opposed_targets": ["player_0", "player_1", "player_4"],
            "action_kind": "team_vote",
            "scope_key": "r1",
        },
    )
    assert detect_contradictions([commitment, larger_team]) == []

    full_endorsement = _commitment_episode(
        episode_id="ep_commit_full",
        metadata={
            "actor_id": "player_0",
            "committed_targets": ["player_1", "player_4"],
            "commitment_kind": "endorse",
            "scope_key": "r2",
        },
    )
    opposing_both = _action_episode(
        episode_id="ep_action_both",
        predicate="team_vote",
        metadata={
            "actor_id": "player_0",
            "opposed_targets": ["player_1", "player_4"],
            "action_kind": "team_vote",
            "scope_key": "r2",
        },
    )
    records = detect_contradictions([full_endorsement, opposing_both])
    assert [record.kind for record in records] == ["endorse_then_oppose"]

    # Self on the ballot is ignored when computing the required coverage set.
    opposing_self_and_both = _action_episode(
        episode_id="ep_action_self_both",
        predicate="team_vote",
        metadata={
            "actor_id": "player_0",
            "opposed_targets": ["player_0", "player_1", "player_4"],
            "action_kind": "team_vote",
            "scope_key": "r2",
        },
    )
    records = detect_contradictions([full_endorsement, opposing_self_and_both])
    assert [record.kind for record in records] == ["endorse_then_oppose"]


def test_endorse_then_oppose_uses_same_scope_positive_union() -> None:
    first = _commitment_episode(
        episode_id="ep_commit_one",
        step=1,
        metadata={
            "actor_id": "player_0",
            "committed_targets": ["player_1"],
            "commitment_kind": "endorse",
            "scope_key": "r1",
        },
    )
    second = _commitment_episode(
        episode_id="ep_commit_two",
        step=2,
        metadata={
            "actor_id": "player_0",
            "committed_targets": ["player_4"],
            "commitment_kind": "endorse",
            "scope_key": "r1",
        },
    )
    action = _action_episode(
        episode_id="ep_action_both",
        step=3,
        predicate="team_vote",
        metadata={
            "actor_id": "player_0",
            "opposed_targets": ["player_0", "player_1", "player_4"],
            "action_kind": "team_vote",
            "scope_key": "r1",
        },
    )
    records = detect_contradictions([first, second, action])
    assert [record.kind for record in records] == ["endorse_then_oppose"]
    assert records[0].target_ids == frozenset(
        {"player_0", "player_1", "player_4"}
    )

    # Only one of the two seats was endorsed, so rejecting the bundle is fine.
    partial = _commitment_episode(
        episode_id="ep_commit_partial",
        step=1,
        metadata={
            "actor_id": "player_0",
            "committed_targets": ["player_1"],
            "commitment_kind": "endorse",
            "scope_key": "r2",
        },
    )
    partial_action = _action_episode(
        episode_id="ep_action_partial",
        step=3,
        predicate="team_vote",
        metadata={
            "actor_id": "player_0",
            "opposed_targets": ["player_0", "player_1", "player_4"],
            "action_kind": "team_vote",
            "scope_key": "r2",
        },
    )
    assert detect_contradictions([partial, partial_action]) == []


def test_intend_exclude_then_support_is_a_contradiction() -> None:
    commitment = _commitment_episode(
        metadata={
            "actor_id": "player_0",
            "committed_targets": ["player_2"],
            "commitment_kind": "intend_exclude",
            "scope_key": "r1",
        }
    )
    action = _action_episode(
        predicate="team_vote",
        metadata={
            "actor_id": "player_0",
            "approved_targets": ["player_2", "player_3"],
            "action_kind": "team_vote",
            "scope_key": "r1",
        },
    )
    records = detect_contradictions([commitment, action])
    assert [record.kind for record in records] == ["accuse_then_support"]
    assert records[0].target_ids == frozenset({"player_2", "player_3"})


def test_team_vote_against_table_suppresses_stance_reversal() -> None:
    edge = DirectedEdgeRecord(
        source_id="player_0",
        target_id="player_1",
        relation_type="facade",
        state={"stated_stance": 0.8},
        prior_state={"stated_stance": -0.8},
        prior_step=2,
        valid_from_step=5,
        reason="public_statement",
    )
    ballot = EpisodeRecord(
        episode_id="ep_team_vote",
        predicate="team_vote",
        summary="Player 1 voted against the approved table team.",
        step=3,
        metadata={
            "team": [0, 1],
            "votes": [1, 0],
            "approved": True,
            "approvers": [0],
            "rejecters": [1],
        },
    )
    assert detect_contradictions([ballot], [edge]) == []


def test_approved_failed_teammate_suppresses_stance_reversal() -> None:
    edge = DirectedEdgeRecord(
        source_id="player_0",
        target_id="player_2",
        relation_type="facade",
        state={"stated_stance": 0.8},
        prior_state={"stated_stance": -0.8},
        prior_step=2,
        valid_from_step=5,
        reason="public_statement",
    )
    vote = EpisodeRecord(
        episode_id="ep_team_vote_approve",
        predicate="team_vote",
        summary="The team was approved; Player 2 voted yes.",
        step=3,
        metadata={
            "team": [0, 1],
            "votes": [1, 1, 1],
            "approved": True,
            "vote_records": [
                {
                    "actor_id": "player_2",
                    "approved_targets": ["player_0", "player_1"],
                    "opposed_targets": [],
                }
            ],
        },
    )
    failed = EpisodeRecord(
        episode_id="ep_failed_quest",
        predicate="quest_outcome",
        summary="The approved team failed.",
        step=4,
        metadata={"team": [0, 1], "success": False, "num_fails": 1},
    )
    assert detect_contradictions([vote, failed], [edge]) == []


def test_accuse_then_support_and_forced_hammer_exemption() -> None:
    commitment = _commitment_episode(
        metadata={
            "actor_id": "char_a",
            "committed_targets": ["char_b"],
            "commitment_kind": "accuse",
            "scope_key": "r2",
        }
    )
    forced_action = _action_episode(
        predicate="team_vote",
        metadata={
            "actor_id": "char_a",
            "approved_targets": ["char_b", "char_c"],
            "action_kind": "team_vote",
            "forced": True,
            "scope_key": "r2",
        },
    )
    assert detect_contradictions([commitment, forced_action]) == []

    normal_action = _action_episode(
        episode_id="ep_action_normal",
        predicate="team_vote",
        metadata={
            "actor_id": "char_a",
            "approved_targets": ["char_b", "char_c"],
            "action_kind": "team_vote",
            "scope_key": "r2",
        },
    )
    records = detect_contradictions([commitment, normal_action])
    assert [record.kind for record in records] == ["accuse_then_support"]


def test_stance_reversal_suppressed_by_intervening_evidence() -> None:
    edge = DirectedEdgeRecord(
        source_id="char_a",
        target_id="char_b",
        relation_type="facade",
        state={"stated_stance": 0.8},
        prior_state={"stated_stance": -0.8},
        prior_step=2,
        valid_from_step=5,
        reason="public_statement",
    )
    records = detect_contradictions([], [edge])
    assert [record.kind for record in records] == ["stance_reversal"]
    assert records[0].target_ids == frozenset({"char_b"})

    intervening = EpisodeRecord(
        episode_id="ep_reveal",
        predicate="revelation",
        summary="New public evidence implicates char_b.",
        step=3,
        metadata={"incriminating_entity_ids": ["char_b"]},
    )
    suppressed = detect_contradictions([intervening], [edge])
    assert suppressed == []

    # An explicit custom predicate has the same suppression contract.
    detector = ContradictionDetector(
        intervening_evidence_predicate=lambda episodes, target, after, before: True
    )
    assert detector.detect([], [edge]) == []


def test_persistence_helpers_aggregate_counts_and_emit_inference_updates() -> None:
    record = ContradictionRecord(
        contradiction_id="contra_one",
        kind="commitment_breach",
        actor_id="char_a",
        target_ids=frozenset({"char_b"}),
        commitment_step=1,
        action_step=3,
        commitment_episode_id="ep_commit",
        action_episode_id="ep_action",
        severity=0.8,
        summary="char_a promised char_b but selected someone else.",
    )
    existing = DirectedEdgeRecord(
        source_id="observer",
        target_id="char_a",
        relation_type="contradiction",
        state={
            "count": 1,
            "cumulative_severity": 0.5,
            "kinds": {"endorse_then_oppose": 1},
            "evidence": ["earlier flip"],
        },
    )
    deltas = contradictions_to_edge_deltas(
        "observer", [record], existing_edges=[existing]
    )
    assert len(deltas) == 1
    delta = deltas[0]
    assert delta.source_id == "observer"
    assert delta.target_id == "char_a"
    assert delta.relation_type == "contradiction"
    assert delta.caused_by_episode_id == "ep_action"
    assert delta.state["count"] == 2
    assert delta.state["cumulative_severity"] == 1.3
    assert delta.state["latest_kind"] == "commitment_breach"
    assert delta.state["evidence"] == [
        "earlier flip",
        "char_a promised char_b but selected someone else.",
    ]

    updates = contradictions_to_epistemic_updates("observer", [record])
    assert len(updates) == 1
    update = updates[0]
    assert update.target_type == "edge"
    assert update.source == "inference"
    assert update.scope == "chain"
    assert update.observer_chain == ["observer"]
    assert update.target_key == "observer:contradiction->char_a"
    assert update.believed_payload is not None
    assert update.believed_payload["count"] == 1


def test_analysis_service_detects_contradictions_on_timeline() -> None:
    world = World(":memory:")
    try:
        timeline = world.timeline("main")
        timeline.commit_step(
            1,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id="ep_commit_service",
                        predicate="statement",
                        summary="A promised to include B.",
                        metadata={
                            "actor_id": "char_a",
                            "committed_targets": ["char_b"],
                            "commitment_kind": "intend_include",
                            "scope_key": "r",
                        },
                    )
                ]
            ),
        )
        timeline.commit_step(
            2,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id="ep_action_service",
                        predicate="proposal",
                        summary="A selected C instead.",
                        metadata={
                            "actor_id": "char_a",
                            "selected_targets": ["char_c"],
                            "scope_key": "r",
                        },
                    )
                ]
            ),
        )
        records = ConversationalAnalysisService(timeline).detect_contradictions()
        assert [record.kind for record in records] == ["commitment_breach"]
        assert records[0].actor_id == "char_a"
    finally:
        world.close()


