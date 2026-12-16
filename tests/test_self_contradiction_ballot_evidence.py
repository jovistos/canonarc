"""Tests for public-ballot evidence in the self-contradiction audit rule."""

from __future__ import annotations

from canonarc import EntityRecord, EpisodeRecord
from canonarc.audit import AuditContext, SelfContradictionRule
from canonarc.models import DirectedEdgeRecord


def test_public_ballots_count_as_intervening_evidence_for_the_voter() -> None:
    facade = DirectedEdgeRecord(
        source_id="player_0",
        target_id="player_1",
        relation_type="facade",
        state={"stated_stance": -0.7},
        valid_from_step=1,
    )
    entities = (
        EntityRecord(entity_id="player_0", canonical_name="Player 0"),
        EntityRecord(entity_id="player_1", canonical_name="Player 1"),
    )
    rule = SelfContradictionRule(focal_entity_id="player_0")
    episodes = (
        # Integer ballot array indexed by seat.
        EpisodeRecord(
            episode_id="ep_votes",
            predicate="team_vote",
            summary="The table voted.",
            step=2,
            metadata={"votes": [1, 0]},
            witnesses=["player_0", "player_1"],
        ),
        # Explicit integer approver/rejecter lists.
        EpisodeRecord(
            episode_id="ep_lists",
            predicate="team_vote",
            summary="The table voted.",
            step=2,
            metadata={"approvers": [0], "rejecters": [1]},
            witnesses=["player_0", "player_1"],
        ),
        # Participant marked as a voter.
        EpisodeRecord(
            episode_id="ep_participant",
            predicate="team_vote",
            summary="The table voted.",
            step=2,
            participants={"player_1": "voter"},
            witnesses=["player_0", "player_1"],
        ),
    )
    for episode in episodes:
        ctx = AuditContext(
            timeline_id="main",
            step=3,
            target_text="I now trust Player 1 completely.",
            entities=entities,
            edges=(facade,),
            all_episodes=(episode,),
        )
        assert rule.check(ctx) == [], episode.episode_id

