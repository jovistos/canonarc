"""Tests for the deterministic board/slot and public-ledger fact rule."""

from __future__ import annotations

import json

from canonarc.audit import AuditContext, StateAndLedgerFactRule
from canonarc.models import EntityRecord, EpisodeRecord

PLAYERS = [f"player_{index}" for index in range(5)]
WITNESSES = list(PLAYERS)


def _context(
    text: str,
    *,
    episodes: tuple[EpisodeRecord, ...] = (),
    entities: tuple[EntityRecord, ...] = (),
) -> AuditContext:
    return AuditContext(
        timeline_id="main",
        step=3,
        target_text=text,
        entities=entities,
        episodes=episodes,
        all_episodes=episodes,
    )


def _vote_episode(mission_id: int = 1) -> EpisodeRecord:
    return EpisodeRecord(
        episode_id=f"vote_{mission_id}",
        step=2,
        predicate="team_vote",
        summary="The table voted on the team.",
        witnesses=WITNESSES,
        metadata={
            "mission_id": mission_id,
            "votes": [1, 1, 0, 0, 0],
            "approved": True,
        },
    )


def test_third_seat_claim_on_two_player_team_is_rejected() -> None:
    rule = StateAndLedgerFactRule(
        active_constraints={"team_size": 2, "allow_hidden_pass": True}
    )
    issues = rule.check(_context("We need the third seat filled."))
    assert [issue.code for issue in issues] == ["nonexistent_team_slot"]

    # The same rule still accepts a seat that does exist.
    assert rule.check(_context("We need the second seat filled.")) == []

    # And it rejects a roster that cannot fit the two open seats.
    overfull = rule.check(_context("I propose Players 0, 2, and 3."))
    assert [issue.code for issue in overfull] == ["roster_exceeds_team_size"]


def test_slot_count_uses_board_entity_metadata() -> None:
    board = EntityRecord(
        entity_id="board",
        kind="board",
        canonical_name="Board",
        state={"team_size": 2},
    )
    rule = StateAndLedgerFactRule()
    issues = rule.check(
        _context("The third slot is open.", entities=(board,))
    )
    assert [issue.code for issue in issues] == ["nonexistent_team_slot"]


def test_ballot_history_hallucination_is_rejected() -> None:
    episode = _vote_episode(1)
    rule = StateAndLedgerFactRule(active_constraints={"team_size": 2})

    issues = rule.check(
        _context("Player 1 rejected Mission 1.", episodes=(episode,))
    )
    assert [issue.code for issue in issues] == ["action_history_mismatch"]
    assert issues[0].evidence["recorded_actions"] == ["approve"]

    # Consistent claims and claims about the actual rejecter pass.
    assert rule.check(
        _context("Player 2 rejected Mission 1.", episodes=(episode,))
    ) == []
    assert rule.check(
        _context("Player 1 approved Mission 1.", episodes=(episode,))
    ) == []


def test_structured_speech_act_claims_are_audited_against_ballots() -> None:
    episode = _vote_episode(1)
    text = json.dumps(
        {
            "speech_acts": [
                {
                    "kind": "claim_action_history",
                    "actor": 1,
                    "action": "reject",
                    "scope_ref": "mission_1",
                }
            ]
        }
    )
    issues = StateAndLedgerFactRule().check(
        _context(text, episodes=(episode,))
    )
    assert [issue.code for issue in issues] == ["action_history_mismatch"]


def test_explicit_approver_lists_are_audited() -> None:
    episode = EpisodeRecord(
        episode_id="vote_approvers",
        step=2,
        predicate="team_vote",
        summary="The table voted.",
        witnesses=WITNESSES,
        metadata={
            "mission_id": 3,
            "approvers": [1],
            "rejecters": [0, 2, 3, 4],
            "approved": True,
        },
    )
    issues = StateAndLedgerFactRule().check(
        _context("Player 1 rejected Mission 3.", episodes=(episode,))
    )
    assert [issue.code for issue in issues] == ["action_history_mismatch"]


def test_fact_rule_rejects_nonexistent_slots_and_overfull_rosters() -> None:
    rule = StateAndLedgerFactRule(active_constraints={"team_size": 2})
    issues = rule.check(_context("We need the third seat filled."))
    assert [issue.code for issue in issues] == ["nonexistent_team_slot"]

    assert rule.check(_context("We need the second seat filled.")) == []

    issues = rule.check(_context("I propose Players 0, 2, and 3."))
    assert [issue.code for issue in issues] == ["roster_exceeds_team_size"]

    assert rule.check(_context("I propose Players 0 and 2.")) == []


def test_fact_rule_reads_board_constraints_from_entity_metadata() -> None:
    board = EntityRecord(
        entity_id="board",
        kind="board",
        canonical_name="Board",
        state={"team_size": 2},
    )
    rule = StateAndLedgerFactRule()
    issues = rule.check(_context("The third slot is open.", entities=(board,)))
    assert [issue.code for issue in issues] == ["nonexistent_team_slot"]


def test_fact_rule_rejects_action_history_contradicted_by_public_ballot() -> None:
    rule = StateAndLedgerFactRule(active_constraints={"team_size": 2})
    episode = _vote_episode(1)
    issues = rule.check(_context("Player 1 rejected Mission 1.", episodes=(episode,)))
    assert [issue.code for issue in issues] == ["action_history_mismatch"]
    assert issues[0].evidence["recorded_actions"] == ["approve"]

    assert rule.check(_context("Player 2 rejected Mission 1.", episodes=(episode,))) == []
    assert rule.check(_context("Player 1 approved Mission 1.", episodes=(episode,))) == []


def test_fact_rule_uses_explicit_approver_lists() -> None:
    episode = EpisodeRecord(
        episode_id="vote_approvers",
        step=2,
        predicate="team_vote",
        summary="The table voted.",
        witnesses=WITNESSES,
        metadata={
            "mission_id": 3,
            "approvers": [1],
            "rejecters": [0, 2, 3, 4],
            "approved": True,
        },
    )
    rule = StateAndLedgerFactRule()
    issues = rule.check(_context("Player 1 rejected Mission 3.", episodes=(episode,)))
    assert [issue.code for issue in issues] == ["action_history_mismatch"]


def test_fact_rule_reads_structured_speech_act_json() -> None:
    episode = _vote_episode(1)
    text = json.dumps(
        {
            "speech_acts": [
                {
                    "kind": "claim_action_history",
                    "actor": 1,
                    "action": "reject",
                    "scope_ref": "mission_1",
                }
            ]
        }
    )
    rule = StateAndLedgerFactRule()
    issues = rule.check(_context(text, episodes=(episode,)))
    assert [issue.code for issue in issues] == ["action_history_mismatch"]


def test_fact_rule_clearance_guard_respects_hidden_pass_setting() -> None:
    text = "Mission 1 proved Players 0 and 2 clean."
    context = _context(text, episodes=(_vote_episode(1),))
    without_hidden_pass = StateAndLedgerFactRule(active_constraints={"team_size": 2})
    assert without_hidden_pass.check(context) == []

    with_hidden_pass = StateAndLedgerFactRule(active_constraints={"team_size": 2, "allow_hidden_pass": True})
    issues = with_hidden_pass.check(context)
    assert [issue.code for issue in issues] == ["absolute_clearance_claim"]
    assert "hidden" in issues[0].message.lower()


def test_deterministic_clearance_softener_rewrites_absolute_claims() -> None:
    cases = {
        "Mission 1 proved Players 0 and 2 clean.": "showed Players 0 and 2 delivered a clean result",
        "Quest 2 proved Players 0, 2, and 4 are clean.": "showed Players 0, 2, and 4 delivered a clean result",
        "Confirmed Player 1 is clean.": "supported Player 1 looking clean so far",
        "Two clean quests already cleared Players 0 and 2.": "gave Players 0 and 2 a clean track record",
        "The proven-clean pair [1, 2] should stay.": "clean-so-far pair",
    }
    for text, expected in cases.items():
        softened = StateAndLedgerFactRule.soften_non_deductive_clearance(text)
        assert expected in softened, softened

    # The softened drafts no longer trip the deterministic clearance guard.
    rule = StateAndLedgerFactRule(active_constraints={"team_size": 2, "allow_hidden_pass": True})
    for text in cases:
        softened = StateAndLedgerFactRule.soften_non_deductive_clearance(text)
        issues = rule.check(
            _context(softened, episodes=(_vote_episode(1),))
        )
        assert "absolute_clearance_claim" not in [issue.code for issue in issues]


def test_clearance_softener_leaves_ordinary_discussion_alone() -> None:
    for text in (
        "A clean quest proves little.",
        "I'm clean and proved it on Mission 3.",
        "Two clean quests are the only evidence we have.",
    ):
        assert StateAndLedgerFactRule.soften_non_deductive_clearance(text) == text
