"""Tests for the canonical speech-act schema and parser."""

from __future__ import annotations

import pytest

from canonarc.analysis import (
    CanonicalSpeechActParser,
    SpeechAct,
    speech_acts_to_commitments,
)


def _parse(text: str) -> list[SpeechAct]:
    return CanonicalSpeechActParser(num_players=5).parse(text, actor_id="player_0")


def _acts(text: str) -> list[SpeechAct]:
    return CanonicalSpeechActParser(num_players=5).parse(text, actor_id="player_0")


def test_tested_rather_than_trusted_parses_as_accusation() -> None:
    for text in (
        "I tested Player 2 rather than trusted them.",
        "Player 2 should be tested rather than trusted.",
        "Player 2 is tested rather than trusted.",
    ):
        acts = _parse(text)
        assert any(
            act.kind == "accuse" and act.targets == ("player_2",) for act in acts
        ), text
        assert not any(act.kind == "endorse" for act in acts), text


def test_two_and_four_is_a_two_player_roster() -> None:
    acts = _parse("I'm leaning toward 2-and-4.")
    rosters = [act for act in acts if act.kind == "intend_include"]
    assert len(rosters) == 1
    assert rosters[0].candidate_target_sets == (("player_2", "player_4"),)
    assert rosters[0].targets == ("player_2", "player_4")


def test_bare_player_reference_does_not_trigger_roster_partition() -> None:
    # A bare name (or a descriptive sentence with no roster verb) must not be
    # turned into an implicit ``intend_include`` partition.
    assert _parse("Player 2") == []
    assert _parse("Player 2 is quiet.") == []
    assert _parse("2-and-4") == []
    for text in ("Player 2", "Player 2 is quiet.", "2-and-4"):
        assert not any(
            act.kind in {"intend_include", "intend_exclude"}
            for act in _parse(text)
        ), text


def test_parser_does_not_invent_targets_for_plain_reference() -> None:
    parser = CanonicalSpeechActParser(num_players=5)
    merged = parser.merge(
        "Player 2 has been quiet.",
        [],
        actor_id="player_0",
    )
    assert merged == []


def test_speech_act_json_coercion_supports_disjunctions_and_action_claims() -> None:
    act = SpeechAct.from_json(
        {
            "kind": "intend_include",
            "targets": [[0, 2], [0, 3]],
            "confidence": 0.8,
        },
        actor_id="player_0",
    )
    assert act.kind == "intend_include"
    assert act.candidate_target_sets == (
        ("player_0", "player_2"),
        ("player_0", "player_3"),
    )
    assert act.targets == ("player_0", "player_2", "player_3")
    assert act.confidence == pytest.approx(0.8)

    action = SpeechAct.from_json(
        {
            "kind": "claim_action_history",
            "actor": 1,
            "action": "reject",
            "scope_ref": "Mission 1",
        }
    )
    assert action.actor_id == "player_1"
    assert action.claimed_actor_id == "player_1"
    assert action.action == "reject"
    assert action.scope_ref == "mission_1"

    clean = SpeechAct.from_json(
        {
            "kind": "claim_proven_clean",
            "mission_id": 2,
            "targets": [0, 2],
        }
    )
    assert clean.kind == "claim_proven_clean"
    assert clean.scope_ref == "mission_2"
    assert clean.targets == ("player_0", "player_2")

    with pytest.raises(ValueError):
        SpeechAct.from_json({"kind": "make_something_up"})


def test_surface_parser_handles_rosters_and_hyphenated_lists() -> None:
    acts = _acts("I propose Players 0, 2, and 3 for the team.")
    roster = next(act for act in acts if act.kind == "intend_include")
    assert roster.candidate_target_sets == (("player_0", "player_2", "player_3"),)

    acts = _acts("I'm leaning toward 2-and-4.")
    roster = next(act for act in acts if act.kind == "intend_include")
    assert roster.candidate_target_sets == (("player_2", "player_4"),)

    acts = _acts("I'd go with myself with 3 or 4.")
    roster = next(act for act in acts if act.kind == "intend_include")
    assert roster.candidate_target_sets == (
        ("player_0", "player_3"),
        ("player_0", "player_4"),
    )

    acts = _acts("Player 2 is not on my team.")
    exclusion = next(act for act in acts if act.kind == "intend_exclude")
    assert exclusion.targets == ("player_2",)


def test_surface_parser_handles_contrast_and_negation() -> None:
    for text in (
        "I tested Player 2 rather than trusted them.",
        "I shouldn't trust Player 2.",
        "I am not convinced by Player 2.",
    ):
        acts = _acts(text)
        assert any(act.kind == "accuse" and act.targets == ("player_2",) for act in acts), text


def test_plain_player_reference_is_not_a_roster_cue() -> None:
    assert _acts("Player 2") == []
    assert _acts("Player 2 is quiet.") == []
    question = _acts("Is Player 2 evil?")
    assert len(question) == 1
    assert question[0].kind == "question"
    assert question[0].targets == ("player_2",)


def test_surface_parser_reads_action_history_and_proven_clean_claims() -> None:
    claims = [act for act in _acts("Player 1 rejected Mission 1.") if act.kind == "claim_action_history"]
    assert len(claims) == 1
    assert claims[0].claimed_actor_id == "player_1"
    assert claims[0].action == "reject"
    assert claims[0].scope_ref == "mission_1"

    voted = [act for act in _acts("Player 1 voted yes on Mission 1.") if act.kind == "claim_action_history"]
    assert voted[0].action == "approve"

    passive = [act for act in _acts("Mission 1 was rejected by Player 1.") if act.kind == "claim_action_history"]
    assert passive[0].claimed_actor_id == "player_1"
    assert passive[0].action == "reject"

    clean = [act for act in _acts("Mission 1 proved Players 0 and 2 clean.") if act.kind == "claim_proven_clean"]
    assert len(clean) == 1
    assert clean[0].scope_ref == "mission_1"
    assert clean[0].targets == ("player_0", "player_2")


def test_parser_merges_structured_disjunction_without_duplicating_surface_act() -> None:
    parser = CanonicalSpeechActParser(num_players=5)
    merged = parser.merge(
        "I propose Players 0 and 2.",
        [
            {
                "kind": "intend_include",
                "targets": [[0, 2], [0, 3]],
                "confidence": 0.7,
            }
        ],
        actor_id="player_0",
    )
    assert len(merged) == 1
    assert merged[0].candidate_target_sets == (
        ("player_0", "player_2"),
        ("player_0", "player_3"),
    )
    assert merged[0].confidence == pytest.approx(0.7)

    payload = {
        "speech_acts": [
            {"kind": "accuse", "targets": [1], "confidence": 0.6},
            {"kind": "question"},
        ]
    }
    parsed = parser.parse_json(payload, actor_id="player_0")
    assert [act.kind for act in parsed] == ["accuse", "question"]
    assert parsed[0].targets == ("player_1",)


def test_speech_acts_bridge_to_contradiction_commitments() -> None:
    acts = [
        SpeechAct(
            kind="intend_include",
            actor_id="player_0",
            candidate_target_sets=(
                ("player_0", "player_2"),
                ("player_0", "player_3"),
            ),
        ),
        SpeechAct(
            kind="claim_proven_clean",
            actor_id="player_0",
            targets=("player_1",),
            scope_ref="mission_1",
        ),
        SpeechAct(
            kind="claim_action_history",
            actor_id="player_0",
            claimed_actor_id="player_1",
            action="reject",
            scope_ref="mission_1",
        ),
        SpeechAct(kind="question", actor_id="player_0", targets=("player_2",)),
    ]
    commitments = speech_acts_to_commitments(acts, step=4, episode_id="ep_speech", scope_key=("mission", 1))
    assert [commitment.kind for commitment in commitments] == [
        "intend_include",
        "endorse",
    ]
    assert commitments[0].candidate_target_sets == (
        frozenset({"player_0", "player_2"}),
        frozenset({"player_0", "player_3"}),
    )
    assert commitments[1].targets == frozenset({"player_1"})
    assert all(
        commitment.actor_id == "player_0" and commitment.step == 4 and commitment.episode_id == "ep_speech"
        for commitment in commitments
    )


def test_bare_without_does_not_turn_roster_phrase_into_exclusion() -> None:
    parser = CanonicalSpeechActParser(num_players=5)
    acts = parser.parse(
        "I'm proposing myself and Player 1 — the two seats that have taken "
        "heat without anchoring a self-serving team.",
        actor_id="player_3",
    )
    rosters = [act for act in acts if act.kind == "intend_include"]
    assert len(rosters) == 1
    assert rosters[0].candidate_target_sets == (("player_1", "player_3"),)
    assert not any(act.kind == "intend_exclude" for act in acts)


def test_without_only_excludes_when_it_governs_a_player_reference() -> None:
    acts = _acts("Without Player 2 we cannot trust this team.")
    exclusion = next(act for act in acts if act.kind == "intend_exclude")
    assert exclusion.targets == ("player_2",)


def test_third_party_roster_description_is_not_speaker_intent() -> None:
    assert _acts("Player 2 pushing to be included.") == []
    acts = _acts(
        "Player 2, proposing yourself after pushing to be included twice is "
        "exactly the pattern you criticized. Put me and Player 1 on this quest "
        "instead — two seats with no self-serving push."
    )
    rosters = [act for act in acts if act.kind == "intend_include"]
    assert len(rosters) == 1
    assert rosters[0].candidate_target_sets == (("player_0", "player_1"),)
