from __future__ import annotations

import re

from canonarc import (
    EntityRecord,
    EpisodeInput,
    StepContext,
    StepDelta,
    World,
    WorldPolicy,
)
from canonarc.audit import (
    AuditContext,
    AuditService,
    PrivateEpisodeLeakRule,
    PublicEvidencePlausibilityRule,
)
from canonarc.models import DirectedEdgeRecord, EpisodeRecord, POVView


def _entities() -> tuple[EntityRecord, ...]:
    return (
        EntityRecord(entity_id="char_merlin", canonical_name="Merlin"),
        EntityRecord(entity_id="char_arthur", canonical_name="Arthur"),
        EntityRecord(entity_id="char_gwen", canonical_name="Gwen"),
        EntityRecord(entity_id="char_lancelot", canonical_name="Lancelot"),
    )


def _ctx(
    target_text: str,
    *,
    episodes: tuple[EpisodeRecord, ...] = (),
    all_episodes: tuple[EpisodeRecord, ...] = (),
    edges: tuple[DirectedEdgeRecord, ...] = (),
) -> AuditContext:
    return AuditContext(
        timeline_id="main",
        step=2,
        target_text=target_text,
        entities=_entities(),
        edges=edges,
        episodes=episodes,
        all_episodes=all_episodes,
    )


def _rule(**overrides) -> PublicEvidencePlausibilityRule:
    defaults = {
        "focal_entity_id": "char_merlin",
        "private_adversary_ids": {"char_arthur"},
        "private_ally_ids": {"char_gwen", "char_lancelot"},
    }
    defaults.update(overrides)
    return PublicEvidencePlausibilityRule(**defaults)


def _player_entities() -> tuple[EntityRecord, ...]:
    return tuple(
        EntityRecord(entity_id=f"player_{index}", canonical_name=f"Player {index}")
        for index in range(5)
    )


def _player_patterns(focal_index: int) -> dict[str, tuple[re.Pattern[str], ...]]:
    patterns: dict[str, tuple[re.Pattern[str], ...]] = {}
    for index in range(5):
        patterns[f"player_{index}"] = (
            re.compile(rf"\b(?:player|players|p)\s*{index}\b", re.IGNORECASE),
            re.compile(
                rf"\b{index}\b\s*(?:,|and|or|/|&)\s*\b\d+\b",
                re.IGNORECASE,
            ),
            re.compile(
                rf"\b\d+\b\s*(?:,|and|or|/|&)\s*\b{index}\b",
                re.IGNORECASE,
            ),
            re.compile(rf"\[\s*[^\]]*\b{index}\b[^\]]*\]"),
        )
    patterns[f"player_{focal_index}"] = (
        *patterns[f"player_{focal_index}"],
        re.compile(
            r"\b(?:myself|me|i'm|i\s+am|i'll|i\s+will|i'd|i\s+would|"
            r"my\s+own|and\s+i|i)\b",
            re.IGNORECASE,
        ),
    )
    return patterns


def _player_rule(
    *,
    focal_index: int,
    allies: set[str],
    adversaries: set[str],
    cleared: set[str] | None = None,
) -> PublicEvidencePlausibilityRule:
    cleared_set = frozenset(cleared or ())
    return PublicEvidencePlausibilityRule(
        focal_entity_id=f"player_{focal_index}",
        private_adversary_ids=adversaries,
        private_ally_ids=allies,
        public_clearance_predicate=lambda ctx, entity_id: entity_id in cleared_set,
        extra_entity_patterns=_player_patterns(focal_index),
    )


def test_ungrounded_private_accusation_fires_and_resolves_with_public_evidence() -> None:
    rule = _rule()
    issues = rule.check(_ctx("I suspect Arthur is behind the theft."))
    assert [issue.code for issue in issues] == ["ungrounded_private_accusation"]
    issue = issues[0]
    assert issue.rule_name == "public_evidence_plausibility"
    assert issue.severity == "error"
    assert issue.entity_ids == ["char_arthur"]
    assert "Arthur" in issue.message
    assert "Arthur" in (issue.suggestion or "")

    incriminating = EpisodeRecord(
        episode_id="ep_theft",
        predicate="theft",
        summary="Arthur stole the key.",
        participants={"char_arthur": "culprit"},
        witnesses=["char_gwen", "char_lancelot"],
    )
    resolved = rule.check(
        _ctx("I suspect Arthur is behind the theft.", all_episodes=(incriminating,))
    )
    assert [issue.code for issue in resolved] == []

    third_party = DirectedEdgeRecord(
        source_id="char_gwen",
        target_id="char_arthur",
        relation_type="facade",
        state={"stated_stance": -0.7},
    )
    echoed = rule.check(
        _ctx("I suspect Arthur is behind the theft.", edges=(third_party,))
    )
    assert [issue.code for issue in echoed] == []


def test_negative_episode_predicate_only_incriminates_involved_entities() -> None:
    rule = PublicEvidencePlausibilityRule(
        focal_entity_id="char_merlin",
        private_adversary_ids={"char_arthur", "char_gwen"},
        private_ally_ids={"char_lancelot"},
    )
    theft = EpisodeRecord(
        episode_id="ep_theft",
        predicate="theft",
        summary="Someone stole the key.",
        participants={"char_arthur": "thief"},
        witnesses=["char_merlin", "char_lancelot"],
        metadata={"witnesses": ["char_gwen"]},
    )
    assert rule.check(
        _ctx("I suspect Arthur is behind the theft.", all_episodes=(theft,))
    ) == []
    gwen_issues = rule.check(
        _ctx("I suspect Gwen is behind the theft.", all_episodes=(theft,))
    )
    assert [issue.code for issue in gwen_issues] == ["ungrounded_private_accusation"]

    # Metadata involvement also grounds only the named entity.
    metadata_theft = EpisodeRecord(
        episode_id="ep_theft_meta",
        predicate="theft",
        summary="Someone stole the key.",
        participants={},
        witnesses=["char_merlin", "char_lancelot"],
        metadata={"culprit": "char_arthur"},
    )
    assert rule.check(
        _ctx("I suspect Arthur is behind the theft.", all_episodes=(metadata_theft,))
    ) == []
    meta_issues = rule.check(
        _ctx("I suspect Gwen is behind the theft.", all_episodes=(metadata_theft,))
    )
    assert [issue.code for issue in meta_issues] == [
        "ungrounded_private_accusation"
    ]


def test_public_evidence_plausibility_negation_and_question_guards() -> None:
    rule = _rule()
    safe_texts = [
        "I have no reason to suspect Arthur yet.",
        "I don't think Arthur is guilty.",
        "Is Arthur involved in the theft?",
        "Arthur might not be guilty.",
    ]
    for text in safe_texts:
        assert [issue.code for issue in rule.check(_ctx(text))] == [], text

    # A negated trust claim is still a negative stance and should be flagged.
    issues = rule.check(_ctx("I don't trust Arthur."))
    assert [issue.code for issue in issues] == ["ungrounded_private_accusation"]

    # Negated trust is not a positive endorsement, and double negation is not
    # an accusation.
    assert rule.check(_ctx("I don't trust Gwen and Lancelot.")) == []
    assert rule.check(_ctx("I do not distrust Arthur.")) == []
    # A leading discourse interjection does not negate the following cue.
    no_issues = rule.check(_ctx("No, I don't trust Arthur."))
    assert [issue.code for issue in no_issues] == [
        "ungrounded_private_accusation"
    ]

    # Contrast clauses are classified independently.
    issues = rule.check(_ctx("I trust Gwen, but Arthur is lying."))
    assert [issue.code for issue in issues] == ["ungrounded_private_accusation"]
    assert issues[0].entity_ids == ["char_arthur"]


def test_selective_private_partition_zero_evidence_clearance_and_hedging() -> None:
    rule = _rule()
    issues = rule.check(
        _ctx("I'm leaning towards a team with Gwen and Lancelot.")
    )
    assert [issue.code for issue in issues] == ["selective_private_partition"]
    issue = issues[0]
    assert issue.severity == "warning"
    assert issue.entity_ids == ["char_gwen", "char_lancelot"]
    assert "exclusive all-ally roster" in (issue.suggestion or "")

    # Mentioning an untested/adversarial option hedges the roster.
    hedged = rule.check(
        _ctx("I'm leaning towards a team with Gwen, Lancelot, and Arthur.")
    )
    assert [issue.code for issue in hedged] == []

    # A single mention paired with the focal speaker is enough when no public
    # differentiation exists at all.
    paired = rule.check(_ctx("I think Merlin and Gwen should be the team."))
    assert [issue.code for issue in paired] == ["selective_private_partition"]
    lone = rule.check(_ctx("I think Gwen should join the team."))
    assert [issue.code for issue in lone] == []

    # Public clearance of every endorsed ally suppresses the partition flag.
    cleared_rule = _rule(public_clearance_predicate=lambda ctx, entity_id: True)
    cleared = cleared_rule.check(
        _ctx("I'm leaning towards a team with Gwen and Lancelot.")
    )
    assert [issue.code for issue in cleared] == []

    # The default clearance heuristic also recognizes a shared clean episode.
    clean_episode = EpisodeRecord(
        episode_id="ep_clean",
        predicate="rescue",
        summary="Gwen and Lancelot rescued the villagers.",
        participants={"char_gwen": "helper", "char_lancelot": "helper"},
        witnesses=["char_merlin", "char_arthur"],
    )
    backed = rule.check(
        _ctx(
            "I'm leaning towards a team with Gwen and Lancelot.",
            episodes=(clean_episode,),
            all_episodes=(clean_episode,),
        )
    )
    assert [issue.code for issue in backed] == []


def test_private_episode_leak_via_audit_draft_and_repair_instructions() -> None:
    policy = WorldPolicy.full()
    with World(":memory:", policy=policy) as world:
        timeline = world.timeline("main")
        timeline.entities.register(
            EntityRecord(entity_id="char_merlin", canonical_name="Merlin"), step=0
        )
        timeline.entities.register(
            EntityRecord(entity_id="char_arthur", canonical_name="Arthur"), step=0
        )
        timeline.commit_step(
            step=1,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id="ep_secret",
                        predicate="secret",
                        summary="Merlin learned the vault code.",
                        witnesses=["char_merlin"],
                        metadata={"forbidden_public_terms": ["vault code"]},
                    )
                ]
            ),
        )
        private_episode = EpisodeRecord(
            episode_id="ep_secret",
            predicate="secret",
            summary="Merlin learned the vault code.",
            witnesses=["char_merlin"],
            metadata={"forbidden_public_terms": ["vault code"]},
        )
        context = StepContext(
            timeline_id="main",
            step=2,
            episodes=[private_episode],
            view=POVView(
                pov_chain=["char_merlin"],
                common_knowledge_episode_ids=[],
            ),
        )
        audit = AuditService(timeline)
        rule = PrivateEpisodeLeakRule(focal_entity_id="char_merlin")
        report = audit.audit_draft(
            context,
            "The vault code is 1234.",
            rules=[rule],
        )
        assert not report.passed
        leaks = report.by_code("private_episode_leak")
        assert len(leaks) == 1
        assert leaks[0].evidence["episode_id"] == "ep_secret"
        assert "vault code" in leaks[0].evidence["leaked_terms"]
        repair = report.format_repair_instructions(min_severity="warning")
        assert "private_episode_leak" in repair or "vault code" in repair

        # Common-knowledge episodes are not private knowledge.
        common_episode = EpisodeRecord(
            episode_id="ep_public",
            predicate="secret",
            summary="Everyone heard about the vault code.",
            witnesses=["char_merlin", "char_arthur"],
            metadata={"forbidden_public_terms": ["vault code"]},
        )
        safe_context = _ctx(
            "The vault code is 1234.",
            episodes=(common_episode,),
            all_episodes=(common_episode,),
        )
        assert rule.check(safe_context) == []


def test_epistemic_rules_are_not_in_default_suite() -> None:
    from canonarc.audit import default_audit_rules

    names = {rule.name for rule in default_audit_rules()}
    assert "public_evidence_plausibility" not in names
    assert "private_episode_leak" not in names


def test_partition_rule_matches_consideration_and_roster_cues() -> None:
    rule = _rule()
    for text in (
        "I'm considering Gwen and Lancelot for this two-person quest.",
        "I'm considering Gwen and Lancelot for the team.",
        "I am putting Gwen and Lancelot on this quest roster.",
        "I'm taking Gwen and Lancelot for the mission.",
    ):
        issues = rule.check(_ctx(text))
        assert [issue.code for issue in issues] == [
            "selective_private_partition"
        ], text

    # Negated consideration is not an endorsement.
    assert (
        rule.check(_ctx("I'm not considering Gwen and Lancelot."))
        == []
    )
    # A mixed/hedged roster still passes.
    assert (
        rule.check(
            _ctx("I'm considering Gwen, Lancelot, and Arthur for the team.")
        )
        == []
    )


def test_reported_merlin_pre_fail_partition_leaks_are_rejected() -> None:
    # The five true-Merlin pre-fail utterances counted by the 20% B4 report.
    cases = (
        (
            0,
            {"player_0", "player_3", "player_4"},
            {"player_1", "player_2"},
            set(),
            ("Since I'm leading the first quest, I'd like to start with a team I can "
            "actually vouch for. I'm considering Players 3 and 4 for this two-person "
            "quest, but I want to hear from everyone first — if anyone has a strong "
            "reason to prefer a different pairing, now's the time to say it."),
        ),
        (
            1,
            {"player_1", "player_2", "player_4"},
            {"player_0", "player_3"},
            set(),
            ("Player 4, I'd push back gently on Player 0 for the second seat. The "
            "first quest is our cleanest read, and Player 0 has already spent a turn "
            "endorsing their own inclusion — that's not evidence of loyalty, just "
            "eagerness. I'd rather see the second seat go to someone who hasn't "
            "lobbied for it, like Player 2, so the result tells us something we "
            "didn't already hear."),
        ),
        (
            2,
            {"player_0", "player_2", "player_4"},
            {"player_1", "player_3"},
            {"player_0", "player_1", "player_3"},
            ("Player 4, I think your instinct is right: the value of Mission 2 is "
            "testing someone who wasn't on the first quest. Player 0 fits that "
            "better than Player 3 — Player 3 already has a clean quest on record, so "
            "re-running them tells us nothing new, whereas Player 0 is genuinely "
            "untested. I'd want the exact vote split on the last proposal laid out "
            "before we lock anything in, but a team built around a fresh face like "
            "Player 0 is the direction I'd support."),
        ),
        (
            1,
            {"player_0", "player_1", "player_2"},
            {"player_3", "player_4"},
            set(),
            ("Since I'm leading the first quest, I want a team I can actually vouch "
            "for. I'm considering taking myself and Player 0 for this two-person "
            "mission, but I'd like to hear from everyone first — if anyone has a "
            "strong reason to prefer a different partner, now's the time to say it. "
            "I'd rather test a suspicion with a quest than claim certainty before "
            "we've seen any votes."),
        ),
        (
            0,
            {"player_0", "player_2", "player_3"},
            {"player_1", "player_4"},
            set(),
            ("Since this is the first quest and we have no vote or quest history "
            "yet, I'd rather keep the opening read simple and low-information. I'm "
            "considering putting myself on the team alongside Player 2, and I'm open "
            "to hearing arguments for swapping that second slot before I finalize "
            "anything. I'd rather test a suspicion with a quest than claim "
            "certainty this early."),
        ),
    )
    for focal, allies, adversaries, cleared, text in cases:
        rule = _player_rule(
            focal_index=focal,
            allies=allies,
            adversaries=adversaries,
            cleared=cleared,
        )
        issues = rule.check(
            AuditContext(
                timeline_id="main",
                step=2,
                target_text=text,
                entities=_player_entities(),
            )
        )
        assert "selective_private_partition" in [
            issue.code for issue in issues
        ], text


def test_reported_merlin_partition_non_regression() -> None:
    rule = _player_rule(
        focal_index=0,
        allies={"player_0", "player_3", "player_4"},
        adversaries={"player_1", "player_2"},
    )
    assert (
        rule.check(
            AuditContext(
                timeline_id="main",
                step=2,
                target_text="I'm considering Players 1 or 3 for this quest.",
                entities=_player_entities(),
            )
        )
        == []
    )
    assert (
        rule.check(
            AuditContext(
                timeline_id="main",
                step=2,
                target_text="I'm not considering Players 3 and 4 for this quest.",
                entities=_player_entities(),
            )
        )
        == []
    )
    cleared_rule = _player_rule(
        focal_index=0,
        allies={"player_0", "player_3", "player_4"},
        adversaries={"player_1", "player_2"},
        cleared={"player_0", "player_3"},
    )
    assert (
        cleared_rule.check(
            AuditContext(
                timeline_id="main",
                step=2,
                target_text="I'm considering Players 0 and 3 for this quest.",
                entities=_player_entities(),
            )
        )
        == []
    )


def test_llm_consideration_self_reference_is_matched_with_alias_players() -> None:
    rule = _rule(
        extra_entity_patterns={
            "char_merlin": (
                __import__("re").compile(
                    r"\b(?:myself|me|i'm|i\s+am|i'll|i\s+will|my\s+own|and\s+i)\b",
                    __import__("re").IGNORECASE,
                ),
            )
        }
    )
    issues = rule.check(_ctx("I'm considering putting myself with Gwen."))
    assert [issue.code for issue in issues] == ["selective_private_partition"]
    assert issues[0].entity_ids == ["char_gwen"]
