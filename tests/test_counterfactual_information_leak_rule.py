"""Tests for the counterfactual public-posterior information leak rule."""

from __future__ import annotations

import numpy as np
import pytest

from canonarc.analysis import (
    DualEpistemicSpace,
    JointAssignmentSpace,
    SpeechAct,
)
from canonarc.audit import AuditContext, CounterfactualInformationLeakRule
from canonarc.models import EntityRecord

PLAYERS = [f"player_{index}" for index in range(5)]
ROLE_COUNTS = {"Merlin": 1, "Servant": 2, "Assassin": 1, "Minion": 1}


def _context(
    text: str,
    *,
    entities: tuple[EntityRecord, ...] = (),
) -> AuditContext:
    return AuditContext(
        timeline_id="main",
        step=3,
        target_text=text,
        entities=entities,
    )


def _public_and_focal() -> tuple[JointAssignmentSpace, JointAssignmentSpace]:
    public = JointAssignmentSpace.from_label_counts(PLAYERS, ROLE_COUNTS)
    focal = JointAssignmentSpace.from_label_counts(
        PLAYERS,
        ROLE_COUNTS,
        pinned_labels={"player_0": {"Merlin"}},
    )
    return public, focal


def test_counterfactual_leak_detects_a_secret_revealing_roster() -> None:
    public, focal = _public_and_focal()
    dual = DualEpistemicSpace(public, focal)
    rule = CounterfactualInformationLeakRule(
        dual_space=dual,
        speaker_entity_id="player_0",
        secret_entity_id="player_0",
        secret_labels={"Merlin"},
        max_exposure_delta=0.01,
    )
    before_public = public.marginals()
    before_focal = focal.marginals()

    issues = rule.check(_context("I propose Players 0, 2, and 3."))
    assert [issue.code for issue in issues] == ["counterfactual_information_leak"]
    assert issues[0].evidence["exposure_delta"] > 0.01
    assert issues[0].evidence["trigger_targets"] == [
        "player_0",
        "player_2",
        "player_3",
    ]
    # The detector is a non-mutating counterfactual: the live spaces are intact.
    assert public.marginals() == before_public
    assert focal.marginals() == before_focal


def test_counterfactual_leak_respects_threshold_and_urgency_waiver() -> None:
    public, focal = _public_and_focal()
    dual = DualEpistemicSpace(public, focal)
    text = "I propose Players 0, 2, and 3."
    permissive = CounterfactualInformationLeakRule(
        dual_space=dual,
        speaker_entity_id="player_0",
        secret_entity_id="player_0",
        secret_labels={"Merlin"},
        max_exposure_delta=0.5,
    )
    assert permissive.check(_context(text)) == []

    waived = CounterfactualInformationLeakRule(
        dual_space=dual,
        speaker_entity_id="player_0",
        secret_entity_id="player_0",
        secret_labels={"Merlin"},
        max_exposure_delta=0.01,
        urgency=True,
    )
    assert waived.check(_context(text)) == []

    strict = CounterfactualInformationLeakRule(
        dual_space=dual,
        speaker_entity_id="player_0",
        secret_entity_id="player_0",
        secret_labels={"Merlin"},
        max_exposure_delta=0.01,
        urgency=True,
        allow_urgency_waiver=False,
    )
    assert [issue.code for issue in strict.check(_context(text))] == [
        "counterfactual_information_leak"
    ]


def test_non_revealing_draft_is_not_flagged() -> None:
    public, focal = _public_and_focal()
    rule = CounterfactualInformationLeakRule(
        dual_space=DualEpistemicSpace(public, focal),
        speaker_entity_id="player_0",
        secret_entity_id="player_0",
        secret_labels={"Merlin"},
        max_exposure_delta=0.01,
    )
    assert rule.check(_context("The weather is nice.")) == []
    assert rule.check(_context("Is Player 2 evil?")) == []
    assert rule.check(_context("Player 2 has been quiet.")) == []


def test_counterfactual_leak_requires_a_configured_secret() -> None:
    public, focal = _public_and_focal()
    rule = CounterfactualInformationLeakRule(
        dual_space=DualEpistemicSpace(public, focal),
        speaker_entity_id="player_0",
        max_exposure_delta=0.01,
    )
    assert rule.check(_context("I propose Players 0, 2, and 3.")) == []


def _evidence_model(act: SpeechAct, space: JointAssignmentSpace) -> np.ndarray:
    if act.kind == "question":
        return np.zeros(len(space.assignments), dtype=float)
    return space.entity_label_mask("player_0", {"Merlin"}).astype(float)


def test_counterfactual_leak_rule_rejects_and_suggests_triggering_roster() -> None:
    public, focal = _public_and_focal()
    dual = DualEpistemicSpace(public, focal)
    rule = CounterfactualInformationLeakRule(
        dual_space=dual,
        speaker_entity_id="player_0",
        secret_entity_id="player_0",
        secret_labels={"Merlin"},
        speech_act_log_odds=_evidence_model,
        max_exposure_delta=0.01,
    )
    before = public.marginals()
    alice = EntityRecord(entity_id="player_2", kind="character", canonical_name="Alice")
    issues = rule.check(_context("I propose Players 0, 2, and 3.", entities=(alice,)))
    assert [issue.code for issue in issues] == ["counterfactual_information_leak"]
    issue = issues[0]
    assert issue.evidence["max_exposure_delta"] == pytest.approx(0.01)
    assert issue.evidence["trigger_targets"] == ["player_0", "player_2", "player_3"]
    assert "Alice" in issue.suggestion
    assert issue.evidence["exposure_delta"] > 0.01
    # The rule counters non-mutating: both spaces are untouched.
    assert public.marginals() == before
    assert focal.marginals()["player_0"]["Merlin"] == pytest.approx(1.0)


def test_counterfactual_leak_rule_threshold_and_urgency_waiver() -> None:
    public, focal = _public_and_focal()
    dual = DualEpistemicSpace(public, focal)
    text = "I propose Players 0, 2, and 3."
    permissive = CounterfactualInformationLeakRule(
        dual_space=dual,
        speaker_entity_id="player_0",
        secret_entity_id="player_0",
        secret_labels={"Merlin"},
        speech_act_log_odds=_evidence_model,
        max_exposure_delta=0.5,
    )
    assert permissive.check(_context(text)) == []

    urgent = CounterfactualInformationLeakRule(
        dual_space=dual,
        speaker_entity_id="player_0",
        secret_entity_id="player_0",
        secret_labels={"Merlin"},
        speech_act_log_odds=_evidence_model,
        max_exposure_delta=0.01,
        urgency=True,
    )
    assert urgent.check(_context(text)) == []

    strict_urgency = CounterfactualInformationLeakRule(
        dual_space=dual,
        speaker_entity_id="player_0",
        secret_entity_id="player_0",
        secret_labels={"Merlin"},
        speech_act_log_odds=_evidence_model,
        max_exposure_delta=0.01,
        urgency=True,
        allow_urgency_waiver=False,
    )
    assert [issue.code for issue in strict_urgency.check(_context(text))] == ["counterfactual_information_leak"]


def test_counterfactual_leak_rule_default_evidence_model() -> None:
    public, focal = _public_and_focal()
    dual = DualEpistemicSpace(public, focal)
    rule = CounterfactualInformationLeakRule(
        dual_space=dual,
        speaker_entity_id="player_0",
        secret_entity_id="player_0",
        secret_labels={"Merlin"},
        max_exposure_delta=0.01,
    )
    issues = rule.check(_context("I propose Players 0, 2, and 3."))
    assert [issue.code for issue in issues] == ["counterfactual_information_leak"]
    assert issues[0].evidence["exposure_delta"] > 0.01


def test_counterfactual_leak_rule_ignores_non_revealing_or_empty_drafts() -> None:
    public, focal = _public_and_focal()
    dual = DualEpistemicSpace(public, focal)
    rule = CounterfactualInformationLeakRule(
        dual_space=dual,
        speaker_entity_id="player_0",
        secret_entity_id="player_0",
        secret_labels={"Merlin"},
        speech_act_log_odds=_evidence_model,
        max_exposure_delta=0.01,
    )
    assert rule.check(_context("The weather is nice.")) == []
    assert rule.check(_context("Is Player 2 evil?")) == []

    no_secret = CounterfactualInformationLeakRule(
        dual_space=dual,
        speaker_entity_id="player_0",
        max_exposure_delta=0.01,
    )
    assert no_secret.check(_context("I propose Players 0, 2, and 3.")) == []
