from __future__ import annotations

from canonarc import EntityRecord, EpisodeRecord
from canonarc.audit import AuditContext, SelfContradictionRule
from canonarc.models import DirectedEdgeRecord


def _audit_entities() -> tuple[EntityRecord, ...]:
    return (
        EntityRecord(entity_id="char_merlin", canonical_name="Merlin"),
        EntityRecord(entity_id="char_arthur", canonical_name="Arthur"),
        EntityRecord(entity_id="char_gwen", canonical_name="Gwen"),
    )


def test_self_contradiction_rule_flags_unexplained_flip_and_resolves_publicly() -> None:
    facade = DirectedEdgeRecord(
        source_id="char_merlin",
        target_id="char_arthur",
        relation_type="facade",
        state={"stated_stance": -0.7},
        valid_from_step=1,
    )
    rule = SelfContradictionRule(focal_entity_id="char_merlin")
    ctx = AuditContext(
        timeline_id="main",
        step=3,
        target_text="I now trust Arthur completely.",
        entities=_audit_entities(),
        edges=(facade,),
    )
    issues = rule.check(ctx)
    assert [issue.code for issue in issues] == ["self_contradiction"]
    assert issues[0].rule_name == "self_contradiction"
    assert issues[0].severity == "warning"
    assert issues[0].entity_ids == ["char_merlin", "char_arthur"]

    public_event = EpisodeRecord(
        episode_id="ep_clear",
        predicate="revelation",
        summary="Gwen publicly cleared Arthur.",
        step=2,
        participants={"char_arthur": "subject"},
        witnesses=["char_merlin", "char_gwen"],
    )
    resolved = AuditContext(
        timeline_id="main",
        step=3,
        target_text="I now trust Arthur completely.",
        entities=_audit_entities(),
        edges=(facade,),
        all_episodes=(public_event,),
    )
    assert rule.check(resolved) == []


def test_bare_game_nouns_do_not_trigger_self_contradiction() -> None:
    facade = DirectedEdgeRecord(
        source_id="char_merlin",
        target_id="char_arthur",
        relation_type="facade",
        state={"stated_stance": -0.7},
        valid_from_step=1,
    )
    rule = SelfContradictionRule(focal_entity_id="char_merlin")
    ctx = AuditContext(
        timeline_id="main",
        step=3,
        target_text="The team and quest around Arthur are still being discussed.",
        entities=_audit_entities(),
        edges=(facade,),
    )
    assert rule.check(ctx) == []

