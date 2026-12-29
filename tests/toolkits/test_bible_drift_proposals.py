from __future__ import annotations

from pathlib import Path

from canonarc import EntityRecord, StepDelta, World
from canonarc.bible import BibleService, propose_drift_rules
from canonarc.models import EdgeDelta, VerificationIssue, VerificationScorecard


def _scorecard(
    step: int,
    *,
    issues: tuple[VerificationIssue, ...],
    timeline_id: str = "main",
) -> VerificationScorecard:
    return VerificationScorecard(
        passed=False,
        overall_score=0.5,
        scores={"terminology_fidelity": 0.5, "register_compliance": 0.5},
        issues=issues,
        timeline_id=timeline_id,
        steps_audited=(step,),
    )


def _terminology_issue(step: int) -> VerificationIssue:
    return VerificationIssue(
        rule_id="exonym_leak",
        code="exonym_leak",
        dimension="terminology_fidelity",
        severity="error",
        message="Untranslated canonical_name 'Phoebe' leaked into target_text.",
        step=step,
        target_key="char_phoebe",
        entity_ids=("char_phoebe",),
        evidence={
            "canonical_name": "Phoebe",
            "expected_target_name": "Fibi",
            "entity_kind": "character",
            "current_base_attributes": {
                "target_name": "Fibii",
                "target_lang": "sr",
            },
        },
        timeline_id="main",
    )


def _register_issue(step: int, tone: str = "warm") -> VerificationIssue:
    return VerificationIssue(
        rule_id="unexplained_register_flip",
        code="unexplained_register_flip",
        dimension="register_compliance",
        severity="warning",
        message="Register flipped without causal provenance.",
        step=step,
        target_key="char_alice:stance->char_bob",
        entity_ids=("char_alice", "char_bob"),
        evidence={
            "key": "register",
            "prior_value": "Vi",
            "new_value": "ti",
            "source_id": "char_alice",
            "target_id": "char_bob",
            "relation_type": "stance",
            "current_edge_state": {"register": "ti", "tone": tone},
        },
        timeline_id="main",
    )


def test_propose_drift_rules_aggregates_terms_and_register_edges() -> None:
    scorecards = [
        _scorecard(1, issues=(_terminology_issue(1), _register_issue(1))),
        _scorecard(2, issues=(_terminology_issue(2), _register_issue(2, "icy"))),
    ]
    proposal = propose_drift_rules(scorecards)

    assert proposal.scorecard_count == 2
    assert proposal.min_occurrences == 2
    assert proposal.at_step == 2
    assert proposal.has_changes
    assert len(proposal.glossary) == 1
    assert len(proposal.exonym_locks) == 1
    glossary = proposal.glossary[0]
    assert glossary.entity_id == "char_phoebe"
    assert glossary.target_name == "Fibi"
    assert glossary.kind == "character"
    assert glossary.occurrence_count == 2
    assert glossary.steps == (1, 2)
    assert set(glossary.issue_codes) == {"exonym_leak"}

    assert len(proposal.register_edges) == 1
    assert len(proposal.edge_patches) == 1
    edge = proposal.register_edges[0]
    assert (edge.source_id, edge.relation_type, edge.target_id) == (
        "char_alice",
        "stance",
        "char_bob",
    )
    assert edge.state["register"] == "ti"
    assert edge.state["tone"] == "icy"
    assert edge.occurrence_count == 2
    assert edge.steps == (1, 2)

    document = proposal.to_bible_document()
    assert document["schema_version"] == 1
    assert document["at_step"] == 2
    assert document["entities"][0]["entity_id"] == "char_phoebe"
    assert document["entities"][0]["base_attributes"]["target_name"] == "Fibi"
    assert document["edges"][0]["state"]["tone"] == "icy"
    assert "glossary lock" in proposal.summary()


def test_propose_drift_rules_respects_min_occurrences_and_dedupes_scorecards() -> None:
    one = _scorecard(1, issues=(_terminology_issue(1), _register_issue(1)))
    # Two issues for the same entity in one scorecard are one occurrence.
    duplicate_within = _scorecard(
        1, issues=(_terminology_issue(1), _terminology_issue(1))
    )
    proposal = propose_drift_rules([duplicate_within])
    assert proposal.glossary == []
    assert proposal.register_edges == []

    second = _scorecard(2, issues=(_terminology_issue(2), _register_issue(2)))
    proposal = propose_drift_rules([one, second], min_occurrences=3)
    assert proposal.glossary == []
    assert not proposal.has_changes

    with_min_two = propose_drift_rules([one, second])
    assert len(with_min_two.glossary) == 1
    assert len(with_min_two.register_edges) == 1


def test_drift_proposal_writes_a_bible_patch_that_syncs(tmp_path: Path) -> None:
    scorecards = [
        _scorecard(1, issues=(_terminology_issue(1), _register_issue(1))),
        _scorecard(2, issues=(_terminology_issue(2), _register_issue(2))),
    ]
    proposal = propose_drift_rules(scorecards)
    patch_path = proposal.write_bible_patch(tmp_path / "drift.json")
    assert patch_path.read_text(encoding="utf-8").startswith("{")

    with World(":memory:") as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(
                entity_id="char_phoebe",
                canonical_name="Phoebe",
                base_attributes={"target_name": "Fibii", "target_lang": "sr"},
            ),
            step=0,
        )
        tl.entities.register(
            EntityRecord(entity_id="char_alice", canonical_name="Alice"), step=0
        )
        tl.entities.register(
            EntityRecord(entity_id="char_bob", canonical_name="Bob"), step=0
        )
        tl.commit_step(
            0,
            delta=StepDelta(
                edges=[
                    EdgeDelta(
                        source_id="char_alice",
                        target_id="char_bob",
                        relation_type="stance",
                        state={"register": "ti"},
                    )
                ]
            ),
        )

        service = BibleService(tl)
        via_service = service.propose_drift_rules(scorecards)
        assert via_service.glossary[0].target_name == "Fibi"
        service.write_drift_proposal(via_service, patch_path)

        report = service.sync_if_changed(
            patch_path,
            step=1,
            mode="merge",
        )
        assert not report.skipped
        assert "char_phoebe" in report.updated_entities
        assert any("char_alice" in key for key in report.updated_edges)

        phoebe = {e.entity_id: e for e in tl.snapshot(1).entities}["char_phoebe"]
        assert phoebe.base_attributes["target_name"] == "Fibi"
        edges = {
            (edge.source_id, edge.relation_type, edge.target_id): edge
            for edge in tl.snapshot(1).edges
        }
        assert edges[("char_alice", "stance", "char_bob")].state["tone"] == "warm"
