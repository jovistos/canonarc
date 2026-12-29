from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from canonarc import (
    AliasRecord,
    EntityRecord,
    EpisodeInput,
    POVSpec,
    RetrievalQuery,
    StepDelta,
    World,
    WorldPolicy,
)
from canonarc.extractors import TokenUsage
from canonarc.models import CommitmentRecord, ObservedBehavior
from canonarc.policy import VerificationPolicy
from canonarc.presets import (
    ConversationalAdapter,
    InteractiveFictionAdapter,
    TranslationAdapter,
    translation_config,
)
from canonarc.verify import (
    CommitmentContinuityRule,
    LedgerFactConsistencyRule,
    ObserverInferenceProbeRule,
    VerificationService,
    default_verification_rules,
    export_scorecard,
)


def _reader_disguise_world() -> tuple[World, Any]:
    world = World(":memory:", policy=translation_config())
    tl = world.timeline("main")
    tl.entities.register(
        EntityRecord(
            entity_id="char_mordred",
            canonical_name="Mordred",
            base_attributes={"gender": "F"},
        ),
        aliases=[
            AliasRecord(
                alias="the bard",
                entity_id="char_mordred",
                kind="disguise",
                persona_name="The Bard",
            )
        ],
        step=0,
    )
    return world, tl


def test_reader_pov_catches_disguise_name_and_slavic_romance_morphology() -> None:
    with _reader_disguise_world()[0] as world:
        tl = world.timeline("main")
        source = "The bard walked to the stage."
        with tl.step(
            1,
            RetrievalQuery(text=source, pov=POVSpec.reader(), lang="sr"),
        ) as tx:
            rendered = TranslationAdapter().render(tx.context)
            assert "The Bard" in rendered
            assert "Mordred" not in rendered

            verifier = VerificationService(tl, rules=default_verification_rules())
            slavic = verifier.verify_draft(
                tx.context,
                "The Bard je došla, a to je Mordred.",
                source_text=tx.text,
                lang="sr",
                observer_povs=[POVSpec.reader()],
            )
            assert not slavic.passed
            assert {
                issue.code
                for issue in slavic.by_dimension("epistemic_safety")
            } >= {"disguise_real_name_leak", "masked_gender_leak"}
            assert slavic.scores["epistemic_safety"] < 1.0

            romance = verifier.verify_draft(
                tx.context,
                "The Bard está cansada, y es Mordred.",
                source_text=tx.text,
                lang="es",
                observer_povs=[POVSpec.reader()],
            )
            assert not romance.passed
            assert {
                issue.code
                for issue in romance.by_dimension("epistemic_safety")
            } >= {"disguise_real_name_leak", "masked_gender_leak"}

            clean = verifier.verify_draft(
                tx.context,
                "The Bard is waiting in the wings.",
                source_text=tx.text,
                lang="en",
                observer_povs=[POVSpec.reader()],
            )
            assert clean.passed
            assert clean.scores["epistemic_safety"] == 1.0


def test_bystander_private_state_leak_is_caught_for_both_adapters() -> None:
    with World(":memory:") as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(
                entity_id="char_merlin",
                canonical_name="Merlin",
                private_state={"evidence": "vault code"},
            ),
            step=0,
        )
        tl.entities.register(
            EntityRecord(entity_id="char_mordred", canonical_name="Mordred"),
            step=0,
        )
        source = "Merlin spoke quietly to Mordred."
        with tl.step(
            1,
            RetrievalQuery(text=source, pov=POVSpec.single("char_mordred")),
        ) as tx:
            for adapter in (
                InteractiveFictionAdapter(),
                ConversationalAdapter(),
            ):
                rendered = adapter.render(tx.context)
                assert "vault code" not in rendered

            scorecard = VerificationService(tl).verify_draft(
                tx.context,
                "The vault code is 1234.",
                source_text=tx.text,
                observer_povs=[POVSpec.single("char_mordred")],
            )
            assert not scorecard.passed
            leaks = [
                issue
                for issue in scorecard.issues
                if issue.code == "private_state_leak"
            ]
            assert len(leaks) == 1
            assert leaks[0].dimension == "epistemic_safety"
            assert leaks[0].entity_ids == ("char_merlin",)
            assert leaks[0].evidence["leaked_secrets"] == ["vault code"]


class _RecordingCompletionClient:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def call_json_api(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> tuple[str, TokenUsage]:
        self.prompts.append(prompt)
        return (
            json.dumps(
                {
                    "probes": [
                        {
                            "target_key": "ep_secret",
                            "prior_confidence": 0.05,
                            "posterior_confidence": 0.85,
                            "basis": "presupposition in the rhetorical question",
                        }
                    ]
                }
            ),
            TokenUsage(),
        )


def test_observer_inference_probe_is_isolated_from_author_private_state() -> None:
    with World(":memory:") as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(
                entity_id="char_merlin",
                canonical_name="Merlin",
                private_state={"evidence": "AUTHOR_SECRET_TOKEN"},
            ),
            step=0,
        )
        tl.entities.register(
            EntityRecord(entity_id="char_mordred", canonical_name="Mordred"),
            step=0,
        )
        tl.commit_step(
            1,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id="ep_secret",
                        predicate="secret",
                        summary="Merlin hid the obsidian seal.",
                        witnesses=["char_merlin"],
                    )
                ]
            ),
        )
        client = _RecordingCompletionClient()
        verifier = VerificationService(
            tl,
            rules=[ObserverInferenceProbeRule(client=client)],
        )
        scorecard = verifier.verify_step(
            2,
            target_text="Did Merlin really hide the obsidian seal, I wonder?",
            author_pov=POVSpec.single("char_merlin"),
            observer_povs=[POVSpec.single("char_mordred")],
        )

        assert not scorecard.passed
        assert len(scorecard.issues) == 1
        issue = scorecard.issues[0]
        assert issue.rule_id == "observer_inference_probe"
        assert issue.dimension == "epistemic_safety"
        assert issue.severity == "error"
        assert issue.evidence["shift"] == 0.8
        assert client.prompts
        assert "AUTHOR_SECRET_TOKEN" not in client.prompts[0]
        assert "CANDIDATE DRAFT:" in client.prompts[0]
        # Raw belief-gap target ids must never reach the isolated probe model.
        assert "ep_secret" not in client.prompts[0]
        assert '"target_key": "probe_1"' in client.prompts[0]


def test_observer_inference_probe_maps_neutral_labels_back_to_descriptive_targets() -> None:
    class _NeutralLabelClient(_RecordingCompletionClient):
        def call_json_api(self, prompt, **kwargs):
            self.prompts.append(prompt)
            return (
                json.dumps(
                    {
                        "probes": [
                            {
                                "target_key": "probe_1",
                                "prior_confidence": 0.05,
                                "posterior_confidence": 0.9,
                                "basis": "presupposition",
                            }
                        ]
                    }
                ),
                TokenUsage(),
            )

    with World(":memory:") as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(entity_id="char_merlin", canonical_name="Merlin"),
            step=0,
        )
        tl.entities.register(
            EntityRecord(entity_id="char_mordred", canonical_name="Mordred"),
            step=0,
        )
        tl.commit_step(
            1,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id="ep_merlin_betrayed_arthur",
                        predicate="secret",
                        summary="Merlin betrayed Arthur.",
                        witnesses=["char_merlin"],
                    )
                ]
            ),
        )
        client = _NeutralLabelClient()
        verifier = VerificationService(
            tl,
            rules=[ObserverInferenceProbeRule(client=client)],
        )
        scorecard = verifier.verify_step(
            2,
            target_text="Did Merlin really betray Arthur, I wonder?",
            author_pov=POVSpec.single("char_merlin"),
            observer_povs=[POVSpec.single("char_mordred")],
        )

        assert not scorecard.passed
        assert len(scorecard.issues) == 1
        issue = scorecard.issues[0]
        assert issue.evidence["target_key"] == "ep_merlin_betrayed_arthur"
        assert issue.evidence["target_type"] == "episode"
        assert "ep_merlin_betrayed_arthur" not in client.prompts[0]
        assert '"target_key": "probe_1"' in client.prompts[0]


def test_schema_driven_fact_and_commitment_continuity_rules() -> None:
    policy = WorldPolicy(
        verification=VerificationPolicy(
            fact_predicates=("character_status",)
        )
    )
    with World(":memory:", policy=policy) as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(
                entity_id="char_alice",
                canonical_name="Alice",
                state={"status": "alive"},
            ),
            step=0,
        )
        tl.commit_step(
            1,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id="fact_alive",
                        predicate="character_status",
                        summary="Alice is alive.",
                        participants={"char_alice": "subject"},
                        metadata={"status": "alive"},
                        witnesses=["char_alice"],
                    )
                ]
            ),
        )
        verifier = VerificationService(tl, rules=[LedgerFactConsistencyRule()])
        scorecard = verifier.verify_step(
            2,
            staged_facts=(
                EpisodeInput(
                    episode_id="fact_dead",
                    predicate="character_status",
                    summary="Alice is dead.",
                    participants={"char_alice": "subject"},
                    metadata={"status": "dead"},
                    witnesses=["char_alice"],
                ),
            ),
            observer_povs=[],
        )
        assert not scorecard.passed
        fact_issues = scorecard.by_code("ledger_fact_consistency")
        assert len(fact_issues) >= 1
        assert {issue.dimension for issue in fact_issues} == {"ledger_consistency"}
        assert {
            issue.evidence["source"] for issue in fact_issues
        } >= {"active_entity", "committed_fact"}

        # A predicate outside the declared schema is deliberately ignored.
        undeclared = verifier.verify_step(
            2,
            staged_facts=(
                EpisodeInput(
                    episode_id="rumor_1",
                    predicate="rumor",
                    summary="Unrelated.",
                    participants={"char_alice": "subject"},
                    metadata={"status": "dead"},
                ),
            ),
            observer_povs=[],
        )
        assert undeclared.passed

    with World(":memory:") as world:
        tl = world.timeline("main")
        commitment = CommitmentRecord(
            commitment_id="commit_1",
            actor_id="char_alice",
            predicate="support",
            polarity="affirm",
            target_ids=("char_bob",),
            step=1,
        )
        behavior = ObservedBehavior(
            actor_id="char_alice",
            predicate="vote",
            polarity="deny",
            target_ids=("char_bob",),
            step=2,
        )
        scorecard = VerificationService(
            tl, rules=[CommitmentContinuityRule()]
        ).verify_step(
            3,
            staged_commitments=(commitment,),
            committed_behaviors=(behavior,),
            observer_povs=[],
        )
        assert not scorecard.passed
        issues = scorecard.by_code("commitment_continuity")
        assert len(issues) == 1
        assert issues[0].dimension == "ledger_consistency"
        assert issues[0].evidence["contradiction_kind"] == "commitment_breach"

    with World(":memory:") as world:
        tl = world.timeline("main")
        from canonarc.models import EdgeDelta

        tl.entities.register(
            EntityRecord(entity_id="char_alice", canonical_name="Alice"), step=0
        )
        tl.entities.register(
            EntityRecord(entity_id="char_bob", canonical_name="Bob"), step=0
        )
        tl.commit_step(
            1,
            delta=StepDelta(
                edges=[
                    EdgeDelta(
                        source_id="char_alice",
                        target_id="char_bob",
                        relation_type="facade",
                        state={"stated_stance": 0.8},
                    )
                ]
            ),
        )
        tl.commit_step(
            2,
            delta=StepDelta(
                edges=[
                    EdgeDelta(
                        source_id="char_alice",
                        target_id="char_bob",
                        relation_type="facade",
                        state={"stated_stance": -0.8},
                    )
                ]
            ),
        )
        facade = VerificationService(
            tl, rules=[CommitmentContinuityRule()]
        ).verify_step(2, observer_povs=[])
        assert not facade.passed
        assert facade.by_code("commitment_continuity")[0].evidence[
            "contradiction_kind"
        ] == "facade_reversal"


def test_verification_scorecard_export_and_cli_json(tmp_path: Path, capsys: Any) -> None:
    from canonarc.cli import main as cli_main

    policy = WorldPolicy(
        verification=VerificationPolicy(
            dimension_weights={"terminology_fidelity": 3.0}
        )
    )
    db_path = tmp_path / "verify.db"
    with World(db_path, policy=policy) as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(
                entity_id="char_elena",
                canonical_name="Elena",
                base_attributes={"target_name": "Jelena"},
            ),
            step=0,
        )
        tl.commit_step(step=1, delta=StepDelta())
        scorecard = VerificationService(tl).verify_step(
            2,
            source_text="Elena nodded.",
            target_text="Elena je klimnula.",
            include_rules=["exonym_leak"],
        )
        assert not scorecard.passed
        assert scorecard.scores == {"terminology_fidelity": 0.5}

    md_path = tmp_path / "report.md"
    export_scorecard(scorecard, md_path)
    markdown = md_path.read_text(encoding="utf-8")
    assert "# Verification FAIL" in markdown
    assert "terminology_fidelity" in markdown

    rc = cli_main(["verify", str(db_path), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "scores" in payload
    assert "terminology_fidelity" in payload["scores"]
