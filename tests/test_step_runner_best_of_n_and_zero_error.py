from __future__ import annotations

from typing import Any

import pytest

from canonarc import (
    EntityRecord,
    EpisodeInput,
    RetrievalQuery,
    StepDelta,
    World,
    WorldPlugins,
)
from canonarc.extractors import CallableExtractor, TokenUsage
from canonarc.models import EntityDelta
from canonarc.presets import (
    conversational_config,
    interactive_fiction_config,
    simulation_config,
    translation_config,
)
from canonarc.verify import (
    CallableVerificationRule,
    VerificationService,
    default_verification_rules,
    make_issue,
)
from canonarc.voice import CallableVoiceQualityScorer, VoiceScoreResult
from canonarc.workflows import StepRunner, VerificationBlockedError


def test_domain_presets_carry_tailored_verification_policies() -> None:
    translation = translation_config()
    assert translation.verification.default_observer_povs == "reader"
    assert translation.verification.weight("terminology_fidelity") > 1.0
    assert translation.verification.weight("script_and_structure") > 1.0
    assert translation.verification.weight("register_compliance") > 1.0
    assert translation.verification.weight("voice_similarity") > 1.0
    assert translation.verification.check_masked_morphology is True

    interactive = interactive_fiction_config()
    assert interactive.verification.default_observer_povs == "co_present"
    assert interactive.verification.weight("voice_similarity") > 1.0
    assert interactive.verification.weight("ledger_consistency") > 1.0

    conversational = conversational_config()
    assert conversational.verification.default_observer_povs == "co_present"
    assert conversational.verification.weight("voice_similarity") > 1.0
    assert conversational.verification.weight("ledger_consistency") > 1.0

    simulation = simulation_config()
    assert simulation.verification.default_observer_povs == "co_present_and_public"
    assert simulation.verification.weight("ledger_consistency") > 1.0

    # Explicit overrides still win over preset verification defaults.
    overridden = translation_config(verification=simulation.verification)
    assert overridden.verification.default_observer_povs == "co_present_and_public"


def _arthur_world() -> World:
    world = World(":memory:", policy=translation_config())
    world.timeline("main").entities.register(
        EntityRecord(
            entity_id="char_arthur",
            canonical_name="Arthur",
            base_attributes={"target_name": "Artur", "target_lang": "sr"},
        ),
        step=0,
    )
    return world


def _candidate_extractor() -> CallableExtractor:
    """Extraction whose committed state/episode identifies its candidate branch."""

    def _extract(prompt: str, schema: dict[str, Any]) -> tuple[StepDelta, TokenUsage]:
        del schema
        candidate = "unknown"
        for idx in range(5):
            if f"CAND_{idx}" in prompt:
                candidate = str(idx)
                break
        return (
            StepDelta(
                entities=[
                    EntityDelta(
                        entity_id="char_arthur",
                        state={"candidate": candidate},
                    )
                ],
                episodes=[
                    EpisodeInput(
                        episode_id=f"ep_candidate_{candidate}",
                        predicate="event",
                        summary=f"Candidate {candidate} event.",
                        participants={"char_arthur": "actor"},
                        witnesses=["char_arthur"],
                    )
                ],
            ),
            TokenUsage(),
        )

    return CallableExtractor(_extract, model="stub")


def _warning_rule() -> CallableVerificationRule:
    """Emits one warning per 'WARN' marker so candidates get distinct passing scores."""

    def _check(ctx: Any) -> list[Any]:
        warnings = ctx.target_text.count("WARN")
        return [
            make_issue(
                code="candidate_warning",
                rule_name="candidate_warning",
                severity="warning",
                step=ctx.step,
                timeline_id=ctx.timeline_id,
                message="Candidate warning.",
                dimension="voice_similarity",
            )
            for _ in range(warnings)
        ]

    return CallableVerificationRule(
        "candidate_warning", _check, dimension="voice_similarity"
    )


def test_failing_verify_never_commits_state_episodes_or_voice() -> None:
    with _arthur_world() as world:
        tl = world.timeline("main")
        runner = StepRunner(
            tl,
            extractor=_candidate_extractor(),
            verifier=VerificationService(tl),
        )
        query = RetrievalQuery(text="Arthur looked toward the gate.", lang="sr")

        with pytest.raises(VerificationBlockedError) as exc_info:
            runner.run_step(
                1,
                'Arthur said, "The gate is sealed by the king\'s command!"',
                query=query,
                draft_text="Arthur pogleda kapiju.",
                verify_draft=True,
                harvest_voice=True,
            )

        error = exc_info.value
        assert error.scorecard.passed is False
        assert error.scorecard.error_count >= 1
        assert error.trace is not None
        assert error.trace.status == "rolled_back"
        assert error.trace.error is not None
        assert len(error.trace.verification_traces) == 1
        assert error.trace.verification_traces[0].passed is False
        assert error.trace.committed_episode_ids == []

        # No state, episodes, voice rows, or checkpoint-less step were committed.
        assert tl.info().head_step == 0
        arthur = {e.entity_id: e for e in tl.snapshot(0).entities}["char_arthur"]
        assert arthur.state == {}
        assert tl.snapshot(1, include_episodes=True).episodes == ()
        assert world.store.voice.get_lineage("main", 1, "char_arthur") == []


def test_sanitizer_commits_only_after_reverification_passes() -> None:
    with _arthur_world() as world:
        tl = world.timeline("main")
        query = RetrievalQuery(text="Arthur looked toward the gate.", lang="sr")
        calls: list[str] = []

        def _still_bad(ctx: Any, draft: str, scorecard: Any) -> str:
            calls.append(f"bad:{scorecard.error_count}:{draft}")
            return "Arthur i dalje stoji pred kapijom."

        runner = StepRunner(
            tl,
            extractor=_candidate_extractor(),
            verifier=VerificationService(tl),
            on_verify_failure="sanitize",
            sanitizer=_still_bad,
        )
        with pytest.raises(VerificationBlockedError) as exc_info:
            runner.run_step(
                1,
                "CAND_0 scene.",
                query=query,
                draft_text="Arthur stoji pred kapijom.",
                verify_draft=True,
            )

        assert calls and calls[0].startswith("bad:")
        assert len(exc_info.value.trace.verification_traces) == 2  # type: ignore[union-attr]
        assert exc_info.value.trace.verification_traces[0].passed is False  # type: ignore[union-attr]
        assert exc_info.value.trace.verification_traces[1].passed is False  # type: ignore[union-attr]
        assert tl.info().head_step == 0

        def _fixed(ctx: Any, draft: str, scorecard: Any) -> str:
            calls.append(f"fixed:{scorecard.error_count}:{draft}")
            return "Artur stoji pred kapijom."

        runner.sanitizer = _fixed
        result = runner.run_step(
            1,
            "CAND_0 scene.",
            query=query,
            draft_text="Arthur stoji pred kapijom.",
            verify_draft=True,
        )

        assert calls[-1].startswith("fixed:")
        assert result.trace.status == "committed"
        assert len(result.trace.verification_traces) == 2
        assert result.trace.verification_traces[0].passed is False
        assert result.trace.verification_traces[1].passed is True
        assert result.commit is not None
        assert tl.info().head_step == 1
        arthur = {e.entity_id: e for e in tl.snapshot(1).entities}["char_arthur"]
        assert arthur.state["candidate"] == "0"
        episode_ids = {
            episode.episode_id
            for episode in tl.snapshot(1, include_episodes=True).episodes
        }
        assert "ep_candidate_0" in episode_ids


def _best_of_n_world_and_verifier() -> tuple[World, VerificationService, CallableExtractor]:
    world = _arthur_world()
    tl = world.timeline("main")
    rules = [*default_verification_rules(), _warning_rule()]
    verifier = VerificationService(tl, rules=rules)
    return world, verifier, _candidate_extractor()


def test_best_of_n_promotes_highest_scoring_clean_candidate_without_orphans() -> None:
    world, verifier, extractor = _best_of_n_world_and_verifier()
    try:
        tl = world.timeline("main")
        runner = StepRunner(tl, extractor=extractor, verifier=verifier)
        candidates = [
            'Arthur said, "CAND_0 the gate is sealed!"',
            'Artur said, "CAND_1 the gate is sealed!" WARN',
            'Artur said, "CAND_2 the gate is sealed by royal command!"',
            'Artur said, "CAND_3 the gate is sealed!" WARN WARN',
        ]

        result = runner.run_best_of_n(
            1,
            candidates,
            query=RetrievalQuery(text="Arthur looked toward the gate.", lang="sr"),
            extract_on_candidates=True,
        )

        assert result.winner_index == 2
        assert result.winner_text == candidates[2]
        assert result.commit is not None
        assert result.commit.timeline_id == "main"
        assert result.trace is not None
        assert result.trace.timeline_id == "main"
        assert result.trace.status == "committed"
        assert result.trace.verification_traces[-1].passed is True
        assert [candidate.draft_text for candidate in result.candidates] == candidates
        assert result.candidates[0].scorecard.passed is False
        assert [result.candidates[i].scorecard.passed for i in (1, 2, 3)] == [
            True,
            True,
            True,
        ]
        assert (
            result.candidates[2].scorecard.overall_score
            > result.candidates[1].scorecard.overall_score
            > result.candidates[3].scorecard.overall_score
        )

        # Only the winning branch's rows reached the parent timeline.
        assert tl.info().head_step == 1
        arthur = {e.entity_id: e for e in tl.snapshot(1).entities}["char_arthur"]
        assert arthur.state["candidate"] == "2"
        episode_ids = {
            episode.episode_id
            for episode in tl.snapshot(1, include_episodes=True).episodes
        }
        assert episode_ids == {"ep_candidate_2"}

        # Speculative branches never materialize as timelines or loser rows.
        assert [info.timeline_id for info in world.list_timelines()] == ["main"]
        assert world.store.voice.get_lineage("main", 1, "char_arthur") == []
    finally:
        world.close()


def test_best_of_n_harvests_voice_only_from_the_winning_branch() -> None:
    scorer = CallableVoiceQualityScorer(
        lambda candidate, metadata, context: VoiceScoreResult(
            score=9.2, reason="distinctive"
        )
    )
    with World(
        ":memory:",
        policy=translation_config(),
        plugins=WorldPlugins(voice_scorer=scorer),
    ) as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(
                entity_id="char_arthur",
                canonical_name="Arthur",
                base_attributes={"target_name": "Artur", "target_lang": "sr"},
            ),
            step=0,
        )
        verifier = VerificationService(
            tl, rules=[*default_verification_rules(), _warning_rule()]
        )
        runner = StepRunner(tl, extractor=_candidate_extractor(), verifier=verifier)
        lines = {
            0: 'Arthur said, "CAND_0 the eastern gate remains sealed until the royal standard returns at dawn!" WARN WARN',
            1: 'Arthur said, "CAND_1 the northern gate remains sealed until the royal standard returns at dawn!" WARN',
            2: 'Arthur said, "CAND_2 the western gate remains sealed until the royal standard returns at dawn!"',
        }
        result = runner.run_best_of_n(
            1,
            list(lines.values()),
            query=RetrievalQuery(
                text="The guards waited at the gate.", lang="sr"
            ),
            extract_on_candidates=True,
            harvest_voice=True,
        )

        assert result.winner_index == 2
        assert result.commit is not None
        lineage = world.store.voice.get_lineage("main", 1, "char_arthur")
        assert len(lineage) == 1
        assert "CAND_2" in lineage[0][0].text
        assert all("CAND_0" not in ex.text for ex, _ in lineage)
        assert all("CAND_1" not in ex.text for ex, _ in lineage)
        episode_ids = {
            episode.episode_id
            for episode in tl.snapshot(1, include_episodes=True).episodes
        }
        assert episode_ids == {"ep_candidate_2"}


def test_best_of_n_without_candidate_extraction_extracts_only_winner() -> None:
    with _arthur_world() as world:
        tl = world.timeline("main")
        verifier = VerificationService(
            tl, rules=[*default_verification_rules(), _warning_rule()]
        )
        extract_calls: list[str] = []
        base = _candidate_extractor()

        def _counting_extract(prompt: str, schema: dict[str, Any]) -> Any:
            extract_calls.append(prompt)
            assert base.fn is not None
            return base.fn(prompt, schema)

        extractor = CallableExtractor(_counting_extract, model="stub")
        runner = StepRunner(tl, extractor=extractor, verifier=verifier)

        result = runner.run_best_of_n(
            1,
            [
                "Arthur spoke loudly. CAND_0",
                "Artur spoke calmly. CAND_1",
                "Artur spoke softly. CAND_2 WARN",
            ],
            query=RetrievalQuery(text="Arthur spoke.", lang="sr"),
            extract_on_candidates=False,
        )

        assert result.winner_index == 1
        assert result.commit is not None
        assert len(extract_calls) == 1
        assert "CAND_1" in extract_calls[0]
        arthur = {e.entity_id: e for e in tl.snapshot(1).entities}["char_arthur"]
        assert arthur.state["candidate"] == "1"
        assert [info.timeline_id for info in world.list_timelines()] == ["main"]


def test_best_of_n_raises_when_no_candidate_passes() -> None:
    with _arthur_world() as world:
        tl = world.timeline("main")
        runner = StepRunner(
            tl,
            extractor=_candidate_extractor(),
            verifier=VerificationService(tl),
        )
        with pytest.raises(VerificationBlockedError) as exc_info:
            runner.run_best_of_n(
                1,
                ["Arthur CAND_0", "Arthur CAND_1"],
                query=RetrievalQuery(text="Arthur spoke.", lang="sr"),
                extract_on_candidates=True,
            )

        assert exc_info.value.scorecard.passed is False
        assert exc_info.value.trace is not None
        assert tl.info().head_step == 0
        assert [info.timeline_id for info in world.list_timelines()] == ["main"]


def test_best_of_n_sanitizes_best_candidate_when_none_pass() -> None:
    with _arthur_world() as world:
        tl = world.timeline("main")
        runner = StepRunner(
            tl,
            extractor=_candidate_extractor(),
            verifier=VerificationService(tl),
            on_verify_failure="sanitize",
            sanitizer=lambda ctx, draft, scorecard: "Artur CAND_0",
        )
        result = runner.run_best_of_n(
            1,
            ["Arthur CAND_0", "Arthur CAND_1"],
            query=RetrievalQuery(text="Arthur spoke.", lang="sr"),
            extract_on_candidates=True,
        )

        # Both original drafts failed; the top-scoring branch was sanitized and
        # re-verified, then promoted only after the sanitized draft passed.
        assert result.candidates[0].scorecard.passed is False
        assert result.candidates[1].scorecard.passed is False
        assert result.winner_index == 0
        assert result.commit is not None
        assert result.trace is not None
        assert result.trace.verification_traces[0].passed is False
        assert result.trace.verification_traces[-1].passed is True
        arthur = {e.entity_id: e for e in tl.snapshot(1).entities}["char_arthur"]
        assert arthur.state["candidate"] == "0"
