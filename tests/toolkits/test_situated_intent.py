"""Situated intent, POV-safe digests, and composable prompt adapter tests.

Every test is offline: LLM clients are deterministic fake ``JsonCompletionClient``
implementations and no network calls are made.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from canonarc import (
    EntityRecord,
    EpisodeRecord,
    EpistemicUpdate,
    POVSpec,
    StepDelta,
    VoiceExemplar,
    World,
    WorldPolicy,
)
from canonarc.engine import RetrievalQuery
from canonarc.extractors import CallableExtractor, TokenUsage, UsageCollector
from canonarc.models import (
    DyadicVoiceOverride,
    EdgeDelta,
    EntityDelta,
    EpistemicDiffReport,
    ProjectedEntity,
    SituatedDigest,
    SituatedIntent,
)
from canonarc.presets import (
    ConversationalAdapter,
    InteractiveFictionAdapter,
    NarrativeToMAdapter,
    PromptAdapter,
    SimulationAdapter,
    SituatedPromptAdapter,
    format_situated_block,
)
from canonarc.workflows import (
    LLMIntentSynthesizer,
    StepRunner,
    apply_intent_to_context,
    build_intent_synthesis_prompt,
    build_situated_digest,
)
from canonarc.workflows.traces import _build_transaction_usage_summary

# ---------------------------------------------------------------------------
# Fake LLM clients / synthesizers (offline)
# ---------------------------------------------------------------------------


class _ScriptedJsonClient:
    """Minimal deterministic JsonCompletionClient returning queued responses."""

    model = "scripted-intent-model"

    def __init__(self, responses: list[str], usage: TokenUsage | None = None) -> None:
        self.responses = list(responses)
        self.usage = usage or TokenUsage(prompt_tokens=10, completion_tokens=5)
        self.prompts: list[str] = []
        self.system_prompts: list[str | None] = []

    def call_json_api(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> tuple[str, TokenUsage]:
        self.prompts.append(prompt)
        self.system_prompts.append(system_prompt)
        response = self.responses.pop(0)
        return response, TokenUsage.from_dict(self.usage.to_dict())


class _RecordingSynth:
    """Deterministic IntentSynthesizer that records invocations."""

    def __init__(self, intent: SituatedIntent | None = None) -> None:
        self.intent = intent
        self.calls: list[str] = []

    def synthesize(
        self,
        ctx: Any,
        digest: SituatedDigest,
        *,
        stimulus: str = "",
    ) -> SituatedIntent:
        self.calls.append(stimulus)
        base = self.intent or SituatedIntent(focal_entity_id=digest.focal_entity_id)
        return base.model_copy(update={"focal_entity_id": digest.focal_entity_id})


# ---------------------------------------------------------------------------
# World builders
# ---------------------------------------------------------------------------


def _court_world(*, secret_overhear: bool = False) -> World:
    """Arthur + Merlin witness a prophecy; Mordred is absent, then enters."""
    world = World(":memory:")
    tl = world.timeline("main")
    for entity_id, name, location in (
        ("char_arthur", "Arthur", "hall"),
        ("char_merlin", "Merlin", "hall"),
        ("char_mordred", "Mordred", "away"),
    ):
        tl.entities.register(
            EntityRecord(
                entity_id=entity_id,
                canonical_name=name,
                state={"location_id": location},
            ),
            step=0,
        )
    tl.commit_step(
        5,
        delta=StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_prophecy",
                    predicate="prophecy",
                    summary="Arthur and Merlin discussed the dragon prophecy.",
                    participants={
                        "char_arthur": "actor",
                        "char_merlin": "listener",
                    },
                    witnesses=["char_arthur", "char_merlin"],
                    location_id="hall",
                    salience=9.0,
                )
            ]
        ),
    )
    if secret_overhear:
        tl.commit_step(
            6,
            delta=StepDelta(
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["char_mordred"],
                        target_type="episode",
                        target_key="ep_prophecy",
                        source="perception",
                    )
                ]
            ),
        )
    tl.commit_step(
        10,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="char_mordred", state={"location_id": "hall"})]
        ),
    )
    return world


def _court_query() -> RetrievalQuery:
    return RetrievalQuery(
        text="Arthur and Merlin discussed the dragon prophecy as Mordred entered.",
        mentions=("Arthur", "Merlin", "Mordred"),
        pov=POVSpec.single("char_arthur"),
        top_k_episodes=5,
        top_k_voice=3,
    )


def _single_character_world(*, private_state: dict[str, Any] | None = None) -> World:
    world = World(":memory:")
    tl = world.timeline("main")
    tl.entities.register(
        EntityRecord(
            entity_id="char_arthur",
            canonical_name="Arthur",
            state={"mood": "calm", "location_id": "hall"},
            private_state=dict(private_state or {}),
        ),
        step=0,
    )
    return world


def _routine_query() -> RetrievalQuery:
    return RetrievalQuery(
        text="Arthur waited quietly.",
        mentions=("Arthur",),
        pov=POVSpec.single("char_arthur"),
        top_k_episodes=5,
    )


def _rupture_world() -> World:
    """Arthur's mood/stance rupture plus an inner-vs-facade split toward Merlin."""
    world = World(":memory:")
    tl = world.timeline("main")
    for entity_id, name in (("char_arthur", "Arthur"), ("char_merlin", "Merlin")):
        tl.entities.register(
            EntityRecord(
                entity_id=entity_id,
                canonical_name=name,
                state={"mood": "calm", "location_id": "hall"},
            ),
            step=0,
        )
    tl.commit_step(
        10,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="char_arthur",
                    state={"mood": "furious"},
                    caused_by_episode_id="ep_arg",
                    reason="Merlin concealed the prophecy",
                )
            ],
            edges=[
                EdgeDelta(
                    source_id="char_arthur",
                    target_id="char_merlin",
                    relation_type="stance",
                    state={"register": "ti", "tone": "furious"},
                    caused_by_episode_id="ep_arg",
                    reason="Concealed the prophecy",
                ),
                EdgeDelta(
                    source_id="char_arthur",
                    target_id="char_merlin",
                    relation_type="facade",
                    state={"register": "Vi", "tone": "cordial"},
                ),
            ],
            episodes=[
                EpisodeRecord(
                    episode_id="ep_arg",
                    predicate="argument",
                    summary="Arthur confronted Merlin over the concealed prophecy.",
                    participants={
                        "char_arthur": "actor",
                        "char_merlin": "target",
                    },
                    witnesses=["char_arthur", "char_merlin"],
                    salience=9.0,
                )
            ],
        ),
    )
    return world


def _rupture_query() -> RetrievalQuery:
    return RetrievalQuery(
        text="Arthur confronted Merlin again in the hall.",
        mentions=("Arthur", "Merlin"),
        pov=POVSpec.single("char_arthur"),
        top_k_episodes=5,
        top_k_voice=3,
    )


# ---------------------------------------------------------------------------
# 1. POV & anti-metagaming safety
# ---------------------------------------------------------------------------


def test_digest_rejects_unfiltered_omniscient_view_by_default() -> None:
    world = _single_character_world()
    try:
        tl = world.timeline("main")
        omniscient_ctx = tl.retrieve_context(
            5, RetrievalQuery(text="Arthur waited.", mentions=("Arthur",))
        )
        assert not omniscient_ctx.is_pov
        with pytest.raises(ValueError, match="POV-projected"):
            build_situated_digest(tl, omniscient_ctx)
        # Supplying focal_entity_id must NOT bypass the POV guard.
        with pytest.raises(ValueError, match="POV-projected"):
            build_situated_digest(
                tl, omniscient_ctx, focal_entity_id="char_arthur"
            )

        # Explicit opt-in still works, but requires an identifiable focal observer.
        digest = build_situated_digest(
            tl, omniscient_ctx, focal_entity_id="char_arthur", allow_omniscient=True
        )
        assert digest.focal_entity_id == "char_arthur"
    finally:
        world.close()


def test_digest_accepts_pov_view_and_infers_focal_observer() -> None:
    world = _single_character_world()
    try:
        tl = world.timeline("main")
        ctx = tl.retrieve_context(5, _routine_query())
        assert ctx.is_pov
        digest = build_situated_digest(tl, ctx)
        assert digest.focal_entity_id == "char_arthur"
        assert digest.step == 5
    finally:
        world.close()


def test_arthur_merlin_mordred_bystander_secrecy_cue() -> None:
    world = _court_world()
    try:
        tl = world.timeline("main")
        ctx = tl.retrieve_context(11, _court_query())
        digest = build_situated_digest(tl, ctx)

        cues = {cue.bystander_id: cue for cue in digest.bystander_cues}
        assert "char_mordred" in cues
        assert cues["char_mordred"].unshared_episode_ids == ["ep_prophecy"]
        assert "char_mordred" in digest.co_present_ids
        # Merlin witnessed the prophecy too, so Arthur must not warn about Merlin.
        assert "ep_prophecy" not in (
            cues.get("char_merlin").unshared_episode_ids if cues.get("char_merlin") else []  # type: ignore[union-attr]
        )
    finally:
        world.close()


def test_secret_eavesdropper_never_leaks_ground_truth_into_subjective_digest() -> None:
    world = _court_world(secret_overhear=True)
    try:
        tl = world.timeline("main")
        ctx = tl.retrieve_context(11, _court_query())
        digest = build_situated_digest(tl, ctx)

        # Arthur has no idea Mordred secretly overheard, so the subjective digest
        # must STILL report the prophecy as unshared from Arthur's point of view.
        mordred_cue = next(
            cue for cue in digest.bystander_cues if cue.bystander_id == "char_mordred"
        )
        assert "ep_prophecy" in mordred_cue.unshared_episode_ids

        # Sanity check: the secret belief really exists in the store.
        mordred_beliefs = tl.epistemics.diff(
            "char_mordred",
            "char_arthur",
            at_step=10,
            perspective="subjective",
            target_types=["episode"],
        )
        assert any(gap.target_key == "ep_prophecy" for gap in mordred_beliefs.gaps)
    finally:
        world.close()


def test_masked_entity_is_never_unmasked_or_diffed(monkeypatch: pytest.MonkeyPatch) -> None:
    world = _court_world()
    try:
        tl = world.timeline("main")
        ctx = tl.retrieve_context(11, _court_query())

        masked = ProjectedEntity(
            entity_id="masked:char_merlin",
            canonical_name="The Grey Pilgrim",
            kind="character",
            state={"location_id": "hall"},
            is_masked=True,
            masked_real_entity_id="char_merlin",
        )
        # Keep only Arthur (focal) and the masked persona in the scene.
        masked_ctx = ctx.model_copy(
            update={
                "entities": [
                    e for e in ctx.entities if e.entity_id == "char_arthur"
                ]
                + [masked]
            }
        )

        diff_calls: list[tuple[str, str]] = []

        def _fake_diff(
            observer_a: str,
            observer_b: str,
            **kwargs: Any,
        ) -> EpistemicDiffReport:
            diff_calls.append((observer_a, observer_b))
            return EpistemicDiffReport(
                timeline_id="main",
                step=10,
                observer_a=observer_a,
                observer_b=observer_b,
                perspective="subjective",
                gaps=[],
            )

        monkeypatch.setattr(tl.epistemics, "diff", _fake_diff)
        digest = build_situated_digest(tl, masked_ctx)

        assert digest.co_present_ids == ["masked:char_merlin"]
        assert diff_calls == []
        assert digest.bystander_cues == []
        assert "char_merlin" not in digest.co_present_ids
    finally:
        world.close()


# ---------------------------------------------------------------------------
# 2. Deterministic digest & latency gate
# ---------------------------------------------------------------------------


def test_routine_turn_requires_no_synthesis_and_makes_zero_llm_calls() -> None:
    world = _single_character_world()
    try:
        tl = world.timeline("main")
        synth = _RecordingSynth()
        runner = StepRunner(tl, adapter=ConversationalAdapter(), intent_synthesizer=synth)

        turn = runner.prepare_turn(5, "Arthur waits.", query=_routine_query())

        assert turn.digest.requires_synthesis is False
        assert turn.intent is None
        assert turn.synthesizer_invoked is False
        assert synth.calls == []
        assert turn.raw_context is turn.context
        assert "Situated Subtext" not in turn.rendered_prompt
    finally:
        world.close()


def test_private_state_triggers_synthesis_gate() -> None:
    world = _single_character_world(private_state={"guilt": "high"})
    try:
        tl = world.timeline("main")
        ctx = tl.retrieve_context(5, _routine_query())
        digest = build_situated_digest(tl, ctx)
        assert digest.private_state == {"guilt": "high"}
        assert digest.requires_synthesis is True
    finally:
        world.close()


def test_trajectory_and_facade_divergence_trigger_synthesis_gate() -> None:
    world = _rupture_world()
    try:
        tl = world.timeline("main")
        ctx = tl.retrieve_context(11, _rupture_query())
        digest = build_situated_digest(tl, ctx)

        assert digest.requires_synthesis is True
        trajectory = next(
            cue for cue in digest.trajectories if cue.subject_key == "char_arthur"
        )
        assert trajectory.shifts["mood"] == ("calm", "furious")
        assert trajectory.caused_by_episode_id == "ep_arg"
        assert trajectory.caused_by_summary == (
            "Arthur confronted Merlin over the concealed prophecy."
        )

        facade = next(
            cue for cue in digest.facade_divergences if cue.target_id == "char_merlin"
        )
        assert facade.inner_stance == {"register": "ti", "tone": "furious"}
        assert facade.outer_facade == {"register": "Vi", "tone": "cordial"}
    finally:
        world.close()


def test_non_layered_relation_never_creates_false_facade_divergence() -> None:
    world = World(":memory:")
    try:
        tl = world.timeline("main")
        for entity_id, name in (("char_arthur", "Arthur"), ("char_merlin", "Merlin")):
            tl.entities.register(
                EntityRecord(entity_id=entity_id, canonical_name=name), step=0
            )
        tl.commit_step(
            10,
            delta=StepDelta(
                edges=[
                    # kinship is NOT in GraphPolicy.edge_layer_order.
                    EdgeDelta(
                        source_id="char_arthur",
                        target_id="char_merlin",
                        relation_type="kinship",
                        state={"closeness": "sworn_brothers"},
                    ),
                    EdgeDelta(
                        source_id="char_arthur",
                        target_id="char_merlin",
                        relation_type="facade",
                        state={"tone": "warm"},
                    ),
                ]
            ),
        )
        ctx = tl.retrieve_context(
            11,
            RetrievalQuery(
                text="Arthur greeted Merlin.",
                mentions=("Arthur", "Merlin"),
                pov=POVSpec.single("char_arthur"),
            ),
        )
        digest = build_situated_digest(tl, ctx)
        assert digest.facade_divergences == []
    finally:
        world.close()


def test_auto_mode_invokes_synthesizer_only_when_digest_requires_it() -> None:
    world = _rupture_world()
    try:
        tl = world.timeline("main")
        synth = _RecordingSynth(
            SituatedIntent(
                focal_entity_id="char_arthur",
                stance_mode="guarded",
                behavioral_goals=["probe Merlin carefully"],
            )
        )
        runner = StepRunner(tl, adapter=ConversationalAdapter(), intent_synthesizer=synth)
        turn = runner.prepare_turn(
            11, "Arthur enters the hall.", query=_rupture_query()
        )
        assert turn.synthesizer_invoked is True
        assert turn.intent is not None
        assert turn.intent.stance_mode == "guarded"
        assert turn.context is not turn.raw_context
        assert synth.calls == ["Arthur enters the hall."]
    finally:
        world.close()


def test_deterministic_mode_never_calls_synthesizer_and_renders_digest() -> None:
    world = _rupture_world()
    try:
        tl = world.timeline("main")
        synth = _RecordingSynth()
        adapter = SituatedPromptAdapter(ConversationalAdapter())
        runner = StepRunner(tl, adapter=adapter, intent_synthesizer=synth)

        turn = runner.prepare_turn(
            11,
            "Arthur enters the hall.",
            query=_rupture_query(),
            mode="deterministic",
        )

        assert synth.calls == []
        assert turn.intent is None
        assert turn.synthesizer_invoked is False
        assert "Situated Subtext & Response Directives:" in turn.rendered_prompt
        assert "Recent state shifts" in turn.rendered_prompt
        assert "Inner stance vs. outer facade" in turn.rendered_prompt
    finally:
        world.close()


# ---------------------------------------------------------------------------
# 3. LLM synthesizer robustness
# ---------------------------------------------------------------------------


def _episode_world() -> World:
    world = World(":memory:")
    tl = world.timeline("main")
    tl.entities.register(
        EntityRecord(entity_id="char_arthur", canonical_name="Arthur"), step=0
    )
    tl.commit_step(
        5,
        delta=StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_real",
                    predicate="event",
                    summary="Arthur remembered the real event.",
                    participants={"char_arthur": "actor"},
                    witnesses=["char_arthur"],
                    salience=8.0,
                )
            ]
        ),
    )
    return world


def _episode_ctx(world: World) -> Any:
    tl = world.timeline("main")
    return tl.retrieve_context(
        6,
        RetrievalQuery(
            text="Arthur remembered the real event.",
            mentions=("Arthur",),
            pov=POVSpec.single("char_arthur"),
            top_k_episodes=5,
        ),
    )


def test_llm_synthesizer_parses_fenced_json_and_sanitizes_output() -> None:
    world = _episode_world()
    try:
        tl = world.timeline("main")
        ctx = _episode_ctx(world)
        digest = build_situated_digest(tl, ctx)
        payload = {
            "focal_entity_id": "char_hallucinated",
            "stance_mode": "guarded",
            "appraisal": "Wary, but composed.",
            "active_tensions": ["Merlin is hiding something"],
            "relevant_episode_ids": ["ep_real", "ep_hallucinated"],
            "behavioral_goals": ["goal one", "goal two", "goal three", "goal four", "goal five"],
            "must_conceal_or_avoid": ["do not reveal the prophecy"],
            "voice_overrides": [
                {"addressee_id": "char_merlin", "constraints": {"register": "Vi"}},
                {"addressee_id": "char_merlin", "constraints": {"tone": "cold"}},
            ],
        }
        client = _ScriptedJsonClient([f"```json\n{json.dumps(payload)}\n```"])
        synth = LLMIntentSynthesizer(client)

        intent = synth.synthesize(ctx, digest, stimulus="Mordred enters.")

        assert intent.focal_entity_id == "char_arthur"
        assert intent.relevant_episode_ids == ["ep_real"]
        assert intent.behavioral_goals == ["goal one", "goal two", "goal three", "goal four"]
        assert len(intent.voice_overrides) == 1
        assert client.prompts[0].startswith("Focal entity: char_arthur")
        assert "Never invent hidden hostility" in (client.system_prompts[0] or "")
        assert "never quoted dialogue lines" in (client.system_prompts[0] or "")
        assert synth.last_usage.api_calls == 1
        assert synth.total_usage.api_calls == 1
    finally:
        world.close()


def test_llm_synthesizer_retries_malformed_json_and_accumulates_usage() -> None:
    world = _episode_world()
    try:
        tl = world.timeline("main")
        ctx = _episode_ctx(world)
        digest = build_situated_digest(tl, ctx)
        valid = json.dumps(
            {"focal_entity_id": "char_arthur", "stance_mode": "direct"}
        )
        client = _ScriptedJsonClient(["this is not json", valid])
        synth = LLMIntentSynthesizer(client, max_retries=1)

        intent = synth.synthesize(ctx, digest)

        assert intent.stance_mode == "direct"
        assert len(client.prompts) == 2
        assert "Previous output failed JSON validation" in client.prompts[1]
        assert synth.last_usage.retry_count == 1
        assert synth.last_usage.validation_errors == 1
        assert synth.total_usage.api_calls == 2

        # A second successful call accumulates into total_usage.
        client.responses.append(valid)
        synth.synthesize(ctx, digest)
        assert synth.total_usage.api_calls == 3
        assert synth.last_usage.api_calls == 1

        # Usage events must expose validation failures to StepTrace aggregation.
        usage = UsageCollector()
        retry_synth = LLMIntentSynthesizer(
            _ScriptedJsonClient(["still not json", valid]), max_retries=1
        )
        with usage.stage("intent_synthesis"):
            retry_synth.synthesize(ctx, digest)
        stage = _build_transaction_usage_summary(usage.events).stages[
            "intent_synthesis"
        ]
        assert stage.api_calls == 2
        assert stage.retry_count == 1
        assert stage.validation_errors == 1
    finally:
        world.close()


def test_llm_synthesizer_direct_fast_path_is_not_paranoid() -> None:
    world = _episode_world()
    try:
        tl = world.timeline("main")
        ctx = _episode_ctx(world)
        digest = build_situated_digest(tl, ctx)
        client = _ScriptedJsonClient(
            [
                json.dumps(
                    {
                        "focal_entity_id": "char_arthur",
                        "stance_mode": "direct",
                        "appraisal": "Calm and straightforward.",
                        "active_tensions": [],
                        "relevant_episode_ids": [],
                        "behavioral_goals": ["answer plainly"],
                        "must_conceal_or_avoid": [],
                        "voice_overrides": [],
                    }
                )
            ]
        )
        intent = LLMIntentSynthesizer(client).synthesize(ctx, digest, stimulus="Hello.")
        block = format_situated_block(intent=intent)
        assert "Stance Mode: **direct**" in block
        assert "Active Tensions" not in block
        assert "Do Not Reveal / Avoid" not in block
        assert "hostility" not in block.lower()
    finally:
        world.close()


def test_intent_prompt_includes_state_cues_and_stimulus() -> None:
    world = _rupture_world()
    try:
        tl = world.timeline("main")
        ctx = tl.retrieve_context(11, _rupture_query())
        digest = build_situated_digest(tl, ctx)
        system_prompt, user_prompt = build_intent_synthesis_prompt(
            ctx, digest, stimulus="Arthur sees Merlin approach."
        )
        assert "routine" in system_prompt
        assert "Focal entity: char_arthur" in user_prompt
        assert "mood: 'calm' -> 'furious'" in user_prompt
        assert "ep_arg" in user_prompt
        assert "outer facade" in user_prompt
        assert "Arthur sees Merlin approach." in user_prompt
    finally:
        world.close()


# ---------------------------------------------------------------------------
# 4. Tier 5 Voice Bank re-ranking synchronization
# ---------------------------------------------------------------------------


def _voice_world() -> World:
    world = World(":memory:")
    tl = world.timeline("main")
    for entity_id, name in (("char_arthur", "Arthur"), ("char_merlin", "Merlin")):
        tl.entities.register(
            EntityRecord(entity_id=entity_id, canonical_name=name), step=0
        )
    tl.commit_step(
        5,
        delta=StepDelta(
            edges=[
                EdgeDelta(
                    source_id="char_arthur",
                    target_id="char_merlin",
                    relation_type="stance",
                    state={"register": "ti", "tone": "furious"},
                )
            ]
        ),
        exemplars=[
            VoiceExemplar(
                exemplar_id="ex_ti_furious",
                step=5,
                speaker_id="char_arthur",
                addressee_id="char_merlin",
                text="Prestani sa tim trikovima odmah, Merline!",
                metadata={"register": "ti", "tone": "furious"},
                quality_score=9.5,
            ),
            VoiceExemplar(
                exemplar_id="ex_vi_cold",
                step=5,
                speaker_id="char_arthur",
                addressee_id="char_merlin",
                text="Vase Velicanstvo, molim Vas za trenutak.",
                metadata={"register": "Vi", "tone": "cold"},
                quality_score=9.5,
            ),
            VoiceExemplar(
                exemplar_id="ex_merlin",
                step=5,
                speaker_id="char_merlin",
                addressee_id="char_arthur",
                text="Arthur, listen to me now.",
                metadata={"register": "ti", "tone": "calm"},
                quality_score=9.0,
            ),
        ],
    )
    return world


def test_voice_bank_reranking_swaps_focal_register_without_db_writes() -> None:
    world = _voice_world()
    try:
        tl = world.timeline("main")
        query = RetrievalQuery(
            text="Arthur spoke to Merlin.",
            mentions=("Arthur", "Merlin"),
            pov=POVSpec.single("char_arthur"),
            top_k_voice=3,
        )
        ctx = tl.retrieve_context(10, query)
        assert [ex.exemplar_id for ex in ctx.voice_exemplars] == [
            "ex_ti_furious",
            "ex_merlin",
        ]

        lineage_before = tl._runtime.store.voice.get_lineage("main", 9, "char_arthur")
        head_before = tl.info().head_step
        intent = SituatedIntent(
            focal_entity_id="char_arthur",
            stance_mode="guarded",
            voice_overrides=[
                DyadicVoiceOverride(
                    addressee_id="char_merlin",
                    constraints={"register": "Vi", "tone": "cold"},
                )
            ],
        )
        projected = apply_intent_to_context(
            tl, ctx, intent, query_text="Arthur spoke to Merlin."
        )

        projected_by_speaker = {
            ex.speaker_id: ex for ex in projected.voice_exemplars if ex.exemplar_id
        }
        assert projected_by_speaker["char_arthur"].exemplar_id == "ex_vi_cold"
        assert projected_by_speaker["char_merlin"].exemplar_id == "ex_merlin"
        # Original context is untouched (pure projection).
        assert [ex.exemplar_id for ex in ctx.voice_exemplars] == [
            "ex_ti_furious",
            "ex_merlin",
        ]
        # Zero DB writes: lineage and head are unchanged.
        lineage_after = tl._runtime.store.voice.get_lineage("main", 9, "char_arthur")
        assert [ex.exemplar_id for ex, _ in lineage_after] == [
            ex.exemplar_id for ex, _ in lineage_before
        ]
        assert tl.info().head_step == head_before
    finally:
        world.close()


def _override_synth() -> _RecordingSynth:
    return _RecordingSynth(
        SituatedIntent(
            focal_entity_id="char_arthur",
            stance_mode="guarded",
            voice_overrides=[
                DyadicVoiceOverride(
                    addressee_id="char_merlin",
                    constraints={"register": "Vi", "tone": "cold"},
                )
            ],
        )
    )


def test_prepare_turn_forwards_top_k_voice_zero() -> None:
    world = _voice_world()
    try:
        tl = world.timeline("main")
        runner = StepRunner(
            tl, adapter=ConversationalAdapter(), intent_synthesizer=_override_synth()
        )
        query = RetrievalQuery(
            text="Arthur spoke to Merlin.",
            mentions=("Arthur", "Merlin"),
            pov=POVSpec.single("char_arthur"),
            top_k_voice=0,
        )
        turn = runner.prepare_turn(10, "Arthur speaks.", query=query, mode="always")
        # Voice retrieval was disabled; re-ranking must not inject exemplars.
        assert turn.raw_context.voice_exemplars == []
        assert turn.context.voice_exemplars == []
    finally:
        world.close()


def _many_voice_world(count: int = 5) -> World:
    world = World(":memory:")
    tl = world.timeline("main")
    for entity_id, name in (("char_arthur", "Arthur"), ("char_merlin", "Merlin")):
        tl.entities.register(
            EntityRecord(entity_id=entity_id, canonical_name=name), step=0
        )
    tl.commit_step(
        5,
        delta=StepDelta(
            edges=[
                EdgeDelta(
                    source_id="char_arthur",
                    target_id="char_merlin",
                    relation_type="stance",
                    state={"register": "Vi", "tone": "cold"},
                )
            ]
        ),
        exemplars=[
            VoiceExemplar(
                exemplar_id=f"ex_vi_{index}",
                step=5,
                speaker_id="char_arthur",
                addressee_id="char_merlin",
                text=f"Vase Velicanstvo, molim Vas, broj {index}.",
                metadata={"register": "Vi", "tone": "cold"},
                quality_score=9.5,
            )
            for index in range(count)
        ],
    )
    return world


def test_prepare_turn_forwards_top_k_voice_five() -> None:
    world = _many_voice_world(5)
    try:
        tl = world.timeline("main")
        runner = StepRunner(
            tl, adapter=ConversationalAdapter(), intent_synthesizer=_override_synth()
        )
        query = RetrievalQuery(
            text="Arthur spoke to Merlin.",
            mentions=("Arthur", "Merlin"),
            pov=POVSpec.single("char_arthur"),
            top_k_voice=5,
        )
        turn = runner.prepare_turn(10, "Arthur speaks.", query=query, mode="always")
        focal_ids = [
            ex.exemplar_id
            for ex in turn.context.voice_exemplars
            if ex.speaker_id == "char_arthur"
        ]
        assert len(focal_ids) == 5
        assert set(focal_ids) == {f"ex_vi_{index}" for index in range(5)}
    finally:
        world.close()


def test_prepare_turn_forwards_inclusive_retrieval_cutoff() -> None:
    world = World(":memory:")
    try:
        tl = world.timeline("main")
        for entity_id, name in (("char_arthur", "Arthur"), ("char_merlin", "Merlin")):
            tl.entities.register(
                EntityRecord(entity_id=entity_id, canonical_name=name), step=0
            )
        tl.commit_step(
            5,
            delta=StepDelta(
                edges=[
                    EdgeDelta(
                        source_id="char_arthur",
                        target_id="char_merlin",
                        relation_type="stance",
                        state={"register": "ti", "tone": "furious"},
                    )
                ]
            ),
            exemplars=[
                VoiceExemplar(
                    exemplar_id="ex_old",
                    step=5,
                    speaker_id="char_arthur",
                    addressee_id="char_merlin",
                    text="Prestani, Merline, odmah!",
                    metadata={"register": "ti", "tone": "furious"},
                    quality_score=9.5,
                )
            ],
        )
        # Commit BOTH the new stance and exemplar at the retrieval step itself.
        tl.commit_step(
            10,
            delta=StepDelta(
                edges=[
                    EdgeDelta(
                        source_id="char_arthur",
                        target_id="char_merlin",
                        relation_type="stance",
                        state={"register": "Vi", "tone": "cold"},
                    )
                ]
            ),
            exemplars=[
                VoiceExemplar(
                    exemplar_id="ex_at_step",
                    step=10,
                    speaker_id="char_arthur",
                    addressee_id="char_merlin",
                    text="Vase Velicanstvo, molim Vas.",
                    metadata={"register": "Vi", "tone": "cold"},
                    quality_score=9.5,
                )
            ],
        )
        runner = StepRunner(
            tl, adapter=ConversationalAdapter(), intent_synthesizer=_override_synth()
        )
        query = RetrievalQuery(
            text="Arthur spoke to Merlin.",
            mentions=("Arthur", "Merlin"),
            pov=POVSpec.single("char_arthur"),
            top_k_voice=3,
            inclusive=True,
        )
        turn = runner.prepare_turn(10, "Arthur speaks.", query=query, mode="always")
        focal_ids = [
            ex.exemplar_id
            for ex in turn.context.voice_exemplars
            if ex.speaker_id == "char_arthur"
        ]
        assert "ex_at_step" in focal_ids
    finally:
        world.close()


def test_prepare_turn_restricts_reranked_voice_to_disguise_persona() -> None:
    world = World(":memory:")
    try:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(
                entity_id="char_arthur",
                canonical_name="Arthur",
                state={"disguise": "The Grey Pilgrim"},
            ),
            step=0,
        )
        tl.entities.register(
            EntityRecord(entity_id="char_merlin", canonical_name="Merlin"), step=0
        )
        tl.commit_step(
            5,
            delta=StepDelta(
                edges=[
                    EdgeDelta(
                        source_id="char_arthur",
                        target_id="char_merlin",
                        relation_type="stance",
                        state={"register": "Vi", "tone": "cold"},
                    )
                ]
            ),
            exemplars=[
                VoiceExemplar(
                    exemplar_id="ex_persona",
                    step=5,
                    speaker_id="char_arthur",
                    addressee_id="char_merlin",
                    text="Vase Velicanstvo, molim Vas.",
                    metadata={
                        "register": "Vi",
                        "tone": "cold",
                        "persona": "The Grey Pilgrim",
                    },
                    quality_score=9.5,
                ),
                VoiceExemplar(
                    exemplar_id="ex_unmasked",
                    step=5,
                    speaker_id="char_arthur",
                    addressee_id="char_merlin",
                    text="Merline, saslusaj me.",
                    metadata={"register": "Vi", "tone": "cold"},
                    quality_score=9.5,
                ),
            ],
        )
        runner = StepRunner(
            tl, adapter=ConversationalAdapter(), intent_synthesizer=_override_synth()
        )
        query = RetrievalQuery(
            text="Arthur spoke to Merlin.",
            mentions=("Arthur", "Merlin"),
            pov=POVSpec.single("char_arthur"),
            top_k_voice=3,
        )
        turn = runner.prepare_turn(10, "Arthur speaks.", query=query, mode="always")
        focal_ids = [
            ex.exemplar_id
            for ex in turn.context.voice_exemplars
            if ex.speaker_id == "char_arthur"
        ]
        assert focal_ids == ["ex_persona"]
    finally:
        world.close()


# ---------------------------------------------------------------------------
# 5. Episode pruning & causal pins
# ---------------------------------------------------------------------------


def _five_episode_world() -> World:
    world = World(":memory:")
    tl = world.timeline("main")
    tl.entities.register(
        EntityRecord(
            entity_id="char_arthur",
            canonical_name="Arthur",
            state={"mood": "calm"},
        ),
        step=0,
    )
    for index in range(1, 6):
        tl.commit_step(
            index,
            delta=StepDelta(
                episodes=[
                    EpisodeRecord(
                        episode_id=f"ep_{index}",
                        predicate="event",
                        summary=(
                            f"Arthur remembered event number {index} "
                            "about the round table."
                        ),
                        participants={"char_arthur": "actor"},
                        witnesses=["char_arthur"],
                        salience=7.0,
                    )
                ]
            ),
        )
    tl.commit_step(
        6,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="char_arthur",
                    state={"mood": "tense"},
                    caused_by_episode_id="ep_4",
                    reason="Event four still haunted him",
                )
            ]
        ),
    )
    return world


def _five_episode_query() -> RetrievalQuery:
    return RetrievalQuery(
        text="Arthur remembered event number 1 2 3 4 5 about the round table.",
        mentions=("Arthur",),
        pov=POVSpec.single("char_arthur"),
        top_k_episodes=5,
    )


def test_apply_intent_prunes_episodes_and_keeps_causal_pins() -> None:
    world = _five_episode_world()
    try:
        tl = world.timeline("main")
        ctx = tl.retrieve_context(10, _five_episode_query())
        assert len(ctx.episodes) == 5

        intent = SituatedIntent(
            focal_entity_id="char_arthur",
            stance_mode="guarded",
            relevant_episode_ids=["ep_1", "ep_3"],
        )
        pinned = apply_intent_to_context(tl, ctx, intent)
        assert [ep.episode_id for ep in pinned.episodes] == ["ep_4", "ep_3", "ep_1"]

        unpinned = apply_intent_to_context(tl, ctx, intent, keep_causal_pins=False)
        assert [ep.episode_id for ep in unpinned.episodes] == ["ep_3", "ep_1"]

        # Direct stance with no relevant episodes must not blank memory.
        direct = SituatedIntent(focal_entity_id="char_arthur", stance_mode="direct")
        untouched = apply_intent_to_context(tl, ctx, direct)
        assert [ep.episode_id for ep in untouched.episodes] == [
            ep.episode_id for ep in ctx.episodes
        ]
    finally:
        world.close()


def test_prepare_turn_forwards_keep_causal_pins() -> None:
    world = _five_episode_world()
    try:
        tl = world.timeline("main")
        synth = _RecordingSynth(
            SituatedIntent(
                focal_entity_id="char_arthur",
                stance_mode="guarded",
                relevant_episode_ids=["ep_1", "ep_3"],
            )
        )
        runner = StepRunner(
            tl, adapter=ConversationalAdapter(), intent_synthesizer=synth
        )
        query = _five_episode_query()

        pinned = runner.prepare_turn(10, "Arthur remembers.", query=query, mode="always")
        assert "ep_4" in {ep.episode_id for ep in pinned.context.episodes}

        unpinned = runner.prepare_turn(
            10,
            "Arthur remembers.",
            query=query,
            mode="always",
            keep_causal_pins=False,
        )
        assert {ep.episode_id for ep in unpinned.context.episodes} == {
            "ep_1",
            "ep_3",
        }
    finally:
        world.close()


# ---------------------------------------------------------------------------
# 6. Composable adapter & protocol compatibility
# ---------------------------------------------------------------------------


def test_situated_adapter_satisfies_prompt_adapter_protocol() -> None:
    wrapped = SituatedPromptAdapter(ConversationalAdapter())
    assert isinstance(wrapped, PromptAdapter)
    assert wrapped.extraction_instructions() == ConversationalAdapter().extraction_instructions()
    assert wrapped.extraction_schema(WorldPolicy()) == ConversationalAdapter().extraction_schema(
        WorldPolicy()
    )


@pytest.mark.parametrize(
    "base_factory",
    [
        ConversationalAdapter,
        InteractiveFictionAdapter,
        NarrativeToMAdapter,
        SimulationAdapter,
    ],
)
def test_situated_adapter_wraps_every_builtin_adapter(base_factory: Any) -> None:
    world = _single_character_world()
    try:
        tl = world.timeline("main")
        ctx = tl.retrieve_context(5, _routine_query())
        base = base_factory()
        wrapped = SituatedPromptAdapter(base)
        assert wrapped.render(ctx) == base.render(ctx)

        digest = SituatedDigest(
            focal_entity_id="char_arthur",
            step=ctx.step,
            private_state={"guilt": "high"},
        )
        rendered = wrapped.render_turn(ctx, digest=digest)
        assert rendered.startswith(base.render(ctx))
        assert "#### Situated Subtext & Response Directives:" in rendered
        assert "Private internal state" in rendered
    finally:
        world.close()


def test_format_situated_block_is_empty_when_nothing_is_actionable() -> None:
    empty_digest = SituatedDigest(focal_entity_id="char_arthur", step=1)
    assert format_situated_block(digest=empty_digest) == ""
    # Co-presence alone must not emit a zero-directive section.
    routine_multi = SituatedDigest(
        focal_entity_id="char_arthur",
        step=1,
        co_present_ids=["char_merlin", "char_mordred"],
    )
    assert routine_multi.requires_synthesis is False
    assert format_situated_block(digest=routine_multi) == ""
    assert format_situated_block() == ""


# ---------------------------------------------------------------------------
# 7. End-to-end StepRunner + counterfactual branching
# ---------------------------------------------------------------------------


def _intent_json() -> str:
    return json.dumps(
        {
            "focal_entity_id": "char_arthur",
            "stance_mode": "guarded",
            "appraisal": "Wary of Mordred's sudden arrival.",
            "active_tensions": ["Mordred must not learn the prophecy"],
            "relevant_episode_ids": ["ep_prophecy"],
            "behavioral_goals": ["deflect questions about the prophecy"],
            "must_conceal_or_avoid": ["the dragon prophecy"],
            "voice_overrides": [
                {
                    "addressee_id": "char_merlin",
                    "constraints": {"register": "ti", "tone": "cold"},
                }
            ],
        }
    )


def test_prepare_turn_run_step_and_counterfactual_branch() -> None:
    world = _court_world()
    try:
        tl = world.timeline("main")
        client = _ScriptedJsonClient([_intent_json()])
        adapter = SituatedPromptAdapter(ConversationalAdapter())
        runner = StepRunner(
            tl,
            adapter=adapter,
            extractor=CallableExtractor(fn=lambda prompt, schema: StepDelta()),
            intent_synthesizer=LLMIntentSynthesizer(client),
        )
        query = _court_query()

        turn = runner.prepare_turn(11, "Mordred has entered.", query=query)
        assert turn.synthesizer_invoked is True
        assert turn.intent is not None
        assert turn.intent.stance_mode == "guarded"

        # Simulated user/LLM reply is committed through the normal StepRunner path.
        result = runner.run_step(
            11,
            "Arthur watched Mordred enter and said nothing of the prophecy.",
            query=query,
            prepared_turn=turn,
        )
        trace = result.trace
        assert trace.situated_digest is not None
        assert trace.situated_intent is not None
        assert trace.situated_intent.stance_mode == "guarded"
        assert "intent_synthesis" in trace.usage.stages
        assert trace.usage.stages["intent_synthesis"].api_calls >= 1
        assert trace.usage.api_calls >= 2  # intent synthesis + extraction

        main_head_before_fork = tl.info().head_step

        # Counterfactual branch: override stance and re-render safely.
        alt = tl.branch(at_step=10, name="alt")
        alt_ctx = alt.retrieve_context(11, query)
        alt_digest = build_situated_digest(alt, alt_ctx)
        overridden = turn.intent.model_copy(update={"stance_mode": "confrontational"})
        alt_projected = apply_intent_to_context(alt, alt_ctx, overridden)
        alt_prompt = adapter.render_turn(
            alt_projected, digest=alt_digest, intent=overridden
        )
        assert "Stance Mode: **confrontational**" in alt_prompt

        # Main timeline is untouched by branch preparation/rendering.
        assert tl.info().head_step == main_head_before_fork
        main_ctx = tl.retrieve_context(11, query)
        assert build_situated_digest(tl, main_ctx).focal_entity_id == "char_arthur"
    finally:
        world.close()


def test_run_step_explicit_intent_overrides_prepared_turn() -> None:
    world = _court_world()
    try:
        tl = world.timeline("main")
        synth = _RecordingSynth(
            SituatedIntent(focal_entity_id="char_arthur", stance_mode="guarded")
        )
        runner = StepRunner(
            tl,
            adapter=ConversationalAdapter(),
            extractor=CallableExtractor(fn=lambda prompt, schema: StepDelta()),
            intent_synthesizer=synth,
        )
        query = _court_query()
        turn = runner.prepare_turn(11, "Mordred enters.", query=query, mode="always")
        override = turn.intent.model_copy(update={"stance_mode": "confrontational"})  # type: ignore[union-attr]

        result = runner.run_step(
            11,
            "Arthur glares at Mordred.",
            query=query,
            prepared_turn=turn,
            intent=override,
        )
        # Explicit overrides beat the prepared turn's intent.
        assert result.trace.situated_intent is not None
        assert result.trace.situated_intent.stance_mode == "confrontational"
        assert result.trace.situated_digest == turn.digest
    finally:
        world.close()


# ---------------------------------------------------------------------------
# 8. Architecture / regression smoke gates
# ---------------------------------------------------------------------------


def test_new_layer3_modules_never_touch_store() -> None:
    package_root = Path(__file__).resolve().parents[2] / "src" / "canonarc"
    targets = [
        *sorted((package_root / "workflows" / "intent").glob("*.py")),
    ]
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        store_attributes = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr == "store"
        ]
        assert store_attributes == [], f"{path} accessed .store: {store_attributes}"


def test_layer0_intent_models_do_not_import_upper_layers() -> None:
    package_root = Path(__file__).resolve().parents[2] / "src" / "canonarc"
    tree = ast.parse((package_root / "models" / "intent.py").read_text(encoding="utf-8"))
    imported = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert not any(
        module.startswith(("canonarc.engine", "canonarc.workflows", "canonarc.presets"))
        or module in {"canonarc.engine", "canonarc.workflows", "canonarc.presets"}
        for module in imported
    )
