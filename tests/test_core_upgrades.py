from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pytest

from canonarc import (
    EpisodeInput,
    EpistemicUpdate,
    POVSpec,
    RetrievalQuery,
    StepDelta,
    VoiceExemplar,
    World,
    WorldPlugins,
    WorldPolicy,
)
from canonarc.embedders import CallableEmbedder
from canonarc.hooks import BaseEngineHooks
from canonarc.models import EdgeDelta, EntityDelta, SituatedIntent
from canonarc.policy import VoicePolicy
from canonarc.presets import ConversationalAdapter, SituatedPromptAdapter
from canonarc.voice import IngestionGate
from canonarc.workflows.intent import apply_intent_to_context, build_situated_digest


class _RecordingHooks(BaseEngineHooks):
    def __init__(self) -> None:
        self.rejections: list[tuple[Literal["gate1", "gate2"], str, str, dict[str, Any]]] = []

    def on_gate_rejected(
        self,
        stage: Literal["gate1", "gate2"],
        text: str,
        reason: str,
        metadata: dict[str, Any],
    ) -> None:
        self.rejections.append((stage, text, reason, metadata))


def test_voice_utterance_harvest_and_similarity_gate() -> None:
    with pytest.raises(ValueError, match="max_similarity"):
        VoicePolicy(max_similarity=0.0)
    with pytest.raises(ValueError, match="max_similarity"):
        VoicePolicy(max_similarity=1.2)
    with pytest.raises(ValueError, match="max_similarity"):
        IngestionGate(max_similarity=0.0)

    hooks = _RecordingHooks()
    policy = WorldPolicy(
        voice=VoicePolicy(
            min_words=8,
            max_words=60,
            min_distinctiveness=0.35,
            min_quality=5.0,
            max_similarity=0.80,
            enforce_gate1_on_commit=True,
        )
    )
    world = World(":memory:", policy=policy, plugins=WorldPlugins(hooks=(hooks,)))
    tl = world.timeline("main")

    tl.commit_step(
        0,
        delta=StepDelta(
            entities=[
                EntityDelta(entity_id="player_0", canonical_name="Player 0", kind="character"),
                EntityDelta(entity_id="player_1", canonical_name="Player 1", kind="character"),
            ]
        ),
        # Step-0 short anchor succeeds when bypass_gate=True even though enforce_gate1_on_commit=True.
        exemplars=[
            VoiceExemplar(
                speaker_id="player_0",
                step=0,
                text="Trust voting records.",
                quality_score=2.0,
                metadata={"register": "analytical"},
            )
        ],
        bypass_gate=True,
    )
    assert len(world.store.voice.get_lineage("main", 0, "player_0")) == 1

    # Unquoted utterance containing internal double quotes passes evaluate_utterance & harvest_utterance.
    utterance_1 = (
        'I voted "Yes" on Mission 1 because Player 1 defended a suspicious roster without concrete evidence.'
    )
    res_1 = tl.voice.harvest_utterance(
        utterance_1,
        speaker_id="player_0",
        addressee_id="player_1",
        step=1,
    )
    assert res_1.candidates_extracted == 1
    assert res_1.gate1_rejected == 0
    assert res_1.gate2_rejected == 0
    assert len(res_1.exemplars) == 1
    assert res_1.exemplars[0].text == utterance_1

    commit_1 = tl.commit_step(1, exemplars=res_1.exemplars)
    assert len(commit_1.exemplars) == 1

    # Near-duplicate paraphrase should be rejected by Gate 1 similarity check (> 0.80).
    near_dup = (
        'I voted "Yes" on Mission 1 because Player 1 defended a suspicious roster without evidence.'
    )
    res_dup = tl.voice.harvest_utterance(
        near_dup,
        speaker_id="player_0",
        addressee_id="player_1",
        step=2,
    )
    assert res_dup.exemplars == []
    assert res_dup.candidates_extracted == 1
    assert res_dup.gate1_rejected == 1
    assert any(
        stage == "gate1" and "similarity" in reason
        for stage, _, reason, _ in hooks.rejections
    )

    # Distinct reasoning should pass Gate 1 + Gate 2.
    distinct = (
        "Before endorsing any expedition team, compare who abstained during the second nomination debate."
    )
    res_distinct = tl.voice.harvest_utterance(
        distinct,
        speaker_id="player_0",
        addressee_id="player_1",
        step=2,
    )
    assert len(res_distinct.exemplars) == 1
    assert res_distinct.gate1_rejected == 0

    # enforce_gate1_on_commit=True rejects short/near-duplicate manual VoiceExemplars on commit_step.
    hooks.rejections.clear()
    commit_2 = tl.commit_step(
        2,
        exemplars=[
            VoiceExemplar(speaker_id="player_0", step=2, text="Too short.", quality_score=9.5),
            VoiceExemplar(speaker_id="player_0", step=2, text=near_dup, quality_score=9.5),
            res_distinct.exemplars[0],
        ],
    )
    assert [ex.text for ex in commit_2.exemplars] == [distinct]
    assert len(hooks.rejections) == 2
    assert all(stage == "gate1" for stage, _, _, _ in hooks.rejections)
    assert any("word_count" in reason for _, _, reason, _ in hooks.rejections)
    assert any("similarity" in reason for _, _, reason, _ in hooks.rejections)
    world.close()


def test_retrieval_voice_speakers_scope() -> None:
    world = World(":memory:")
    tl = world.timeline("main")

    entities = [
        EntityDelta(entity_id="table", canonical_name="Round Table", kind="location"),
        *[
            EntityDelta(
                entity_id=f"player_{i}",
                canonical_name=f"Player {i}",
                kind="character",
                state={"location_id": "table"},
            )
            for i in range(5)
        ],
    ]
    exemplars = [
        VoiceExemplar(
            speaker_id=f"player_{i}",
            step=0,
            text=f"Player {i} insists on checking every nomination pattern before trusting anyone at the table.",
            quality_score=9.0,
        )
        for i in range(5)
    ]
    tl.commit_step(0, delta=StepDelta(entities=entities), exemplars=exemplars, bypass_gate=True)

    # 1. Explicit voice_speakers=("player_0",) even when query mentions Player 1 and Player 2.
    ctx_explicit = tl.retrieve_context(
        1,
        RetrievalQuery(
            text="Player 1 and Player 2 argued about the mission roster.",
            location_id="table",
            pov=POVSpec.single("player_0"),
            fallback_on_empty_mentions="all",
            voice_speakers=("player_0",),
            top_k_voice=3,
        ),
    )
    projected_players = {e.entity_id for e in ctx_explicit.entities if e.kind == "character"}
    assert projected_players == {f"player_{i}" for i in range(5)}
    assert len(ctx_explicit.voice_exemplars) == 1
    assert {ex.speaker_id for ex in ctx_explicit.voice_exemplars} == {"player_0"}

    # 2. voice_speakers="pov_only" restricts strictly to POV root ("player_0").
    ctx_pov = tl.retrieve_context(
        1,
        RetrievalQuery(
            text="Player 1 and Player 2 argued about the mission roster.",
            location_id="table",
            pov=POVSpec.single("player_0"),
            fallback_on_empty_mentions="all",
            voice_speakers="pov_only",
            top_k_voice=3,
        ),
    )
    assert {e.entity_id for e in ctx_pov.entities if e.kind == "character"} == {
        f"player_{i}" for i in range(5)
    }
    assert len(ctx_pov.voice_exemplars) == 1
    assert {ex.speaker_id for ex in ctx_pov.voice_exemplars} == {"player_0"}

    # 3. Default voice_speakers=None preserves backward-compatible mention-driven retrieval.
    ctx_default = tl.retrieve_context(
        1,
        RetrievalQuery(
            text="Player 1 and Player 2 argued about the mission roster.",
            location_id="table",
            pov=POVSpec.single("player_0"),
            fallback_on_empty_mentions="all",
            top_k_voice=3,
        ),
    )
    assert {ex.speaker_id for ex in ctx_default.voice_exemplars} == {"player_1", "player_2"}
    world.close()


def test_conversational_adapter_voice_dedup() -> None:
    world = World(":memory:")
    tl = world.timeline("main")

    anchor_text = "As a calm strategist, I examine voting coalitions before making accusations."
    turn1_text = "I reject the proposed team because Player 2 avoided explaining their vote."
    turn2_text = "Let us keep Player 1 on the roster and test Player 3 on the next quest."

    tl.commit_step(
        0,
        delta=StepDelta(
            entities=[
                EntityDelta(entity_id="player_0", canonical_name="Player 0", kind="character"),
                EntityDelta(entity_id="player_1", canonical_name="Player 1", kind="character"),
            ],
            episodes=[
                EpisodeInput(
                    episode_id="ep_night_reveal",
                    predicate="night_reveal",
                    summary="Night reveal: You are Merlin and Player 2 is evil.",
                    participants={"player_0": "observer"},
                    witnesses=["player_0"],
                    salience=9.0,
                )
            ],
        ),
        exemplars=[
            VoiceExemplar(
                exemplar_id="ex_anchor",
                speaker_id="player_0",
                step=0,
                text=anchor_text,
                quality_score=9.5,
            )
        ],
        bypass_gate=True,
    )
    tl.commit_step(
        1,
        delta=StepDelta(
            episodes=[
                EpisodeInput(
                    episode_id="ep_turn_1",
                    predicate="statement",
                    summary=f'Player 0 said: "{turn1_text}"',
                    participants={"player_0": "speaker"},
                    witnesses=["player_0", "player_1"],
                    salience=7.0,
                )
            ]
        ),
        exemplars=[
            VoiceExemplar(
                exemplar_id="ex_turn_1",
                speaker_id="player_0",
                step=1,
                text=turn1_text,
                quality_score=9.0,
            )
        ],
        bypass_gate=True,
    )
    tl.commit_step(
        2,
        delta=StepDelta(
            episodes=[
                EpisodeInput(
                    episode_id="ep_turn_2",
                    predicate="statement",
                    summary=f"Player 0 stated:   {turn2_text.upper()}",
                    participants={"player_0": "speaker"},
                    witnesses=["player_0", "player_1"],
                    salience=7.0,
                )
            ]
        ),
        exemplars=[
            VoiceExemplar(
                exemplar_id="ex_turn_2",
                speaker_id="player_0",
                step=2,
                text=turn2_text,
                quality_score=9.0,
            )
        ],
        bypass_gate=True,
    )

    ctx = tl.retrieve_context(
        3,
        RetrievalQuery(
            pov=POVSpec.single("player_0"),
            fallback_on_empty_mentions="all",
            voice_speakers="pov_only",
            top_k_voice=5,
            top_k_episodes=10,
        ),
    )

    adapter = ConversationalAdapter()
    rendered = adapter.render(ctx)
    prior_section = rendered.split("#### Prior Utterances:")[1]
    # Step-0 anchor is preserved even though ep_night_reveal exists at step=0.
    assert anchor_text in prior_section
    # Turn 1 and Turn 2 exemplars are deduplicated against rendered episode summaries.
    assert turn1_text not in prior_section
    assert turn2_text not in prior_section

    # SituatedPromptAdapter.render_turn() delegates to ConversationalAdapter.render().
    situated = SituatedPromptAdapter(adapter)
    rendered_turn = situated.render_turn(ctx)
    assert anchor_text in rendered_turn.split("#### Prior Utterances:")[1]
    assert turn1_text not in rendered_turn.split("#### Prior Utterances:")[1]

    # When apply_intent_to_context prunes ep_turn_1, ex_turn_1 is retained in Prior Utterances.
    intent = SituatedIntent(
        focal_entity_id="player_0",
        stance_mode="guarded",
        appraisal="Focus only on the night reveal and turn 2.",
        relevant_episode_ids=["ep_night_reveal", "ep_turn_2"],
    )
    pruned_ctx = apply_intent_to_context(tl, ctx, intent)
    rendered_pruned = adapter.render(pruned_ctx)
    pruned_prior = rendered_pruned.split("#### Prior Utterances:")[1]
    assert anchor_text in pruned_prior
    assert turn1_text in pruned_prior
    assert turn2_text not in pruned_prior

    # Disabling deduplication renders all exemplars verbatim.
    raw_adapter = ConversationalAdapter(deduplicate_voice_against_episodes=False)
    raw_prior = raw_adapter.render(ctx).split("#### Prior Utterances:")[1]
    assert anchor_text in raw_prior
    assert turn1_text in raw_prior
    assert turn2_text in raw_prior
    world.close()


def test_ephemeral_branch_zero_embedder_calls() -> None:
    calls: list[str] = []
    fail_on_call = False

    def _embed(text: str) -> np.ndarray:
        if fail_on_call:
            raise AssertionError(f"Unexpected embedder call during lookahead: {text!r}")
        calls.append(text)
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    embedder = CallableEmbedder(_embed, dim=4, embedder_id="test_counting_embedder")
    world = World(":memory:", plugins=WorldPlugins(embedder=embedder))
    tl = world.timeline("main")

    tl.commit_step(
        0,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="player_0",
                    canonical_name="Player 0",
                    kind="character",
                    state={"location_id": "table"},
                ),
                EntityDelta(
                    entity_id="player_1",
                    canonical_name="Player 1",
                    kind="character",
                    state={"location_id": "table"},
                ),
            ],
            episodes=[
                EpisodeInput(
                    episode_id="ep_base",
                    predicate="statement",
                    summary="Player 1 proposed an initial mission team.",
                    participants={"player_1": "speaker"},
                    witnesses=["player_0", "player_1"],
                    salience=6.0,
                )
            ],
        ),
        exemplars=[
            VoiceExemplar(
                speaker_id="player_0",
                step=0,
                text="I weigh every voting record carefully before approving a team.",
                quality_score=9.0,
            )
        ],
        bypass_gate=True,
    )
    assert len(calls) > 0
    calls_before = len(calls)

    # Any embedder call from here on must fail the test.
    fail_on_call = True
    with tl.ephemeral_branch(0, name_prefix="lookahead") as branch:
        assert branch.timeline_id.startswith("lookahead_")
        assert len(world.list_timelines()) == 2

        branch.commit_step(
            1,
            delta=StepDelta(
                edges=[
                    EdgeDelta(
                        source_id="player_0",
                        target_id="player_1",
                        relation_type="stance",
                        state={"trust": "low"},
                    )
                ],
                episodes=[
                    EpisodeInput(
                        episode_id="ep_hypothetical",
                        predicate="accusation",
                        summary="Player 0 hypothetically accused Player 1 of sabotaging Mission 1.",
                        participants={"player_0": "speaker", "player_1": "target"},
                        witnesses=["player_0", "player_1"],
                        salience=8.0,
                    )
                ],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["player_1"],
                        target_type="episode",
                        target_key="ep_hypothetical",
                        status="active",
                        source="testimony",
                        believed_payload={"summary": "Player 0 questioned Player 1's vote."},
                    )
                ],
            ),
            exemplars=[
                VoiceExemplar(
                    speaker_id="player_0",
                    step=1,
                    text="Player 1's vote contradicts everything they claimed in round one.",
                    quality_score=9.0,
                )
            ],
            bypass_gate=True,
            skip_embeddings=True,
            record_checkpoint=False,
        )

        ctx = branch.retrieve_context(
            2,
            RetrievalQuery(
                text="Player 1 defended their mission vote.",
                location_id="table",
                pov=POVSpec.single("player_0"),
                fallback_on_empty_mentions="all",
                voice_speakers="pov_only",
                skip_semantic_scoring=True,
            ),
        )
        assert any(ep.episode_id == "ep_hypothetical" for ep in ctx.episodes)
        assert any(
            edge.source_id == "player_0" and edge.target_id == "player_1"
            for edge in ctx.active_edges
        )
        assert len(ctx.voice_exemplars) >= 1

        digest = build_situated_digest(branch, ctx, focal_entity_id="player_0")
        assert digest.focal_entity_id == "player_0"

    assert len(calls) == calls_before
    assert [t.timeline_id for t in world.list_timelines()] == ["main"]

    # Branch must also be deleted if an exception is raised inside the context manager.
    with (
        pytest.raises(RuntimeError, match="boom"),
        tl.ephemeral_branch(0, name_prefix="err_branch") as err_branch,
    ):
        assert len(world.list_timelines()) == 2
        assert err_branch.timeline_id.startswith("err_branch_")
        raise RuntimeError("boom")

    assert [t.timeline_id for t in world.list_timelines()] == ["main"]
    assert len(calls) == calls_before
    world.close()
