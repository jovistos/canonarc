from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from canonarc import (
    AliasRecord,
    EntityRecord,
    EpisodeRecord,
    EpistemicUpdate,
    StepDelta,
    VoiceExemplar,
    World,
    WorldPlugins,
    WorldPolicy,
)
from canonarc.bible import BibleService
from canonarc.engine import RetrievalQuery, compute_step_hash
from canonarc.extractors import CallableExtractor
from canonarc.models import EdgeDelta, EntityDelta
from canonarc.policy import ALL_TIERS, PROFILE_TIERS, GraphPolicy, TierProfile
from canonarc.presets import TranslationAdapter
from canonarc.workflows import StepRunner
from canonarc.workflows.extraction import (
    build_extraction_messages_for_timeline,
)


class _SpyEmbedder:
    """Embedder that counts every call so we can assert zero embedding work."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.calls: int = 0

    def embed_text(self, text: str) -> np.ndarray:
        self.calls += 1
        return np.ones(self.dim, dtype=np.float32)

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        self.calls += 1
        return [np.ones(self.dim, dtype=np.float32) for _ in texts]


def test_schema_policy_tier_profiles_and_validation() -> None:
    assert GraphPolicy().profile == TierProfile.FULL
    assert GraphPolicy().active_tiers == ALL_TIERS
    assert GraphPolicy.lexicon_only().active_tiers == frozenset({1, 4})
    assert GraphPolicy.state_only().active_tiers == frozenset({1, 2, 3, 4})
    assert GraphPolicy.full().active_tiers == ALL_TIERS
    assert GraphPolicy(profile="lexicon_only").profile is TierProfile.LEXICON_ONLY  # type: ignore[arg-type]
    assert PROFILE_TIERS[TierProfile.LEXICON_ONLY] == frozenset({1, 4})

    custom = GraphPolicy.with_tiers({1, 2, 3, 4, 5})
    assert custom.has_tier(5) is True
    assert custom.has_tier(6) is False

    with pytest.raises(ValueError, match="Tier 1"):
        GraphPolicy.with_tiers({2, 3, 4})

    with pytest.raises(ValueError, match="Invalid tier"):
        GraphPolicy.with_tiers({1, 7})


def test_lexicon_only_zero_llm_zero_embedder_and_checkpoint_resumability(tmp_path: Path) -> None:
    spy_embedder = _SpyEmbedder()
    extractor_calls = 0

    def _fail_if_called(prompt: str, text: str) -> StepDelta:
        nonlocal extractor_calls
        extractor_calls += 1
        raise AssertionError("Extractor must not be called in LEXICON_ONLY profile")

    db_path = tmp_path / "nonfiction.sqlite"
    extractor = CallableExtractor(_fail_if_called)  # type: ignore[arg-type]

    with World(db_path, policy=WorldPolicy.lexicon_only(), plugins=WorldPlugins(embedder=spy_embedder)) as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(
                entity_id="term_gradient_descent",
                kind="term",
                canonical_name="gradient descent",
                base_attributes={
                    "target_name": "gradijentni spust",
                    "gender": "masculine",
                    "declension": "inanimate",
                },
            ),
            aliases=[
                AliasRecord(
                    alias="gradijentnog spusta",
                    entity_id="term_gradient_descent",
                    kind="permanent",
                    lang="sr",
                )
            ],
        )
        tl.entities.register(
            EntityRecord(
                entity_id="term_backprop",
                kind="term",
                canonical_name="backpropagation",
                base_attributes={"target_name": "propagacija unazad"},
            )
        )

        # prev_text mentions backpropagation, current text only mentions gradient descent:
        # LEXICON_ONLY must skip the character-halo pass over prev_text.
        chunk_text = "We optimize the loss using gradient descent."
        chunk_hash = compute_step_hash(chunk_text, model="test-model")
        with tl.step(
            1,
            RetrievalQuery(
                text=chunk_text,
                prev_text="Earlier we introduced backpropagation.",
            ),
            content_hash=chunk_hash,
        ) as tx:
            ctx = tx.context
            assert [e.entity_id for e in ctx.entities] == ["term_gradient_descent"]
            assert ctx.active_edges == []
            assert ctx.related_entities == []
            assert ctx.background_edges == []
            assert ctx.voice_exemplars == []
            assert ctx.episodes == []

            formatted = TranslationAdapter(lexicon_only=True).render(ctx)
            assert "## Terminology & glossary — binding" in formatted
            assert "target='gradijentni spust'" in formatted
            assert "[mood:" not in formatted

            # StepRunner.extract_delta must be a zero-LLM no-op that still allows checkpointing
            outcome = StepRunner(tl, extractor=extractor).extract_delta(tx.context, chunk_text)
            assert outcome.skipped_by_policy is True
            assert outcome.normalized_delta == StepDelta()
            tx.stage_delta(outcome.normalized_delta)

        assert extractor_calls == 0
        assert spy_embedder.calls == 0
        assert tl.checkpoints.is_committed(1, content_hash=chunk_hash) is True
        assert tl.checkpoints.last_step() == 1

        # Explicit calls to disabled tier writers are safe no-ops with zero embeddings
        assert tl.episodes.index(
            2, [EpisodeRecord(summary="ignored", predicate="note")]
        ) == []
        assert tl.voice.index(
            2,
            [
                VoiceExemplar(
                    step=2,
                    speaker_id="term_gradient_descent",
                    text="ignored dialogue line",
                )
            ],
            bypass_gate=True,
        ) == []
        assert spy_embedder.calls == 0

        # apply_delta strips Tier 2/3/6 payloads while keeping Tier 1/4 glossary updates
        tl.commit_step(2, delta=StepDelta(
                entities=[
                    EntityDelta(
                        entity_id="term_gradient_descent",
                        state={"mood": "should_be_stripped"},
                        add_aliases=["GD"],
                    )
                ],
                edges=[
                    EdgeDelta(
                        source_id="term_gradient_descent",
                        target_id="term_backprop",
                        relation_type="stance",
                        state={"register": "formal"},
                    )
                ],
                episodes=[EpisodeRecord(summary="should be dropped")],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["term_gradient_descent"],
                        target_type="episode",
                        target_key="ep_1",
                    )
                ],
            ), record_checkpoint=False)
        assert spy_embedder.calls == 0
        ctx2 = tl.retrieve_context(3, RetrievalQuery(text="GD converges quickly."))
        assert len(ctx2.entities) == 1
        assert ctx2.entities[0].entity_id == "term_gradient_descent"
        assert ctx2.entities[0].state == {}
        assert ctx2.active_edges == []
        assert ctx2.episodes == []

        # BibleService.render defaults include_edges=False in LEXICON_ONLY
        bible_json, res = BibleService(tl).render(format="json")
        parsed = json.loads(bible_json)
        assert "edges" not in parsed
        assert res.edge_count == 0


def test_lexicon_only_requires_no_extractor() -> None:
    """extract_and_commit works in LEXICON_ONLY even when extractor=None."""
    with World(policy=WorldPolicy.lexicon_only()) as world:
        tl = world.timeline("main")
        res = StepRunner(tl).run_step(1, "Intro paragraph.", content_hash="h1")
        assert res.trace.staged_delta == StepDelta()
        assert tl.checkpoints.is_committed(1, content_hash="h1") is True


def test_state_only_enables_tiers_1_to_4_and_prunes_extraction_schema() -> None:
    spy_embedder = _SpyEmbedder()
    captured_prompts: list[str] = []

    def _extractor(prompt: str, text: str) -> StepDelta:
        captured_prompts.append(prompt)
        return StepDelta(
            entities=[
                EntityDelta(entity_id="char_arthur", state={"mood": "furious"}),
            ],
            edges=[
                EdgeDelta(
                    source_id="char_arthur",
                    target_id="char_merlin",
                    relation_type="stance",
                    state={"register": "ti", "tone": "angry"},
                )
            ],
            # Even if LLM emits an episode, STATE_ONLY must drop it and skip embedding
            episodes=[EpisodeRecord(summary="Arthur shouted at Merlin")],
        )

    extractor = CallableExtractor(_extractor)  # type: ignore[arg-type]
    with World(policy=WorldPolicy.state_only(), plugins=WorldPlugins(embedder=spy_embedder)) as world:
        tl = world.timeline("main")
        tl.entities.seed(
            [
                EntityRecord(entity_id="char_arthur", canonical_name="Arthur"),
                EntityRecord(entity_id="char_merlin", canonical_name="Merlin"),
            ]
        )

        # build_extraction_messages prunes Tier 6 fields from JSON schema
        ctx0 = tl.retrieve_context(1, RetrievalQuery(text="Arthur faced Merlin."))
        sys_prompt, user_prompt = build_extraction_messages_for_timeline(tl, ctx0, "Arthur faced Merlin.")
        schema_section = sys_prompt.split("### Target StepDelta JSON Schema:\n\n", 1)[1]
        schema = json.loads(schema_section)
        assert "entities" in schema["properties"]
        assert "edges" in schema["properties"]
        assert "episodes" not in schema["properties"]
        assert "epistemic_updates" not in schema["properties"]
        assert "is_flashback" not in schema["properties"]
        assert "EpisodeRecord" not in schema.get("$defs", {})
        assert "EpistemicUpdate" not in schema.get("$defs", {})
        assert "### Recent Episode IDs" not in user_prompt

        with tl.step(1, RetrievalQuery(text="Arthur shouted at Merlin.")) as tx:
            outcome = StepRunner(tl, extractor=extractor).extract_delta(
                tx.context, "Arthur shouted at Merlin."
            )
            tx.stage_delta(outcome.normalized_delta)
            tx.stage_exemplars(
                [
                    VoiceExemplar(
                        step=1,
                        speaker_id="char_arthur",
                        text="How dare you deceive me!",
                    )
                ],
                bypass_gate=True,
            )

        assert len(captured_prompts) == 1
        assert spy_embedder.calls == 0

        # Next step retrieves Tier 2 edges and Tier 3 mood, but zero voice/episodes
        ctx2 = tl.retrieve_context(2, RetrievalQuery(text="Arthur looked at Merlin."))
        arthur = next(e for e in ctx2.entities if e.entity_id == "char_arthur")
        assert arthur.state["mood"] == "furious"
        assert len(ctx2.active_edges) == 1
        assert ctx2.active_edges[0].state["register"] == "ti"
        assert ctx2.voice_exemplars == []
        assert ctx2.episodes == []

        # BibleService.render defaults include_edges=True in STATE_ONLY
        bible_json, res = BibleService(tl).render(format="json")
        parsed = json.loads(bible_json)
        assert "edges" in parsed
        assert res.edge_count == 1


def test_unified_pipeline_and_mid_project_upgrade_lexicon_to_full(tmp_path: Path) -> None:
    """A single loop handles LEXICON_ONLY and FULL, and a SQLite DB can upgrade cleanly."""
    db_path = tmp_path / "book.sqlite"

    # Phase 1: Start in LEXICON_ONLY
    with World(db_path, policy=WorldPolicy.lexicon_only()) as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(
                entity_id="char_lyra",
                canonical_name="Lyra",
                base_attributes={"target_name": "Lira", "gender": "feminine"},
            )
        )
        StepRunner(tl).run_step(1, "Lyra enters.", content_hash="s1")
        assert tl.checkpoints.is_committed(1, content_hash="s1") is True

    # Phase 2: Reopen same SQLite DB in FULL profile without migration
    with World(db_path, policy=WorldPolicy.full()) as world:
        tl = world.timeline("main")
        assert tl.checkpoints.is_committed(1, content_hash="s1") is True
        tl.commit_step(
            2,
            delta=StepDelta(
                entities=[EntityDelta(entity_id="char_lyra", state={"mood": "determined"})],
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_vault",
                        predicate="discovery",
                        summary="Lyra found the hidden key.",
                        participants={"char_lyra": "actor"},
                        witnesses=["char_lyra"],
                    )
                ],
            ),
            exemplars=[
                VoiceExemplar(
                    step=2,
                    speaker_id="char_lyra",
                    text="We leave at dawn, no matter the cost.",
                    metadata={"register": "formal"},
                )
            ],
            bypass_gate=True,
        )
        ctx = tl.retrieve_context(3, RetrievalQuery(text="Lyra checked the hidden key."))
        assert ctx.entities[0].state["mood"] == "determined"
        assert len(ctx.episodes) == 1
        assert ctx.episodes[0].episode_id == "ep_vault"
        assert len(ctx.voice_exemplars) == 1
