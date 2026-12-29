import subprocess
import sys

import numpy as np
import pytest

from canonarc import EntityRecord, EpisodeRecord, POVSpec, SQLiteStore, StepDelta, VoiceExemplar, World, WorldPlugins
from canonarc.embedders import OfflineNgramEmbedder
from canonarc.engine import RetrievalQuery
from canonarc.lexical import DefaultLexicalResolver
from canonarc.models import EdgeDelta, EntityDelta, ResolvedMention
from canonarc.policy import VoicePolicy
from canonarc.presets import simulation_config
from canonarc.store import TimelineBranchConflictError
from canonarc.voice import VoiceBank
from canonarc.workflows import StepRunner


def test_custom_store_injection():
    custom_store = SQLiteStore(":memory:")
    world = World(store=custom_store)
    tl = world.timeline("main")
    assert world.store is custom_store
    tl.entities.register(EntityRecord(entity_id="a1", canonical_name="Trader Alice"), step=0)
    ctx = tl.retrieve_context(step=1, query=RetrievalQuery(mentions=("Trader Alice",)))
    assert len(ctx.entities) == 1
    assert ctx.entities[0].entity_id == "a1"
    world.close()


def test_schema_policy_domain_keys_and_sparse_fallback():
    voice_policy = VoicePolicy(
        hard_filter_keys=("channel",),
        soft_boost_weights={"urgency": 0.25, "stance": 0.15},
        fallback_on_empty_hard_filter=True,
        hard_filter_mismatch_penalty=0.2,
    )
    world = World(":memory:", policy=simulation_config(voice=voice_policy))
    tl = world.timeline("main")

    tl.entities.register(EntityRecord(entity_id="agent_risk", canonical_name="RiskOfficer"), step=0)
    tl.entities.register(EntityRecord(entity_id="agent_desk", canonical_name="TradingDesk"), step=0)
    tl.commit_step(
        step=1,
        delta=StepDelta(
            edges=[
                EdgeDelta(
                    source_id="agent_risk",
                    target_id="agent_desk",
                    relation_type="stance",
                    state={"channel": "slack", "urgency": "high", "stance": "hawkish"},
                )
            ]
        ),
        exemplars=[
            VoiceExemplar(
                step=1,
                speaker_id="agent_risk",
                text="Escalate margin call immediately before market close.",
                metadata={"channel": "email", "urgency": "low", "stance": "dovish"},
            ),
            VoiceExemplar(
                step=1,
                speaker_id="agent_risk",
                text="Cut exposure on desk alpha right now.",
                metadata={"channel": "slack", "urgency": "high", "stance": "hawkish"},
            ),
        ],
        bypass_gate=True,
    )

    ctx = tl.retrieve_context(
        step=2,
        query=RetrievalQuery(text="RiskOfficer pinged TradingDesk", top_k_voice=2),
    )
    assert len(ctx.voice_exemplars) == 1
    assert "Cut exposure" in ctx.voice_exemplars[0].text

    # Now switch channel to 'phone' where 0 exemplars exist -> fallback_on_empty_hard_filter prevents starvation
    tl.commit_step(
        step=2,
        delta=StepDelta(
            edges=[
                EdgeDelta(
                    source_id="agent_risk",
                    target_id="agent_desk",
                    relation_type="stance",
                    state={"channel": "phone"},
                )
            ]
        ),
    )
    ctx_fallback = tl.retrieve_context(
        step=3,
        query=RetrievalQuery(text="RiskOfficer called TradingDesk", top_k_voice=1),
    )
    assert len(ctx_fallback.voice_exemplars) == 1
    world.close()


def test_word_boundary_and_fuzzy_mention_resolver():
    world = World(":memory:", plugins=WorldPlugins(mention_resolver=DefaultLexicalResolver(fuzzy_threshold=85.0)))
    tl = world.timeline("main")
    tl.entities.register(EntityRecord(entity_id="char_art", canonical_name="Art"), step=0)
    tl.entities.register(EntityRecord(entity_id="char_artur", canonical_name="Artur"), step=0)

    # "started" must NOT match "Art"
    ctx_false = tl.retrieve_context(
        step=1,
        query=RetrievalQuery(
            text="The storm started at midnight.",
            fallback_on_empty_mentions="none",
        ),
    )
    assert ctx_false.resolved_mentions == []
    assert ctx_false.entities == []

    # Inflected form "Artura" should fuzzy-match "Artur"
    ctx_inflected = tl.retrieve_context(
        step=1,
        query=RetrievalQuery(
            text="Videli smo Artura na trgu.",
            fallback_on_empty_mentions="none",
        ),
    )
    assert [m.entity_id for m in ctx_inflected.resolved_mentions] == ["char_artur"]
    assert ctx_inflected.resolved_mentions[0].matched_via == "fuzzy"
    world.close()

    # Default world (without explicit fallback_on_empty_mentions) must NOT dump all entities on empty match
    default_world = World(":memory:")
    default_tl = default_world.timeline("main")
    default_tl.entities.register(EntityRecord(entity_id="char_art", canonical_name="Art"), step=0)
    default_tl.entities.register(EntityRecord(entity_id="char_zh", canonical_name="李雷"), step=0)

    ctx_empty = default_tl.retrieve_context(
        step=1, query=RetrievalQuery(text="The storm started at midnight.")
    )
    assert ctx_empty.entities == []

    # CJK entity without spaces around it should still match
    ctx_zh = default_tl.retrieve_context(step=1, query=RetrievalQuery(text="李雷去了学校。"))
    assert [e.entity_id for e in ctx_zh.entities] == ["char_zh"]
    default_world.close()


def test_custom_mention_resolver_and_pov_fallback():
    class StubNERResolver:
        def resolve(self, text, explicit_mentions, entities, aliases, *, lang=None):
            return [ResolvedMention(surface_text="he", entity_id="char_bob", matched_via="alias")]

    world = World(":memory:", plugins=WorldPlugins(mention_resolver=StubNERResolver()))
    tl = world.timeline("main")
    tl.entities.register(EntityRecord(entity_id="char_alice", canonical_name="Alice"), step=0)
    tl.entities.register(EntityRecord(entity_id="char_bob", canonical_name="Bob"), step=0)

    ctx = tl.retrieve_context(step=1, query=RetrievalQuery(text="He nodded."))
    assert [e.entity_id for e in ctx.entities] == ["char_bob"]

    # Test pov_only fallback when resolver returns nothing
    class EmptyResolver:
        def resolve(self, text, explicit_mentions, entities, aliases, *, lang=None):
            return []

    tl = world.with_plugins(mention_resolver=EmptyResolver()).timeline("main")
    ctx_pov = tl.retrieve_context(
        step=1,
        query=RetrievalQuery(
            text="Silence.",
            pov=POVSpec.single("char_alice"),
            fallback_on_empty_mentions="pov_only",
        ),
    )
    assert [e.entity_id for e in ctx_pov.entities] == ["char_alice"]
    world.close()


def test_extraction_prompt_normalization_and_transaction():
    class MockExtractor:
        def extract_delta(self, system_prompt: str, user_prompt: str, scene_text: str) -> StepDelta:
            assert "char_arthur" in system_prompt
            assert "StepDelta" in system_prompt
            # Simulate LLM emitting display names & temporary episode ID
            return StepDelta(
                episodes=[
                    EpisodeRecord(
                        episode_id="temp_ep_1",
                        predicate="argument",
                        summary="Arthur confronted Merlin.",
                        participants={"Arthur": "actor", "Merlin": "target"},
                    )
                ],
                edges=[
                    EdgeDelta(
                        source_id="Arthur",
                        target_id="Merlin",
                        state={"tone": "angry"},
                        caused_by_episode_id="temp_ep_1",
                    )
                ],
            )

    extractor = MockExtractor()
    world = World(":memory:")
    tl = world.timeline("main")
    tl.entities.register(EntityRecord(entity_id="char_arthur", canonical_name="Arthur"), step=0)
    tl.entities.register(EntityRecord(entity_id="char_merlin", canonical_name="Merlin"), step=0)

    res = StepRunner(tl, extractor=extractor).run_step(
        1,
        "Arthur slammed the table.",
        query=RetrievalQuery(text="Arthur confronted Merlin."),
    )
    delta = res.trace.staged_delta
    assert delta is not None
    assert delta.edges[0].source_id == "char_arthur"
    assert delta.edges[0].target_id == "char_merlin"
    assert "char_arthur" in delta.episodes[0].participants

    ctx = tl.retrieve_context(step=2, query=RetrievalQuery(text="Arthur spoke to Merlin."))
    assert len(ctx.active_edges) == 1
    assert ctx.active_edges[0].state["tone"] == "angry"
    assert ctx.active_edges[0].caused_by_episode_id == "temp_ep_1"
    world.close()


def test_deterministic_ngram_embedder_across_subprocesses():
    import os
    from pathlib import Path

    src_dir = str(Path(__file__).resolve().parents[2] / "src")
    env = {**os.environ, "PYTHONPATH": src_dir}
    code = (
        "from canonarc.voice import OfflineNgramEmbedder; "
        "import json; "
        "v = OfflineNgramEmbedder(dim=32).embed_text('Arthur drew Excalibur').tolist(); "
        "print(json.dumps(v))"
    )
    out1 = subprocess.check_output([sys.executable, "-c", code], text=True, env=env).strip()
    out2 = subprocess.check_output([sys.executable, "-c", code], text=True, env=env).strip()
    assert out1 == out2


def test_dimension_mismatch_guard_in_voice_bank():
    bank = VoiceBank(embedder=OfflineNgramEmbedder(dim=64))
    wrong_dim_bytes = np.ones(128, dtype=np.float32).tobytes()
    ex = VoiceExemplar(step=1, speaker_id="s1", text="Hold the line!")
    ranked = bank.rank_exemplars("Hold the line!", [(ex, wrong_dim_bytes)], top_k=1)
    assert len(ranked) == 1
    assert ranked[0].match_score > 0.9


def test_branch_isolation_rollback_guard_snapshot_and_state_key_deletion():
    world = World(":memory:")
    main = world.timeline("main")
    main.entities.register(
        EntityRecord(entity_id="c1", canonical_name="Alice", state={"mood": "calm", "disguise": "bard"}),
        step=0,
    )
    main.commit_step(
        step=2,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="c1", state={"disguise": None})],
            episodes=[EpisodeRecord(episode_id="ep_shared", summary="Shared step 2 event")],
        ),
        exemplars=[VoiceExemplar(exemplar_id="vx_1", step=2, speaker_id="c1", text="A quiet tune.")],
        bypass_gate=True,
    )

    # Verify None removed 'disguise' while keeping 'mood'
    ctx3 = main.retrieve_context(step=3, query=RetrievalQuery(mentions=("Alice",)))
    assert ctx3.entities[0].state == {"mood": "calm"}

    # Branch at step 2: voice exemplar at step 2 MUST be visible on child branch
    alt = main.branch(at_step=2, name="alt")
    ctx_alt = alt.retrieve_context(step=3, query=RetrievalQuery(mentions=("Alice",), top_k_voice=1))
    assert len(ctx_alt.voice_exemplars) == 1

    # Committing same episode_id on 'alt' must NOT overwrite 'main'
    alt.commit_step(
        step=3,
        delta=StepDelta(episodes=[EpisodeRecord(episode_id="ep_shared", summary="Alt branch event")]),
    )
    main_eps = main.episodes.query()
    alt_eps = alt.episodes.query()
    assert [e.summary for e in main_eps] == ["Shared step 2 event"]
    assert any(e.summary == "Alt branch event" for e in alt_eps)

    # Rolling back 'main' before child branch fork_step=2 must raise TimelineBranchConflictError
    with pytest.raises(TimelineBranchConflictError):
        main.rollback_to(1)

    # Export snapshot must preserve voice exemplars and valid_from_step
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        snap_path = Path(tmp) / "snap.db"
        alt.export_snapshot(snap_path, at_step=3)
        snap_world = World(snap_path)
        snap_tl = snap_world.timeline("main")
        snap_ctx = snap_tl.retrieve_context(
            step=4, query=RetrievalQuery(mentions=("Alice",), top_k_voice=1)
        )
        assert len(snap_ctx.voice_exemplars) == 1
        assert snap_ctx.entities[0].valid_from_step == 2
        snap_world.close()

    # Passing force=True on Timeline overrides the branch conflict guard
    with pytest.raises(TimelineBranchConflictError):
        main.rollback_to(1)
    assert main.rollback_to(1, force=True) >= 1
    assert main.rollback_to(0, force=True) >= 0
    world.close()
