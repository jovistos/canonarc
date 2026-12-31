from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from canonarc import (
    CommitmentRecord,
    EntityRecord,
    EpisodeInput,
    EpistemicUpdate,
    POVSpec,
    RetrievalQuery,
    StepDelta,
    World,
)
from canonarc.cli import main as cli_main
from canonarc.engine.services._voice_extraction import _overlay_staged_delta_entities
from canonarc.keys import edge_subject_key, parse_edge_subject_key
from canonarc.models import AliasInput, EdgeDelta, EntityDelta
from canonarc.workflows.intent import build_situated_digest


def test_step_transaction_preserves_staged_commitments_across_merges() -> None:
    with World.ephemeral() as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(entity_id="char_alice", canonical_name="Alice"), step=0
        )
        c1 = CommitmentRecord(
            commitment_id="c1",
            step=1,
            actor_id="char_alice",
            predicate="vote",
            polarity="affirm",
            target_ids=("char_alice",),
        )
        with tl.step(1) as tx:
            tx.stage_delta(StepDelta(commitments=[c1]))
            tx.stage_episodes(
                [EpisodeInput(episode_id="ep1", summary="Alice spoke.")]
            )
        active = tl.commitments.list_active(at_step=1)
        assert [c.commitment_id for c in active] == ["c1"]


def test_step_transaction_rerun_clean_ignores_stale_inclusive_step_records() -> None:
    with World.ephemeral() as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(
                entity_id="char_alice",
                canonical_name="Alice",
                state={"mood": "calm"},
            ),
            step=0,
        )
        tl.commit_step(
            5,
            delta=StepDelta(
                entities=[EntityDelta(entity_id="char_alice", state={"mood": "furious"})]
            ),
        )
        with tl.step(
            5,
            query=RetrievalQuery(mentions=("Alice",), inclusive=True),
            rerun_clean=True,
        ) as tx:
            alice = next(e for e in tx.context.entities if e.entity_id == "char_alice")
            assert alice.state["mood"] == "calm"


def test_sqlite_watermarked_edge_belief_excludes_internal_ttl_metadata() -> None:
    with World(":memory:") as world:
        tl = world.timeline("main")
        for eid, name in (("char_a", "Alice"), ("char_b", "Bob")):
            tl.entities.register(EntityRecord(entity_id=eid, canonical_name=name), step=0)
        tl.commit_step(
            1,
            delta=StepDelta(
                edges=[
                    EdgeDelta(
                        source_id="char_a",
                        target_id="char_b",
                        relation_type="stance",
                        state={"trust": "high"},
                        invalidated_by_predicates=("betrayal",),
                        salience_half_life=10.0,
                    )
                ],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["char_a"],
                        target_type="edge",
                        target_key=edge_subject_key("char_a", "char_b", "stance"),
                        as_of_step=1,
                    )
                ],
            ),
        )
        beliefs = tl.epistemics.resolve_pov(["char_a"], at_step=1)
        edge_belief = next(b for b in beliefs if b.target_type == "edge")
        assert edge_belief.believed_value == {"trust": "high"}
        assert edge_belief.truth_status == "aligned"


def test_resolve_pov_include_episodes_false_omits_episode_beliefs() -> None:
    with World.ephemeral() as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(entity_id="char_a", canonical_name="Alice"), step=0
        )
        tl.commit_step(
            1,
            episodes=[
                EpisodeInput(
                    episode_id="ep1",
                    summary="Secret meeting.",
                    witnesses=["char_a"],
                )
            ],
        )
        no_eps = tl.epistemics.resolve_pov(
            ["char_a"], at_step=1, include_episodes=False
        )
        assert all(b.target_type != "episode" for b in no_eps)

        batch_no_eps = tl.epistemics.resolve_pov_batch(
            [["char_a"]], at_step=1, include_episodes=False
        )
        assert all(b.target_type != "episode" for b in batch_no_eps[("char_a",)])


def test_pov_cache_returns_frozen_and_dict_isolated_beliefs() -> None:
    with World.ephemeral() as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(
                entity_id="char_a", canonical_name="Alice", state={"mood": "calm"}
            ),
            step=0,
        )
        first = tl.epistemics.resolve_pov(["char_a"], at_step=0)
        ent_belief = next(b for b in first if b.target_key == "char_a")
        with pytest.raises(ValidationError):
            ent_belief.status = "forgotten"
        assert isinstance(ent_belief.believed_value, dict)
        ent_belief.believed_value["mood"] = "MUTATED"

        second = tl.epistemics.resolve_pov(["char_a"], at_step=0)
        ent_belief_2 = next(b for b in second if b.target_key == "char_a")
        assert ent_belief_2.believed_value == {"mood": "calm"}


def test_canonical_edge_keys_in_context_summary_and_situated_digest() -> None:
    with World.ephemeral() as world:
        tl = world.timeline("main")
        for eid, name in (("char_a", "Alice"), ("char_b", "Bob")):
            tl.entities.register(EntityRecord(entity_id=eid, canonical_name=name), step=0)
        tl.commit_step(
            1,
            delta=StepDelta(
                edges=[
                    EdgeDelta(
                        source_id="char_a",
                        target_id="char_b",
                        relation_type="trust_level",
                        state={"trust": "high"},
                    )
                ]
            ),
        )
        tl.commit_step(
            2,
            delta=StepDelta(
                edges=[
                    EdgeDelta(
                        source_id="char_a",
                        target_id="char_b",
                        relation_type="trust_level",
                        state={"trust": "low"},
                    )
                ]
            ),
        )
        ctx = tl.retrieve_context(
            2,
            RetrievalQuery(
                mentions=("Alice", "Bob"),
                pov=POVSpec.single("char_a"),
                inclusive=True,
            ),
        )
        expected_key = edge_subject_key("char_a", "char_b", "trust_level")
        assert expected_key in ctx.to_summary().active_edge_keys
        digest = build_situated_digest(tl, ctx, focal_entity_id="char_a")
        edge_cues = [c for c in digest.trajectories if c.subject_key != "char_a"]
        assert len(edge_cues) == 1
        assert edge_cues[0].subject_key == expected_key
        parsed = parse_edge_subject_key(edge_cues[0].subject_key)
        assert parsed is not None
        assert parsed.relation_type == "trust_level"
        assert parsed.target_id == "char_b"


def test_voice_overlay_accepts_alias_input_and_remove_aliases() -> None:
    base_ent = EntityRecord(entity_id="char_a", canonical_name="Alice")
    delta = StepDelta(
        entities=[
            EntityDelta(
                entity_id="char_a",
                add_aliases=[
                    AliasInput(
                        alias="The Raven",
                        entity_id="char_a",
                        kind="disguise",
                        persona_name="Raven",
                    )
                ],
                remove_aliases=["Old Alias"],
            )
        ]
    )
    from canonarc.models import AliasRecord

    _, aliases = _overlay_staged_delta_entities(
        [base_ent],
        [AliasRecord(alias="Old Alias", entity_id="char_a")],
        delta,
    )
    assert [a.alias for a in aliases] == ["The Raven"]
    assert aliases[0].kind == "disguise"


def test_speculative_overlay_diff_and_capped_history() -> None:
    with World(":memory:") as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(
                entity_id="char_a", canonical_name="Alice", state={"mood": "calm"}
            ),
            step=1,
        )
        spec = tl.speculate(at_step=1)
        # Advance parent after fork
        tl.commit_step(
            5,
            delta=StepDelta(
                entities=[EntityDelta(entity_id="char_a", state={"mood": "parent_step5"})]
            ),
        )
        # Commit divergent state on speculative timeline
        spec.commit_step(
            2,
            delta=StepDelta(
                entities=[EntityDelta(entity_id="char_a", state={"mood": "spec_step2"})]
            ),
        )
        hist = spec.get_history("char_a", record_type="entity")
        assert [h.valid_from_step for h in hist] == [1, 2]

        diff = spec._runtime.store.timelines.diff("main", spec.timeline_id, at_step=5)
        assert any(c.subject_key == "char_a" for c in diff.changed)


def test_cli_history_missing_timeline_returns_clean_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db_path = tmp_path / "test.sqlite"
    with World(db_path):
        pass
    rc = cli_main(["history", str(db_path), "char_a", "--timeline", "nonexistent"])
    assert rc == 1
    assert "not found" in capsys.readouterr().err


def test_speculative_overlay_preserves_inherited_group_beliefs() -> None:
    with World(":memory:") as world:
        tl = world.timeline("main")
        for eid, name in (("char_a", "Alice"), ("char_b", "Bob")):
            tl.entities.register(
                EntityRecord(entity_id=eid, canonical_name=name), step=0
            )
        tl.commit_step(
            1,
            delta=StepDelta(
                entities=[
                    EntityDelta(
                        entity_id="char_a", state={"secret": "vault_key"}
                    )
                ],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="group",
                        group_members=["char_a", "char_b"],
                        target_type="entity",
                        target_key="char_a",
                        as_of_step=1,
                    )
                ],
            ),
        )
        spec = tl.speculate(at_step=1)
        try:
            beliefs = spec.epistemics.resolve_pov(["char_a"], at_step=1)
            by_key = {b.target_key: b for b in beliefs}
            assert "char_a" in by_key
            assert by_key["char_a"].believed_value == {"secret": "vault_key"}
        finally:
            spec.discard()


def test_speculative_overlay_rollback_does_not_resurrect_episodes_or_voice() -> None:
    from canonarc.models import VoiceExemplar

    with World(":memory:") as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(entity_id="char_a", canonical_name="Alice"), step=0
        )
        spec = tl.speculate(at_step=0)
        spec.commit_step(
            1,
            episodes=[EpisodeInput(episode_id="ep_keep", summary="Kept episode.")],
        )
        spec.voice.index(
            1,
            [
                VoiceExemplar(
                    exemplar_id="vox_keep",
                    speaker_id="char_a",
                    step=1,
                    text="Kept line.",
                )
            ],
        )
        spec.commit_step(
            2,
            episodes=[EpisodeInput(episode_id="ep_drop", summary="Rolled-back episode.")],
        )
        spec.voice.index(
            2,
            [
                VoiceExemplar(
                    exemplar_id="vox_drop",
                    speaker_id="char_a",
                    step=2,
                    text="Dropped line.",
                )
            ],
        )
        spec.rollback_to(1)
        spec.promote()

        eps = {ep.episode_id for ep in tl.episodes.query(cutoff_step=2)}
        assert "ep_keep" in eps
        assert "ep_drop" not in eps
        vox = {
            ex.exemplar_id
            for ex, _ in world.store.voice.get_lineage("main", 2, "char_a")
        }
        assert "vox_keep" in vox
        assert "vox_drop" not in vox


def test_first_seen_step_and_revision_count_preserved_after_snapshot_and_overlay(
    tmp_path: Path,
) -> None:
    with World(":memory:") as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(entity_id="char_a", canonical_name="Alice", state={"v": 1}),
            step=1,
        )
        tl.commit_step(
            2,
            delta=StepDelta(entities=[EntityDelta(entity_id="char_a", state={"v": 2})]),
        )
        tl.commit_step(
            3,
            delta=StepDelta(entities=[EntityDelta(entity_id="char_a", state={"v": 3})]),
        )
        # Overlay mutation after 3 parent revisions
        spec = tl.speculate(at_step=3)
        try:
            spec.commit_step(
                4,
                delta=StepDelta(
                    entities=[EntityDelta(entity_id="char_a", state={"v": 4})]
                ),
            )
            alice_spec = next(
                e for e in spec.snapshot(4).entities if e.entity_id == "char_a"
            )
            assert alice_spec.first_seen_step == 1
            assert alice_spec.revision_count == 4
        finally:
            spec.discard()

        # Reopened snapshot DB mutation after 3 parent revisions
        snap_path = tmp_path / "snap.sqlite"
        tl.export_snapshot(snap_path, at_step=3)
    with World(snap_path) as snap_world:
        snap_tl = snap_world.timeline("main")
        snap_tl.commit_step(
            4,
            delta=StepDelta(
                entities=[EntityDelta(entity_id="char_a", state={"v": 4})]
            ),
        )
        alice_snap = next(
            e for e in snap_tl.snapshot(4).entities if e.entity_id == "char_a"
        )
        assert alice_snap.first_seen_step == 1
        assert alice_snap.revision_count == 4


def test_same_step_overwrite_after_tombstone_preserves_first_seen_and_revision_count(
    tmp_path: Path,
) -> None:
    with World(":memory:") as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(entity_id="char_a", canonical_name="Alice", state={"v": 1}),
            step=1,
        )
        tl.commit_step(
            2,
            delta=StepDelta(entities=[EntityDelta(entity_id="char_a", remove=True)]),
        )
        tl.entities.register(
            EntityRecord(entity_id="char_a", canonical_name="Alice", state={"v": 3}),
            step=3,
        )

        spec = tl.speculate(at_step=3)
        try:
            spec.commit_step(
                3,
                delta=StepDelta(
                    entities=[EntityDelta(entity_id="char_a", state={"v": 30})]
                ),
            )
            alice_spec = next(
                e for e in spec.snapshot(3).entities if e.entity_id == "char_a"
            )
            assert alice_spec.first_seen_step == 1
            assert alice_spec.revision_count == 3
        finally:
            spec.discard()

        snap_path = tmp_path / "snap_tomb.sqlite"
        tl.export_snapshot(snap_path, at_step=3)

    with World(snap_path) as snap_world:
        snap_tl = snap_world.timeline("main")
        snap_tl.commit_step(
            3,
            delta=StepDelta(
                entities=[EntityDelta(entity_id="char_a", state={"v": 30})]
            ),
        )
        alice_snap = next(
            e for e in snap_tl.snapshot(3).entities if e.entity_id == "char_a"
        )
        assert alice_snap.first_seen_step == 1
        assert alice_snap.revision_count == 3


def test_speculative_overlay_episode_delete_rolls_back_cleanly() -> None:
    with World(":memory:") as world:
        tl = world.timeline("main")
        tl.commit_step(
            1,
            episodes=[EpisodeInput(episode_id="ep_base", summary="Inherited episode.")],
        )
        spec = tl.speculate(at_step=1)
        spec.commit_step(
            2,
            episodes=[EpisodeInput(episode_id="ep_ov", summary="Overlay step-2 episode.")],
        )
        spec.commit_step(5, delta=StepDelta())
        removed = spec._runtime.store.episodes.delete(spec.timeline_id, ["ep_base", "ep_ov"])
        assert removed == 2
        assert {ep.episode_id for ep in spec.episodes.query(cutoff_step=5)} == set()

        spec.rollback_to(3)
        assert {ep.episode_id for ep in spec.episodes.query(cutoff_step=3)} == {
            "ep_base",
            "ep_ov",
        }
        spec.promote()
        assert {ep.episode_id for ep in tl.episodes.query(cutoff_step=3)} == {
            "ep_base",
            "ep_ov",
        }


def test_sqlite_overlay_hydrates_full_group_members() -> None:
    with World(":memory:") as world:
        tl = world.timeline("main")
        for eid, name in (("char_a", "Alice"), ("char_b", "Bob")):
            tl.entities.register(
                EntityRecord(entity_id=eid, canonical_name=name), step=0
            )
        tl.commit_step(
            1,
            delta=StepDelta(
                entities=[EntityDelta(entity_id="char_a", state={"s": "ok"})],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="group",
                        group_members=["char_a", "char_b"],
                        target_type="entity",
                        target_key="char_a",
                        as_of_step=1,
                    )
                ],
            ),
        )
        spec = tl.speculate(at_step=1)
        try:
            rows = spec._runtime.store.epistemics.get_active_beliefs(
                spec.timeline_id, 1, ("char_a",)
            )
            group_rows = [r for r in rows if r.scope == "group"]
            assert len(group_rows) == 1
            assert group_rows[0].group_members == frozenset({"char_a", "char_b"})
        finally:
            spec.discard()


def test_graph_patch_batch_preserves_optimistic_concurrency_with_voice_embeddings() -> None:
    from canonarc.engine.pipeline import (
        ConcurrentWriteConflictError,
        StepCommitBatch,
        WritePipeline,
    )
    from canonarc.models import EntityPatch, GraphPatch, VoiceExemplar

    with World(":memory:") as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(entity_id="char_a", canonical_name="Alice"), step=0
        )
        patch = GraphPatch(entities=[EntityPatch(entity_id="char_a", state={"v": 1})])
        exemplars = (
            VoiceExemplar(
                speaker_id="char_a",
                step=1,
                text="We hold the gate at dawn, whatever the cost.",
                quality_score=0.95,
            ),
        )
        batch = StepCommitBatch(
            graph_patch=patch,
            exemplars=exemplars,
            bypass_gate=True,
        )
        prepared = WritePipeline.prepare(tl._runtime, tl.timeline_id, 1, batch)
        assert prepared.prepared_revision_stamp is not None
        with world.store.transaction():
            WritePipeline.persist(tl._runtime, prepared)

        # External write between prepare and persist must trigger conflict even on GraphPatch
        prepared_conflict = WritePipeline.prepare(tl._runtime, tl.timeline_id, 2, batch)
        tl.commit_step(
            2,
            delta=StepDelta(entities=[EntityDelta(entity_id="char_a", state={"v": 99})]),
        )
        with (
            pytest.raises(ConcurrentWriteConflictError),
            world.store.transaction(),
        ):
            WritePipeline.persist(tl._runtime, prepared_conflict)


def test_single_item_llm_inflection_generator_records_usage_on_parse_failure() -> None:
    from canonarc.extractors import TokenUsage
    from canonarc.workflows.inflection import LLMInflectionGenerator

    class _BadClient:
        model = "mock-inflect"

        def call_json_api(
            self,
            prompt: str,
            *,
            system_prompt: str | None = None,
            max_tokens: int | None = None,
            temperature: float | None = 0.0,
        ) -> tuple[str, TokenUsage]:
            return "not-json", TokenUsage(prompt_tokens=10, completion_tokens=5, api_calls=1)

    gen = LLMInflectionGenerator(_BadClient(), max_retries=1)
    with pytest.raises(ValueError):
        gen.generate_inflections("Aleksandar", "sr")
    assert gen.api_calls == 2
    assert gen.total_usage.api_calls == 2
    assert gen.total_usage.validation_errors == 2
    assert gen.total_usage.prompt_tokens == 20
