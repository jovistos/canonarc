import sqlite3
import tempfile
from pathlib import Path

import pytest
from tests.conftest import seed_store_entity as register_entity

from canonarc import (
    AliasRecord,
    EntityRecord,
    EpisodeRecord,
    EpistemicUpdate,
    POVSpec,
    StepDelta,
    VoiceExemplar,
    World,
)
from canonarc.engine import RetrievalQuery
from canonarc.keys import alias_subject_key
from canonarc.models import EdgeDelta, EntityDelta, EntityPatch, GraphPatch
from canonarc.store import SQLiteStore, TimelineBranchConflictError


def test_sqlite_pragmas_and_foreign_keys():
    """PRAGMA foreign_keys=ON is enforced and file-backed DBs use WAL mode."""
    store = SQLiteStore(":memory:")
    fk_on = store.conn.execute("PRAGMA foreign_keys;").fetchone()[0]
    assert fk_on == 1
    with pytest.raises(sqlite3.IntegrityError), store.conn:
        store.conn.execute(
            "INSERT INTO graph_revisions (timeline_id, step, record_type, subject_key, is_tombstone, payload) "
            "VALUES ('nonexistent_tl', 1, 'entity', 'e1', 0, '{}')"
        )
    store.close()

    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "wal_test.sqlite"
        file_store = SQLiteStore(db_file)
        mode = file_store.conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert mode.lower() == "wal"
        file_store.close()


def test_timeline_head_step_and_fork_step_required():
    """TimelineInfo.head_step reflects max step across tables, and fork_step=None is rejected for branches."""
    world = World(":memory:")
    main = world.timeline("main")
    main.entities.register(EntityRecord(entity_id="char_a", canonical_name="Alice"), step=0)
    main.commit_step(
        step=12,
        delta=StepDelta(entities=[EntityDelta(entity_id="char_a", state={"mood": "happy"})]),
    )
    main_info = world.store.timelines.get("main")
    assert main_info is not None
    assert main_info.head_step == 12

    with pytest.raises(ValueError, match="fork_step"):
        world.store.timelines.create("bad_branch", parent_id="main", fork_step=None)

    alt = main.branch(at_step=12, name="alt_route")
    branch_info = world.store.timelines.get("alt_route")
    assert branch_info is not None
    assert branch_info.head_step == 12

    alt.episodes.index(
        step=25,
        episodes=[EpisodeRecord(episode_id="ep_alt", summary="Branch event")],
    )
    timelines = {t.timeline_id: t for t in world.list_timelines()}
    assert timelines["main"].head_step == 12
    assert timelines["alt_route"].head_step == 25
    world.close()


def test_alias_scoping_case_normalization_and_safe_removal():
    """Shared epithets across entities do not collide, and mixed-case aliases tombstone cleanly."""
    world = World(":memory:")
    tl = world.timeline("main")
    tl.entities.register(
        EntityRecord(entity_id="char_a", canonical_name="Alice"),
        aliases=["The Captain", "The Old Wizard"],
        step=0,
    )
    tl.entities.register(
        EntityRecord(entity_id="char_b", canonical_name="Bob"),
        aliases=["the captain"],
        step=0,
    )

    aliases_0 = world.store.graph.get_all_aliases("main", 0)
    captain_entities = {a.entity_id for a in aliases_0 if a.alias.lower() == "the captain"}
    assert captain_entities == {"char_a", "char_b"}

    # Remove mixed-case aliases from Alice only
    tl.commit_step(
        step=5,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="char_a",
                    remove_aliases=["the captain", "the old wizard"],
                )
            ]
        ),
    )

    aliases_5 = world.store.graph.get_all_aliases("main", 5)
    assert [(a.entity_id, a.alias.lower()) for a in aliases_5] == [("char_b", "the captain")]
    world.close()


def test_get_history_branch_dedup_tombstones_and_large_steps():
    """get_history handles branch overrides, record_type isolation, tombstones, and steps > 999999999."""
    store = SQLiteStore(":memory:")
    register_entity(store, 
        "main",
        EntityRecord(entity_id="hero", canonical_name="Hero", state={"hp": 100}),
        aliases=["hero"],
        step=0,
    )
    store.graph.apply_patch(
        "main",
        10,
        GraphPatch(entities=[EntityPatch(entity_id="hero", state={"hp": 80})]),
    )
    store.timelines.create("alt", parent_id="main", fork_step=10)
    store.graph.apply_patch(
        "alt",
        10,
        GraphPatch(entities=[EntityPatch(entity_id="hero", state={"hp": 999})]),
    )
    store.graph.apply_patch(
        "alt",
        2_000_000_000,
        GraphPatch(entities=[EntityPatch(entity_id="hero", remove=True)]),
    )

    hist = store.graph.get_history("alt", "hero", record_type="entity")
    assert len(hist) == 3
    assert hist[0].valid_from_step == 0
    assert hist[0].valid_to_step == 9
    assert hist[1].valid_from_step == 10
    assert hist[1].timeline_id == "alt"
    assert hist[1].payload["state"]["hp"] == 999
    assert hist[1].valid_to_step == 1_999_999_999
    assert hist[2].is_tombstone is True
    assert hist[2].valid_from_step == 2_000_000_000
    assert hist[2].valid_to_step == 2_000_000_000
    store.close()


def test_export_snapshot_preserves_epistemics_trajectory_and_voice():
    """export_snapshot preserves epistemic belief history, prior_state trajectory, and voice_exemplars."""
    world = World(":memory:")
    tl = world.timeline("main")
    tl.entities.register(
        EntityRecord(entity_id="char_arthur", canonical_name="Arthur", state={"mood": "calm"}),
        step=0,
    )
    tl.commit_step(
        step=5,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="char_arthur", state={"mood": "furious"})],
            episodes=[
                EpisodeRecord(
                    episode_id="ep_secret",
                    summary="The vault was robbed.",
                    participants={"char_merlin": "witness"},
                )
            ],
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["char_arthur"],
                    target_type="episode",
                    target_key="ep_secret",
                    source="testimony",
                    believed_payload={"summary": "The vault is safe."},
                    is_deceptive=True,
                )
            ],
        ),
        exemplars=[
            VoiceExemplar(
                exemplar_id="ex_1",
                step=5,
                speaker_id="char_arthur",
                text="Nobody touches my vault without answering to me!",
                quality_score=9.5,
            )
        ],
        bypass_gate=True,
    )
    # At step 20, Arthur learns the truth
    tl.epistemics.record_belief(
        step=20,
        observer_chain=["char_arthur"],
        target_type="episode",
        target_key="ep_secret",
        source="testimony",
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        snap_path = Path(tmpdir) / "save_25.sqlite"
        tl.export_snapshot(snap_path, at_step=25)
        loaded_world = World(snap_path)
        loaded_tl = loaded_world.timeline("main")

        # 1. Voice exemplar survived
        voice = loaded_world.store.voice.get_lineage("main", 25, "char_arthur")
        assert len(voice) == 1
        assert voice[0][0].exemplar_id == "ex_1"

        # 2. Prior state trajectory survived
        arthur = loaded_world.store.graph.get_entity("main", "char_arthur", cutoff_step=25)
        assert arthur is not None
        assert arthur.state == {"mood": "furious"}
        assert arthur.prior_state == {"mood": "calm"}
        assert arthur.prior_step == 0

        # 3. Time-traveling epistemics survived: at step 10 Arthur is still deceived; at step 25 he knows the truth
        beliefs_at_10 = {
            b.target_key: b for b in loaded_tl.epistemics.resolve_pov(["char_arthur"], at_step=10)
            if b.target_type == "episode"
        }
        assert beliefs_at_10["ep_secret"].believed_value == "The vault is safe."
        assert beliefs_at_10["ep_secret"].truth_status == "deceived"

        beliefs_at_25 = {
            b.target_key: b for b in loaded_tl.epistemics.resolve_pov(["char_arthur"], at_step=25)
            if b.target_type == "episode"
        }
        assert beliefs_at_25["ep_secret"].believed_value == "The vault was robbed."
        assert beliefs_at_25["ep_secret"].truth_status == "aligned"
        loaded_world.close()
    world.close()


def test_step_transaction_preserves_data_on_exception_and_guards_branches():
    """StepTransaction does not delete >= step data if an exception occurs inside the with-block."""
    world = World(":memory:")
    tl = world.timeline("main")
    tl.entities.register(EntityRecord(entity_id="char_a", canonical_name="Alice", state={"hp": 10}), step=0)
    tl.commit_step(
        step=5,
        delta=StepDelta(entities=[EntityDelta(entity_id="char_a", state={"hp": 5})]),
    )

    with pytest.raises(RuntimeError, match="LLM timeout"), tl.step(step=5, rerun_clean=True):
        raise RuntimeError("LLM timeout")

    # Step 5 data must still be intact!
    alice = world.store.graph.get_entity("main", "char_a", cutoff_step=5)
    assert alice is not None
    assert alice.state["hp"] == 5

    # Child branch guard still triggers on __enter__
    tl.branch(at_step=5, name="child")
    with pytest.raises(TimelineBranchConflictError), tl.step(step=5, rerun_clean=True):
        pass
    world.close()


def test_deceived_believed_summary_replaced_and_multipov_all_isolation():
    """Re-asserting testimony without a payload upgrades belief to ground truth; pov_mode='all' isolates secrets."""
    world = World(":memory:")
    tl = world.timeline("main")
    tl.entities.register(
        EntityRecord(
            entity_id="char_alice",
            canonical_name="Alice",
            private_state={"secret": "alice_secret"},
        ),
        step=0,
    )
    tl.entities.register(
        EntityRecord(
            entity_id="char_bob",
            canonical_name="Bob",
            private_state={"secret": "bob_secret"},
        ),
        step=0,
    )
    tl.entities.register(
        EntityRecord(entity_id="char_spy", canonical_name="Mallory"),
        aliases=[
            AliasRecord(
                alias="the merchant",
                entity_id="char_spy",
                kind="disguise",
                persona_name="Innocent Merchant",
            )
        ],
        step=0,
    )
    tl.epistemics.record_belief(
        step=0,
        observer_chain=["char_alice"],
        target_type="alias",
        target_key=alias_subject_key("char_spy", "the merchant"),
    )
    tl.commit_step(
        step=2,
        delta=StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_lie",
                    summary="Mallory stole the key.",
                    participants={"char_alice": "witness"},
                )
            ],
            entities=[
                EntityDelta(
                    entity_id="char_spy",
                    state={"mood": "nervous"},
                    caused_by_episode_id="ep_lie",
                    reason="Stole the key",
                )
            ],
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["char_bob"],
                    target_type="episode",
                    target_key="ep_lie",
                    source="testimony",
                    believed_payload={"summary": "The key was lost."},
                    is_deceptive=True,
                )
            ],
        ),
    )
    # Re-asserting testimony at step 3 without a deceptive payload replaces the cover story with the truth.
    tl.epistemics.record_belief(
        step=3,
        observer_chain=["char_bob"],
        target_type="episode",
        target_key="ep_lie",
        source="testimony",
    )
    bob_belief = {
        b.target_key: b
        for b in tl.epistemics.resolve_pov(["char_bob"], at_step=5)
        if b.target_type == "episode"
    }["ep_lie"]
    assert bob_belief.believed_value == "Mallory stole the key."
    assert bob_belief.truth_status == "aligned"

    # Multi-POV with pov_mode="all": Bob doesn't know the disguise, so it stays masked.
    ctx = tl.retrieve_context(
        step=5,
        query=RetrievalQuery(
            text="Alice and Bob spoke with the merchant.",
            mentions=("Alice", "Bob"),
            pov=POVSpec.multi(("char_alice", "char_bob"), mode="all"),
        ),
    )
    ids = {e.entity_id for e in ctx.entities}
    assert "masked:char_spy" in ids
    assert "char_spy" not in ids
    alice = next(e for e in ctx.entities if e.entity_id == "char_alice")
    bob = next(e for e in ctx.entities if e.entity_id == "char_bob")
    assert alice.private_state == {}
    assert bob.private_state == {}
    world.close()


def test_lexical_resolver_finditer_and_subphrase_guard():
    """Shorter canonical name appearing after a longer alias is still found; shorter alias inside longer phrase is skipped."""
    world = World(":memory:")
    tl = world.timeline("main")
    tl.entities.register(EntityRecord(entity_id="char_arthur", canonical_name="Arthur"), step=0)
    tl.entities.register(
        EntityRecord(entity_id="char_impostor", canonical_name="Mordred"),
        aliases=[
            AliasRecord(
                alias="King Arthur of Camelot",
                entity_id="char_impostor",
                kind="disguise",
                persona_name="False King",
            ),
            AliasRecord(alias="the guard", entity_id="char_impostor", kind="epithet"),
        ],
        step=0,
    )
    tl.entities.register(
        EntityRecord(entity_id="char_captain", canonical_name="The Guard Captain"),
        step=0,
    )

    ctx = tl.retrieve_context(
        step=1,
        query=RetrievalQuery(
            text="King Arthur of Camelot greeted Arthur while The Guard Captain watched.",
            inclusive=True,
        ),
    )
    resolved_ids = {m.entity_id for m in ctx.resolved_mentions}
    # Both char_impostor (via "King Arthur of Camelot"), char_arthur (second "Arthur"), and char_captain
    assert "char_impostor" in resolved_ids
    assert "char_arthur" in resolved_ids
    assert "char_captain" in resolved_ids
    # "the guard" inside "The Guard Captain" must NOT have matched char_impostor as "the guard"
    assert not any(m.surface_text == "the guard" for m in ctx.resolved_mentions)
    world.close()


def test_provenance_not_inherited_on_unrelated_state_mutation():
    """Mutating state without caused_by_episode_id/reason does not carry over stale provenance."""
    world = World(":memory:")
    tl = world.timeline("main")
    tl.entities.register(EntityRecord(entity_id="char_a", canonical_name="Alice", state={"mood": "calm"}), step=0)
    tl.commit_step(
        step=5,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="char_a",
                    state={"mood": "furious"},
                    caused_by_episode_id="ep_5",
                    reason="Betrayed at step 5",
                )
            ]
        ),
    )
    tl.commit_step(
        step=10,
        delta=StepDelta(entities=[EntityDelta(entity_id="char_a", state={"mood": "calm"})]),
    )
    alice = world.store.graph.get_entity("main", "char_a", cutoff_step=10)
    assert alice is not None
    assert alice.state == {"mood": "calm"}
    assert alice.caused_by_episode_id is None
    assert alice.reason is None
    world.close()


def test_step_transaction_atomic_rollback_on_commit_failure(monkeypatch):
    """If commit_step fails in StepTransaction.__exit__, rollback_to is also rolled back atomically."""
    world = World(":memory:")
    tl = world.timeline("main")
    tl.entities.register(EntityRecord(entity_id="char_a", canonical_name="Alice", state={"hp": 10}), step=0)
    tl.commit_step(
        step=5,
        delta=StepDelta(entities=[EntityDelta(entity_id="char_a", state={"hp": 5})]),
    )

    def _boom(*args, **kwargs):
        raise RuntimeError("Simulated DB write failure")

    from canonarc.engine.pipeline import WritePipeline

    # The DB write phase is ``persist``; it runs inside the transaction that also
    # contains the rerun-clean rollback, so a failure must roll back both.
    monkeypatch.setattr(WritePipeline, "persist", _boom)

    with (
        pytest.raises(RuntimeError, match="Simulated DB write failure"),
        tl.step(step=5, rerun_clean=True) as tx,
    ):
        tx.stage_delta(StepDelta(entities=[EntityDelta(entity_id="char_a", state={"hp": 99})]))

    alice = world.store.graph.get_entity("main", "char_a", cutoff_step=5)
    assert alice is not None
    assert alice.state["hp"] == 5
    world.close()


def test_causal_store_thread_safety_and_asyncio_to_thread(tmp_path):
    """World/Timeline can be used across worker threads and asyncio.to_thread without ProgrammingError."""
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    world = World(tmp_path / "threaded.db")
    tl = world.timeline("main")
    tl.entities.register(EntityRecord(entity_id="char_a", canonical_name="Alice", state={"hp": 100}), step=0)

    def worker(step_num: int) -> str:
        tl.commit_step(
            step=step_num,
            delta=StepDelta(entities=[EntityDelta(entity_id="char_a", state={"hp": 100 - step_num})]),
        )
        ctx = tl.retrieve_context(step=step_num, query=RetrievalQuery(text="Alice", inclusive=True))
        return ctx.entities[0].entity_id

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(1, 9)))
    assert results == ["char_a"] * 8

    async def async_check() -> str:
        return await asyncio.to_thread(worker, 9)

    assert asyncio.run(async_check()) == "char_a"
    alice = world.store.graph.get_entity("main", "char_a", cutoff_step=9)
    assert alice is not None
    assert alice.state["hp"] == 91
    world.close()


def test_copresent_scene_entities_isolated_from_1hop_social_graph_neighbors():
    """1-hop social graph neighbors stay in related_entities/background_edges rather than
    polluting co-present scene entities, ignorant annotations, or episode causal pinning."""
    from canonarc.presets import InteractiveFictionAdapter

    world = World(":memory:")
    tl = world.timeline("main")
    tl.entities.register(
        EntityRecord(
            entity_id="char_arthur",
            canonical_name="Arthur",
            state={"mood": "weary", "location_id": "loc_woods"},
        ),
        step=0,
    )
    tl.entities.register(
        EntityRecord(
            entity_id="char_merlin",
            canonical_name="Merlin",
            state={"mood": "contemplative", "location_id": "loc_camelot"},
        ),
        step=0,
    )
    tl.entities.register(
        EntityRecord(
            entity_id="char_morgause",
            canonical_name="Morgause",
            state={"mood": "scheming", "location_id": "loc_orkney"},
        ),
        step=0,
    )
    tl.entities.register(
        EntityRecord(
            entity_id="char_ranger",
            canonical_name="Alden",
            state={"mood": "alert", "location_id": "loc_woods"},
        ),
        step=0,
    )

    tl.commit_step(
        step=5,
        delta=StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_orkney_plot",
                    predicate="conspiracy",
                    summary="Morgause forged a secret pact in Orkney.",
                    participants={"char_morgause": "actor"},
                    salience=3.0,
                ),
                EpisodeRecord(
                    episode_id="ep_woods_omen",
                    predicate="discovery",
                    summary="Arthur found the broken silver hilt by the frozen stream.",
                    location_id="loc_woods",
                    participants={"char_arthur": "actor"},
                    salience=9.0,
                ),
            ],
            edges=[
                EdgeDelta(
                    source_id="char_arthur",
                    target_id="char_merlin",
                    relation_type="stance",
                    state={"register": "Vi", "tone": "reverent", "trust": 0.9},
                ),
                EdgeDelta(
                    source_id="char_arthur",
                    target_id="char_morgause",
                    relation_type="stance",
                    state={"register": "formal", "tone": "hostile", "trust": -0.9},
                    caused_by_episode_id="ep_orkney_plot",
                    reason="Morgause betrayed the realm",
                ),
            ],
        ),
    )

    # 1. Solo scene: only Arthur is mentioned (no location_id passed)
    ctx_solo = tl.retrieve_context(
        step=10,
        query=RetrievalQuery(
            text="Arthur knelt beside the frozen stream and examined the hilt.",
            mentions=("Arthur",),
            top_k_episodes=1,
        ),
    )
    assert [e.entity_id for e in ctx_solo.entities] == ["char_arthur"]
    assert ctx_solo.active_edges == []
    assert {e.entity_id for e in ctx_solo.related_entities} == {"char_merlin", "char_morgause"}
    assert len(ctx_solo.background_edges) == 2

    # Off-screen edge caused_by_episode_id='ep_orkney_plot' must NOT hijack top_k_episodes=1
    assert [ep.episode_id for ep in ctx_solo.episodes] == ["ep_woods_omen"]

    # Preset rendering lists only Arthur under Characters Present and emits no bogus ignorant tags
    rendered = InteractiveFictionAdapter().render(ctx_solo)
    assert "**Arthur** (char_arthur)" in rendered
    assert "char_merlin" not in rendered
    assert "char_morgause" not in rendered
    assert "ignorant:" not in rendered

    # Opt-in include_background_edges renders off-screen ties under their own distinct header
    rendered_with_bg = InteractiveFictionAdapter(include_background_edges=True).render(ctx_solo)
    assert "#### Off-Screen Ties (Not Present in Scene):" in rendered_with_bg
    assert "char_arthur → char_merlin" in rendered_with_bg

    # 2. Co-located scene with location_id='loc_woods' brings in Alden alongside Arthur
    ctx_colocated = tl.retrieve_context(
        step=10,
        query=RetrievalQuery(
            text="Arthur knelt beside the frozen stream.",
            mentions=("Arthur",),
            location_id="loc_woods",
        ),
    )
    assert {e.entity_id for e in ctx_colocated.entities} == {"char_arthur", "char_ranger"}
    assert {e.entity_id for e in ctx_colocated.related_entities} == {"char_merlin", "char_morgause"}
    world.close()
