import tempfile
from pathlib import Path

from tests.conftest import seed_store_entity as register_entity

from canonarc.models import EdgePatch, EntityPatch, EntityRecord, GraphPatch
from canonarc.store import EpisodeQuery, ObserverFilter, SQLiteStore


def test_lineage_resolution_and_branching():
    store = SQLiteStore(":memory:")

    # Step 0: Seed Arthur and Merlin on 'main'
    register_entity(store, 
        "main",
        EntityRecord(
            entity_id="char_arthur",
            canonical_name="Arthur",
            base_attributes={"gender": "M"},
            state={"mood": "calm"},
        ),
        step=0,
    )
    register_entity(store, 
        "main",
        EntityRecord(
            entity_id="char_merlin",
            canonical_name="Merlin",
            base_attributes={"gender": "M"},
        ),
        aliases=["the old wizard"],
        step=0,
    )

    # Step 10: Arthur -> Merlin (formal, respectful)
    store.graph.apply_patch(
        "main",
        10,
        GraphPatch(
            edges=[
                EdgePatch(
                    source_id="char_arthur",
                    target_id="char_merlin",
                    state={"register": "formal", "tone": "respectful"},
                )
            ]
        ),
    )

    # Fork branch 'route_b' at step 50
    store.timelines.create("route_b", parent_id="main", fork_step=50)

    # Step 82 on 'main': Arthur becomes furious and switches to informal
    store.graph.apply_patch(
        "main",
        82,
        GraphPatch(
            entities=[EntityPatch(entity_id="char_arthur", state={"mood": "furious"})],
            edges=[
                EdgePatch(
                    source_id="char_arthur",
                    target_id="char_merlin",
                    state={"register": "informal", "tone": "furious"},
                )
            ],
        ),
    )

    # Step 55 on 'route_b': Arthur becomes warm and friendly
    store.graph.apply_patch(
        "route_b",
        55,
        GraphPatch(
            entities=[EntityPatch(entity_id="char_arthur", state={"mood": "warm"})],
            edges=[
                EdgePatch(
                    source_id="char_arthur",
                    target_id="char_merlin",
                    state={"register": "formal", "tone": "warm"},
                )
            ],
        ),
    )

    # Query main at step 85: sees furious state
    main_art = store.graph.get_entity("main", "char_arthur", cutoff_step=85)
    assert main_art is not None
    assert main_art.state["mood"] == "furious"
    main_edge = store.graph.get_edge("main", "char_arthur", "char_merlin", cutoff_step=85)
    assert main_edge is not None
    assert main_edge.state["register"] == "informal"
    assert main_edge.state["tone"] == "furious"

    # Query route_b at step 85: MUST ignore main's step 82 mutation!
    b_art = store.graph.get_entity("route_b", "char_arthur", cutoff_step=85)
    assert b_art is not None
    assert b_art.state["mood"] == "warm"
    b_edge = store.graph.get_edge("route_b", "char_arthur", "char_merlin", cutoff_step=85)
    assert b_edge is not None
    assert b_edge.state["register"] == "formal"
    assert b_edge.state["tone"] == "warm"

    # Verify 1-hop alias inherited across branches
    aliases_b = store.graph.get_all_aliases("route_b", cutoff_step=85)
    assert any(a.alias == "the old wizard" and a.entity_id == "char_merlin" for a in aliases_b)


def test_rollback_to():
    store = SQLiteStore(":memory:")
    register_entity(store, 
        "main",
        EntityRecord(entity_id="char_arthur", canonical_name="Arthur", state={"mood": "calm"}),
        step=0,
    )
    store.graph.apply_patch(
        "main",
        10,
        GraphPatch(entities=[EntityPatch(entity_id="char_arthur", state={"mood": "tense"})]),
    )
    store.graph.apply_patch(
        "main",
        20,
        GraphPatch(entities=[EntityPatch(entity_id="char_arthur", state={"mood": "furious"})]),
    )

    assert store.graph.get_entity("main", "char_arthur", cutoff_step=25).state["mood"] == "furious"

    # Rollback to step 15 (deletes step 20)
    store.timelines.rollback_to("main", 15)
    art = store.graph.get_entity("main", "char_arthur", cutoff_step=25)
    assert art.state["mood"] == "tense"

    # Rollback to step 5 (deletes step 10)
    store.timelines.rollback_to("main", 5)
    art0 = store.graph.get_entity("main", "char_arthur", cutoff_step=25)
    assert art0.state["mood"] == "calm"


def test_export_snapshot():
    store = SQLiteStore(":memory:")
    register_entity(store, 
        "main",
        EntityRecord(entity_id="hero", canonical_name="Hero", state={"level": 5}),
        step=0,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        snap_path = Path(tmpdir) / "slot_1.sqlite"
        store.timelines.export_snapshot("main", snap_path, at_step=10)
        assert snap_path.exists()

        snap_store = SQLiteStore(snap_path)
        hero = snap_store.graph.get_entity("main", "hero", cutoff_step=1)
        assert hero is not None
        assert hero.state["level"] == 5
        snap_store.close()


def test_multigraph_independent_edge_lifecycles():
    store = SQLiteStore(":memory:")
    register_entity(store, "main", EntityRecord(entity_id="char_arthur", canonical_name="Arthur"), step=0)
    register_entity(store, "main", EntityRecord(entity_id="char_kay", canonical_name="Sir Kay"), step=0)

    # Step 1: Kinship edge
    store.graph.apply_patch(
        "main",
        1,
        GraphPatch(
            edges=[
                EdgePatch(
                    source_id="char_arthur",
                    target_id="char_kay",
                    relation_type="kinship",
                    state={"relation": "foster_brother"},
                )
            ]
        ),
    )

    # Step 10: Financial debt edge
    store.graph.apply_patch(
        "main",
        10,
        GraphPatch(
            edges=[
                EdgePatch(
                    source_id="char_arthur",
                    target_id="char_kay",
                    relation_type="debt",
                    state={"gold": 100},
                )
            ]
        ),
    )

    # Step 20: Conversational stance edge
    store.graph.apply_patch(
        "main",
        20,
        GraphPatch(
            edges=[
                EdgePatch(
                    source_id="char_arthur",
                    target_id="char_kay",
                    relation_type="stance",
                    state={"register": "informal", "tone": "warm"},
                )
            ]
        ),
    )

    # Step 25 assertions: 3 distinct typed edges exist concurrently
    kinship = store.graph.get_edge("main", "char_arthur", "char_kay", relation_type="kinship", cutoff_step=25)
    assert kinship is not None
    assert kinship.relation_type == "kinship"
    assert kinship.state["relation"] == "foster_brother"
    assert kinship.valid_from_step == 1

    debt = store.graph.get_edge("main", "char_arthur", "char_kay", relation_type="debt", cutoff_step=25)
    assert debt is not None
    assert debt.relation_type == "debt"
    assert debt.state["gold"] == 100
    assert debt.valid_from_step == 10

    stance = store.graph.get_edge("main", "char_arthur", "char_kay", relation_type="stance", cutoff_step=25)
    assert stance is not None
    assert stance.relation_type == "stance"
    assert stance.state["tone"] == "warm"
    assert stance.valid_from_step == 20

    all_kay_edges = store.graph.get_edges_between("main", "char_arthur", "char_kay", cutoff_step=25)
    assert len(all_kay_edges) == 3

    # Step 30: Mutate conversational stance only
    store.graph.apply_patch(
        "main",
        30,
        GraphPatch(
            edges=[
                EdgePatch(
                    source_id="char_arthur",
                    target_id="char_kay",
                    relation_type="stance",
                    state={"tone": "annoyed"},
                )
            ]
        ),
    )

    # Step 35 assertions: stance valid_from_step updated, but kinship valid_from_step is NOT clobbered
    new_stance = store.graph.get_edge("main", "char_arthur", "char_kay", relation_type="stance", cutoff_step=35)
    assert new_stance.state["tone"] == "annoyed"
    assert new_stance.state["register"] == "informal"  # merged
    assert new_stance.valid_from_step == 30

    kinship_after = store.graph.get_edge("main", "char_arthur", "char_kay", relation_type="kinship", cutoff_step=35)
    assert kinship_after.valid_from_step == 1

    # Step 40: Pay off debt (tombstone ONLY debt relation)
    store.graph.apply_patch(
        "main",
        40,
        GraphPatch(
            edges=[
                EdgePatch(
                    source_id="char_arthur",
                    target_id="char_kay",
                    relation_type="debt",
                    remove=True,
                )
            ]
        ),
    )

    # Step 45 assertions: debt is gone, kinship and stance remain active!
    assert store.graph.get_edge("main", "char_arthur", "char_kay", relation_type="debt", cutoff_step=45) is None
    assert store.graph.get_edge("main", "char_arthur", "char_kay", relation_type="kinship", cutoff_step=45) is not None
    assert store.graph.get_edge("main", "char_arthur", "char_kay", relation_type="stance", cutoff_step=45) is not None

    # Filtered active edges query
    kinship_only = store.graph.get_all_edges("main", cutoff_step=45, relation_type="kinship")
    assert len(kinship_only) == 1
    assert kinship_only[0].relation_type == "kinship"

    # Export snapshot and verify typed edges are preserved
    with tempfile.TemporaryDirectory() as tmpdir:
        snap_path = Path(tmpdir) / "multigraph_snap.sqlite"
        store.timelines.export_snapshot("main", snap_path, at_step=45)
        snap_store = SQLiteStore(snap_path)
        snap_kinship = snap_store.graph.get_edge("main", "char_arthur", "char_kay", relation_type="kinship", cutoff_step=1)
        assert snap_kinship is not None
        assert snap_kinship.relation_type == "kinship"
        assert snap_kinship.state["relation"] == "foster_brother"
        snap_store.close()


def test_bounded_episode_loading_and_sql_prefilter():
    """get_lineage_episodes(limit=...) bounds rows loaded while preserving pinned, cue, FTS, and POV matches."""
    from canonarc import POVSpec, World
    from canonarc.engine import RetrievalQuery
    from canonarc.models import EpisodeRecord, EpistemicUpdate

    world = World(":memory:")
    tl = world.timeline("main")
    tl.entities.register(EntityRecord(entity_id="char_arthur", canonical_name="Arthur"), step=0)
    tl.entities.register(EntityRecord(entity_id="char_merlin", canonical_name="Merlin"), step=0)

    # Insert an old episode at step 1 that should be found via FTS + cue even after 300 filler episodes
    world.store.episodes.insert(
        "main",
        [
            (
                EpisodeRecord(
                    episode_id="ep_old_sword",
                    timeline_id="main",
                    step=1,
                    summary="Arthur forged the enchanted broadsword in the hidden smithy.",
                    location_id="loc_smithy",
                    salience=5.0,
                    participants={"char_arthur": "smith"},
                    witnesses=[],
                ),
                b"",
            ),
            (
                EpisodeRecord(
                    episode_id="ep_secret_merlin",
                    timeline_id="main",
                    step=2,
                    summary="Merlin hid the ancient crown.",
                    salience=9.0,
                    participants={"char_merlin": "actor"},
                ),
                b"",
            ),
        ],
    )

    # Insert 300 newer filler episodes
    filler = [
        (
            EpisodeRecord(
                episode_id=f"ep_filler_{i}",
                timeline_id="main",
                step=10 + i,
                summary=f"Routine patrol number {i} along the eastern wall.",
                salience=3.0,
                participants={"char_merlin": "observer"},
            ),
            b"",
        )
        for i in range(300)
    ]
    world.store.episodes.insert("main", filler)

    # Compile direct-witnessing epistemics (insert_episodes intentionally skips the engine's
    # observability pipeline, so record the awareness rows explicitly).
    tl.epistemics.record(
        310,
        [
            EpistemicUpdate(
                scope="chain",
                observer_chain=["char_arthur"],
                target_type="episode",
                target_key="ep_old_sword",
                source="perception",
            ),
            EpistemicUpdate(
                scope="chain",
                observer_chain=["char_merlin"],
                target_type="episode",
                target_key="ep_secret_merlin",
                source="perception",
            ),
            *[
                EpistemicUpdate(
                    scope="public",
                    target_type="episode",
                    target_key=f"ep_filler_{i}",
                    source="perception",
                )
                for i in range(300)
            ],
        ],
    )

    # Bounded query with limit=10: must still surface ep_old_sword via FTS + cue, and exclude ep_secret_merlin for Arthur POV
    bounded = world.store.episodes.get_lineage_candidates(
        "main",
        400,
        EpisodeQuery(
            limit=10,
            observer_filter=ObserverFilter(observer_chains=(("char_arthur",),)),
            cue_entity_ids=("char_arthur",),
            query_text="enchanted broadsword smithy",
        ),
    )
    assert len(bounded) == 10
    bounded_ids = {ep.episode_id for ep, _ in bounded}
    assert "ep_old_sword" in bounded_ids
    assert "ep_secret_merlin" not in bounded_ids

    # Forgotten override in branch should be respected by get_known_episode_ids & POV-filtered get_lineage_episodes
    world.branch("main", 350, "alt")
    world.store.epistemics.record_updates(
        "alt",
        360,
        [
            EpistemicUpdate(
                scope="chain",
                observer_chain=["char_arthur"],
                target_type="episode",
                target_key="ep_old_sword",
                status="forgotten",
                source="memory",
            )
        ],
    )
    def _known(episode_ids):
        beliefs = world.store.epistemics.get_known_episode_beliefs(
            "alt",
            400,
            ObserverFilter(observer_chains=(("char_arthur",),)),
            episode_ids=episode_ids,
        )
        return {
            eid
            for eid, rows in beliefs.items()
            if any(not b.is_deceptive for b in rows)
        }

    assert "ep_old_sword" not in _known(["ep_old_sword", "ep_filler_0"])
    assert "ep_filler_0" in _known(["ep_old_sword", "ep_filler_0"])

    # End-to-end retrieve_context() on main with > 200 episodes still recalls ep_old_sword
    ctx = tl.retrieve_context(
        400,
        RetrievalQuery(
            text="Arthur asked about the enchanted broadsword.",
            mentions=("char_arthur",),
            pov=POVSpec.single("char_arthur"),
            top_k_episodes=3,
        ),
    )
    assert any(ep.episode_id == "ep_old_sword" for ep in ctx.episodes)
    world.close()
