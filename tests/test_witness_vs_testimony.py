from __future__ import annotations

from dataclasses import replace

from canonarc import EpisodeRecord, EpistemicUpdate, POVSpec, StepDelta, Timeline, World, WorldPolicy
from canonarc.engine import RetrievalQuery
from canonarc.models import EntityDelta, extract_episode_override_summary
from canonarc.policy import EpisodicPolicy, EpisodicScoringPolicy, VoicePolicy
from canonarc.presets import ConversationalAdapter
from canonarc.store import ObserverFilter


def _known_episode_ids(world: World, cutoff: int, chain: list[str]) -> set[str]:
    beliefs = world.store.epistemics.get_known_episode_beliefs(
        "main",
        cutoff,
        ObserverFilter(observer_chains=(tuple(chain),)),
    )
    return {
        eid
        for eid, rows in beliefs.items()
        if any(not b.is_deceptive for b in rows)
    }


def _seed_timeline(*, config: WorldPolicy | None = None) -> tuple[World, Timeline]:
    eff_config = (
        replace(config, epistemic_default="closed")
        if config is not None
        else WorldPolicy(epistemic_default="closed")
    )
    world = World(":memory:", policy=eff_config)
    tl = world.timeline("main")
    tl.commit_step(
        1,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="alice",
                    canonical_name="Alice",
                    kind="character",
                    state={"location_id": "room"},
                ),
                EntityDelta(
                    entity_id="bob",
                    canonical_name="Bob",
                    kind="character",
                    state={"location_id": "room"},
                ),
                EntityDelta(
                    entity_id="charlie",
                    canonical_name="Charlie",
                    kind="character",
                    state={"location_id": "away"},
                ),
                EntityDelta(
                    entity_id="loc_room",
                    canonical_name="Briefing Room",
                    kind="location",
                ),
            ]
        ),
    )
    tl.commit_step(
        2,
        delta=StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_launch",
                    step=2,
                    predicate="disclosure",
                    summary="Alice tells Bob the launch is Friday and secretly confesses she is resigning.",
                    participants={"alice": "speaker"},
                    witnesses=["bob"],
                    location_id="loc_room",
                )
            ]
        ),
    )
    return world, tl


def test_epistemic_update_is_deceptive_defaults_false_and_in_schema() -> None:
    upd = EpistemicUpdate(
        scope="chain",
        observer_chain=["charlie"],
        target_type="episode",
        target_key="ep_launch",
        source="testimony",
        believed_payload={"summary": "Truthful partial recap"},
    )
    assert upd.is_deceptive is False
    schema = StepDelta.model_json_schema()
    ep_props = schema["$defs"]["EpistemicUpdate"]["properties"]
    assert "is_deceptive" in ep_props
    assert ep_props["is_deceptive"]["default"] is False
    assert extract_episode_override_summary(None) is None
    assert extract_episode_override_summary({"summary": "  Recap  "}) == "Recap"
    assert extract_episode_override_summary(None, {"relayed_summary": "Relayed"}) == "Relayed"


def test_truthful_relayed_testimony_separates_from_direct_witnessing_and_deception() -> None:
    _world, tl = _seed_timeline()

    # Step 6: Charlie arrives; Bob gives a truthful partial recap omitting Alice's resignation.
    tl.commit_step(
        6,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="charlie", state={"location_id": "room"})],
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["charlie"],
                    target_type="episode",
                    target_key="ep_launch",
                    status="active",
                    source="testimony",
                    believed_payload={
                        "summary": "Bob told Charlie that the launch is Friday.",
                    },
                    metadata={"informed_by": "bob"},
                )
            ],
        ),
    )

    # 1. Direct witness (Alice) still gets verbatim summary, location, and direct provenance.
    ctx_alice = tl.retrieve_context(7, RetrievalQuery(pov=POVSpec.single("alice"), top_k_episodes=5))
    assert len(ctx_alice.episodes) == 1
    assert "resigning" in ctx_alice.episodes[0].summary
    assert ctx_alice.episodes[0].location_id == "loc_room"
    prov_alice = ctx_alice.view.episode_provenance["ep_launch"]  # type: ignore[union-attr]
    assert prov_alice.is_direct_witness is True
    assert prov_alice.source == "perception"
    assert prov_alice.formed_at_step == 2
    assert prov_alice.is_relayed_summary is False
    assert prov_alice.is_deceived is False

    # 2. Secondhand listener (Charlie) gets ONLY the relayed summary, no location leak, testimony provenance.
    ctx_charlie = tl.retrieve_context(7, RetrievalQuery(pov=POVSpec.single("charlie"), top_k_episodes=5))
    assert len(ctx_charlie.episodes) == 1
    ep_c = ctx_charlie.episodes[0]
    assert ep_c.summary == "Bob told Charlie that the launch is Friday."
    assert "resigning" not in ep_c.summary
    assert ep_c.location_id is None
    prov_c = ctx_charlie.view.episode_provenance["ep_launch"]  # type: ignore[union-attr]
    assert prov_c.is_direct_witness is False
    assert prov_c.source == "testimony"
    assert prov_c.formed_at_step == 6
    assert prov_c.is_relayed_summary is True
    assert prov_c.is_deceived is False
    assert prov_c.informed_by == "bob"

    # 3. Truthful partial recap does NOT mark Charlie as deceived in who_knows / resolve_pov / known_episode_ids.
    awareness = tl.epistemics.query_awareness("episode", "ep_launch", at_step=7)
    assert "charlie" in awareness.aware
    assert "charlie" not in awareness.deceived
    assert awareness.has_divergent_belief is False

    known_ids = _known_episode_ids(_world, 7, ["charlie"])
    assert "ep_launch" in known_ids

    beliefs_c = [
        b for b in tl.epistemics.resolve_pov(["charlie"], at_step=7) if b.target_type == "episode"
    ]
    assert len(beliefs_c) == 1
    assert beliefs_c[0].believed_value == "Bob told Charlie that the launch is Friday."
    assert beliefs_c[0].truth_status == "aligned"
    assert beliefs_c[0].source == "testimony"
    assert beliefs_c[0].formed_at_step == 6

    # 4. Prompt rendering clearly distinguishes secondhand report from direct witnessing.
    rendered_c = ConversationalAdapter().render(ctx_charlie)
    assert "[Turn 2 | reported at Turn 6 (secondhand by Bob)]" in rendered_c
    assert "Bob told Charlie that the launch is Friday." in rendered_c
    assert "resigning" not in rendered_c
    assert "loc_room" not in rendered_c
    assert "deceived" not in rendered_c.lower()


def test_metadata_relayed_summary_fallback() -> None:
    _world, tl = _seed_timeline()
    tl.commit_step(
        5,
        delta=StepDelta(
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["charlie"],
                    target_type="episode",
                    target_key="ep_launch",
                    status="active",
                    source="testimony",
                    metadata={
                        "relayed_summary": "Launch moved to Friday.",
                        "informed_by": "bob",
                    },
                )
            ]
        ),
    )

    ctx_c = tl.retrieve_context(6, RetrievalQuery(pov=POVSpec.single("charlie"), top_k_episodes=5))
    assert len(ctx_c.episodes) == 1
    assert ctx_c.episodes[0].summary == "Launch moved to Friday."
    assert "resigning" not in ctx_c.episodes[0].summary
    assert ctx_c.episodes[0].location_id is None
    assert ctx_c.view.episode_provenance["ep_launch"].is_direct_witness is False  # type: ignore[union-attr]
    assert ctx_c.view.episode_provenance["ep_launch"].is_relayed_summary is True  # type: ignore[union-attr]
    assert ctx_c.view.episode_provenance["ep_launch"].is_deceived is False  # type: ignore[union-attr]

    awareness = tl.epistemics.query_awareness("episode", "ep_launch", at_step=6)
    assert "charlie" in awareness.aware
    assert "charlie" not in awareness.deceived


def test_deceptive_testimony_preserves_deceived_semantics_without_prompt_leak() -> None:
    _world, tl = _seed_timeline()
    tl.commit_step(
        6,
        delta=StepDelta(
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["charlie"],
                    target_type="episode",
                    target_key="ep_launch",
                    status="active",
                    source="testimony",
                    believed_payload={"summary": "Bob claimed the launch was cancelled."},
                    is_deceptive=True,
                )
            ]
        ),
    )

    awareness = tl.epistemics.query_awareness("episode", "ep_launch", at_step=7)
    assert "charlie" in awareness.deceived
    assert awareness.has_divergent_belief is True

    known_ids = _known_episode_ids(_world, 7, ["charlie"])
    assert "ep_launch" not in known_ids

    beliefs_c = [
        b for b in tl.epistemics.resolve_pov(["charlie"], at_step=7) if b.target_type == "episode"
    ]
    assert beliefs_c[0].truth_status == "deceived"

    ctx_c = tl.retrieve_context(7, RetrievalQuery(pov=POVSpec.single("charlie"), top_k_episodes=5))
    assert ctx_c.episodes[0].summary == "Bob claimed the launch was cancelled."
    assert ctx_c.view.episode_provenance["ep_launch"].is_deceived is True  # type: ignore[union-attr]
    assert ctx_c.view.episode_provenance["ep_launch"].is_direct_witness is False  # type: ignore[union-attr]

    # Prompt must NOT tell Charlie he is deceived!
    rendered = ConversationalAdapter().render(ctx_c)
    assert "[Turn 2 | reported at Turn 6 (secondhand)]" in rendered
    assert "deceived" not in rendered.lower()


def test_testimony_without_summary_policies() -> None:
    # 0. Default policy ("omit") prevents verbatim leakage when believed_payload is None
    assert EpisodicScoringPolicy().testimony_without_summary == "omit"
    _world_default, tl_default = _seed_timeline()
    tl_default.commit_step(
        6,
        delta=StepDelta(
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["charlie"],
                    target_type="episode",
                    target_key="ep_launch",
                    status="active",
                    source="testimony",
                )
            ]
        ),
    )
    ctx_default = tl_default.retrieve_context(7, RetrievalQuery(pov=POVSpec.single("charlie"), top_k_episodes=5))
    assert ctx_default.episodes == []

    # 1. "stub" policy prevents verbatim leakage when believed_payload is None
    stub_policy = WorldPolicy(
        voice=VoicePolicy(hard_filter_keys=()),
        episodic=EpisodicPolicy(
            scoring=EpisodicScoringPolicy(testimony_without_summary="stub")
        ),
    )
    _world_stub, tl_stub = _seed_timeline(config=stub_policy)
    tl_stub.commit_step(
        6,
        delta=StepDelta(
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["charlie"],
                    target_type="episode",
                    target_key="ep_launch",
                    status="active",
                    source="testimony",
                )
            ]
        ),
    )
    ctx_stub = tl_stub.retrieve_context(7, RetrievalQuery(pov=POVSpec.single("charlie"), top_k_episodes=5))
    assert len(ctx_stub.episodes) == 1
    assert "resigning" not in ctx_stub.episodes[0].summary
    assert "Secondhand report at Turn 6 referencing Turn 2" in ctx_stub.episodes[0].summary
    assert ctx_stub.episodes[0].location_id is None

    # 2. "verbatim" policy remains available as an explicit opt-in
    verbatim_policy = WorldPolicy(
        voice=VoicePolicy(hard_filter_keys=()),
        episodic=EpisodicPolicy(
            scoring=EpisodicScoringPolicy(testimony_without_summary="verbatim")
        ),
    )
    _world_verbatim, tl_verbatim = _seed_timeline(config=verbatim_policy)
    tl_verbatim.commit_step(
        6,
        delta=StepDelta(
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["charlie"],
                    target_type="episode",
                    target_key="ep_launch",
                    status="active",
                    source="testimony",
                )
            ]
        ),
    )
    ctx_verbatim = tl_verbatim.retrieve_context(
        7, RetrievalQuery(pov=POVSpec.single("charlie"), top_k_episodes=5)
    )
    assert len(ctx_verbatim.episodes) == 1
    assert "resigning" in ctx_verbatim.episodes[0].summary


def test_multi_pov_any_vs_all_common_ground_with_relayed_testimony() -> None:
    _world, tl = _seed_timeline()
    tl.commit_step(
        6,
        delta=StepDelta(
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["charlie"],
                    target_type="episode",
                    target_key="ep_launch",
                    status="active",
                    source="testimony",
                    believed_payload={
                        "summary": "The launch is Friday.",
                    },
                )
            ]
        ),
    )

    # pov_mode="any": Alice's direct witnessing dominates
    ctx_any = tl.retrieve_context(
        7, RetrievalQuery(pov=POVSpec.multi(["alice", "charlie"], mode="any"), top_k_episodes=5)
    )
    assert len(ctx_any.episodes) == 1
    assert "resigning" in ctx_any.episodes[0].summary
    assert ctx_any.view.episode_provenance["ep_launch"].is_direct_witness is True  # type: ignore[union-attr]

    # pov_mode="all": conservative common ground only includes the relayed summary
    ctx_all = tl.retrieve_context(
        7, RetrievalQuery(pov=POVSpec.multi(["alice", "charlie"], mode="all"), top_k_episodes=5)
    )
    assert len(ctx_all.episodes) == 1
    assert ctx_all.episodes[0].summary == "The launch is Friday."
    assert "resigning" not in ctx_all.episodes[0].summary
    assert ctx_all.episodes[0].location_id is None
    assert ctx_all.view.episode_provenance["ep_launch"].is_direct_witness is False  # type: ignore[union-attr]


def test_group_testimony_does_not_claim_direct_copresence_in_nested_pov() -> None:
    _world, tl = _seed_timeline()
    tl.commit_step(
        6,
        delta=StepDelta(
            epistemic_updates=[
                EpistemicUpdate(
                    scope="group",
                    group_members=["alice", "bob", "charlie"],
                    target_type="episode",
                    target_key="ep_launch",
                    status="active",
                    source="testimony",
                    believed_payload={
                        "summary": "Bob briefed Charlie in front of Alice that the launch is Friday.",
                    },
                )
            ]
        ),
    )

    ctx_nested = tl.retrieve_context(7, RetrievalQuery(pov=POVSpec.nested("alice", "charlie"), top_k_episodes=5))
    assert len(ctx_nested.episodes) == 1
    assert ctx_nested.view.episode_provenance["ep_launch"].is_direct_witness is False  # type: ignore[union-attr]
    assert ctx_nested.view.episode_provenance["ep_launch"].is_common_knowledge is True  # type: ignore[union-attr]

    rendered = ConversationalAdapter().render(ctx_nested)
    assert "directly heard" not in rendered
    assert "shared briefing" in rendered
    assert "resigning" not in rendered


def test_testimony_upgrades_to_direct_perception() -> None:
    _world, tl = _seed_timeline()
    tl.commit_step(
        6,
        delta=StepDelta(
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["charlie"],
                    target_type="episode",
                    target_key="ep_launch",
                    status="active",
                    source="testimony",
                    believed_payload={
                        "summary": "The launch is Friday.",
                    },
                )
            ]
        ),
    )
    # Turn 10: Charlie watches the full recording (direct perception)
    tl.commit_step(
        10,
        delta=StepDelta(
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["charlie"],
                    target_type="episode",
                    target_key="ep_launch",
                    status="active",
                    source="perception",
                )
            ]
        ),
    )

    ctx_c = tl.retrieve_context(11, RetrievalQuery(pov=POVSpec.single("charlie"), top_k_episodes=5))
    assert len(ctx_c.episodes) == 1
    assert "resigning" in ctx_c.episodes[0].summary
    assert ctx_c.episodes[0].location_id == "loc_room"
    assert ctx_c.view.episode_provenance["ep_launch"].is_direct_witness is True  # type: ignore[union-attr]
    assert ctx_c.view.episode_provenance["ep_launch"].source == "perception"  # type: ignore[union-attr]


def test_episode_gaps_remain_accurate_for_secondhand_turns_and_prompt_rendering() -> None:
    from canonarc.models import EpisodeGap, GapRecapRef

    _world, tl = _seed_timeline()
    # Add a third-party character (Dave) who wasn't present at Turn 2.
    tl.commit_step(
        3,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="dave",
                    canonical_name="Dave",
                    kind="character",
                    state={"location_id": "away"},
                )
            ],
            episodes=[
                EpisodeRecord(
                    episode_id="ep_3",
                    step=3,
                    predicate="statement",
                    summary="Alice and Bob discuss confidential budget cuts.",
                    participants={"alice": "speaker"},
                    witnesses=["bob"],
                    location_id="loc_room",
                )
            ],
        ),
    )
    tl.commit_step(
        4,
        delta=StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_4",
                    step=4,
                    predicate="statement",
                    summary="Bob agrees to keep it quiet.",
                    participants={"bob": "speaker"},
                    witnesses=["alice"],
                    location_id="loc_room",
                )
            ]
        ),
    )
    # Turn 5: Charlie arrives and directly witnesses Turn 5.
    tl.commit_step(
        5,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="charlie", state={"location_id": "room"})],
            episodes=[
                EpisodeRecord(
                    episode_id="ep_5",
                    step=5,
                    predicate="greeting",
                    summary="Charlie joins the room and says hello.",
                    participants={"charlie": "speaker"},
                    witnesses=["alice", "bob"],
                    location_id="loc_room",
                )
            ],
        ),
    )
    # Turn 6: Dave relays a secondhand summary of Turn 2 (ep_launch) to Charlie.
    tl.commit_step(
        6,
        delta=StepDelta(
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["charlie"],
                    target_type="episode",
                    target_key="ep_launch",
                    status="active",
                    source="testimony",
                    believed_payload={
                        "summary": "Dave told Charlie the launch is Friday.",
                    },
                    metadata={"informed_by": "dave"},
                )
            ]
        ),
    )

    ctx_c = tl.retrieve_context(
        7,
        RetrievalQuery(
            pov=POVSpec.single("charlie", include_epistemic_gaps=True),
            top_k_episodes=10,
        ),
    )
    # Charlie was absent for Turns 2-4; secondhand recap of Turn 2 must NOT erase Turn 2 from gaps,
    # and the gap cross-references that Turn 2 was later reported at Turn 6.
    assert ctx_c.view.episode_gaps == [  # type: ignore[union-attr]
        EpisodeGap(
            start_step=2,
            end_step=4,
            count=3,
            reported_episodes=[
                GapRecapRef(
                    episode_id="ep_launch",
                    episode_step=2,
                    reported_at_step=6,
                    source="testimony",
                    completeness=None,
                )
            ],
        )
    ]

    rendered = ConversationalAdapter().render(ctx_c)
    assert (
        "[Turns 2\u20134: 3 turns occurred while absent/unobserved; 1 of 3 reported at Turn 6]"
        in rendered
    )
    assert "[Turn 2 | reported at Turn 6 (secondhand by Dave)] Dave told Charlie the launch is Friday." in rendered
    assert "[Turn 5 | greeting @ Briefing Room] Charlie joins the room and says hello." in rendered
    assert "resigning" not in rendered
    assert "budget cuts" not in rendered

    # If Charlie later directly perceives Turn 2 (e.g. watches recording), Turn 2 leaves the gap.
    tl.commit_step(
        8,
        delta=StepDelta(
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["charlie"],
                    target_type="episode",
                    target_key="ep_launch",
                    status="active",
                    source="perception",
                )
            ]
        ),
    )
    ctx_c_after = tl.retrieve_context(
        9,
        RetrievalQuery(
            pov=POVSpec.single("charlie", include_epistemic_gaps=True),
            top_k_episodes=10,
        ),
    )
    assert ctx_c_after.view.episode_gaps == [EpisodeGap(start_step=3, end_step=4, count=2)]  # type: ignore[union-attr]


def test_graph_belief_truth_status_distinguishes_honest_error_stale_and_deception(tmp_path) -> None:
    """Explicit is_deceptive cleanly separates honest graph mistakes, stale watermarks, and deception."""
    from canonarc import EntityRecord

    db_path = tmp_path / "graph_truth.db"
    snap_path = tmp_path / "graph_truth_snap.db"
    world = World(db_path, policy=WorldPolicy(epistemic_default="closed"))
    tl = world.timeline("main")
    tl.entities.register(
        EntityRecord(entity_id="char_target", canonical_name="Target", state={"status": "alive", "loc": "hall"}),
        step=0,
    )
    tl.entities.register(EntityRecord(entity_id="char_alice", canonical_name="Alice"), step=0)
    tl.entities.register(EntityRecord(entity_id="char_bob", canonical_name="Bob"), step=0)
    tl.entities.register(EntityRecord(entity_id="char_carol", canonical_name="Carol"), step=0)
    tl.entities.register(EntityRecord(entity_id="char_dave", canonical_name="Dave"), step=0)
    tl.entities.register(EntityRecord(entity_id="char_eve", canonical_name="Eve"), step=0)

    # 1. Honest mistake (is_deceptive=False, no watermark, wrong payload) -> "false" (NOT "aligned")
    tl.epistemics.record_belief(
        1,
        observer_chain=["char_alice"],
        target_type="entity",
        target_key="char_target",
        source="inference",
        believed_payload={"status": "dead"},
        is_deceptive=False,
    )
    # 2. Watermarked partial override (is_deceptive=False, as_of_step=0, diverges from GT) -> "stale"
    tl.epistemics.record_belief(
        1,
        observer_chain=["char_bob"],
        target_type="entity",
        target_key="char_target",
        source="perception",
        as_of_step=0,
        believed_payload={"loc": None},
        is_deceptive=False,
    )
    # 3. Matching override (is_deceptive=False, matches GT) -> "aligned"
    tl.epistemics.record_belief(
        1,
        observer_chain=["char_carol"],
        target_type="entity",
        target_key="char_target",
        source="testimony",
        believed_payload={"status": "alive", "loc": "hall"},
        is_deceptive=False,
    )
    # 4. Deceptive testimony (is_deceptive=True, source="testimony") -> "deceived"
    tl.epistemics.record_belief(
        1,
        observer_chain=["char_dave"],
        target_type="entity",
        target_key="char_target",
        source="testimony",
        believed_payload={"status": "dead"},
        is_deceptive=True,
    )
    # 5. Deceptive non-testimony (is_deceptive=True, source="inference") -> "false"
    tl.epistemics.record_belief(
        1,
        observer_chain=["char_eve"],
        target_type="entity",
        target_key="char_target",
        source="inference",
        believed_payload={"status": "dead"},
        is_deceptive=True,
    )

    def _status(obs: str) -> str:
        beliefs = {b.target_key: b for b in tl.epistemics.resolve_pov([obs], at_step=1, epistemic_default="closed")}
        return beliefs["char_target"].truth_status

    assert _status("char_alice") == "false"
    assert _status("char_bob") == "stale"
    assert _status("char_carol") == "aligned"
    assert _status("char_dave") == "deceived"
    assert _status("char_eve") == "false"

    # Snapshot export preserves is_deceptive for both True and False rows
    tl.export_snapshot(snap_path, at_step=1)
    world.close()

    snap_world = World(snap_path, policy=WorldPolicy(epistemic_default="closed"))
    snap_tl = snap_world.timeline("main")
    try:
        assert {
            b.target_key: b for b in snap_tl.epistemics.resolve_pov(["char_alice"], at_step=1, epistemic_default="closed")
        }["char_target"].truth_status == "false"
        assert {
            b.target_key: b for b in snap_tl.epistemics.resolve_pov(["char_dave"], at_step=1, epistemic_default="closed")
        }["char_target"].truth_status == "deceived"
    finally:
        snap_world.close()


def test_legacy_schema_v2_migrates_is_deceptive_column(tmp_path) -> None:
    """Opening a legacy v2 SQLite DB without epistemic_states.is_deceptive migrates it idempotently."""
    import sqlite3

    from canonarc.store import SQLiteStore

    db_path = tmp_path / "legacy_v2.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE timelines (
            timeline_id TEXT PRIMARY KEY,
            parent_id TEXT,
            fork_step INTEGER,
            metadata TEXT NOT NULL DEFAULT '{}'
        );
        INSERT INTO timelines VALUES ('main', NULL, NULL, '{}');
        CREATE TABLE epistemic_states (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timeline_id TEXT NOT NULL,
            step INTEGER NOT NULL,
            scope TEXT NOT NULL DEFAULT 'chain',
            observer_chain TEXT NOT NULL DEFAULT '',
            belief_order INTEGER NOT NULL DEFAULT 1,
            target_type TEXT NOT NULL,
            target_key TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active',
            source TEXT NOT NULL DEFAULT 'perception',
            representation TEXT NOT NULL DEFAULT 'explicit',
            as_of_step INTEGER,
            believed_payload TEXT,
            believed_embedding BLOB NOT NULL DEFAULT X'',
            metadata TEXT NOT NULL DEFAULT '{}'
        );
        INSERT INTO epistemic_states
            (timeline_id, step, scope, observer_chain, belief_order, target_type, target_key, status, source, believed_payload)
        VALUES
            ('main', 1, 'chain', 'alice', 1, 'episode', 'ep_1', 'active', 'testimony', '{"summary": "Legacy recap"}');
        """
    )
    conn.commit()
    conn.close()

    store = SQLiteStore(db_path)
    try:
        cols = {
            str(r[1]) for r in store.conn.execute("PRAGMA table_info(epistemic_states)").fetchall()
        }
        assert "is_deceptive" in cols
        ver = store.conn.execute(
            "SELECT value FROM store_metadata WHERE key = 'schema_version'"
        ).fetchone()
        assert ver is not None and ver[0] == "3"

        beliefs = store.epistemics.get_active_beliefs("main", 5, ["alice"], target_types=("episode",))
        assert len(beliefs) == 1
        assert beliefs[0].is_deceptive is False
    finally:
        store.close()


def test_entity_merge_migration_preserves_is_deceptive() -> None:
    """migrate_entity_episodes preserves is_deceptive=True and is_deceptive=False across entity merges."""
    _world, tl = _seed_timeline()
    tl.commit_step(
        3,
        delta=StepDelta(
            entities=[
                EntityDelta(entity_id="charlie_dup", canonical_name="Charles", kind="character"),
            ],
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["charlie_dup"],
                    target_type="episode",
                    target_key="ep_launch",
                    source="testimony",
                    believed_payload={"summary": "Launch was cancelled."},
                    is_deceptive=True,
                ),
            ],
        ),
    )
    tl.entities.merge("charlie_dup", "charlie", step=4)
    beliefs = tl.epistemics.resolve_pov(["charlie"], at_step=4, epistemic_default="closed")
    ep_belief = next(b for b in beliefs if b.target_type == "episode" and b.target_key == "ep_launch")
    assert ep_belief.truth_status == "deceived"
    assert ep_belief.believed_value == "Launch was cancelled."
