from __future__ import annotations

import math
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from canonarc import (
    EpistemicUpdate,
    RetrievalQuery,
    SpeculativeTimeline,
    SQLiteStore,
    StepDelta,
    StorageBackend,
    World,
)
from canonarc.epistemics import resolve_pov
from canonarc.models import (
    AliasInput,
    CommitmentRecord,
    EdgeDelta,
    EntityDelta,
    EpisodeInput,
    VoiceExemplar,
)
from canonarc.store import (
    InMemoryBackend,
    ObserverFilter,
    SQLiteExportableBackend,
    TimelineBranchConflictError,
)
from canonarc.tom import BeliefSpace, ConstraintSpace, SubsetCountConstraint


def _make_store_sqlite() -> StorageBackend:
    return SQLiteStore(":memory:")


def _make_store_memory() -> StorageBackend:
    return InMemoryBackend()


_BACKEND_FACTORIES = [
    pytest.param(_make_store_sqlite, id="sqlite"),
    pytest.param(_make_store_memory, id="memory"),
]


# --- 1A: BeliefSpace Structural Protocol Seam -----------------------------


def test_constraint_space_satisfies_belief_space_protocol() -> None:
    space = ConstraintSpace.from_label_counts(
        ["a", "b", "c"],
        {"good": 2, "evil": 1},
    )
    assert isinstance(space, BeliefSpace)
    assert space.entities == ("a", "b", "c")
    assert space.labels == ("good", "evil")
    assert space.conflict_detected is False

    clone_a = space.copy()
    clone_b = space.copy()
    assert isinstance(clone_a, BeliefSpace)

    ll = np.array([0.0, -0.5, -1.2])
    assert clone_a.apply_log_likelihood(ll, temperature=1.5) is True
    assert clone_b.apply_world_log_likelihoods(ll, temperature=1.5) is True
    assert np.allclose(clone_a.log_weights, clone_b.log_weights)
    assert math.isclose(clone_a.entropy(), clone_b.entropy(), rel_tol=0.0, abs_tol=1e-12)
    assert clone_a.marginals() == clone_b.marginals()
    assert clone_a.group_marginals({"evil"}) == clone_b.group_marginals({"evil"})
    assert math.isclose(
        clone_a.prob_subset_count(["a", "b"], {"evil"}, max_count=0),
        clone_b.prob_subset_count(["a", "b"], {"evil"}, max_count=0),
    )

    c = SubsetCountConstraint(entities=frozenset({"a"}), target_labels=frozenset({"evil"}), min_count=0, max_count=0)
    assert clone_a.add_constraint(c) is True
    assert clone_a.apply_markov_transition(drift_rate=0.05) is True


# --- 1B: Rich Commitments, TTL & Write-Time Trigger Retirement ------------


@pytest.mark.parametrize("factory", _BACKEND_FACTORIES)
def test_rich_commitments_ttl_and_pov_visibility(factory: Callable[[], StorageBackend]) -> None:
    world = World(factory())
    tl = world.timeline("main")
    try:
        pub = CommitmentRecord(
            commitment_id="c_pub",
            actor_id="alice",
            predicate="support",
            polarity="promise",
            target_ids=("treaty",),
            scope="public",
            condition_text="if peace holds",
            valid_until_step=5,
            status="open",
            step=1,
        )
        bilateral = CommitmentRecord(
            commitment_id="c_bilat",
            actor_id="alice",
            predicate="ally",
            polarity="affirm",
            target_ids=("bob",),
            addressee_ids=("bob",),
            scope="group",
            step=1,
        )
        priv = CommitmentRecord(
            commitment_id="c_priv",
            actor_id="alice",
            predicate="betray",
            polarity="promise",
            target_ids=("carol",),
            scope="private",
            step=1,
        )
        tl.commit_step(1, delta=StepDelta(commitments=[pub, bilateral, priv]))

        # Public visibility sees only c_pub for carol
        carol_view = tl.commitments.list_active(at_step=2, observers=["carol"])
        assert [c.commitment_id for c in carol_view] == ["c_pub"]

        # Bob sees c_pub and c_bilat
        bob_view = tl.commitments.list_active(at_step=2, observers=["bob"])
        assert [c.commitment_id for c in bob_view] == ["c_bilat", "c_pub"]

        # Alice sees all three
        alice_view = tl.commitments.list_active(at_step=2, observers=["alice"])
        assert [c.commitment_id for c in alice_view] == ["c_bilat", "c_priv", "c_pub"]

        # Rich fields preserved
        got = tl.commitments.get("c_pub", at_step=2)
        assert got is not None
        assert got.condition_text == "if peace holds"
        assert got.valid_until_step == 5
        assert got.status == "open"

        # TTL expiration: at step 5 (exclusive), c_pub is no longer active
        assert [c.commitment_id for c in tl.commitments.list_active(at_step=4)] == [
            "c_bilat",
            "c_priv",
            "c_pub",
        ]
        assert [c.commitment_id for c in tl.commitments.list_active(at_step=5)] == [
            "c_bilat",
            "c_priv",
        ]
        assert [c.commitment_id for c in tl.commitments.list_active(at_step=5, include_inactive=True)] == [
            "c_bilat",
            "c_priv",
            "c_pub",
        ]

        # Status transition preserves history on earlier steps
        updated = tl.commitments.update_status("c_bilat", "breached", at_step=3)
        assert updated is not None and updated.status == "breached"
        assert tl.commitments.get("c_bilat", at_step=2).status == "open"  # type: ignore[union-attr]
        assert tl.commitments.get("c_bilat", at_step=3).status == "breached"  # type: ignore[union-attr]
    finally:
        world.close()


@pytest.mark.parametrize("factory", _BACKEND_FACTORIES)
def test_entity_edge_ttl_and_write_time_trigger_retirement(factory: Callable[[], StorageBackend]) -> None:
    world = World(factory())
    tl = world.timeline("main")
    try:
        tl.commit_step(
            1,
            delta=StepDelta(
                entities=[
                    EntityDelta(
                        entity_id="temp_buff",
                        canonical_name="Haste",
                        kind="artifact",
                        state={"active": True},
                        valid_until_step=4,
                        salience_half_life=2.5,
                    ),
                    EntityDelta(
                        entity_id="ally_oath",
                        canonical_name="Oath",
                        kind="artifact",
                        state={"active": True},
                        invalidated_by_predicates=("betrayal",),
                    ),
                ],
                edges=[
                    EdgeDelta(
                        source_id="alice",
                        target_id="bob",
                        relation_type="truce",
                        state={"active": True},
                        valid_until_step=4,
                        invalidated_by_predicates=("betrayal",),
                        salience_half_life=3.0,
                    )
                ],
                commitments=[
                    CommitmentRecord(
                        commitment_id="c_oath",
                        actor_id="alice",
                        predicate="protect",
                        polarity="promise",
                        target_ids=("bob",),
                        invalidated_by_predicates=("betrayal",),
                        step=1,
                    )
                ],
            ),
        )

        # At step 3, both TTL and trigger-guarded records are active.
        snap3 = tl.snapshot(at_step=3, include_edges=True)
        e_map3 = {e.entity_id: e for e in snap3.entities}
        assert "temp_buff" in e_map3
        assert e_map3["temp_buff"].valid_until_step == 4
        assert e_map3["temp_buff"].salience_half_life == 2.5
        assert "ally_oath" in e_map3
        assert e_map3["ally_oath"].invalidated_by_predicates == ("betrayal",)
        assert len(snap3.edges) == 1
        assert snap3.edges[0].salience_half_life == 3.0

        # At step 4, temp_buff and truce edge expire via TTL range filter.
        snap4 = tl.snapshot(at_step=4, include_edges=True)
        assert {e.entity_id for e in snap4.entities} == {"ally_oath"}
        assert snap4.edges == ()

        # At step 3, committing a 'betrayal' episode retires ally_oath, truce edge, and c_oath at write time.
        tl.commit_step(
            3,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id="ep_betray",
                        predicate="betrayal",
                        summary="Alice broke the truce with Bob.",
                        participants={"alice": "actor", "bob": "target"},
                    )
                ]
            ),
        )
        snap3_after = tl.snapshot(at_step=3, include_edges=True)
        assert {e.entity_id for e in snap3_after.entities} == {"temp_buff"}
        assert snap3_after.edges == ()
        # Explicit tombstone exists in history at step 3.
        hist = tl.get_history("ally_oath", record_type="entity")
        assert any(h.is_tombstone and h.valid_from_step == 3 for h in hist)
        # Commitment retired to retracted.
        c_after = tl.commitments.get("c_oath", at_step=3)
        assert c_after is not None and c_after.status == "retracted"
        assert c_after.metadata.get("retired_by_predicate") == "betrayal"
        # Earlier step 2 remains untouched.
        assert tl.commitments.get("c_oath", at_step=2).status == "open"  # type: ignore[union-attr]
        assert {e.entity_id for e in tl.snapshot(at_step=2).entities} == {"temp_buff", "ally_oath"}
    finally:
        world.close()


# --- 1C: InMemoryBackend Parity, export_sqlite & POV Cache ---------------


@pytest.mark.parametrize("factory", _BACKEND_FACTORIES)
def test_storage_parity_branches_epistemics_episodes_voice_checkpoints(
    factory: Callable[[], StorageBackend],
) -> None:
    store = factory()
    assert isinstance(store, SQLiteExportableBackend)
    assert callable(store.revision_stamp)
    assert callable(store.epistemics.resolve_watermarked_graph)
    world = World(store)
    main = world.timeline("main")
    try:
        main.commit_step(
            1,
            delta=StepDelta(
                entities=[
                    EntityDelta(
                        entity_id="alice",
                        canonical_name="Alice",
                        kind="character",
                        state={"location": "hall", "mood": "calm"},
                        add_aliases=[AliasInput(alias="The Fox", entity_id="alice", kind="disguise", persona_name="Merchant")],
                    ),
                    EntityDelta(entity_id="bob", canonical_name="Bob", kind="character", state={"location": "hall"}),
                ],
                edges=[
                    EdgeDelta(source_id="alice", target_id="bob", relation_type="stance", state={"trust": 0.6}),
                ],
                episodes=[
                    EpisodeInput(
                        episode_id="ep_1",
                        predicate="talk",
                        summary="Alice and Bob discussed the vault key in the hall.",
                        location_id="hall",
                        participants={"alice": "speaker", "bob": "listener"},
                    )
                ],
            ),
            exemplars=[
                VoiceExemplar(step=1, speaker_id="alice", text="We should move before dusk.", quality_score=0.9, distinctiveness_score=0.8)
            ],
            bypass_gate=True,
            content_hash="h1",
        )
        main.commit_step(
            2,
            delta=StepDelta(
                entities=[EntityDelta(entity_id="alice", state={"mood": "suspicious"})],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["bob"],
                        target_type="entity",
                        target_key="alice",
                        status="active",
                        source="perception",
                        as_of_step=1,
                    ),
                    EpistemicUpdate(
                        scope="group",
                        group_members=["alice", "bob"],
                        target_type="episode",
                        target_key="ep_1",
                        status="active",
                        source="perception",
                    ),
                ],
            ),
            content_hash="h2",
        )

        # Fork branch and mutate independently.
        alt = main.branch(1, "alt")
        alt.commit_step(
            2,
            delta=StepDelta(
                entities=[EntityDelta(entity_id="alice", state={"mood": "furious"})],
            ),
        )

        diff = world.diff_timelines("main", "alt", at_step=2)
        assert len(diff.changed) == 1
        assert diff.changed[0].subject_key == "alice"

        # Rollback conflict check.
        with pytest.raises(TimelineBranchConflictError):
            main.rollback_to(0)

        # POV resolution matches watermarked stale belief for bob.
        bob_pov = main.epistemics.resolve_pov(["bob"], at_step=2, include_ground_truth=True)
        alice_belief = next(b for b in bob_pov if b.target_type == "entity" and b.target_key == "alice")
        assert alice_belief.truth_status == "stale"
        assert alice_belief.believed_value == {"location": "hall", "mood": "calm"}

        # Batched POV resolution equals individual calls.
        batched = main.epistemics.resolve_pov_batch(
            [["alice"], ["bob"]], at_step=2, include_ground_truth=True
        )
        assert batched[("bob",)] == bob_pov
        assert batched[("alice",)] == main.epistemics.resolve_pov(["alice"], at_step=2, include_ground_truth=True)

        # Transaction rollback atomicity.
        with pytest.raises(RuntimeError), store.transaction():
            store.metadata.set("tx_key", "should_rollback")
            raise RuntimeError("boom")
        assert store.metadata.get("tx_key") is None

        # Delete cascade works.
        deleted_rows = world.delete_timeline("alt", cascade=True)
        assert deleted_rows >= 1
        assert [t.timeline_id for t in world.list_timelines()] == ["main"]
        assert main.checkpoints.last_step() == 2
        assert len(store.voice.get_lineage("main", 2, "alice")) == 1
    finally:
        world.close()


def test_ephemeral_export_sqlite_bit_identical_pov(tmp_path: Path) -> None:
    eph = World.ephemeral()
    tl = eph.timeline("main")
    tl.commit_step(
        1,
        delta=StepDelta(
            entities=[
                EntityDelta(entity_id="arthur", canonical_name="Arthur", state={"hp": 100}, valid_until_step=10),
                EntityDelta(entity_id="merlin", canonical_name="Merlin", state={"mana": 50}),
            ],
            edges=[EdgeDelta(source_id="arthur", target_id="merlin", relation_type="stance", state={"trust": 0.9})],
            episodes=[
                EpisodeInput(
                    episode_id="ep_secret",
                    predicate="whisper",
                    summary="Merlin hid the sword in the lake.",
                    participants={"merlin": "actor"},
                )
            ],
            commitments=[
                CommitmentRecord(
                    commitment_id="c1",
                    actor_id="merlin",
                    predicate="guard",
                    polarity="promise",
                    target_ids=("sword",),
                    addressee_ids=("arthur",),
                    scope="group",
                    step=1,
                )
            ],
        ),
        exemplars=[
            VoiceExemplar(step=1, speaker_id="merlin", text="Patience, young king.", quality_score=0.95, distinctiveness_score=0.9)
        ],
    )
    branch = tl.branch(1, "what_if")
    branch.commit_step(
        2,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="arthur", state={"hp": 40})],
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["arthur"],
                    target_type="entity",
                    target_key="arthur",
                    status="active",
                    source="perception",
                    as_of_step=1,
                ),
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["arthur", "merlin"],
                    target_type="episode",
                    target_key="ep_secret",
                    status="active",
                    source="testimony",
                    is_deceptive=True,
                    believed_payload={"summary": "Merlin threw the sword in the river."},
                ),
            ],
        ),
    )

    out_db = tmp_path / "exported.sqlite"
    eph.export_sqlite(out_db)
    assert out_db.exists()

    loaded = World(out_db)
    try:
        for tid in ("main", "what_if"):
            step = 1 if tid == "main" else 2
            for chain in (["arthur"], ["merlin"], ["arthur", "merlin"]):
                a = resolve_pov(eph.store, tid, step, chain, include_ground_truth=True)
                b = resolve_pov(loaded.store, tid, step, chain, include_ground_truth=True)
                assert [r.model_dump() for r in a] == [r.model_dump() for r in b]
        assert loaded.timeline("main").commitments.get("c1", at_step=1) == tl.commitments.get("c1", at_step=1)
        arthur_what_if = next(e for e in loaded.timeline("what_if").snapshot(at_step=2).entities if e.entity_id == "arthur")
        assert arthur_what_if.state == {"hp": 40}
        assert loaded.timeline("main").snapshot(at_step=10).entities == tuple(
            e for e in loaded.timeline("main").snapshot(at_step=10).entities if e.entity_id != "arthur"
        )
    finally:
        loaded.close()
        eph.close()


def test_pov_cache_invalidates_on_commit_rollback_and_parent_mutation() -> None:
    world = World.ephemeral()
    main = world.timeline("main")
    try:
        main.commit_step(
            1,
            delta=StepDelta(
                entities=[EntityDelta(entity_id="x", canonical_name="X", state={"v": 1})],
            ),
        )
        p1 = main.epistemics.resolve_pov(["alice"], at_step=1)
        p1_cached = main.epistemics.resolve_pov(["alice"], at_step=1)
        assert [b.model_dump() for b in p1] == [b.model_dump() for b in p1_cached]

        # Same-step overwrite invalidates cache.
        main.commit_step(
            1,
            delta=StepDelta(
                entities=[EntityDelta(entity_id="x", state={"v": 2})],
            ),
        )
        p1_after = main.epistemics.resolve_pov(["alice"], at_step=1)
        x_val = next(b.believed_value for b in p1_after if b.target_key == "x")
        assert x_val == {"v": 2}

        # Rollback invalidates cache.
        main.commit_step(
            2,
            delta=StepDelta(entities=[EntityDelta(entity_id="x", state={"v": 3})]),
        )
        p2 = main.epistemics.resolve_pov(["alice"], at_step=2)
        assert next(b.believed_value for b in p2 if b.target_key == "x") == {"v": 3}
        main.rollback_to(1)
        p2_after = main.epistemics.resolve_pov(["alice"], at_step=2)
        assert next(b.believed_value for b in p2_after if b.target_key == "x") == {"v": 2}

        # Child cache invalidated when parent mutates.
        child = main.branch(1, "child")
        child_p = child.epistemics.resolve_pov(["alice"], at_step=1)
        assert next(b.believed_value for b in child_p if b.target_key == "x") == {"v": 2}
        main.commit_step(1, delta=StepDelta(entities=[EntityDelta(entity_id="x", state={"v": 99})]))
        child_p2 = child.epistemics.resolve_pov(["alice"], at_step=1)
        assert next(b.believed_value for b in child_p2 if b.target_key == "x") == {"v": 99}
    finally:
        world.close()


def test_ephemeral_speculate_depth8_faster_than_sqlite() -> None:
    def _run_bench(world: World, rounds: int = 10) -> float:
        tl = world.timeline("main")
        tl.commit_step(
            0,
            delta=StepDelta(
                entities=[
                    EntityDelta(entity_id=f"p{i}", canonical_name=f"P{i}", state={"score": i})
                    for i in range(6)
                ],
                episodes=[
                    EpisodeInput(
                        episode_id=f"ep_{i}",
                        predicate="move",
                        summary=f"Player p{i} moved on turn {i}.",
                        participants={f"p{i}": "actor"},
                    )
                    for i in range(4)
                ],
            ),
        )
        t0 = time.perf_counter()
        for _ in range(rounds):
            stack = [tl]
            for d in range(1, 9):
                spec = stack[-1].speculate(label=f"d{d}")
                spec.commit_step(
                    d,
                    delta=StepDelta(
                        entities=[EntityDelta(entity_id="p0", state={"score": d * 10})],
                        episodes=[
                            EpisodeInput(
                                episode_id=f"spec_{d}",
                                predicate="move",
                                summary=f"Speculative move at depth {d}.",
                                participants={"p0": "actor"},
                            )
                        ],
                    ),
                    skip_embeddings=True,
                    record_checkpoint=False,
                )
                spec.retrieve_context(d, RetrievalQuery(mentions=("p0",)))
                stack.append(spec)
            for spec_tl in reversed(stack[1:]):
                assert isinstance(spec_tl, SpeculativeTimeline)
                spec_tl.discard()
        return time.perf_counter() - t0

    sqlite_world = World(":memory:")
    mem_world = World.ephemeral()
    try:
        # Warm-up
        _run_bench(sqlite_world, rounds=1)
        _run_bench(mem_world, rounds=1)
        t_sql = _run_bench(sqlite_world, rounds=10)
        t_mem = _run_bench(mem_world, rounds=10)
        assert t_mem < t_sql, f"Expected ephemeral ({t_mem:.4f}s) faster than sqlite ({t_sql:.4f}s)"
    finally:
        sqlite_world.close()
        mem_world.close()


def test_observer_filter_on_inmemory_episodes() -> None:
    store = InMemoryBackend()
    world = World(store)
    tl = world.timeline("main")
    try:
        tl.commit_step(
            1,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id="ep_a",
                        predicate="say",
                        summary="Secret note for Alice only.",
                        participants={"alice": "reader"},
                    ),
                    EpisodeInput(
                        episode_id="ep_ab",
                        predicate="say",
                        summary="Shared note for Alice and Bob.",
                        participants={"alice": "speaker", "bob": "listener"},
                    ),
                ]
            ),
        )
        obs_bob = ObserverFilter.from_chains((("bob",),))
        items = store.episodes.get_lineage_candidates("main", 1, query=None)
        assert len(items) == 2
        from canonarc.store import EpisodeQuery

        bob_items = store.episodes.get_lineage_candidates(
            "main", 1, query=EpisodeQuery(observer_filter=obs_bob)
        )
        assert [ep.episode_id for ep, _ in bob_items] == ["ep_ab"]
    finally:
        world.close()


# --- Regression tests for adversarial probing fixes -------------------------


def test_contradiction_detector_ignores_expired_and_inactive_commitments() -> None:
    from canonarc.models import ObservedBehavior
    from canonarc.tom.commitments import ContradictionDetector

    detector = ContradictionDetector()
    behavior_step5 = ObservedBehavior(
        actor_id="alice",
        step=5,
        predicate="support",
        polarity="deny",
        target_ids=("bob",),
    )
    expired = CommitmentRecord(
        commitment_id="c_exp",
        step=1,
        actor_id="alice",
        predicate="support",
        polarity="affirm",
        target_ids=("bob",),
        valid_until_step=3,
        status="open",
    )
    boundary = CommitmentRecord(
        commitment_id="c_bnd",
        step=1,
        actor_id="alice",
        predicate="support",
        polarity="affirm",
        target_ids=("bob",),
        valid_until_step=5,
        status="open",
    )
    retracted = CommitmentRecord(
        commitment_id="c_ret",
        step=1,
        actor_id="alice",
        predicate="support",
        polarity="affirm",
        target_ids=("bob",),
        status="retracted",
    )
    fulfilled = CommitmentRecord(
        commitment_id="c_ful",
        step=1,
        actor_id="alice",
        predicate="support",
        polarity="affirm",
        target_ids=("bob",),
        status="fulfilled",
    )
    active = CommitmentRecord(
        commitment_id="c_ok",
        step=1,
        actor_id="alice",
        predicate="support",
        polarity="affirm",
        target_ids=("bob",),
        valid_until_step=6,
        status="open",
    )

    breaches = detector.detect_commitment_breaches(
        [expired, boundary, retracted, fulfilled, active],
        [behavior_step5],
    )
    assert [b.commitment.commitment_id for b in breaches if b.commitment is not None] == ["c_ok"]


@pytest.mark.parametrize("factory", [_make_store_sqlite, _make_store_memory], ids=["sqlite", "memory"])
def test_watermarked_graph_respects_valid_until_step_ttl(
    factory: Callable[[], StorageBackend],
) -> None:
    store = factory()
    world = World(store)
    tl = world.timeline("main")
    try:
        tl.commit_step(
            1,
            delta=StepDelta(
                entities=[
                    EntityDelta(
                        entity_id="buff_wm_exp",
                        canonical_name="Buff Exp",
                        state={"active": True},
                        valid_until_step=4,
                    ),
                    EntityDelta(
                        entity_id="buff_wm_ok",
                        canonical_name="Buff Ok",
                        state={"active": True},
                        valid_until_step=4,
                    ),
                    EntityDelta(
                        entity_id="buff_unwm",
                        canonical_name="Buff Unwm",
                        state={"active": True},
                        valid_until_step=4,
                    ),
                ],
                edges=[
                    EdgeDelta(
                        source_id="alice",
                        target_id="bob",
                        relation_type="truce",
                        state={"active": True},
                        valid_until_step=4,
                    ),
                ],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["alice"],
                        target_type="entity",
                        target_key="buff_wm_exp",
                        as_of_step=5,
                    ),
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["alice"],
                        target_type="entity",
                        target_key="buff_wm_ok",
                        as_of_step=3,
                    ),
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["alice"],
                        target_type="entity",
                        target_key="buff_unwm",
                        as_of_step=None,
                    ),
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["alice"],
                        target_type="edge",
                        target_key="alice:truce->bob",
                        as_of_step=None,
                    ),
                    EpistemicUpdate(
                        scope="public",
                        target_type="entity",
                        target_key="buff_unwm",
                        as_of_step=None,
                    ),
                ],
            ),
        )
        # Renew buff_unwm at step 5 — unwatermarked step-1 belief must NOT leak step-5 renewal.
        tl.commit_step(
            5,
            delta=StepDelta(
                entities=[
                    EntityDelta(
                        entity_id="buff_unwm",
                        canonical_name="Buff Unwm",
                        state={"active": "renewed"},
                        valid_until_step=None,
                    ),
                ],
            ),
        )

        # At step 3, unwatermarked beliefs are still active (< valid_until_step=4).
        pov3 = {
            b.target_key: b.believed_value
            for b in resolve_pov(store, "main", 3, ["alice"])
        }
        assert pov3["buff_unwm"] == {"active": True}
        assert pov3["alice:truce->bob"] == {"active": True}

        # At step 5, as_of_step=5 and unwatermarked beliefs are expired (>= 4);
        # explicit as_of_step=3 stays believed active.
        pov5 = {
            b.target_key: b.believed_value
            for b in resolve_pov(store, "main", 5, ["alice"])
        }
        assert pov5["buff_wm_exp"] == {}
        assert pov5["buff_wm_ok"] == {"active": True}
        assert pov5["buff_unwm"] == {}
        assert pov5["alice:truce->bob"] == {}

        # Fallback path (scope_mode="public") agrees on TTL expiry.
        pub5 = {
            b.target_key: b.believed_value
            for b in resolve_pov(store, "main", 5, ["__public__"], scope_mode="public")
        }
        assert pub5["buff_unwm"] == {}

        # Overlay fallback agrees as well.
        spec = tl.speculate(label="ttl_check")
        spec_pov5 = {
            b.target_key: b.believed_value
            for b in spec.epistemics.resolve_pov(["alice"], at_step=5)
        }
        assert spec_pov5["buff_wm_exp"] == {}
        assert spec_pov5["buff_wm_ok"] == {"active": True}
        assert spec_pov5["buff_unwm"] == {}
        assert spec_pov5["alice:truce->bob"] == {}
        spec.discard()
    finally:
        world.close()


@pytest.mark.parametrize("use_ephemeral", [False, True], ids=["sqlite", "memory"])
def test_export_snapshot_supports_inmemory_and_preserves_invalidation_triggers(
    tmp_path: Path,
    use_ephemeral: bool,
) -> None:
    world = World.ephemeral() if use_ephemeral else World(":memory:")
    tl = world.timeline("main")
    try:
        tl.commit_step(
            1,
            delta=StepDelta(
                entities=[
                    EntityDelta(
                        entity_id="arthur",
                        canonical_name="Arthur",
                        state={"mood": "calm"},
                    ),
                    EntityDelta(
                        entity_id="oath_seal",
                        canonical_name="Oath Seal",
                        state={"active": True},
                        invalidated_by_predicates=("betrayal",),
                    ),
                ],
                commitments=[
                    CommitmentRecord(
                        commitment_id="c_vow",
                        step=1,
                        actor_id="arthur",
                        predicate="protect",
                        polarity="affirm",
                        target_ids=("merlin",),
                        invalidated_by_predicates=("betrayal",),
                    ),
                ],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["merlin"],
                        target_type="entity",
                        target_key="arthur",
                        as_of_step=1,
                    ),
                ],
            ),
        )
        tl.commit_step(
            2,
            delta=StepDelta(
                entities=[EntityDelta(entity_id="arthur", state={"mood": "wary"})],
            ),
        )

        snap_path = tmp_path / f"snap_{'mem' if use_ephemeral else 'sql'}.sqlite"
        tl.export_snapshot(snap_path, at_step=2)
        assert snap_path.exists()
    finally:
        world.close()

    reopened = World(snap_path)
    try:
        assert reopened.store.metadata.get("_has_invalidation_triggers") == "1"
        rmain = reopened.timeline("main")
        # Stale watermark preserved across snapshot export.
        merlin_pov = {
            b.target_key: b.believed_value
            for b in rmain.epistemics.resolve_pov(["merlin"], at_step=2)
        }
        assert merlin_pov["arthur"] == {"mood": "calm"}

        # Advancing with the trigger predicate still retires entity & commitment.
        rmain.commit_step(
            3,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id="ep_betray",
                        predicate="betrayal",
                        summary="A betrayal broke the seal.",
                        participants={"arthur": "actor"},
                    ),
                ],
            ),
        )
        snap3 = rmain.snapshot(at_step=3)
        assert all(e.entity_id != "oath_seal" for e in snap3.entities)
        vow = rmain.commitments.get("c_vow", at_step=3)
        assert vow is not None and vow.status == "retracted"
    finally:
        reopened.close()


def test_version_and_root_exports() -> None:
    import tomllib

    import canonarc

    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert data["project"]["version"] == "0.4.0"
    assert canonarc.__version__ == "0.4.0"
    assert hasattr(canonarc, "InMemoryBackend")
    assert hasattr(canonarc, "CommitmentRecord")
    assert hasattr(canonarc, "CommitmentStatus")
    assert canonarc.InMemoryBackend is InMemoryBackend
    assert canonarc.CommitmentRecord is CommitmentRecord
    assert "InMemoryBackend" in canonarc.__all__
    assert "CommitmentRecord" in canonarc.__all__
    assert "CommitmentStatus" in canonarc.__all__

