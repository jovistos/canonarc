"""3-backend storage parity suite: SQLiteStore vs InMemoryBackend vs SpeculativeStoreOverlay."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from canonarc import (
    AliasRecord,
    CommitmentRecord,
    EntityRecord,
    EpisodeInput,
    EpistemicUpdate,
    InMemoryBackend,
    POVSpec,
    RetrievalQuery,
    SQLiteStore,
    StepDelta,
    VoiceExemplar,
    World,
    WorldPolicy,
)
from canonarc.models import EdgeDelta, EntityDelta
from canonarc.store import EpisodeQuery, SpeculativeStoreOverlay, StorageBackend
from canonarc.voice import VoiceTarget


@contextmanager
def _open_world(backend_kind: str, *, policy: WorldPolicy | None = None) -> Iterator[tuple[World, str]]:
    if backend_kind == "sqlite":
        world = World(SQLiteStore(":memory:"), policy=policy)
        try:
            yield world, "main"
        finally:
            world.close()
    elif backend_kind == "memory":
        world = World(InMemoryBackend(), policy=policy)
        try:
            yield world, "main"
        finally:
            world.close()
    elif backend_kind == "overlay":
        base = SQLiteStore(":memory:")
        overlay = SpeculativeStoreOverlay(
            base,
            parent_timeline_id="main",
            fork_step=0,
            timeline_id="main::spec::parity",
        )
        world = World(overlay, policy=policy)
        try:
            yield world, "main::spec::parity"
        finally:
            overlay.discard()
            base.close()
    else:
        raise AssertionError(f"Unknown backend_kind: {backend_kind!r}")


_BACKENDS = ("sqlite", "memory", "overlay")


@pytest.mark.parametrize("backend", _BACKENDS)
def test_parity_entity_edge_alias_trajectories_and_ttl(backend: str) -> None:
    with _open_world(backend) as (world, tl_id):
        tl = world.timeline(tl_id)
        tl.entities.register(
            EntityRecord(
                entity_id="char_alice",
                canonical_name="Alice",
                state={"mood": "calm", "location_id": "loc_hall"},
            ),
            aliases=[AliasRecord(alias="Al", entity_id="char_alice", kind="permanent")],
            step=0,
        )
        tl.entities.register(
            EntityRecord(
                entity_id="char_bob",
                canonical_name="Bob",
                state={"mood": "guarded", "location_id": "loc_hall"},
            ),
            step=0,
        )
        tl.commit_step(
            1,
            delta=StepDelta(
                entities=[
                    EntityDelta(
                        entity_id="char_alice",
                        state={"mood": "suspicious"},
                        reason="overheard whisper",
                    )
                ],
                edges=[
                    EdgeDelta(
                        source_id="char_alice",
                        target_id="char_bob",
                        relation_type="stance",
                        state={"trust": 0.8},
                    )
                ],
            ),
        )
        tl.commit_step(
            2,
            delta=StepDelta(
                edges=[
                    EdgeDelta(
                        source_id="char_alice",
                        target_id="char_bob",
                        relation_type="stance",
                        state={"trust": 0.2},
                        valid_until_step=4,
                    )
                ]
            ),
        )

        snap2 = tl.snapshot(2)
        alice = next(e for e in snap2.entities if e.entity_id == "char_alice")
        assert alice.state["mood"] == "suspicious"
        assert alice.prior_state is not None
        assert alice.prior_state["mood"] == "calm"
        assert alice.prior_step == 0
        assert alice.first_seen_step == 0
        assert alice.revision_count == 2

        edge2 = next(
            e
            for e in snap2.edges
            if e.source_id == "char_alice" and e.target_id == "char_bob"
        )
        assert edge2.state["trust"] == 0.2
        assert edge2.prior_state == {"trust": 0.8}
        assert edge2.prior_step == 1
        assert edge2.first_seen_step == 1
        assert edge2.revision_count == 2

        # TTL expires at step 4 (valid_until_step=4 is exclusive)
        snap4 = tl.snapshot(4)
        assert not any(
            e.source_id == "char_alice" and e.target_id == "char_bob"
            for e in snap4.edges
        )


@pytest.mark.parametrize("backend", _BACKENDS)
def test_parity_epistemics_watermarks_diff_and_awareness(backend: str) -> None:
    with _open_world(backend, policy=WorldPolicy(epistemic_default="closed")) as (
        world,
        tl_id,
    ):
        tl = world.timeline(tl_id)
        tl.commit_step(
            0,
            delta=StepDelta(
                entities=[
                    EntityDelta(
                        entity_id="char_alice",
                        canonical_name="Alice",
                        state={"has_key": False},
                    ),
                    EntityDelta(
                        entity_id="char_bob",
                        canonical_name="Bob",
                        state={"location_id": "loc_vault"},
                    ),
                ],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="group",
                        group_members=["char_alice", "char_bob"],
                        target_type="entity",
                        target_key="char_alice",
                        as_of_step=0,
                    )
                ],
            ),
        )
        tl.commit_step(
            1,
            delta=StepDelta(
                entities=[
                    EntityDelta(
                        entity_id="char_alice",
                        state={"has_key": True},
                    )
                ],
                episodes=[
                    EpisodeInput(
                        episode_id="ep_steal_key",
                        predicate="theft",
                        summary="Alice quietly stole the vault key.",
                        participants={"char_alice": "actor"},
                        witnesses=["char_alice"],
                    )
                ],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["char_alice"],
                        target_type="entity",
                        target_key="char_alice",
                        as_of_step=1,
                    )
                ],
            ),
        )

        # Watermarked graph resolution must return Alice's current state vs Bob's stale step-0 state
        alice_beliefs = tl.epistemics.resolve_pov(
            ["char_alice"], at_step=1, include_ground_truth=True
        )
        bob_beliefs = tl.epistemics.resolve_pov(
            ["char_bob"], at_step=1, include_ground_truth=True
        )
        alice_self = next(
            b
            for b in alice_beliefs
            if b.target_type == "entity" and b.target_key == "char_alice"
        )
        bob_about_alice = next(
            b
            for b in bob_beliefs
            if b.target_type == "entity" and b.target_key == "char_alice"
        )
        assert alice_self.believed_value == {"has_key": True}
        assert alice_self.truth_status == "aligned"
        assert bob_about_alice.believed_value == {"has_key": False}
        assert bob_about_alice.truth_status == "stale"

        diff = tl.epistemics.diff(
            "char_alice", "char_bob", at_step=1, perspective="omniscient"
        )
        gap_keys = {(g.target_type, g.target_key): g.gap_kind for g in diff.gaps}
        assert gap_keys[("entity", "char_alice")] == "stale"
        assert gap_keys[("episode", "ep_steal_key")] == "missing"

        awareness = tl.epistemics.query_awareness("episode", "ep_steal_key", at_step=1)
        assert "char_alice" in awareness.direct_aware
        assert "char_bob" in awareness.ignorant


@pytest.mark.parametrize("backend", _BACKENDS)
def test_parity_episodes_voice_commitments_and_entity_merge(backend: str) -> None:
    with _open_world(backend) as (world, tl_id):
        tl = world.timeline(tl_id)
        tl.entities.register(
            EntityRecord(entity_id="char_arthur", canonical_name="Arthur"), step=0
        )
        tl.entities.register(
            EntityRecord(entity_id="char_arther", canonical_name="Arther"), step=0
        )
        tl.commit_step(
            1,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id="ep_oath",
                        predicate="oath",
                        summary="Arther swore to defend the bridge.",
                        participants={"char_arther": "actor"},
                        witnesses=["char_arther"],
                    )
                ],
                commitments=[
                    CommitmentRecord(
                        commitment_id="com_bridge",
                        actor_id="char_arther",
                        target_ids=("loc_bridge",),
                        predicate="defend",
                        polarity="promise",
                        step=1,
                        invalidated_by_predicates=("bridge_fallen",),
                    )
                ],
            ),
            exemplars=[
                VoiceExemplar(
                    speaker_id="char_arther",
                    step=1,
                    text="By my sworn oath, no banner shall cross this river while I breathe!",
                    quality_score=9.5,
                )
            ],
            bypass_gate=True,
        )

        # Query episode before merge
        eps = tl.episodes.query(
            cutoff_step=1, query=EpisodeQuery(participants=("char_arther",))
        )
        assert [ep.episode_id for ep in eps] == ["ep_oath"]

        # Merge duplicate into canonical across graph + voice + episodes + epistemics
        report = tl.entities.merge("char_arther", "char_arthur", step=2)
        assert report.voice_exemplars_migrated == 1
        assert report.episodes_migrated == 1
        assert report.epistemics_migrated >= 1

        # Voice exemplars now belong to char_arthur
        ranked = tl.voice.rank_for_targets("char_arthur", [VoiceTarget()], at_step=2)
        assert len(ranked) == 1
        assert ranked[0].speaker_id == "char_arthur"

        # Episodes migrated to char_arthur
        eps_after = tl.episodes.query(
            cutoff_step=2, query=EpisodeQuery(participants=("char_arthur",))
        )
        assert [ep.episode_id for ep in eps_after] == ["ep_oath"]

        # Epistemic POV for char_arthur sees ep_oath
        ctx = tl.retrieve_context(
            3, RetrievalQuery(text="bridge", pov=POVSpec.single("char_arthur"))
        )
        assert [ep.episode_id for ep in ctx.episodes] == ["ep_oath"]

        # Write-time trigger retirement works identically across all 3 backends
        tl.commit_step(
            3,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id="ep_fall",
                        predicate="bridge_fallen",
                        summary="The stone bridge collapsed.",
                        participants={"char_arthur": "witness"},
                        witnesses=["char_arthur"],
                    )
                ]
            ),
        )
        store: StorageBackend = world.store
        active_commitments = store.commitments.list_active(tl_id, cutoff_step=3)
        assert active_commitments == []


@pytest.mark.parametrize("backend", ("sqlite", "memory"))
def test_parity_fork_diff_rollback_and_step_metadata(backend: str) -> None:
    with _open_world(backend) as (world, tl_id):
        main = world.timeline(tl_id)
        main.entities.register(
            EntityRecord(entity_id="char_a", canonical_name="A", state={"hp": 10}),
            step=0,
        )
        main.commit_step(
            1,
            delta=StepDelta(entities=[EntityDelta(entity_id="char_a", state={"hp": 7})]),
            record_checkpoint=True,
        )
        main.metadata.set(
            "custom_sync:main:v1", '{"timeline_id": "main", "step": 1, "hash": "abc"}'
        )
        alt = main.branch(0, "alt")
        alt.commit_step(
            1,
            delta=StepDelta(entities=[EntityDelta(entity_id="char_a", state={"hp": 3})]),
            record_checkpoint=True,
        )

        diff = world.diff_timelines("main", "alt", at_step=1)
        assert len(diff.changed) == 1
        assert diff.changed[0].subject_key == "char_a"
        assert diff.changed[0].timeline_a["state"]["hp"] == 7
        assert diff.changed[0].timeline_b["state"]["hp"] == 3

        # Rollback on main past step 1 clears step-scoped metadata JSON (step >= 1)
        main.commit_step(
            2,
            delta=StepDelta(entities=[EntityDelta(entity_id="char_a", state={"hp": 1})]),
            record_checkpoint=True,
        )
        main.rollback_to(0)
        assert main.info().head_step == 0
        assert main.snapshot(0).entities[0].state["hp"] == 10
        assert main.metadata.get("custom_sync:main:v1") is None
