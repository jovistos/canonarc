from __future__ import annotations

from pathlib import Path

from canonarc import EntityRecord, EpisodeRecord, EpistemicUpdate, POVSpec, StepDelta, World, WorldPlugins, WorldPolicy
from canonarc.embedders import OfflineNgramEmbedder
from canonarc.engine import RetrievalQuery
from canonarc.models import EdgeDelta, EntityDelta
from canonarc.observability import CoLocationObservabilityPolicy
from compat import apply_delta


def test_pure_override_as_of_step_none_does_not_leak_ground_truth() -> None:
    """Bug 1: as_of_step=None + believed_payload must NOT merge ground-truth attributes from b.step."""
    world = World(":memory:", policy=WorldPolicy(epistemic_default="closed"))
    tl = world.timeline("main")
    tl.entities.register(
        EntityRecord(
            entity_id="char_target",
            canonical_name="Target",
            state={"status": "alive", "secret_location": "bunker_7", "hp": 100},
        ),
        step=0,
    )
    tl.entities.register(EntityRecord(entity_id="char_alice", canonical_name="Alice"), step=0)

    # Pure fabricated/deceived override with as_of_step=None
    tl.epistemics.record_belief(
        1,
        observer_chain=["char_alice"],
        target_type="entity",
        target_key="char_target",
        source="testimony",
        as_of_step=None,
        believed_payload={"status": "dead"},
        is_deceptive=True,
    )

    alice_beliefs = {
        b.target_key: b for b in tl.epistemics.resolve_pov(["char_alice"], at_step=1, epistemic_default="closed")
    }
    assert "char_target" in alice_beliefs
    # Must NOT leak secret_location or hp from ground truth!
    assert alice_beliefs["char_target"].believed_value == {"status": "dead"}
    assert alice_beliefs["char_target"].truth_status == "deceived"

    # Explicit watermark + partial override still merges watermarked attributes
    tl.epistemics.record_belief(
        2,
        observer_chain=["char_alice"],
        target_type="entity",
        target_key="char_target",
        source="testimony",
        as_of_step=0,
        believed_payload={"status": "injured"},
    )
    alice_beliefs_2 = {
        b.target_key: b for b in tl.epistemics.resolve_pov(["char_alice"], at_step=2, epistemic_default="closed")
    }
    assert alice_beliefs_2["char_target"].believed_value == {
        "status": "injured",
        "secret_location": "bunker_7",
        "hp": 100,
    }
    world.close()


def test_export_snapshot_preserves_stale_watermarks_and_tombstoned_subjects(tmp_path: Path) -> None:
    """Bug 2: export_snapshot() must preserve revisions referenced by stale watermarks older than prior_step."""
    src_db = tmp_path / "source.db"
    snap_db = tmp_path / "snapshot.db"

    with World(src_db, policy=WorldPolicy(epistemic_default="closed")) as world:
        tl = world.timeline("main")
        tl.entities.register(EntityRecord(entity_id="char_bob", canonical_name="Bob"), step=0)
        tl.entities.register(
            EntityRecord(
                entity_id="item_orb",
                kind="artifact",
                canonical_name="Orb",
                state={"location": "vault", "power": 1},
            ),
            step=1,
        )
        tl.entities.register(
            EntityRecord(
                entity_id="item_scroll",
                kind="artifact",
                canonical_name="Scroll",
                state={"location": "desk"},
            ),
            step=1,
        )
        # Bob observes both at step 1
        tl.epistemics.record_belief(
            1,
            observer_chain=["char_bob"],
            target_type="entity",
            target_key="item_orb",
            as_of_step=1,
        )
        tl.epistemics.record_belief(
            1,
            observer_chain=["char_bob"],
            target_type="entity",
            target_key="item_scroll",
            as_of_step=1,
        )
        # Orb mutates at step 5 and step 10 (so step 1 is older than prior_step=5)
        apply_delta(tl, 
            5,
            StepDelta(entities=[EntityDelta(entity_id="item_orb", state={"location": "tower", "power": 2})]),
        )
        apply_delta(tl, 
            10,
            StepDelta(
                entities=[
                    EntityDelta(entity_id="item_orb", state={"location": "abyss", "power": 3}),
                    # Scroll is destroyed (tombstoned) at step 10
                    EntityDelta(entity_id="item_scroll", remove=True),
                ]
            ),
        )
        tl.export_snapshot(snap_db, at_step=10)

    with World(snap_db, policy=WorldPolicy(epistemic_default="closed")) as reloaded:
        reloaded_tl = reloaded.timeline("main")
        # Ground truth at step 10: orb is in abyss (revision_count preserved), scroll is removed
        orb_gt = reloaded.store.graph.get_entity("main", "item_orb", cutoff_step=10)
        assert orb_gt is not None
        assert orb_gt.state == {"location": "abyss", "power": 3}
        assert orb_gt.revision_count == 3
        assert orb_gt.first_seen_step == 1
        assert reloaded.store.graph.get_entity("main", "item_scroll", cutoff_step=10) is None

        # Bob's stale step-1 watermarks must still resolve intact after snapshot reload!
        bob_pov = {b.target_key: b for b in reloaded_tl.epistemics.resolve_pov(["char_bob"], at_step=10)}
        assert bob_pov["item_orb"].believed_value == {"location": "vault", "power": 1}
        assert bob_pov["item_orb"].truth_status == "stale"
        assert bob_pov["item_scroll"].believed_value == {"location": "desk"}
        assert bob_pov["item_scroll"].truth_status == "stale"


def test_colocation_departure_order2_and_restricted_destination_no_leak() -> None:
    """Bug 3: CoLocationObservabilityPolicy preserves Order-2 departure knowledge & blocks restricted destination leaks."""
    policy = CoLocationObservabilityPolicy(
        restricted_rooms={"room_secret": {"char_alice"}},
    )
    world = World(":memory:", policy=WorldPolicy(epistemic_default="closed"), plugins=WorldPlugins(observability=policy))
    tl = world.timeline("main")
    tl.entities.register(
        EntityRecord(entity_id="char_alice", canonical_name="Alice", state={"location": "room_a"}),
        step=0,
    )
    tl.entities.register(
        EntityRecord(entity_id="char_bob", canonical_name="Bob", state={"location": "room_a", "mood": "calm"}),
        step=0,
    )
    tl.entities.register(
        EntityRecord(entity_id="char_carol", canonical_name="Carol", state={"location": "room_a", "mood": "alert"}),
        step=0,
    )

    # Step 1: Bob leaves room_a for unrestricted room_b -> Alice and Bob co-witness departure (Order-2!)
    apply_delta(tl, 
        1,
        StepDelta(entities=[EntityDelta(entity_id="char_bob", state={"location": "room_b"})]),
    )
    alice_bob_order2 = {
        b.target_key: b for b in tl.epistemics.resolve_pov(["char_alice", "char_bob"], at_step=1)
    }
    assert "char_bob" in alice_bob_order2
    assert alice_bob_order2["char_bob"].believed_value == {"location": "room_b", "mood": "calm"}

    # Step 2: Carol leaves room_a for room_secret (restricted for Alice!)
    apply_delta(tl, 
        2,
        StepDelta(entities=[EntityDelta(entity_id="char_carol", state={"location": "room_secret"})]),
    )
    alice_pov = {b.target_key: b for b in tl.epistemics.resolve_pov(["char_alice"], at_step=2)}
    carol_pov = {b.target_key: b for b in tl.epistemics.resolve_pov(["char_carol"], at_step=2)}
    alice_carol_o2 = {
        b.target_key: b for b in tl.epistemics.resolve_pov(["char_alice", "char_carol"], at_step=2)
    }

    # Carol knows she is in room_secret
    assert carol_pov["char_carol"].believed_value["location"] == "room_secret"  # type: ignore[index]
    # Alice knows Carol left room_a (location=None), without leaking room_secret!
    assert alice_pov["char_carol"].believed_value["location"] is None  # type: ignore[index]
    assert alice_pov["char_carol"].believed_value.get("mood") == "alert"  # type: ignore[union-attr]
    # Order-2 ["alice", "carol"] also matches departure without leaking room_secret!
    assert "char_carol" in alice_carol_o2
    assert alice_carol_o2["char_carol"].believed_value["location"] is None  # type: ignore[index]
    world.close()


def test_project_scene_for_pov_respects_forgotten_and_suppressed_in_open_mode() -> None:
    """Bug 4: retrieve_context() in open mode must exclude forgotten/suppressed entities & edges."""
    world = World(":memory:", policy=WorldPolicy(epistemic_default="open"))
    tl = world.timeline("main")
    tl.entities.register(
        EntityRecord(entity_id="char_alice", canonical_name="Alice", state={"location": "hall"}),
        step=0,
    )
    tl.entities.register(
        EntityRecord(entity_id="char_ghost", canonical_name="Ghost", state={"location": "hall", "aura": "eerie"}),
        step=0,
    )
    apply_delta(tl, 
        1,
        StepDelta(
            edges=[
                EdgeDelta(
                    source_id="char_alice",
                    target_id="char_ghost",
                    relation_type="knows",
                    state={"bond": "secret"},
                )
            ]
        ),
    )
    # Mark Ghost entity and edge as forgotten/suppressed for Alice
    tl.epistemics.record(
        2,
        [
            EpistemicUpdate(
                scope="chain",
                observer_chain=["char_alice"],
                target_type="entity",
                target_key="char_ghost",
                status="forgotten",
            ),
            EpistemicUpdate(
                scope="chain",
                observer_chain=["char_alice"],
                target_type="edge",
                target_key="char_alice:knows->char_ghost",
                status="suppressed",
            ),
        ],
    )

    ctx = tl.retrieve_context(
        2,
        RetrievalQuery(
            text="Alice looks around the hall for Ghost.",
            mentions=("char_alice", "char_ghost"),
            pov=POVSpec.single("char_alice", epistemic_default="open"),
            inclusive=True,
        ),
    )
    projected_ent_ids = {e.entity_id for e in ctx.entities}
    projected_rel_ids = {e.entity_id for e in ctx.related_entities}
    projected_edge_keys = {
        (e.source_id, e.target_id, e.relation_type) for e in (*ctx.active_edges, *ctx.background_edges)
    }

    assert "char_alice" in projected_ent_ids
    assert "char_ghost" not in projected_ent_ids
    assert "char_ghost" not in projected_rel_ids
    assert ("char_alice", "char_ghost", "knows") not in projected_edge_keys
    world.close()


def test_reindex_embeddings_updates_epistemic_believed_embedding(tmp_path: Path) -> None:
    """Bug 5: on_embedder_mismatch='reindex' and reindex_embeddings() must re-embed believed_embedding."""
    db_path = tmp_path / "reembed.db"
    emb_64 = OfflineNgramEmbedder(dim=64)
    emb_128 = OfflineNgramEmbedder(dim=128)

    with World(db_path, plugins=WorldPlugins(embedder=emb_64)) as world:
        tl = world.timeline("main")
        tl.entities.register(EntityRecord(entity_id="char_alice", canonical_name="Alice"), step=0)
        tl.entities.register(EntityRecord(entity_id="char_bob", canonical_name="Bob"), step=0)
        apply_delta(tl, 
            1,
            StepDelta(
                episodes=[
                    EpisodeRecord(
                        episode_id="ep_heist",
                        predicate="heist",
                        summary="Alice stole the crown jewels from the vault",
                        participants={"char_alice": "actor"},
                    )
                ],
                epistemic_updates=[
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=["char_bob"],
                        target_type="episode",
                        target_key="ep_heist",
                        source="testimony",
                        believed_payload={"summary": "A stray cat knocked over the lantern"},
                    )
                ],
            ),
        )
        row_before = world.store.conn.execute(  # type: ignore[attr-defined]
            "SELECT length(believed_embedding) FROM epistemic_states WHERE target_key = 'ep_heist' AND believed_payload IS NOT NULL"
        ).fetchone()
        assert row_before[0] == 64 * 4  # float32 * 64

    # Reopen with 128-dim embedder and on_embedder_mismatch="reindex"
    with World(db_path, policy=WorldPolicy(on_embedder_mismatch="reindex"), plugins=WorldPlugins(embedder=emb_128)) as migrated:
        migrated_tl = migrated.timeline("main")
        row_after = migrated.store.conn.execute(  # type: ignore[attr-defined]
            "SELECT length(believed_embedding) FROM epistemic_states WHERE target_key = 'ep_heist' AND believed_payload IS NOT NULL"
        ).fetchone()
        assert row_after[0] == 128 * 4  # re-embedded to 128 dims!

        counts = migrated.reindex_embeddings()
        assert counts["episodes"] == 1
        assert counts["epistemic_overrides"] == 1

        # Verify retrieval with Bob's POV works cleanly on the re-indexed 128-dim believed_embedding
        ctx = migrated_tl.retrieve_context(
            1,
            RetrievalQuery(
                text="Did a stray cat knock over the lantern?",
                mentions=("char_bob",),
                pov=POVSpec.single("char_bob"),
                inclusive=True,
            ),
        )
        assert any(ep.episode_id == "ep_heist" and "stray cat" in ep.summary for ep in ctx.episodes)
