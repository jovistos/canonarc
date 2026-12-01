from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from canonarc import (
    AliasRecord,
    CanonArcEngine,
    CausalStore,
    EntityDelta,
    EntityRecord,
    EpisodeRecord,
    EpistemicUpdate,
    StepDelta,
)


def test_epistemic_update_scope_validation() -> None:
    # Valid chain, group, public
    u_chain = EpistemicUpdate(
        scope="chain", observer_chain=["bob", "alice"], target_type="entity", target_key="item_marble"
    )
    assert u_chain.observer_chain == ["bob", "alice"]

    u_group = EpistemicUpdate(
        scope="group", group_members=["alice", "bob", "alice"], target_type="entity", target_key="item_marble"
    )
    assert u_group.group_members == ["alice", "bob"]

    u_pub = EpistemicUpdate(scope="public", target_type="entity", target_key="item_marble")
    assert u_pub.observer_chain == []
    assert u_pub.group_members == []

    # Invalid combinations
    with pytest.raises(ValidationError):
        EpistemicUpdate(scope="chain", observer_chain=[], target_type="entity", target_key="x")
    with pytest.raises(ValidationError):
        EpistemicUpdate(
            scope="chain", observer_chain=["a"], group_members=["b"], target_type="entity", target_key="x"
        )
    with pytest.raises(ValidationError):
        EpistemicUpdate(scope="group", group_members=[], target_type="entity", target_key="x")
    with pytest.raises(ValidationError):
        EpistemicUpdate(scope="public", observer_chain=["a"], target_type="entity", target_key="x")


def test_sally_anne_common_knowledge_and_higher_order_watermarks() -> None:
    engine = CanonArcEngine(":memory:", epistemic_default="closed")

    # Step 0: Register Sally, Anne, and the marble in the basket
    engine.register_entity(EntityRecord(entity_id="char_sally", canonical_name="Sally"), step=0)
    engine.register_entity(EntityRecord(entity_id="char_anne", canonical_name="Anne"), step=0)
    engine.register_entity(
        EntityRecord(
            entity_id="item_marble",
            kind="artifact",
            canonical_name="Marble",
            state={"location": "basket"},
        ),
        step=0,
    )

    # Step 1: Sally and Anne co-witness the marble in the basket -> single scope='group' row
    engine.record_common_knowledge(
        1,
        group_members=["char_sally", "char_anne"],
        target_type="entity",
        target_key="item_marble",
        as_of_step=1,
    )

    # Step 2: Sally leaves; Anne secretly moves the marble to the box
    engine.apply_delta(
        2,
        StepDelta(
            entities=[
                EntityDelta(entity_id="item_marble", state={"location": "box"}),
            ],
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["char_anne"],
                    target_type="entity",
                    target_key="item_marble",
                    as_of_step=2,
                )
            ],
        ),
    )

    # Order 1: Anne knows the marble is in the box (aligned)
    anne_pov = {b.target_key: b for b in engine.resolve_pov(["char_anne"], at_step=2, include_ground_truth=True)}
    assert anne_pov["item_marble"].believed_value == {"location": "box"}
    assert anne_pov["item_marble"].truth_status == "aligned"
    assert anne_pov["item_marble"].ground_truth_value == {"location": "box"}

    # Order 1: Sally still believes the marble is in the basket (stale)
    sally_pov = {b.target_key: b for b in engine.resolve_pov(["char_sally"], at_step=2)}
    assert sally_pov["item_marble"].believed_value == {"location": "basket"}
    assert sally_pov["item_marble"].truth_status == "stale"

    # Order 2: Anne believes Sally believes the marble is in the basket (matches group common knowledge)
    anne_sally = {b.target_key: b for b in engine.resolve_pov(["char_anne", "char_sally"], at_step=2)}
    assert anne_sally["item_marble"].believed_value == {"location": "basket"}
    assert anne_sally["item_marble"].truth_status == "stale"
    assert anne_sally["item_marble"].belief_order == 2

    # Order 3: Anne believes Sally believes Anne believes the marble is in the basket
    order3 = {
        b.target_key: b
        for b in engine.resolve_pov(["char_anne", "char_sally", "char_anne"], at_step=2)
    }
    assert order3["item_marble"].believed_value == {"location": "basket"}
    assert order3["item_marble"].truth_status == "stale"
    assert order3["item_marble"].belief_order == 3

    # Step 3: Selective forgetting — Sally forgets, but Anne still thinks Sally remembers
    engine.record_belief(
        3,
        observer_chain=["char_sally"],
        target_type="entity",
        target_key="item_marble",
        status="forgotten",
    )
    assert engine.resolve_pov(["char_sally"], at_step=3) == []
    anne_sally_3 = {b.target_key: b for b in engine.resolve_pov(["char_anne", "char_sally"], at_step=3)}
    assert anne_sally_3["item_marble"].believed_value == {"location": "basket"}

    # retrieve_context with pov_chain projects the higher-order stale state
    ctx = engine.retrieve_context(
        4,
        mentions=["Marble"],
        pov_chain=["char_anne", "char_sally"],
        epistemic_default="closed",
    )
    assert len(ctx.entities) == 1
    assert ctx.entities[0].state == {"location": "basket"}
    engine.close()


def test_deception_zero_leak_vector_and_provenance_redaction() -> None:
    engine = CanonArcEngine(":memory:")
    engine.register_entity(
        EntityRecord(
            entity_id="char_alice",
            canonical_name="Alice",
            private_state={"secret_plan": "escape_tonight"},
        ),
        step=0,
    )
    engine.register_entity(EntityRecord(entity_id="char_bob", canonical_name="Bob"), step=0)

    # Step 1: Secret theft episode witnessed only by Alice, causing Alice's mood change
    engine.apply_delta(
        1,
        StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_theft",
                    predicate="theft",
                    summary="Alice stole the obsidian cipher from the vault",
                    participants={"char_alice": "actor"},
                    witnesses=["char_alice"],
                )
            ],
            entities=[
                EntityDelta(
                    entity_id="char_alice",
                    state={"mood": "nervous"},
                    caused_by_episode_id="ep_theft",
                    reason="stole the obsidian cipher",
                )
            ],
        ),
    )

    # Step 2: Alice deceives Bob with a cover story (testimony -> 'deceived')
    engine.record_belief(
        2,
        observer_chain=["char_bob"],
        target_type="episode",
        target_key="ep_theft",
        source="testimony",
        believed_payload={"summary": "Alice baked warm cinnamon bread in the kitchen"},
        is_deceptive=True,
    )
    # Also test Order-2 belief: Bob thinks Alice inferred something false
    engine.record_belief(
        2,
        observer_chain=["char_bob", "char_alice"],
        target_type="entity",
        target_key="char_bob",
        source="inference",
        believed_payload={"mood": "oblivious"},
    )

    # Verify truth_status derivation
    bob_beliefs = {
        (b.target_type, b.target_key): b
        for b in engine.resolve_pov(["char_bob"], at_step=2, epistemic_default="closed")
    }
    assert bob_beliefs[("episode", "ep_theft")].truth_status == "deceived"
    assert bob_beliefs[("episode", "ep_theft")].believed_value == (
        "Alice baked warm cinnamon bread in the kitchen"
    )

    bob_alice = {
        (b.target_type, b.target_key): b
        for b in engine.resolve_pov(["char_bob", "char_alice"], at_step=2, epistemic_default="closed")
    }
    assert bob_alice[("entity", "char_bob")].truth_status == "false"

    # Verify retrieve_context for Bob:
    # 1. Alice's private_state is stripped
    # 2. Alice's causal provenance (caused_by_episode_id & reason) is redacted because Bob is deceived
    # 3. Episode summary is Bob's cover story and scored against believed_embedding
    ctx_bob = engine.retrieve_context(
        3,
        text="cinnamon bread kitchen",
        mentions=["Alice", "Bob"],
        pov_entity_ids=["char_bob"],
    )
    alice_rec = next(e for e in ctx_bob.entities if e.entity_id == "char_alice")
    assert alice_rec.private_state == {}
    assert alice_rec.caused_by_episode_id is None
    assert alice_rec.reason is None

    assert len(ctx_bob.episodes) == 1
    assert ctx_bob.episodes[0].summary == "Alice baked warm cinnamon bread in the kitchen"
    assert "obsidian cipher" not in ctx_bob.episodes[0].summary

    # Verify Alice sees her own private_state and true provenance
    ctx_alice = engine.retrieve_context(
        3,
        text="obsidian cipher vault",
        mentions=["Alice", "Bob"],
        pov_entity_ids=["char_alice"],
    )
    alice_self = next(e for e in ctx_alice.entities if e.entity_id == "char_alice")
    assert alice_self.private_state == {"secret_plan": "escape_tonight"}
    assert alice_self.caused_by_episode_id == "ep_theft"
    assert ctx_alice.episodes[0].summary == "Alice stole the obsidian cipher from the vault"
    engine.close()


def test_disguise_piercing_via_alias_beliefs() -> None:
    engine = CanonArcEngine(":memory:")
    engine.register_entity(
        EntityRecord(entity_id="char_lyra", canonical_name="Lyra"),
        aliases=[AliasRecord(alias="hooded courier", entity_id="char_lyra", kind="disguise", persona_name="Hooded Courier")],
        step=0,
    )
    engine.register_entity(EntityRecord(entity_id="char_bob", canonical_name="Bob"), step=0)
    engine.register_entity(EntityRecord(entity_id="char_guard", canonical_name="Guard"), step=0)

    # Bob pierces Lyra's disguise; Guard does not
    alias_key = CausalStore.alias_subject_key("char_lyra", "hooded courier")
    engine.record_belief(
        1,
        observer_chain=["char_bob"],
        target_type="alias",
        target_key=alias_key,
        source="perception",
        as_of_step=1,
    )

    ctx_guard = engine.retrieve_context(2, text="The hooded courier arrived.", pov_entity_ids=["char_guard"])
    assert any(e.entity_id == "masked:char_lyra" for e in ctx_guard.entities)
    assert all(e.entity_id != "char_lyra" for e in ctx_guard.entities)

    ctx_bob = engine.retrieve_context(2, text="The hooded courier arrived.", pov_entity_ids=["char_bob"])
    lyra = next(e for e in ctx_bob.entities if e.entity_id == "char_lyra")
    assert lyra.disguised_as == "Hooded Courier"
    engine.close()


def test_branch_rollback_snapshot_and_merge_isolation(tmp_path: Path) -> None:
    engine = CanonArcEngine(":memory:", epistemic_default="closed")
    engine.register_entity(EntityRecord(entity_id="char_alice", canonical_name="Alice"), step=0)
    engine.register_entity(EntityRecord(entity_id="char_bob", canonical_name="Bob"), step=0)
    engine.register_entity(EntityRecord(entity_id="char_bob_dup", canonical_name="Robert"), step=0)
    engine.register_entity(
        EntityRecord(entity_id="item_key", kind="artifact", canonical_name="Key", state={"loc": "desk"}),
        step=0,
    )
    engine.record_common_knowledge(
        1,
        group_members=["char_alice", "char_bob"],
        target_type="entity",
        target_key="item_key",
        as_of_step=1,
    )

    # Branch at step 1
    branch_sess = engine.session("main").branch(1, "alt")
    branch_sess.apply_delta(
        2,
        StepDelta(
            entities=[EntityDelta(entity_id="item_key", state={"loc": "pocket"})],
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["char_alice"],
                    target_type="entity",
                    target_key="item_key",
                    as_of_step=2,
                )
            ],
        ),
    )

    # Branch sees pocket for Alice, desk for Bob; main still sees desk for Alice
    assert branch_sess.resolve_pov(["char_alice"], at_step=2)[0].believed_value == {"loc": "pocket"}
    assert branch_sess.resolve_pov(["char_bob"], at_step=2)[0].believed_value == {"loc": "desk"}
    assert engine.resolve_pov(["char_alice"], at_step=2, timeline_id="main")[0].believed_value == {
        "loc": "desk"
    }

    # Snapshot export preserves epistemic_states and epistemic_group_members
    snap_path = tmp_path / "snap.db"
    branch_sess.export_snapshot(snap_path, at_step=2)
    snap_engine = CanonArcEngine(snap_path, epistemic_default="closed")
    assert snap_engine.resolve_pov(["char_alice"], at_step=2)[0].believed_value == {"loc": "pocket"}
    assert snap_engine.resolve_pov(["char_bob"], at_step=2)[0].believed_value == {"loc": "desk"}
    snap_engine.close()

    # Rollback on branch removes step 2 epistemic update
    branch_sess.rollback_to(1)
    assert branch_sess.resolve_pov(["char_alice"], at_step=2)[0].believed_value == {"loc": "desk"}

    # Merge duplicate entity migrates epistemic_states & group members
    engine.record_belief(
        2,
        observer_chain=["char_bob_dup"],
        target_type="entity",
        target_key="item_key",
        believed_payload={"loc": "vault"},
    )
    report = engine.merge_entities("char_bob_dup", "char_bob", step=3)
    assert report.epistemics_migrated >= 1
    bob_after = engine.resolve_pov(["char_bob"], at_step=3)
    assert bob_after[0].believed_value == {"loc": "vault"}
    engine.close()
