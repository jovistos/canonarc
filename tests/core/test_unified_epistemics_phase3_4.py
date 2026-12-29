from __future__ import annotations

import json
from pathlib import Path

from canonarc import (
    EntityRecord,
    EpisodeRecord,
    EpistemicUpdate,
    ObservabilityPolicy,
    StepDelta,
    World,
    WorldPlugins,
    WorldPolicy,
)
from canonarc.cli import main as cli_main
from canonarc.epistemics import CoLocationObservabilityPolicy
from canonarc.models import EdgeDelta, EntityDelta
from canonarc.observability import ExplicitWitnessPolicy


def _build_sally_anne_world(db_path: str | Path = ":memory:") -> World:
    world = World(db_path, policy=WorldPolicy(epistemic_default="closed"))
    tl = world.timeline("main")
    tl.entities.register(EntityRecord(entity_id="char_sally", canonical_name="Sally"), step=0)
    tl.entities.register(EntityRecord(entity_id="char_anne", canonical_name="Anne"), step=0)
    tl.entities.register(
        EntityRecord(
            entity_id="item_marble",
            kind="artifact",
            canonical_name="Marble",
            state={"location": "basket"},
        ),
        step=0,
    )
    tl.epistemics.record_common_knowledge(
        1,
        group_members=["char_sally", "char_anne"],
        target_type="entity",
        target_key="item_marble",
        as_of_step=1,
    )
    tl.commit_step(2, delta=StepDelta(
            entities=[EntityDelta(entity_id="item_marble", state={"location": "box"})],
            epistemic_updates=[
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["char_anne"],
                    target_type="entity",
                    target_key="item_marble",
                    as_of_step=2,
                )
            ],
        ), record_checkpoint=False)
    return world


def test_epistemic_diff_subjective_vs_omniscient() -> None:
    world = _build_sally_anne_world()
    tl = world.timeline("main")

    # Subjective (anti-metagaming) from Sally's perspective:
    # Sally believes marble is in basket, and believes Anne also believes basket -> 0 gaps!
    sally_subj = tl.epistemics.diff(
        "char_sally", "char_anne", at_step=2, perspective="subjective"
    )
    assert sally_subj.perspective == "subjective"
    assert sally_subj.gaps == []

    # Subjective from Anne's perspective:
    # Anne knows marble is in box (step 2), and knows Sally thinks it is in basket (step 1) -> stale gap, no ground truth leak
    anne_subj = tl.epistemics.diff(
        "char_anne", "char_sally", at_step=2, perspective="subjective"
    )
    assert len(anne_subj.gaps) == 1
    gap = anne_subj.gaps[0]
    assert gap.target_type == "entity"
    assert gap.target_key == "item_marble"
    assert gap.gap_kind == "stale"
    assert gap.observer_a_belief is not None
    assert gap.observer_a_belief.believed_value == {"location": "box"}
    assert gap.observer_b_belief is not None
    assert gap.observer_b_belief.believed_value == {"location": "basket"}
    assert gap.ground_truth_value is None

    # Omniscient from Sally vs Anne:
    # Compares Sally's 1st-order belief (basket) vs Anne's 1st-order belief (box), with ground truth attached
    omni = tl.epistemics.diff(
        "char_sally", "char_anne", at_step=2, perspective="omniscient"
    )
    assert len(omni.gaps) == 1
    ogap = omni.gaps[0]
    assert ogap.gap_kind == "stale"
    assert ogap.ground_truth_value == {"location": "box"}
    world.close()


def test_epistemic_diff_missing_deceived_false_and_session() -> None:
    world = World(":memory:", policy=WorldPolicy(epistemic_default="closed"))
    tl = world.timeline("main")
    tl.entities.register(EntityRecord(entity_id="char_alice", canonical_name="Alice"), step=0)
    tl.entities.register(EntityRecord(entity_id="char_bob", canonical_name="Bob"), step=0)

    tl.commit_step(1, delta=StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_secret",
                    predicate="heist",
                    summary="Alice took the emerald",
                    participants={"char_alice": "actor"},
                )
            ],
            epistemic_updates=[
                # Alice deceives Bob about ep_secret, and Alice knows Bob believes the lie
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["char_bob"],
                    target_type="episode",
                    target_key="ep_secret",
                    source="testimony",
                    believed_payload={"summary": "Alice was reading in the library"},
                    is_deceptive=True,
                ),
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["char_alice", "char_bob"],
                    target_type="episode",
                    target_key="ep_secret",
                    source="testimony",
                    believed_payload={"summary": "Alice was reading in the library"},
                    is_deceptive=True,
                ),
                # Alice also knows a private entity fact that Bob doesn't know at all
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["char_alice"],
                    target_type="entity",
                    target_key="char_alice",
                    as_of_step=1,
                ),
            ],
        ), record_checkpoint=False)

    # Filter by target_types=["episode"]
    ep_only = tl.epistemics.diff(
        "char_alice",
        "char_bob",
        at_step=1,
        perspective="subjective",
        target_types=["episode"],
    )
    assert len(ep_only.gaps) == 1
    assert ep_only.gaps[0].target_key == "ep_secret"
    assert ep_only.gaps[0].gap_kind == "deceived"

    # Full subjective diff includes both missing entity and deceived episode
    full_diff = tl.epistemics.diff(
        "char_alice", "char_bob", at_step=1, perspective="subjective"
    )
    by_key = {(g.target_type, g.target_key): g for g in full_diff.gaps}
    assert by_key[("entity", "char_alice")].gap_kind == "missing"
    assert by_key[("episode", "ep_secret")].gap_kind == "deceived"

    # Inference false belief on a branch
    branch_tl = tl.branch(1, "what_if")
    branch_tl.epistemics.record_belief(
        2,
        observer_chain=["char_alice", "char_bob"],
        target_type="entity",
        target_key="char_alice",
        source="inference",
        believed_payload={"mood": "calm"},
    )
    branch_diff = branch_tl.epistemics.diff(
        "char_alice", "char_bob", at_step=2, perspective="subjective", target_types=["entity"]
    )
    assert len(branch_diff.gaps) == 1
    assert branch_diff.gaps[0].gap_kind == "false"
    world.close()


def test_cli_inspect_pov_chain_and_epistemic_diff(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / "sally_anne.db"
    world = _build_sally_anne_world(db_path)
    world.close()

    # 1. canonarc inspect --pov-chain char_anne>char_sally --step 4 --epistemic-default closed --json
    rc = cli_main(
        [
            "inspect",
            str(db_path),
            "--pov-chain",
            "char_anne>char_sally",
            "--step",
            "4",
            "--epistemic-default",
            "closed",
            "--json",
        ]
    )
    assert rc == 0
    inspect_out = json.loads(capsys.readouterr().out)
    ent_by_id = {e["entity_id"]: e for e in inspect_out["entities"]}
    assert "item_marble" in ent_by_id
    assert ent_by_id["item_marble"]["state"] == {"location": "basket"}

    # 2. canonarc epistemic-diff (subjective JSON)
    rc = cli_main(
        [
            "epistemic-diff",
            str(db_path),
            "char_anne",
            "char_sally",
            "--step",
            "2",
            "--perspective",
            "subjective",
            "--epistemic-default",
            "closed",
            "--json",
        ]
    )
    assert rc == 0
    diff_out = json.loads(capsys.readouterr().out)
    assert diff_out["perspective"] == "subjective"
    assert len(diff_out["gaps"]) == 1
    assert diff_out["gaps"][0]["gap_kind"] == "stale"
    assert diff_out["gaps"][0]["ground_truth_value"] is None

    # 3. canonarc epistemic-diff (omniscient human-readable)
    rc = cli_main(
        [
            "epistemic-diff",
            str(db_path),
            "char_sally",
            "char_anne",
            "--step",
            "2",
            "--perspective",
            "omniscient",
            "--epistemic-default",
            "closed",
            "--target-types",
            "entity",
        ]
    )
    assert rc == 0
    text_out = capsys.readouterr().out
    assert "Epistemic diff (omniscient)" in text_out
    assert "[stale] entity:item_marble" in text_out
    assert "ground_truth=" in text_out


def test_explicit_witness_policy_no_duplicate_rows_and_override_precedence() -> None:
    policy = ExplicitWitnessPolicy()
    assert isinstance(policy, ObservabilityPolicy)

    world = World(":memory:", plugins=WorldPlugins(observability=policy))
    tl = world.timeline("main")
    tl.entities.register(EntityRecord(entity_id="char_alice", canonical_name="Alice"), step=0)
    tl.entities.register(EntityRecord(entity_id="char_bob", canonical_name="Bob"), step=0)

    tl.commit_step(1, delta=StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_meeting",
                    predicate="meeting",
                    summary="Alice and Bob met at dawn",
                    participants={"char_alice": "actor"},
                    witnesses=["char_bob"],
                )
            ],
            epistemic_updates=[
                # Explicit suppression for Bob at the same step should override derived witness
                EpistemicUpdate(
                    scope="chain",
                    observer_chain=["char_bob"],
                    target_type="episode",
                    target_key="ep_meeting",
                    status="suppressed",
                )
            ],
        ), record_checkpoint=False)

    # Verify exactly 2 rows in epistemic_states (1 derived group row + 1 explicit suppression row, no duplicates)
    count = world.store.conn.execute(  # type: ignore[attr-defined]
        "SELECT COUNT(*) FROM epistemic_states WHERE target_type = 'episode' AND target_key = 'ep_meeting'"
    ).fetchone()[0]
    assert count == 2

    # Alice knows ep_meeting, Bob's explicit suppression won
    alice_eps = {
        b.target_key for b in tl.epistemics.resolve_pov(["char_alice"], at_step=1, epistemic_default="closed")
    }
    bob_eps = {
        b.target_key for b in tl.epistemics.resolve_pov(["char_bob"], at_step=1, epistemic_default="closed")
    }
    assert "ep_meeting" in alice_eps
    assert "ep_meeting" not in bob_eps
    world.close()


def test_colocation_observability_policy_sally_anne_and_restrictions() -> None:
    policy = CoLocationObservabilityPolicy(
        restricted_rooms={"loc_vault": {"char_charlie"}},
        hidden_triggers={
            "item_switch": {"secret_armed"},
            "item_trap": {"char_bob"},
        },
    )
    assert isinstance(policy, ObservabilityPolicy)

    world = World(":memory:", policy=WorldPolicy(epistemic_default="closed"), plugins=WorldPlugins(observability=policy))
    tl = world.timeline("main")
    # Seed characters and objects
    tl.entities.register(
        EntityRecord(entity_id="char_sally", canonical_name="Sally", state={"location": "loc_kitchen"}),
        step=0,
    )
    tl.entities.register(
        EntityRecord(entity_id="char_anne", canonical_name="Anne", state={"location": "loc_kitchen"}),
        step=0,
    )
    tl.entities.register(
        EntityRecord(entity_id="char_charlie", canonical_name="Charlie", state={"location": "loc_vault"}),
        step=0,
    )
    tl.entities.register(
        EntityRecord(entity_id="char_bob", canonical_name="Bob", state={"location": "loc_kitchen"}),
        step=0,
    )
    tl.entities.register(
        EntityRecord(
            entity_id="item_marble",
            kind="artifact",
            canonical_name="Marble",
            state={"location": "loc_kitchen", "container": "basket"},
        ),
        step=0,
    )

    # Step 1: Marble placed in basket inside loc_kitchen -> Sally, Anne, Bob co-witness automatically
    tl.commit_step(1, delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="item_marble",
                    state={"location": "loc_kitchen", "container": "basket"},
                )
            ]
        ), record_checkpoint=False)

    # Step 2: Sally leaves loc_kitchen for loc_garden
    tl.commit_step(2, delta=StepDelta(
            entities=[EntityDelta(entity_id="char_sally", state={"location": "loc_garden"})]
        ), record_checkpoint=False)

    # Step 3: Anne moves marble to box in loc_kitchen (Sally is in loc_garden -> gets NO update!)
    tl.commit_step(3, delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="item_marble",
                    state={"location": "loc_kitchen", "container": "box"},
                )
            ],
            edges=[
                EdgeDelta(
                    source_id="char_anne",
                    target_id="item_marble",
                    relation_type="holding",
                    state={"status": "touched"},
                )
            ],
        ), record_checkpoint=False)

    # Order 1: Anne sees container='box' (aligned); Sally still sees container='basket' (stale)
    anne_pov = {
        (b.target_type, b.target_key): b for b in tl.epistemics.resolve_pov(["char_anne"], at_step=3)
    }
    sally_pov = {
        (b.target_type, b.target_key): b for b in tl.epistemics.resolve_pov(["char_sally"], at_step=3)
    }
    assert anne_pov[("entity", "item_marble")].believed_value["container"] == "box"  # type: ignore[index]
    assert anne_pov[("entity", "item_marble")].truth_status == "aligned"
    assert ("edge", "char_anne:holding->item_marble") in anne_pov

    assert sally_pov[("entity", "item_marble")].believed_value["container"] == "basket"  # type: ignore[index]
    assert sally_pov[("entity", "item_marble")].truth_status == "stale"
    assert ("edge", "char_anne:holding->item_marble") not in sally_pov

    # Order 2 & 3 automatically resolved from the Step-1 group row!
    anne_sally = {
        b.target_key: b for b in tl.epistemics.resolve_pov(["char_anne", "char_sally"], at_step=3)
    }
    assert anne_sally["item_marble"].believed_value["container"] == "basket"  # type: ignore[index]
    assert anne_sally["item_marble"].truth_status == "stale"

    # Subjective epistemic_diff works out-of-the-box with CoLocationObservabilityPolicy!
    anne_diff = tl.epistemics.diff(
        "char_anne", "char_sally", at_step=3, perspective="subjective", target_types=["entity"]
    )
    assert any(g.target_key == "item_marble" and g.gap_kind == "stale" for g in anne_diff.gaps)
    sally_diff = tl.epistemics.diff(
        "char_sally", "char_anne", at_step=3, perspective="subjective", target_types=["entity"]
    )
    assert not any(g.target_key == "item_marble" for g in sally_diff.gaps)

    # Step 4: Restricted room — Charlie is in loc_vault but restricted from observing loc_vault
    tl.commit_step(4, delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="item_relic",
                    kind="artifact",
                    canonical_name="Relic",
                    state={"location": "loc_vault", "status": "glowing"},
                )
            ]
        ), record_checkpoint=False)
    charlie_pov = {b.target_key for b in tl.epistemics.resolve_pov(["char_charlie"], at_step=4)}
    assert "item_relic" not in charlie_pov

    # Step 5: Hidden triggers — hidden state key suppresses co-located propagation; agent trigger excludes Bob
    tl.commit_step(5, delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="item_switch",
                    kind="artifact",
                    canonical_name="Switch",
                    state={"secret_armed": True},
                ),
                EntityDelta(
                    entity_id="item_trap",
                    kind="artifact",
                    canonical_name="Trap",
                    state={"location": "loc_kitchen", "armed": True},
                ),
            ]
        ), record_checkpoint=False)
    anne_5 = {b.target_key for b in tl.epistemics.resolve_pov(["char_anne"], at_step=5)}
    bob_5 = {b.target_key for b in tl.epistemics.resolve_pov(["char_bob"], at_step=5)}
    assert "item_switch" not in anne_5
    assert "item_switch" not in bob_5
    assert "item_trap" in anne_5
    assert "item_trap" not in bob_5
    world.close()
