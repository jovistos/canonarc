from __future__ import annotations

import pytest

from canonarc import StepDelta, World
from canonarc.analysis import revise_edge_credence
from canonarc.keys import edge_subject_key
from canonarc.models import EntityDelta


def _timeline():
    world = World(":memory:")
    timeline = world.timeline("main")
    timeline.commit_step(
        1,
        delta=StepDelta(
            entities=[
                EntityDelta(entity_id="alice", canonical_name="Alice", kind="character"),
                EntityDelta(entity_id="bob", canonical_name="Bob", kind="character"),
                EntityDelta(
                    entity_id="charlie", canonical_name="Charlie", kind="character"
                ),
            ]
        ),
    )
    return timeline


def test_revise_edge_credence_reads_uses_public_pov_and_commits() -> None:
    timeline = _timeline()
    key = edge_subject_key("alice", "bob", "credence")
    timeline.epistemics.record_belief(
        2,
        observer_chain=["alice"],
        target_type="edge",
        target_key=key,
        source="inference",
        believed_payload={"credence": 0.5},
    )
    updated = revise_edge_credence(
        timeline,
        observer_id="alice",
        target_id="bob",
        relation_type="credence",
        likelihood_ratio=2.0,
        default_credence=0.5,
        apply=True,
        step=3,
        reason="trusted testimony",
    )
    assert updated == pytest.approx(2.0 / 3.0, abs=1e-6)
    beliefs = [
        belief
        for belief in timeline.epistemics.resolve_pov(["alice"], at_step=3)
        if belief.target_type == "edge" and belief.target_key == key
    ]
    assert beliefs
    assert beliefs[0].believed_value["credence"] == pytest.approx(
        2.0 / 3.0, abs=1e-6
    )
    assert beliefs[0].believed_value["last_reason"] == "trusted testimony"
