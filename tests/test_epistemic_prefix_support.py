from __future__ import annotations

from canonarc import StepDelta, World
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


def test_trace_prefixes_reports_effective_order_and_lower_order_shortcuts() -> None:
    timeline = _timeline()
    timeline.epistemics.record_belief(
        5,
        observer_chain=["alice", "bob"],
        target_type="episode",
        target_key="ep_trace",
        source="inference",
        believed_payload={"summary": "Order-2 support only."},
    )
    trace = timeline.epistemics.trace_prefixes(
        ["alice", "bob", "charlie"],
        at_step=5,
        target_type="episode",
        target_key="ep_trace",
    )
    assert trace.effective_order == 2
    assert trace.observer_chain == ("alice", "bob", "charlie")
    supported = {
        entry.prefix
        for entry in trace.prefixes
        if entry.supported and entry.target_key == "ep_trace"
    }
    assert ("alice", "bob") in supported
    assert ("alice", "bob", "charlie") not in supported
