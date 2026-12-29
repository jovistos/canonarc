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


def test_secret_overhearing_emits_listener_order2_and_informer_chain() -> None:
    timeline = _timeline()
    timeline.epistemics.propagate_episode_awareness(
        2,
        episode_ids=["ep_secret"],
        listeners=["charlie"],
        source="perception",
        common_knowledge=False,
        co_present=["alice", "bob"],
    )
    # Charlie heard it and knows the room witnesses Alice/Bob heard it.
    assert {
        belief.target_key
        for belief in timeline.epistemics.resolve_pov(
            ["charlie", "alice"], at_step=2
        )
        if belief.target_type == "episode"
    } == {"ep_secret"}
    # Alice does not know Charlie overheard.
    assert {
        belief.target_key
        for belief in timeline.epistemics.resolve_pov(
            ["alice", "charlie"], at_step=2
        )
        if belief.target_type == "episode"
    } == set()

    timeline.epistemics.propagate_episode_awareness(
        3,
        episode_ids=["ep_whisper"],
        listeners=["charlie"],
        source="testimony",
        common_knowledge=False,
        metadata={"speaker_id": "bob"},
    )
    # The private whisperer Bob knows Charlie now holds the relayed claim.
    assert {
        belief.target_key
        for belief in timeline.epistemics.resolve_pov(
            ["bob", "charlie"], at_step=3
        )
        if belief.target_type == "episode"
    } == {"ep_whisper"}


def test_open_deceptive_recap_does_not_overwrite_direct_witness_truth() -> None:
    timeline = _timeline()
    updates = timeline.epistemics.propagate_episode_awareness(
        2,
        episode_ids=["ep_public"],
        listeners=["charlie"],
        source="testimony",
        common_knowledge=True,
        co_present=["alice", "bob"],
        believed_payload={"summary": "A cover story."},
        is_deceptive=True,
    )
    assert updates

    def has_public(chain: list[str]) -> bool:
        return any(
            belief.target_type == "episode"
            and belief.target_key == "ep_public"
            for belief in timeline.epistemics.resolve_pov(chain, at_step=2)
        )

    # Only the listener receives the deception at Order-1; the direct
    # witnesses' own beliefs are never overwritten by the cover story.
    assert has_public(["charlie"])
    assert not has_public(["alice"])
    assert not has_public(["bob"])
    # Order-2 chains still remember who told whom in front of whom.
    assert has_public(["alice", "charlie"])
    assert has_public(["bob", "charlie"])
    assert has_public(["charlie", "alice"])
    assert has_public(["charlie", "bob"])


def test_presumed_observation_is_order2_only() -> None:
    timeline = _timeline()
    timeline.epistemics.record_presumed_observation(
        2,
        observer_id="alice",
        presumed_observers=["bob"],
        target_type="episode",
        target_key="ep_presumed",
    )
    assert {
        belief.target_key
        for belief in timeline.epistemics.resolve_pov(
            ["alice", "bob"], at_step=2
        )
        if belief.target_type == "episode" and belief.target_key == "ep_presumed"
    } == {"ep_presumed"}
    # Bob's own Order-1 belief is untouched.
    assert all(
        belief.target_key != "ep_presumed"
        for belief in timeline.epistemics.resolve_pov(["bob"], at_step=2)
    )
