from __future__ import annotations

import pytest

from canonarc import EpisodeRecord, StepDelta, Timeline, World
from canonarc.analysis import (
    AbsenceInterval,
    PresenceSegment,
    SegmentCohort,
    get_absence_intervals,
    get_presence_segments,
    get_segment_cohort,
)
from canonarc.models import EntityDelta
from canonarc.presets import conversational_config


def _entity(entity_id: str, location_id: str, *, kind: str = "character") -> EntityDelta:
    return EntityDelta(
        entity_id=entity_id,
        canonical_name=entity_id.capitalize(),
        kind=kind,
        state={"location_id": location_id},
    )


def _seed_multi_gap_conversation() -> Timeline:
    """
    Timeline of room presence (steps 1..8):
      step 1: alice, bob, charlie, dana
      step 2: alice, bob, charlie, dana
      step 3: alice, bob, dana          (charlie leaves)
      step 4: alice, bob                (dana leaves; charlie still away)
      step 5: alice, bob                (charlie & dana away)
      step 6: alice, bob, charlie       (charlie returns; dana still away)
      step 7: alice, bob                (charlie leaves again; dana still away)
      step 8: alice, bob, charlie, dana (both return)
    """
    world = World(":memory:", policy=conversational_config())
    tl = world.timeline("main")
    tl.commit_step(
        1,
        delta=StepDelta(
            entities=[
                _entity("alice", "room"),
                _entity("bob", "room"),
                _entity("charlie", "room"),
                _entity("dana", "room"),
                _entity("keycard", "room", kind="item"),
            ]
        ),
    )
    tl.commit_step(2, delta=StepDelta())
    tl.commit_step(
        3,
        delta=StepDelta(
            entities=[_entity("charlie", "away")],
            episodes=[
                EpisodeRecord(
                    episode_id="ep_launch",
                    step=3,
                    predicate="disclosure",
                    summary="Alice says the launch date is Oct 12.",
                    participants={"alice": "speaker", "keycard": "instrument"},
                    witnesses=["bob", "dana"],
                    location_id="room",
                )
            ],
        ),
    )
    tl.commit_step(4, delta=StepDelta(entities=[_entity("dana", "away")]))
    tl.commit_step(
        5,
        delta=StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_codename",
                    step=5,
                    predicate="disclosure",
                    summary="Bob reveals the codename is Project Atlas.",
                    participants={"bob": "speaker"},
                    witnesses=["alice"],
                    location_id="room",
                )
            ]
        ),
    )
    tl.commit_step(6, delta=StepDelta(entities=[_entity("charlie", "room")]))
    tl.commit_step(7, delta=StepDelta(entities=[_entity("charlie", "away")]))
    tl.commit_step(
        8,
        delta=StepDelta(entities=[_entity("charlie", "room"), _entity("dana", "room")]),
    )
    return tl


def test_presence_segments_and_multiple_absence_intervals() -> None:
    tl = _seed_multi_gap_conversation()

    charlie_present = get_presence_segments(tl, "charlie")
    assert charlie_present == [
        PresenceSegment(entity_id="charlie", start_step=1, end_step=2, location_id="room"),
        PresenceSegment(entity_id="charlie", start_step=6, end_step=6, location_id="room"),
        PresenceSegment(entity_id="charlie", start_step=8, end_step=8, location_id="room"),
    ]
    assert charlie_present[0].steps == (1, 2)
    assert charlie_present[0].length == 2

    charlie_absent = get_absence_intervals(tl, "charlie")
    assert charlie_absent == [
        AbsenceInterval(
            entity_id="charlie",
            start_step=3,
            end_step=5,
            location_id="room",
            prior_present_step=2,
            return_step=6,
        ),
        AbsenceInterval(
            entity_id="charlie",
            start_step=7,
            end_step=7,
            location_id="room",
            prior_present_step=6,
            return_step=8,
        ),
    ]
    assert charlie_absent[0].steps == (3, 4, 5)
    assert charlie_absent[0].length == 3

    # Alice never left
    assert get_absence_intervals(tl, "alice") == []
    assert get_presence_segments(tl, "alice") == [
        PresenceSegment(entity_id="alice", start_step=1, end_step=8, location_id="room")
    ]


def test_segment_cohort_partitioning_and_interval_chaining() -> None:
    tl = _seed_multi_gap_conversation()
    first_gap = get_absence_intervals(tl, "charlie")[0]
    assert first_gap.steps == (3, 4, 5)

    # Chaining AbsenceInterval directly into get_segment_cohort
    cohort = get_segment_cohort(tl, first_gap)
    assert cohort == SegmentCohort(
        steps=(3, 4, 5),
        location_id="room",
        always_present=("alice", "bob"),
        partially_present=("dana",),
        always_absent=("charlie",),
        per_step_present={
            3: ("alice", "bob", "dana"),
            4: ("alice", "bob"),
            5: ("alice", "bob"),
        },
    )

    # Non-agent items (keycard) must not appear in any cohort bucket
    assert "keycard" not in cohort.always_present
    assert "keycard" not in cohort.partially_present
    assert "keycard" not in cohort.always_absent

    # Explicit unsorted/duplicate steps normalize identically
    cohort_explicit = get_segment_cohort(tl, [5, 3, 4, 3])
    assert cohort_explicit == cohort


def test_leading_and_trailing_absence_flags() -> None:
    world = World(":memory:", policy=conversational_config())
    tl = world.timeline("main")
    tl.commit_step(
        1,
        delta=StepDelta(
            entities=[
                _entity("alice", "room"),
                _entity("latecomer", "away"),
                _entity("leaver", "room"),
                _entity("never_here", "away"),
            ]
        ),
    )
    tl.commit_step(2, delta=StepDelta())
    tl.commit_step(
        3,
        delta=StepDelta(
            entities=[
                _entity("latecomer", "room"),
                _entity("leaver", "away"),
            ]
        ),
    )
    tl.commit_step(4, delta=StepDelta())

    # Default: include_leading=False, include_trailing=True
    assert get_absence_intervals(tl, "latecomer") == []
    assert get_absence_intervals(tl, "latecomer", include_leading=True) == [
        AbsenceInterval(
            entity_id="latecomer",
            start_step=1,
            end_step=2,
            location_id="room",
            prior_present_step=None,
            return_step=3,
        )
    ]

    assert get_absence_intervals(tl, "leaver") == [
        AbsenceInterval(
            entity_id="leaver",
            start_step=3,
            end_step=4,
            location_id="room",
            prior_present_step=2,
            return_step=None,
        )
    ]
    assert get_absence_intervals(tl, "leaver", include_trailing=False) == []

    # Never present: excluded unless both include_leading and include_trailing are True
    assert get_absence_intervals(tl, "never_here") == []
    assert get_absence_intervals(tl, "never_here", include_leading=True) == [
        AbsenceInterval(
            entity_id="never_here",
            start_step=1,
            end_step=4,
            location_id="room",
            prior_present_step=None,
            return_step=None,
        )
    ]
    assert (
        get_absence_intervals(
            tl, "never_here", include_leading=True, include_trailing=False
        )
        == []
    )


def test_source_modes_location_vs_witnesses_vs_combined() -> None:
    world = World(":memory:", policy=conversational_config())
    tl = world.timeline("main")
    # Step 1: only location_id state, no episodes
    tl.commit_step(
        1,
        delta=StepDelta(entities=[_entity("alice", "room"), _entity("bob", "away")]),
    )
    # Step 2: bob is marked away in location_id, but directly witnesses a room episode
    tl.commit_step(
        2,
        delta=StepDelta(
            episodes=[
                EpisodeRecord(
                    episode_id="ep_peek",
                    step=2,
                    predicate="disclosure",
                    summary="Alice speaks while Bob is listed as witness.",
                    participants={"alice": "speaker"},
                    witnesses=["bob"],
                    location_id="room",
                ),
                # Episode in another room should NOT count toward location_id="room"
                EpisodeRecord(
                    episode_id="ep_hallway",
                    step=2,
                    predicate="chat",
                    summary="Charlie chats in the hallway.",
                    participants={"charlie": "speaker"},
                    witnesses=[],
                    location_id="hallway",
                ),
            ]
        ),
    )

    loc_cohort = get_segment_cohort(tl, [1, 2], source="location")
    assert loc_cohort.always_present == ("alice",)
    assert loc_cohort.always_absent == ("bob",)

    wit_cohort = get_segment_cohort(tl, [1, 2], source="witnesses")
    assert wit_cohort.per_step_present == {1: (), 2: ("alice", "bob")}
    assert wit_cohort.partially_present == ("alice", "bob")
    assert "charlie" not in wit_cohort.always_present
    assert "charlie" not in wit_cohort.partially_present

    comb_cohort = get_segment_cohort(tl, [1, 2], source="combined")
    assert comb_cohort.always_present == ("alice",)
    assert comb_cohort.partially_present == ("bob",)
    assert comb_cohort.per_step_present == {1: ("alice",), 2: ("alice", "bob")}


def test_epistemic_recap_does_not_erase_physical_absence_interval() -> None:
    tl = _seed_multi_gap_conversation()

    # Alice briefs Charlie at step 6 about ep_launch (from step 3)
    tl.epistemics.propagate_episode_awareness(
        6,
        episode_ids=["ep_launch"],
        listeners=["charlie"],
        source="testimony",
        common_knowledge=True,
        co_present=["alice", "bob"],
        believed_payload={"summary": "The launch date is Oct 12."},
    )

    # Epistemically Charlie now knows ep_launch at step 6,
    # but physically Charlie was still absent during steps 3..5.
    intervals = get_absence_intervals(tl, "charlie", start_step=1, end_step=6)
    assert intervals == [
        AbsenceInterval(
            entity_id="charlie",
            start_step=3,
            end_step=5,
            location_id="room",
            prior_present_step=2,
            return_step=6,
        )
    ]


def test_branched_timelines_are_isolated() -> None:
    world = World(":memory:", policy=conversational_config())
    tl = world.timeline("main")
    tl.commit_step(
        1,
        delta=StepDelta(entities=[_entity("alice", "room"), _entity("charlie", "room")]),
    )
    branch_tl = tl.branch(at_step=1, name="charlie_stays")

    # On main: Charlie leaves at step 2 and returns at step 3
    tl.commit_step(2, delta=StepDelta(entities=[_entity("charlie", "away")]))
    tl.commit_step(3, delta=StepDelta(entities=[_entity("charlie", "room")]))

    # On branch: Charlie stays the entire time
    branch_tl.commit_step(2, delta=StepDelta())
    branch_tl.commit_step(3, delta=StepDelta())

    assert get_absence_intervals(tl, "charlie") == [
        AbsenceInterval(
            entity_id="charlie",
            start_step=2,
            end_step=2,
            location_id="room",
            prior_present_step=1,
            return_step=3,
        )
    ]
    assert get_absence_intervals(branch_tl, "charlie") == []
    assert get_segment_cohort(branch_tl, [2]).always_present == (
        "alice",
        "charlie",
    )


def test_edge_cases_and_validation() -> None:
    empty_tl = World(":memory:", policy=conversational_config()).timeline("main")
    assert get_presence_segments(empty_tl, "alice") == []
    assert get_absence_intervals(empty_tl, "alice") == []
    assert get_presence_segments(empty_tl, "   ") == []
    assert get_absence_intervals(empty_tl, "") == []

    empty_cohort = get_segment_cohort(empty_tl, [])
    assert empty_cohort == SegmentCohort(
        steps=(),
        location_id="room",
        always_present=(),
        partially_present=(),
        always_absent=(),
        per_step_present={},
    )

    with pytest.raises(ValueError, match="source must be one of"):
        get_absence_intervals(empty_tl, "alice", source="invalid")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="source must be one of"):
        get_segment_cohort(empty_tl, [1], source="invalid")  # type: ignore[arg-type]
