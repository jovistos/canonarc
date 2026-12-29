"""Physical presence, absence, and cohort analysis over a committed timeline."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, Any

from ..models import EpisodeRecord
from ._util import dedup_ids
from .types import AbsenceInterval, PresenceSegment, PresenceSource, SegmentCohort

if TYPE_CHECKING:
    from ..engine.timeline import Timeline


def detect_joining_participants(
    timeline: Timeline,
    step: int,
    *,
    location_id: str = "room",
    speakers: Sequence[str] = (),
    agent_kinds: Collection[str] = ("character", "agent"),
) -> list[str]:
    """Detects participants who joined or re-entered ``location_id`` at ``step``.

    Uses pure graph state comparison between ``step - 1`` and ``step`` (no text heuristics).
    Also includes any participant in ``speakers`` who was not at ``location_id`` at ``step - 1``.
    """
    if step <= 0:
        return []

    kind_set = set(agent_kinds)

    prev_entities = timeline.snapshot(step - 1).entities
    curr_entities = timeline.snapshot(step).entities

    prev_locations: dict[str, Any] = {
        e.entity_id: e.state.get("location_id")
        for e in prev_entities
        if e.kind in kind_set
    }
    curr_present: set[str] = {
        e.entity_id
        for e in curr_entities
        if e.kind in kind_set and e.state.get("location_id") == location_id
    }

    joining: set[str] = set()
    for eid in curr_present:
        if prev_locations.get(eid) != location_id:
            joining.add(eid)

    for spk in dedup_ids(speakers):
        if prev_locations.get(spk) != location_id:
            joining.add(spk)

    return sorted(joining)


def detect_recently_joined_participants(
    timeline: Timeline,
    step: int,
    *,
    window_steps: int = 2,
    location_id: str = "room",
    speakers: Sequence[str] = (),
    agent_kinds: Collection[str] = ("character", "agent"),
) -> list[str]:
    """Detects participants who joined ``location_id`` within ``window_steps`` ending at ``step``
    and are still physically present at ``step``.

    When ``window_steps == 1``, equivalent to ``detect_joining_participants``.
    """
    if window_steps < 1:
        raise ValueError(f"window_steps must be >= 1; got {window_steps!r}")
    if step <= 0:
        return []
    if window_steps == 1:
        return detect_joining_participants(
            timeline,
            step,
            location_id=location_id,
            speakers=speakers,
            agent_kinds=agent_kinds,
        )

    kind_set = set(agent_kinds)
    curr_entities = timeline.snapshot(step).entities
    curr_present: set[str] = {
        e.entity_id
        for e in curr_entities
        if e.kind in kind_set and e.state.get("location_id") == location_id
    }
    curr_present.update(dedup_ids(speakers))
    if not curr_present:
        return []

    start_s = max(1, step - window_steps + 1)
    # Cache each step's location map once across the window instead of fetching
    # step-1 and step twice per iteration.
    locations_by_step: dict[int, dict[str, Any]] = {
        step: {
            e.entity_id: e.state.get("location_id")
            for e in curr_entities
            if e.kind in kind_set
        }
    }
    for s in range(start_s - 1, step):
        locations_by_step[s] = {
            e.entity_id: e.state.get("location_id")
            for e in timeline.snapshot(s).entities
            if e.kind in kind_set
        }

    clean_speakers = dedup_ids(speakers)
    recently_joined: set[str] = set()
    for s in range(start_s, step + 1):
        prev_locs = locations_by_step[s - 1]
        curr_locs = locations_by_step[s]
        for eid, loc in curr_locs.items():
            if loc == location_id and prev_locs.get(eid) != location_id:
                recently_joined.add(eid)
        if s == step:
            for spk in clean_speakers:
                if prev_locs.get(spk) != location_id:
                    recently_joined.add(spk)

    return sorted(recently_joined & curr_present)


def find_unobserved_episodes(
    timeline: Timeline,
    participant_id: str,
    *,
    before_step: int,
    limit: int = 20,
) -> list[EpisodeRecord]:
    """Returns prior lineage episodes before ``before_step`` not yet known to ``participant_id``."""
    clean_id = participant_id.strip() if isinstance(participant_id, str) else ""
    if not clean_id or before_step <= 0:
        return []

    prior_episodes = list(
        timeline.snapshot(before_step - 1, include_episodes=True).episodes
    )
    if not prior_episodes:
        return []

    known_beliefs = timeline.epistemics.resolve_pov(
        [clean_id],
        at_step=before_step - 1,
    )
    known_episode_ids = {
        b.target_key
        for b in known_beliefs
        if b.target_type == "episode" and b.status == "active"
    }

    unobserved = [ep for ep in prior_episodes if ep.episode_id not in known_episode_ids]
    unobserved.sort(key=lambda ep: (ep.step, ep.seq, ep.episode_id))
    if limit > 0 and len(unobserved) > limit:
        return unobserved[-limit:]
    return unobserved


def _validate_presence_source(source: str) -> PresenceSource:
    if source not in ("combined", "location", "witnesses"):
        raise ValueError(
            f"source must be one of 'combined', 'location', 'witnesses'; got {source!r}"
        )
    return source  # type: ignore[return-value]


def _discover_timeline_step_bounds(
    timeline: Timeline,
    *,
    start_step: int | None,
    end_step: int | None,
) -> tuple[int, int] | None:
    if start_step is not None and end_step is not None:
        return (start_step, end_step) if start_step <= end_step else None

    discovered: set[int] = set()
    for cp in timeline.checkpoints.list_all(cutoff_step=end_step):
        discovered.add(cp.step)

    for ep in timeline.snapshot(end_step, include_episodes=True).episodes:
        discovered.add(ep.step)

    if not discovered:
        return None

    lo = start_step if start_step is not None else min(discovered)
    hi = end_step if end_step is not None else max(discovered)
    if lo > hi:
        return None
    return (lo, hi)


def _resolve_step_presence(
    timeline: Timeline,
    steps: Sequence[int],
    *,
    location_id: str,
    agent_kinds: Collection[str],
    source: PresenceSource,
) -> tuple[dict[int, set[str]], set[str]]:
    ordered_steps = sorted(set(steps))
    per_step_present: dict[int, set[str]] = {s: set() for s in ordered_steps}
    universe: set[str] = set()
    if not ordered_steps:
        return per_step_present, universe

    kind_set = set(agent_kinds)
    entity_kinds: dict[str, str] = {}
    max_step = ordered_steps[-1]

    if source in ("location", "combined"):
        min_step = ordered_steps[0]
        mutation_steps = sorted(
            {
                min_step,
                *(
                    s
                    for s in timeline.list_mutation_steps(min_step, max_step)
                    if min_step <= s <= max_step
                ),
            }
        )
        present_at_mutation: dict[int, set[str]] = {}
        for m_step in mutation_steps:
            present_now: set[str] = set()
            for e in timeline.snapshot(m_step, include_edges=False).entities:
                entity_kinds[e.entity_id] = e.kind
                if e.kind in kind_set:
                    universe.add(e.entity_id)
                    if e.state.get("location_id") == location_id:
                        present_now.add(e.entity_id)
            present_at_mutation[m_step] = present_now

        mut_idx = 0
        current_present: set[str] = present_at_mutation[mutation_steps[0]]
        for s in ordered_steps:
            while (
                mut_idx + 1 < len(mutation_steps)
                and mutation_steps[mut_idx + 1] <= s
            ):
                mut_idx += 1
                current_present = present_at_mutation[mutation_steps[mut_idx]]
            per_step_present[s].update(current_present)
    else:
        for e in timeline.snapshot(max_step, include_edges=False).entities:
            entity_kinds[e.entity_id] = e.kind
            if e.kind in kind_set:
                universe.add(e.entity_id)

    if source in ("witnesses", "combined"):
        for ep in timeline.snapshot(max_step, include_episodes=True).episodes:
            if ep.step not in per_step_present:
                continue
            if ep.location_id is not None and ep.location_id != location_id:
                continue
            for raw_id in (*ep.participants.keys(), *ep.witnesses):
                eid = raw_id.strip() if isinstance(raw_id, str) else ""
                if not eid:
                    continue
                if eid in entity_kinds and entity_kinds[eid] not in kind_set:
                    continue
                per_step_present[ep.step].add(eid)
                universe.add(eid)

    return per_step_present, universe


def get_presence_segments(
    timeline: Timeline,
    entity_id: str,
    *,
    start_step: int | None = None,
    end_step: int | None = None,
    location_id: str = "room",
    agent_kinds: Collection[str] = ("character", "agent"),
    source: PresenceSource = "combined",
) -> list[PresenceSegment]:
    """Returns contiguous step intervals where ``entity_id`` was physically present at ``location_id``.

    Computed purely from committed graph ``location_id`` state and/or episode witnesses on
    ``timeline`` (no external metadata or LLM calls).
    """
    clean_id = entity_id.strip() if isinstance(entity_id, str) else ""
    if not clean_id:
        return []

    eff_source = _validate_presence_source(source)
    bounds = _discover_timeline_step_bounds(
        timeline, start_step=start_step, end_step=end_step
    )
    if bounds is None:
        return []

    lo, hi = bounds
    steps = list(range(lo, hi + 1))
    per_step_present, _ = _resolve_step_presence(
        timeline,
        steps,
        location_id=location_id,
        agent_kinds=agent_kinds,
        source=eff_source,
    )

    segments: list[PresenceSegment] = []
    seg_start: int | None = None
    for s in steps:
        is_present = clean_id in per_step_present[s]
        if is_present and seg_start is None:
            seg_start = s
        elif not is_present and seg_start is not None:
            segments.append(
                PresenceSegment(
                    entity_id=clean_id,
                    start_step=seg_start,
                    end_step=s - 1,
                    location_id=location_id,
                )
            )
            seg_start = None

    if seg_start is not None:
        segments.append(
            PresenceSegment(
                entity_id=clean_id,
                start_step=seg_start,
                end_step=steps[-1],
                location_id=location_id,
            )
        )

    return segments


def get_absence_intervals(
    timeline: Timeline,
    entity_id: str,
    *,
    start_step: int | None = None,
    end_step: int | None = None,
    location_id: str = "room",
    agent_kinds: Collection[str] = ("character", "agent"),
    source: PresenceSource = "combined",
    include_leading: bool = False,
    include_trailing: bool = True,
) -> list[AbsenceInterval]:
    """Returns contiguous step intervals where ``entity_id`` was physically absent from ``location_id``.

    Computed purely from committed graph ``location_id`` state and/or episode witnesses.
    Physical absence intervals are unaffected by later epistemic propagation (e.g., recaps or
    testimony); use ``find_unobserved_episodes()`` or ``timeline.epistemics.resolve_pov()`` for epistemic state.

    Args:
        include_leading: Include an initial absence span before ``entity_id`` was ever present
            (``prior_present_step=None``). Defaults to ``False``.
        include_trailing: Include an open-ended absence span after ``entity_id`` last left without
            returning (``return_step=None``). Defaults to ``True``.
    """
    clean_id = entity_id.strip() if isinstance(entity_id, str) else ""
    if not clean_id:
        return []

    eff_source = _validate_presence_source(source)
    bounds = _discover_timeline_step_bounds(
        timeline, start_step=start_step, end_step=end_step
    )
    if bounds is None:
        return []

    lo, hi = bounds
    steps = list(range(lo, hi + 1))
    per_step_present, _ = _resolve_step_presence(
        timeline,
        steps,
        location_id=location_id,
        agent_kinds=agent_kinds,
        source=eff_source,
    )

    intervals: list[AbsenceInterval] = []
    gap_start: int | None = None
    last_present: int | None = None

    for s in steps:
        is_present = clean_id in per_step_present[s]
        if is_present:
            if gap_start is not None:
                prior = last_present
                if prior is not None or include_leading:
                    intervals.append(
                        AbsenceInterval(
                            entity_id=clean_id,
                            start_step=gap_start,
                            end_step=s - 1,
                            location_id=location_id,
                            prior_present_step=prior,
                            return_step=s,
                        )
                    )
                gap_start = None
            last_present = s
        else:
            if gap_start is None:
                gap_start = s

    if (
        gap_start is not None
        and include_trailing
        and (last_present is not None or include_leading)
    ):
        intervals.append(
            AbsenceInterval(
                entity_id=clean_id,
                start_step=gap_start,
                end_step=steps[-1],
                location_id=location_id,
                prior_present_step=last_present,
                return_step=None,
            )
        )

    return intervals


def get_segment_cohort(
    timeline: Timeline,
    steps: Sequence[int] | AbsenceInterval | PresenceSegment,
    *,
    location_id: str | None = None,
    agent_kinds: Collection[str] = ("character", "agent"),
    source: PresenceSource = "combined",
) -> SegmentCohort:
    """Computes physical presence/witness cohorts across ``steps`` (or a segment/interval).

    Partitions known participants into ``always_present``, ``partially_present``, and
    ``always_absent`` purely from committed graph ``location_id`` state and/or episode witnesses.
    """
    eff_source = _validate_presence_source(source)
    if isinstance(steps, (AbsenceInterval, PresenceSegment)):
        raw_steps: Sequence[int] = steps.steps
        eff_location = location_id if location_id is not None else steps.location_id
    else:
        raw_steps = steps
        eff_location = location_id if location_id is not None else "room"

    ordered_steps = tuple(sorted({int(s) for s in raw_steps}))
    if not ordered_steps:
        return SegmentCohort(
            steps=(),
            location_id=eff_location,
            always_present=(),
            partially_present=(),
            always_absent=(),
            per_step_present={},
        )

    per_step_sets, universe = _resolve_step_presence(
        timeline,
        ordered_steps,
        location_id=eff_location,
        agent_kinds=agent_kinds,
        source=eff_source,
    )

    always_present_set = {
        pid for pid in universe if all(pid in per_step_sets[s] for s in ordered_steps)
    }
    any_present_set = {pid for s in ordered_steps for pid in per_step_sets[s]}
    partially_present_set = any_present_set - always_present_set
    always_absent_set = universe - any_present_set

    return SegmentCohort(
        steps=ordered_steps,
        location_id=eff_location,
        always_present=tuple(sorted(always_present_set)),
        partially_present=tuple(sorted(partially_present_set)),
        always_absent=tuple(sorted(always_absent_set)),
        per_step_present={s: tuple(sorted(per_step_sets[s])) for s in ordered_steps},
    )


__all__ = [
    "detect_joining_participants",
    "detect_recently_joined_participants",
    "find_unobserved_episodes",
    "get_absence_intervals",
    "get_presence_segments",
    "get_segment_cohort",
]
