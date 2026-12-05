from __future__ import annotations

import json
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from ..extractors import JsonCompletionClient
from ..extractors.json_utils import (
    invoke_with_optional_kwargs,
    strip_json_fences,
    unpack_callable_result,
)
from ..models import EpisodeRecord, EpistemicSource, EpistemicUpdate, RecapCompleteness

if TYPE_CHECKING:
    from ..engine.timeline import Timeline

RecapLinkerClient = JsonCompletionClient | Callable[..., Any]
PresenceSource = Literal["combined", "location", "witnesses"]


@dataclass(frozen=True)
class PresenceSegment:
    """Contiguous range of steps during which an entity was physically present at ``location_id``."""

    entity_id: str
    start_step: int
    end_step: int
    location_id: str = "room"

    @property
    def steps(self) -> tuple[int, ...]:
        return tuple(range(self.start_step, self.end_step + 1))

    @property
    def length(self) -> int:
        return self.end_step - self.start_step + 1


@dataclass(frozen=True)
class AbsenceInterval:
    """Contiguous range of steps during which an entity was absent from ``location_id``."""

    entity_id: str
    start_step: int
    end_step: int
    location_id: str = "room"
    prior_present_step: int | None = None
    return_step: int | None = None

    @property
    def steps(self) -> tuple[int, ...]:
        return tuple(range(self.start_step, self.end_step + 1))

    @property
    def length(self) -> int:
        return self.end_step - self.start_step + 1


@dataclass(frozen=True)
class SegmentCohort:
    """Physical presence/witness cohort breakdown across a sequence of steps.

    Note: Reflects physical presence and direct episode witnesses, not downstream epistemic
    propagation (e.g., later recaps or testimony). Use ``engine.resolve_pov()`` or
    ``find_unobserved_episodes()`` for epistemic knowledge queries.
    """

    steps: tuple[int, ...]
    location_id: str
    always_present: tuple[str, ...]
    partially_present: tuple[str, ...]
    always_absent: tuple[str, ...]
    per_step_present: dict[int, tuple[str, ...]]

_LINKER_SYSTEM_PROMPT = (
    "You are a precise epistemic episode linker for multi-party conversations. "
    "Given a conversational turn (and optional recent prior turn context) and a list of earlier "
    "episodes missed by one or more joining/returning participants, identify ONLY the specific "
    "missed episode_ids whose concrete substantive claim, fact, decision, or answer is explicitly "
    "restated, briefed, or overheard in the turn. Never link an episode based solely on a bare "
    "topic mention, keyword overlap, vague acknowledgment/agreement, or meta-reference that a "
    "discussion occurred. "
    "For every source=\"testimony\" link, you MUST provide relayed_summary (or believed_summary "
    "for deceptive/false recaps) containing ONLY the concrete claim actually stated in the current "
    "turn—never copy unrecapped details from the missed episode—and label recap_completeness as "
    "\"full\" (the complete substantive claim/decision was conveyed) or \"partial\" (only a subset "
    "or fragment of the episode's details was conveyed). "
    "Return strict JSON only."
)


def _dedup_ids(ids: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(i.strip() for i in ids if isinstance(i, str) and i.strip()))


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

    for spk in _dedup_ids(speakers):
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
    curr_present.update(_dedup_ids(speakers))
    if not curr_present:
        return []

    start_s = max(1, step - window_steps + 1)
    recently_joined: set[str] = set()
    for s in range(start_s, step + 1):
        step_joined = detect_joining_participants(
            timeline,
            s,
            location_id=location_id,
            speakers=speakers if s == step else (),
            agent_kinds=agent_kinds,
        )
        recently_joined.update(step_joined)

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
        for s in ordered_steps:
            entities = timeline.snapshot(s).entities
            for e in entities:
                entity_kinds[e.entity_id] = e.kind
                if e.kind in kind_set:
                    universe.add(e.entity_id)
                    if e.state.get("location_id") == location_id:
                        per_step_present[s].add(e.entity_id)
    else:
        for e in timeline.snapshot(max_step).entities:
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


def build_recap_overhearing_prompt(
    *,
    turn_text: str,
    joining_participants: Sequence[str],
    present_participants: Sequence[str],
    candidate_episodes_by_participant: Mapping[str, Sequence[EpisodeRecord]],
    prior_turns: Sequence[str] = (),
) -> str:
    """Builds a compact, structured JSON prompt for linking recaps and overhearings to missed episodes."""
    episodes_by_id: dict[str, EpisodeRecord] = {}
    missed_by: dict[str, list[str]] = {}
    for pid, eps in candidate_episodes_by_participant.items():
        for ep in eps:
            episodes_by_id.setdefault(ep.episode_id, ep)
            missed_by.setdefault(ep.episode_id, [])
            if pid not in missed_by[ep.episode_id]:
                missed_by[ep.episode_id].append(pid)

    ordered_eps = sorted(episodes_by_id.values(), key=lambda ep: (ep.step, ep.seq, ep.episode_id))

    lines: list[str] = [
        "Analyze whether the conversational turn below recaps, briefs, or reveals (including via overhearing/eavesdropping) any of the candidate missed episodes to the joining participant(s).",
        "",
        f"Joining/Returning Participants: {', '.join(joining_participants)}",
        f"Present Participants: {', '.join(present_participants)}",
        "",
        "Candidate Missed Episodes:",
    ]
    for ep in ordered_eps:
        miss_list = ", ".join(sorted(missed_by.get(ep.episode_id, [])))
        lines.append(
            f"- {ep.episode_id} (Turn {ep.step}, missed by: {miss_list}): {ep.summary}"
        )

    clean_prior = [t.strip() for t in prior_turns if isinstance(t, str) and t.strip()]
    if clean_prior:
        lines.extend(["", "Recent Prior Turns (context for anaphora/questions only):"])
        for prior in clean_prior:
            lines.append(f"- {prior}")

    lines.extend(
        [
            "",
            "Current Turn Text:",
            turn_text.strip(),
            "",
            "Instructions:",
            "- Return ONLY valid JSON with key \"links\" (a list of objects).",
            "- Include an entry ONLY for candidate episode_ids whose specific substantive claim, fact, decision, or answer is actually stated or revealed in Current Turn Text (using Recent Prior Turns only to resolve references/questions) — enough that the listener could learn that missed fact/answer from this exchange.",
            "- On partial recaps or partial overhearing, include ONLY the specific episode_id(s) whose concrete content is revealed; omit other missed episodes even if they share the same topic.",
            "- Do NOT link an episode on greetings, small talk, unrelated topics, bare topic callbacks/mentions (e.g., 'We were just talking about X', 'Speaking of Y...'), meta-references to the prior discussion (e.g., 'Last I recall you were discussing Z', 'Did you finish talking about X?'), or vague agreements/opaque continuations (e.g., 'Sounds like a great plan!', 'That makes sense', 'I agree with Alice' without restating what Alice said). In all such cases, return {\"links\": []}.",
            "- Use source=\"testimony\" when someone tells/briefs/recaps the specific claim or content of the episode to the listener(s).",
            "- Use source=\"perception\" when the listener(s) overheard/eavesdropped on the specific claim or content of the episode.",
            "- Set common_knowledge=true if the present participants mutually know the listener(s) learned/overheard it (e.g., an open recap or acknowledged overhearing); set common_knowledge=false for secret/unacknowledged overhearing or private whispering.",
            "- Set recap_completeness to \"full\" ONLY if the turn conveys the complete substantive claim, fact, decision, or answer of the candidate episode with no material detail omitted; set recap_completeness to \"partial\" if only a subset or fragment of the episode's content was conveyed.",
            "- For every truthful source=\"testimony\" link, you MUST set relayed_summary to a concise summary of ONLY the concrete claim, fact, or answer explicitly stated in Current Turn Text (never include unrecapped details from the candidate episode). Links with source=\"testimony\" and neither relayed_summary nor believed_summary are discarded.",
            "- Set believed_summary to a string ONLY if the listener was fed a false/deceptive claim about the episode (and leave relayed_summary null); otherwise set believed_summary to null.",
            "",
            "JSON Schema:",
            '{"links": [{"episode_id": "<candidate_id>", "listeners": ["<participant_id>"], "source": "testimony" | "perception", "common_knowledge": true | false, "recap_completeness": "full" | "partial", "relayed_summary": "<concise summary of ONLY what this turn actually relayed, or null>", "believed_summary": null}]}',
        ]
    )
    return "\n".join(lines)


def _parse_linker_payload(raw: Any) -> list[dict[str, Any]]:
    payload = raw
    if isinstance(payload, str):
        cleaned = strip_json_fences(payload)
        if not cleaned:
            return []
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            return []

    if isinstance(payload, Mapping):
        items = payload.get("links", [])
    elif isinstance(payload, list):
        items = payload
    else:
        return []

    if not isinstance(items, list):
        return []
    return [dict(item) for item in items if isinstance(item, Mapping)]


def _invoke_linker_client(
    client: RecapLinkerClient,
    prompt: str,
    *,
    max_tokens: int | None = 512,
    temperature: float | None = 0.0,
) -> Any:
    if isinstance(client, JsonCompletionClient):
        raw_text, _ = client.call_json_api(
            prompt,
            system_prompt=_LINKER_SYSTEM_PROMPT,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return raw_text
    if callable(client):
        raw = invoke_with_optional_kwargs(
            client,
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        unpacked, _ = unpack_callable_result(raw)
        return unpacked
    raise TypeError(
        f"client must be a JsonCompletionClient or callable, got {type(client).__name__}"
    )


def link_recap_or_overhearing(
    timeline: Timeline,
    step: int,
    turn_text: str,
    client: RecapLinkerClient,
    *,
    joining_participants: Sequence[str] | None = None,
    present_participants: Sequence[str] | None = None,
    location_id: str = "room",
    speakers: Sequence[str] = (),
    agent_kinds: Collection[str] = ("character", "agent"),
    max_candidate_episodes: int = 20,
    recap_window_steps: int = 2,
    prior_turns: Sequence[str] = (),
    apply: bool = False,
    max_tokens: int | None = 512,
    temperature: float | None = 0.0,
    require_testimony_summary: bool = True,
) -> list[EpistemicUpdate]:
    """Targeted join/re-entry helper that links recaps or overhearings to specific missed episodes.

    Designed to run on turns where a previously absent participant joins/speaks or is still within
    the configurable post-join ``recap_window_steps`` window:
    - Makes **zero LLM calls** if no participant recently joined/re-entered or none have unobserved
      episodes.
    - Strictly validates returned ``episode_id``s and listener IDs against the candidate unobserved
      set to prevent hallucinated IDs or false-positive leakage.
    - Records ``recap_completeness`` (``"full"`` or ``"partial"``) in ``EpistemicUpdate.metadata``.
    - Returns ``list[EpistemicUpdate]`` (and optionally commits them via ``timeline.epistemics.record``
      when ``apply=True``).
    """
    if recap_window_steps < 1:
        raise ValueError(f"recap_window_steps must be >= 1; got {recap_window_steps!r}")
    if not isinstance(turn_text, str) or not turn_text.strip():
        return []

    joining = (
        _dedup_ids(joining_participants)
        if joining_participants is not None
        else detect_recently_joined_participants(
            timeline,
            step,
            window_steps=recap_window_steps,
            location_id=location_id,
            speakers=speakers,
            agent_kinds=agent_kinds,
        )
    )
    if not joining:
        return []

    candidates_by_participant: dict[str, list[EpisodeRecord]] = {}
    allowed_listeners_by_episode: dict[str, set[str]] = {}
    for pid in joining:
        unobserved = find_unobserved_episodes(
            timeline,
            pid,
            before_step=step,
            limit=max_candidate_episodes,
        )
        if unobserved:
            candidates_by_participant[pid] = unobserved
            for ep in unobserved:
                allowed_listeners_by_episode.setdefault(ep.episode_id, set()).add(pid)

    if not candidates_by_participant:
        return []

    active_joining = list(candidates_by_participant.keys())
    if present_participants is not None:
        present = _dedup_ids([*present_participants, *active_joining])
    else:
        curr_entities = timeline.snapshot(step).entities
        kind_set = set(agent_kinds)
        room_ids = sorted(
            e.entity_id
            for e in curr_entities
            if e.kind in kind_set and e.state.get("location_id") == location_id
        )
        present = _dedup_ids([*room_ids, *active_joining, *_dedup_ids(speakers)])

    prompt = build_recap_overhearing_prompt(
        turn_text=turn_text,
        joining_participants=active_joining,
        present_participants=present,
        candidate_episodes_by_participant=candidates_by_participant,
        prior_turns=prior_turns,
    )
    raw = _invoke_linker_client(
        client,
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    links = _parse_linker_payload(raw)
    if not links:
        return []

    updates: list[EpistemicUpdate] = []
    for item in links:
        ep_id = item.get("episode_id")
        if not isinstance(ep_id, str) or ep_id.strip() not in allowed_listeners_by_episode:
            continue
        clean_ep_id = ep_id.strip()
        allowed_listeners = allowed_listeners_by_episode[clean_ep_id]

        raw_listeners = item.get("listeners")
        if isinstance(raw_listeners, str):
            raw_listeners = [raw_listeners]
        if not isinstance(raw_listeners, list):
            continue
        valid_listeners = [
            lid for lid in _dedup_ids(raw_listeners) if lid in allowed_listeners
        ]
        if not valid_listeners:
            continue

        raw_source = item.get("source", "testimony")
        if raw_source not in ("testimony", "perception"):
            continue
        source: EpistemicSource = raw_source

        common_knowledge = bool(item.get("common_knowledge", source == "testimony"))
        believed_summary = item.get("believed_summary")
        relayed_summary = item.get("relayed_summary")
        believed_payload: dict[str, Any] | None = None
        is_deceptive = False
        if isinstance(believed_summary, str) and believed_summary.strip():
            believed_payload = {"summary": believed_summary.strip()}
            is_deceptive = True
        elif isinstance(relayed_summary, str) and relayed_summary.strip():
            believed_payload = {"summary": relayed_summary.strip()}
            is_deceptive = False

        if source == "testimony" and believed_payload is None and require_testimony_summary:
            continue

        raw_completeness = item.get("recap_completeness")
        completeness: RecapCompleteness | None = None
        if isinstance(raw_completeness, str):
            norm_comp = raw_completeness.strip().lower()
            if norm_comp == "full":
                completeness = "full"
            elif norm_comp == "partial":
                completeness = "partial"
        if completeness is None and source == "testimony":
            completeness = "partial"
        update_metadata: dict[str, Any] = (
            {"recap_completeness": completeness} if completeness is not None else {}
        )

        if common_knowledge:
            group = _dedup_ids([*valid_listeners, *present])
            if len(group) >= 2:
                updates.append(
                    EpistemicUpdate(
                        scope="group",
                        group_members=group,
                        target_type="episode",
                        target_key=clean_ep_id,
                        status="active",
                        source=source,
                        believed_payload=believed_payload,
                        is_deceptive=is_deceptive,
                        metadata=dict(update_metadata),
                    )
                )
            else:
                updates.append(
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=group,
                        target_type="episode",
                        target_key=clean_ep_id,
                        status="active",
                        source=source,
                        believed_payload=believed_payload,
                        is_deceptive=is_deceptive,
                        metadata=dict(update_metadata),
                    )
                )
        else:
            for lid in valid_listeners:
                updates.append(
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=[lid],
                        target_type="episode",
                        target_key=clean_ep_id,
                        status="active",
                        source=source,
                        believed_payload=believed_payload,
                        is_deceptive=is_deceptive,
                        metadata=dict(update_metadata),
                    )
                )

    if apply and updates:
        timeline.epistemics.record(step, updates)

    return updates


class ConversationalAnalysisService:
    """Layer 3 multi-party conversational / Theory-of-Mind analysis facade.

    Consumes ``timeline.snapshot(...)``, ``timeline.policy``, and
    ``timeline.text_processor`` through the underlying ``Timeline`` handle; never
    reaches into the timeline's storage backend.
    """

    def __init__(self, timeline: Timeline) -> None:
        self.timeline = timeline

    def detect_joining_participants(
        self,
        step: int,
        *,
        location_id: str = "room",
        speakers: Sequence[str] = (),
        agent_kinds: Collection[str] = ("character", "agent"),
    ) -> list[str]:
        return detect_joining_participants(
            self.timeline,
            step,
            location_id=location_id,
            speakers=speakers,
            agent_kinds=agent_kinds,
        )

    def detect_recently_joined_participants(
        self,
        step: int,
        *,
        window_steps: int = 3,
        location_id: str = "room",
        speakers: Sequence[str] = (),
        agent_kinds: Collection[str] = ("character", "agent"),
    ) -> list[str]:
        return detect_recently_joined_participants(
            self.timeline,
            step,
            window_steps=window_steps,
            location_id=location_id,
            speakers=speakers,
            agent_kinds=agent_kinds,
        )

    def find_unobserved_episodes(
        self,
        participant_id: str,
        *,
        before_step: int,
        limit: int = 20,
    ) -> list[EpisodeRecord]:
        return find_unobserved_episodes(
            self.timeline,
            participant_id,
            before_step=before_step,
            limit=limit,
        )

    def get_presence_segments(
        self,
        entity_id: str,
        *,
        start_step: int | None = None,
        end_step: int | None = None,
        location_id: str = "room",
        agent_kinds: Collection[str] = ("character", "agent"),
        source: PresenceSource = "combined",
    ) -> list[PresenceSegment]:
        return get_presence_segments(
            self.timeline,
            entity_id,
            start_step=start_step,
            end_step=end_step,
            location_id=location_id,
            agent_kinds=agent_kinds,
            source=source,
        )

    def get_absence_intervals(
        self,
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
        return get_absence_intervals(
            self.timeline,
            entity_id,
            start_step=start_step,
            end_step=end_step,
            location_id=location_id,
            agent_kinds=agent_kinds,
            source=source,
            include_leading=include_leading,
            include_trailing=include_trailing,
        )

    def get_segment_cohort(
        self,
        steps: Sequence[int] | AbsenceInterval | PresenceSegment,
        *,
        location_id: str | None = None,
        agent_kinds: Collection[str] = ("character", "agent"),
        source: PresenceSource = "combined",
    ) -> SegmentCohort:
        return get_segment_cohort(
            self.timeline,
            steps,
            location_id=location_id,
            agent_kinds=agent_kinds,
            source=source,
        )

    def link_recap_or_overhearing(
        self,
        step: int,
        turn_text: str,
        client: RecapLinkerClient,
        *,
        joining_participants: Sequence[str] | None = None,
        present_participants: Sequence[str] | None = None,
        location_id: str = "room",
        speakers: Sequence[str] = (),
        agent_kinds: Collection[str] = ("character", "agent"),
        max_candidate_episodes: int = 20,
        recap_window_steps: int = 2,
        prior_turns: Sequence[str] = (),
        apply: bool = False,
        max_tokens: int | None = 512,
        temperature: float | None = 0.0,
        require_testimony_summary: bool = True,
    ) -> list[EpistemicUpdate]:
        return link_recap_or_overhearing(
            self.timeline,
            step,
            turn_text,
            client,
            joining_participants=joining_participants,
            present_participants=present_participants,
            location_id=location_id,
            speakers=speakers,
            agent_kinds=agent_kinds,
            max_candidate_episodes=max_candidate_episodes,
            recap_window_steps=recap_window_steps,
            prior_turns=prior_turns,
            apply=apply,
            max_tokens=max_tokens,
            temperature=temperature,
            require_testimony_summary=require_testimony_summary,
        )
