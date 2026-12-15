"""Recap/overhearing linking: prompt construction, LLM invocation, and validation."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..extractors import JsonCompletionClient
from ..extractors.json_utils import (
    invoke_with_optional_kwargs,
    strip_json_fences,
    unpack_callable_result,
)
from ..models import EpisodeRecord, EpistemicSource, EpistemicUpdate, RecapCompleteness
from ._util import dedup_ids
from .presence import detect_recently_joined_participants, find_unobserved_episodes
from .types import RecapLinkerClient

if TYPE_CHECKING:
    from ..engine.timeline import Timeline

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


@dataclass(frozen=True)
class _LinkFields:
    """Validated, normalized fields for one accepted linker entry."""

    episode_id: str
    listeners: list[str]
    source: EpistemicSource
    common_knowledge: bool
    believed_payload: dict[str, Any] | None
    is_deceptive: bool
    metadata: dict[str, Any]


def _normalize_completeness(
    raw_completeness: Any, source: EpistemicSource
) -> RecapCompleteness | None:
    completeness: RecapCompleteness | None = None
    if isinstance(raw_completeness, str):
        norm_comp = raw_completeness.strip().lower()
        if norm_comp == "full":
            completeness = "full"
        elif norm_comp == "partial":
            completeness = "partial"
    if completeness is None and source == "testimony":
        completeness = "partial"
    return completeness


def _parse_link_fields(
    item: Mapping[str, Any],
    *,
    allowed_listeners_by_episode: Mapping[str, set[str]],
    require_testimony_summary: bool,
) -> _LinkFields | None:
    """Validates one linker entry against the candidate set; returns ``None`` if it must be dropped."""
    ep_id = item.get("episode_id")
    if not isinstance(ep_id, str) or ep_id.strip() not in allowed_listeners_by_episode:
        return None
    clean_ep_id = ep_id.strip()
    allowed_listeners = allowed_listeners_by_episode[clean_ep_id]

    raw_listeners = item.get("listeners")
    if isinstance(raw_listeners, str):
        raw_listeners = [raw_listeners]
    if not isinstance(raw_listeners, list):
        return None
    valid_listeners = [
        lid for lid in dedup_ids(raw_listeners) if lid in allowed_listeners
    ]
    if not valid_listeners:
        return None

    raw_source = item.get("source", "testimony")
    if raw_source not in ("testimony", "perception"):
        return None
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
        return None

    completeness = _normalize_completeness(item.get("recap_completeness"), source)
    update_metadata: dict[str, Any] = (
        {"recap_completeness": completeness} if completeness is not None else {}
    )

    return _LinkFields(
        episode_id=clean_ep_id,
        listeners=valid_listeners,
        source=source,
        common_knowledge=common_knowledge,
        believed_payload=believed_payload,
        is_deceptive=is_deceptive,
        metadata=update_metadata,
    )


def _group_update(fields: _LinkFields, members: list[str]) -> EpistemicUpdate:
    return EpistemicUpdate(
        scope="group",
        group_members=members,
        target_type="episode",
        target_key=fields.episode_id,
        status="active",
        source=fields.source,
        believed_payload=fields.believed_payload,
        is_deceptive=fields.is_deceptive,
        metadata=dict(fields.metadata),
    )


def _chain_update(fields: _LinkFields, chain: list[str]) -> EpistemicUpdate:
    return EpistemicUpdate(
        scope="chain",
        observer_chain=chain,
        target_type="episode",
        target_key=fields.episode_id,
        status="active",
        source=fields.source,
        believed_payload=fields.believed_payload,
        is_deceptive=fields.is_deceptive,
        metadata=dict(fields.metadata),
    )


def _build_link_updates(
    fields: _LinkFields,
    *,
    present: Sequence[str],
    room_present: Sequence[str] = (),
    speakers: Sequence[str] = (),
    missed_listeners: Collection[str] = (),
) -> list[EpistemicUpdate]:
    listener_set = set(fields.listeners)
    missed_set = set(missed_listeners)
    # Room witnesses (plus explicit hallway speakers) are the only legitimate
    # Order-2 peers.  Co-joining absentees must never be paired with a listener.
    known_peers = dedup_ids(
        [
            *[p for p in room_present if p not in missed_set],
            *[p for p in speakers if p not in missed_set],
        ]
    )
    peer_observers = [p for p in known_peers if p not in listener_set]

    if fields.common_knowledge:
        if fields.is_deceptive and peer_observers:
            # Same self-deception guard as EpistemicService: listeners get the
            # cover story, while direct witnesses keep their Order-1 truth.
            updates: list[EpistemicUpdate] = [
                _chain_update(fields, [listener]) for listener in fields.listeners
            ]
            for listener in fields.listeners:
                for peer in peer_observers:
                    updates.append(_chain_update(fields, [peer, listener]))
                    updates.append(_chain_update(fields, [listener, peer]))
            return updates
        group = dedup_ids([*fields.listeners, *present])
        if len(group) >= 2:
            return [_group_update(fields, group)]
        return [_chain_update(fields, group)]

    updates = [_chain_update(fields, [lid]) for lid in fields.listeners]
    if fields.source == "perception":
        peers = [
            p
            for p in room_present
            if p not in listener_set and p not in missed_set
        ]
    else:
        peers = [
            p
            for p in speakers
            if p not in listener_set and p not in missed_set
        ]
    for listener in fields.listeners:
        for peer in dedup_ids(peers):
            updates.append(_chain_update(fields, [listener, peer]))
    return updates


def _resolve_joining_participants(
    timeline: Timeline,
    step: int,
    *,
    joining_participants: Sequence[str] | None,
    recap_window_steps: int,
    location_id: str,
    speakers: Sequence[str],
    agent_kinds: Collection[str],
) -> list[str]:
    if joining_participants is not None:
        return dedup_ids(joining_participants)
    return detect_recently_joined_participants(
        timeline,
        step,
        window_steps=recap_window_steps,
        location_id=location_id,
        speakers=speakers,
        agent_kinds=agent_kinds,
    )


def _collect_link_candidates(
    timeline: Timeline,
    joining: Sequence[str],
    *,
    step: int,
    limit: int,
) -> tuple[dict[str, list[EpisodeRecord]], dict[str, set[str]]]:
    candidates_by_participant: dict[str, list[EpisodeRecord]] = {}
    allowed_listeners_by_episode: dict[str, set[str]] = {}
    for pid in joining:
        unobserved = find_unobserved_episodes(
            timeline,
            pid,
            before_step=step,
            limit=limit,
        )
        if unobserved:
            candidates_by_participant[pid] = unobserved
            for ep in unobserved:
                allowed_listeners_by_episode.setdefault(ep.episode_id, set()).add(pid)
    return candidates_by_participant, allowed_listeners_by_episode


def _resolve_presence_context(
    timeline: Timeline,
    *,
    step: int,
    active_joining: Sequence[str],
    present_participants: Sequence[str] | None,
    location_id: str,
    speakers: Sequence[str],
    agent_kinds: Collection[str],
) -> tuple[list[str], list[str]]:
    """Returns ``(present, room_present)`` keeping active joiners separate.

    ``present`` is the broad participant set used for common-knowledge groups
    (and the linker prompt); ``room_present`` contains only agents physically in
    the location, so hallway speakers and co-joining absentees cannot be
    mistaken for Order-2 witnesses.
    """
    if present_participants is not None:
        room_present = dedup_ids(present_participants)
        present = dedup_ids([*room_present, *active_joining])
        return present, room_present

    curr_entities = timeline.snapshot(step).entities
    kind_set = set(agent_kinds)
    room_present = sorted(
        e.entity_id
        for e in curr_entities
        if e.kind in kind_set and e.state.get("location_id") == location_id
    )
    present = dedup_ids([*room_present, *active_joining, *dedup_ids(speakers)])
    return present, room_present


def _resolve_present_participants(
    timeline: Timeline,
    *,
    step: int,
    active_joining: Sequence[str],
    present_participants: Sequence[str] | None,
    location_id: str,
    speakers: Sequence[str],
    agent_kinds: Collection[str],
) -> list[str]:
    present, _room_present = _resolve_presence_context(
        timeline,
        step=step,
        active_joining=active_joining,
        present_participants=present_participants,
        location_id=location_id,
        speakers=speakers,
        agent_kinds=agent_kinds,
    )
    return present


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

    joining = _resolve_joining_participants(
        timeline,
        step,
        joining_participants=joining_participants,
        recap_window_steps=recap_window_steps,
        location_id=location_id,
        speakers=speakers,
        agent_kinds=agent_kinds,
    )
    if not joining:
        return []

    candidates_by_participant, allowed_listeners_by_episode = _collect_link_candidates(
        timeline,
        joining,
        step=step,
        limit=max_candidate_episodes,
    )
    if not candidates_by_participant:
        return []

    active_joining = list(candidates_by_participant.keys())
    present, room_present = _resolve_presence_context(
        timeline,
        step=step,
        active_joining=active_joining,
        present_participants=present_participants,
        location_id=location_id,
        speakers=speakers,
        agent_kinds=agent_kinds,
    )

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
        fields = _parse_link_fields(
            item,
            allowed_listeners_by_episode=allowed_listeners_by_episode,
            require_testimony_summary=require_testimony_summary,
        )
        if fields is None:
            continue
        updates.extend(
            _build_link_updates(
                fields,
                present=present,
                room_present=room_present,
                speakers=speakers,
                missed_listeners=allowed_listeners_by_episode.get(
                    fields.episode_id, set()
                ),
            )
        )

    if apply and updates:
        timeline.epistemics.record(step, updates)

    return updates


__all__ = [
    "build_recap_overhearing_prompt",
    "link_recap_or_overhearing",
]
