from __future__ import annotations

import json
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ..extractors.protocols import (
    JsonCompletionClient,
    _invoke_with_optional_kwargs,
    _strip_json_fences,
    _unpack_callable_result,
)
from ..models import EpisodeRecord, EpistemicSource, EpistemicUpdate
from ..store.protocols import fetch_active_graph_state

if TYPE_CHECKING:
    from ..engine.core import CanonArcEngine

RecapLinkerClient = JsonCompletionClient | Callable[..., Any]

_LINKER_SYSTEM_PROMPT = (
    "You are a precise epistemic episode linker for multi-party conversations. "
    "Given a conversational turn and a list of earlier episodes missed by one or more "
    "joining/returning participants, identify ONLY the specific missed episode_ids whose "
    "concrete substantive claim, fact, decision, or answer is explicitly restated, briefed, "
    "or overheard in the turn. Never link an episode based solely on a bare topic mention, "
    "keyword overlap, vague acknowledgment/agreement, or meta-reference that a discussion occurred. "
    "For every source=\"testimony\" link, you MUST provide relayed_summary (or believed_summary "
    "for deceptive/false recaps) containing ONLY the concrete claim actually stated in the current "
    "turn—never copy unrecapped details from the missed episode. "
    "Return strict JSON only."
)


def _dedup_ids(ids: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(i.strip() for i in ids if isinstance(i, str) and i.strip()))


def detect_joining_participants(
    engine: CanonArcEngine,
    step: int,
    *,
    location_id: str = "room",
    speakers: Sequence[str] = (),
    agent_kinds: Collection[str] = ("character", "agent"),
    timeline_id: str | None = None,
) -> list[str]:
    """Detects participants who joined or re-entered ``location_id`` at ``step``.

    Uses pure graph state comparison between ``step - 1`` and ``step`` (no text heuristics).
    Also includes any participant in ``speakers`` who was not at ``location_id`` at ``step - 1``.
    """
    if step <= 0:
        return []

    tl = timeline_id or engine.active_timeline
    kind_set = set(agent_kinds)

    prev_entities, _, _ = fetch_active_graph_state(engine.store, tl, step - 1)
    curr_entities, _, _ = fetch_active_graph_state(engine.store, tl, step)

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


def find_unobserved_episodes(
    engine: CanonArcEngine,
    participant_id: str,
    *,
    before_step: int,
    limit: int = 20,
    timeline_id: str | None = None,
) -> list[EpisodeRecord]:
    """Returns prior lineage episodes before ``before_step`` not yet known to ``participant_id``."""
    clean_id = participant_id.strip() if isinstance(participant_id, str) else ""
    if not clean_id or before_step <= 0:
        return []

    tl = timeline_id or engine.active_timeline
    prior_episodes = [
        ep for ep, _ in engine.store.get_lineage_episodes(tl, before_step - 1)
    ]
    if not prior_episodes:
        return []

    known_beliefs = engine.resolve_pov(
        [clean_id],
        at_step=before_step - 1,
        timeline_id=tl,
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


def build_recap_overhearing_prompt(
    *,
    turn_text: str,
    joining_participants: Sequence[str],
    present_participants: Sequence[str],
    candidate_episodes_by_participant: Mapping[str, Sequence[EpisodeRecord]],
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

    lines.extend(
        [
            "",
            "Current Turn Text:",
            turn_text.strip(),
            "",
            "Instructions:",
            "- Return ONLY valid JSON with key \"links\" (a list of objects).",
            "- Include an entry ONLY for candidate episode_ids whose specific substantive claim, fact, decision, or answer is actually stated or revealed in the turn — enough that the listener could learn that missed fact/answer from THIS turn alone.",
            "- On partial recaps or partial overhearing, include ONLY the specific episode_id(s) whose concrete content is revealed; omit other missed episodes even if they share the same topic.",
            "- Do NOT link an episode on greetings, small talk, unrelated topics, bare topic callbacks/mentions (e.g., 'We were just talking about X', 'Speaking of Y...'), meta-references to the prior discussion (e.g., 'Last I recall you were discussing Z', 'Did you finish talking about X?'), or vague agreements/opaque continuations (e.g., 'Sounds like a great plan!', 'That makes sense', 'I agree with Alice' without restating what Alice said). In all such cases, return {\"links\": []}.",
            "- Use source=\"testimony\" when someone tells/briefs/recaps the specific claim or content of the episode to the listener(s).",
            "- Use source=\"perception\" when the listener(s) overheard/eavesdropped on the specific claim or content of the episode.",
            "- Set common_knowledge=true if the present participants mutually know the listener(s) learned/overheard it (e.g., an open recap or acknowledged overhearing); set common_knowledge=false for secret/unacknowledged overhearing or private whispering.",
            "- For every truthful source=\"testimony\" link, you MUST set relayed_summary to a concise summary of ONLY the concrete claim, fact, or answer explicitly stated in Current Turn Text (never include unrecapped details from the candidate episode). Links with source=\"testimony\" and neither relayed_summary nor believed_summary are discarded.",
            "- Set believed_summary to a string ONLY if the listener was fed a false/deceptive claim about the episode (and leave relayed_summary null); otherwise set believed_summary to null.",
            "",
            "JSON Schema:",
            '{"links": [{"episode_id": "<candidate_id>", "listeners": ["<participant_id>"], "source": "testimony" | "perception", "common_knowledge": true | false, "relayed_summary": "<concise summary of ONLY what this turn actually relayed, or null>", "believed_summary": null}]}',
        ]
    )
    return "\n".join(lines)


def _parse_linker_payload(raw: Any) -> list[dict[str, Any]]:
    payload = raw
    if isinstance(payload, str):
        cleaned = _strip_json_fences(payload)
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
        raw = _invoke_with_optional_kwargs(
            client,
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        unpacked, _ = _unpack_callable_result(raw)
        return unpacked
    raise TypeError(
        f"client must be a JsonCompletionClient or callable, got {type(client).__name__}"
    )


def link_recap_or_overhearing(
    engine: CanonArcEngine,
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
    apply: bool = False,
    timeline_id: str | None = None,
    max_tokens: int | None = 512,
    temperature: float | None = 0.0,
    require_testimony_summary: bool = True,
) -> list[EpistemicUpdate]:
    """Targeted join/re-entry helper that links recaps or overhearings to specific missed episodes.

    Designed to run only on turns where a previously absent participant joins or speaks:
    - Makes **zero LLM calls** if no participant joined/re-entered or none have unobserved episodes.
    - Strictly validates returned ``episode_id``s and listener IDs against the candidate unobserved
      set to prevent hallucinated IDs or false-positive leakage.
    - Returns ``list[EpistemicUpdate]`` (and optionally commits them via ``record_epistemics``
      when ``apply=True``).
    """
    if not isinstance(turn_text, str) or not turn_text.strip():
        return []

    tl = timeline_id or engine.active_timeline
    joining = (
        _dedup_ids(joining_participants)
        if joining_participants is not None
        else detect_joining_participants(
            engine,
            step,
            location_id=location_id,
            speakers=speakers,
            agent_kinds=agent_kinds,
            timeline_id=tl,
        )
    )
    if not joining:
        return []

    candidates_by_participant: dict[str, list[EpisodeRecord]] = {}
    allowed_listeners_by_episode: dict[str, set[str]] = {}
    for pid in joining:
        unobserved = find_unobserved_episodes(
            engine,
            pid,
            before_step=step,
            limit=max_candidate_episodes,
            timeline_id=tl,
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
        curr_entities, _, _ = fetch_active_graph_state(engine.store, tl, step)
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
                    )
                )

    if apply and updates:
        engine.record_epistemics(step, updates, timeline_id=tl)

    return updates
