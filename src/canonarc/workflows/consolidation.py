"""Layer 3 LLM-backed Tier 6 episode consolidation.

The deterministic ``EpisodeConsolidator`` protocol and the non-LLM adapters live in
``canonarc.episodic`` (Layer 2). This module owns prompt construction and the
``JsonCompletionClient`` adapter so Layer 2 never imports ``extractors``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..episodic import (
    _EMPTY_ENTITY_NAMES,
    ConsolidationSummary,
    _parse_consolidation_summary,
)
from ..extractors import (
    JsonCompletionClient,
    TokenUsage,
    validate_json_completion_client,
)
from ..models import EpisodeRecord

_CONSOLIDATION_SYSTEM_PROMPT = (
    "You are a precise narrative memory consolidator. "
    "Compact a chronological list of low-salience narrative episodes into one concise, "
    "information-dense summary episode.\n"
    "Rules:\n"
    "1. Preserve concrete plot facts, named entities, objects, locations, and decisions.\n"
    "2. Do NOT invent events, motives, or causal links not stated in the input episodes.\n"
    "3. Select only the primary participants (up to 5) from the provided entity IDs.\n"
    "4. Return ONLY a valid JSON object with schema:\n"
    '{"summary": "<1-3 concise sentences>", "salience": <float 4.5-7.5>, '
    '"key_participant_ids": ["<entity_id>", ...], "location_id": "<location_id or null>"}'
)


def build_consolidation_prompt(
    episodes: Sequence[EpisodeRecord],
    *,
    entity_names: Mapping[str, str] | None = None,
    chapter_id: str | None = None,
) -> tuple[str, str]:
    """Builds a prefix-cache-friendly (system_prompt, user_prompt) pair for episode consolidation."""
    names = entity_names or {}
    lines: list[str] = []
    if chapter_id:
        lines.append(f"Chapter: {chapter_id}")
    lines.append(f"Episodes to consolidate ({len(episodes)}):")
    for ep in episodes:
        meta_bits: list[str] = [f"step={ep.step}"]
        if ep.chapter_id and ep.chapter_id != chapter_id:
            meta_bits.append(f"chapter={ep.chapter_id}")
        if ep.scene_id:
            meta_bits.append(f"scene={ep.scene_id}")
        if ep.predicate and ep.predicate != "event":
            meta_bits.append(f"type={ep.predicate}")
        meta_bits.append(f"salience={ep.salience:.1f}")

        entry = f"- [{', '.join(meta_bits)}] {ep.summary.strip()}"
        if ep.participants:
            part_strs = [
                f"{names.get(eid, eid)} ({eid}: {role})" if eid in names else f"{eid} ({role})"
                for eid, role in ep.participants.items()
            ]
            entry += f" | participants: {', '.join(part_strs)}"
        if ep.location_id:
            loc_name = names.get(ep.location_id)
            loc_str = f"{loc_name} ({ep.location_id})" if loc_name else ep.location_id
            entry += f" | location: {loc_str}"
        lines.append(entry)
    lines.append("Return ONLY valid JSON.")
    return _CONSOLIDATION_SYSTEM_PROMPT, "\n".join(lines)


class LLMEpisodeConsolidator:
    """LLM-backed Tier 6 episode consolidator reusing any JsonCompletionClient."""

    def __init__(
        self,
        client: JsonCompletionClient,
        *,
        max_retries: int = 1,
        max_tokens: int = 512,
        temperature: float = 0.0,
        min_salience: float = 4.5,
        max_salience: float = 7.5,
    ) -> None:
        self.client: JsonCompletionClient = validate_json_completion_client(client)
        self.max_retries = max(0, int(max_retries))
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.min_salience = float(min_salience)
        self.max_salience = float(max_salience)
        self.last_usage: TokenUsage = TokenUsage()
        self.total_usage: TokenUsage = TokenUsage()

    def summarize_episodes(
        self,
        episodes: Sequence[EpisodeRecord],
        *,
        entity_names: Mapping[str, str] = _EMPTY_ENTITY_NAMES,
        chapter_id: str | None = None,
    ) -> ConsolidationSummary:
        if not episodes:
            raise ValueError("Cannot consolidate an empty sequence of episodes.")

        names_map = dict(entity_names) if isinstance(entity_names, Mapping) else {}
        system_prompt, base_user_prompt = build_consolidation_prompt(
            episodes,
            entity_names=names_map,
            chapter_id=chapter_id,
        )
        current_prompt = base_user_prompt
        call_usage = TokenUsage()
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            raw_content, usage = self.client.call_json_api(
                current_prompt,
                system_prompt=system_prompt,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            if attempt > 0:
                usage.retry_count += 1
            call_usage.add(usage)
            try:
                result = _parse_consolidation_summary(
                    raw_content,
                    episodes,
                    min_salience=self.min_salience,
                    max_salience=self.max_salience,
                    strict_json=True,
                )
                self.last_usage = call_usage
                self.total_usage.add(call_usage)
                return result
            except Exception as exc:  # noqa: BLE001
                call_usage.validation_errors += 1
                last_exc = exc
                current_prompt = (
                    f"{base_user_prompt}\n\n"
                    f"Previous output failed JSON validation with error: {exc}\n"
                    'Return ONLY valid JSON: {"summary": "...", "salience": 6.0, '
                    '"key_participant_ids": [...], "location_id": null}'
                )

        self.last_usage = call_usage
        self.total_usage.add(call_usage)
        assert last_exc is not None
        raise last_exc
