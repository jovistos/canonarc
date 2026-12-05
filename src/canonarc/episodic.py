from __future__ import annotations

import inspect
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Protocol

import numpy as np

from .embedders import Embedder, OfflineNgramEmbedder, cosine_similarity
from .models import EpisodeRecord, ProjectedEpisode
from .policy import DEFAULT_EPISODIC_POLICY, EpisodicScoringPolicy

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
_THINK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL)


def _strip_json_fences(raw: str) -> str:
    """Removes reasoning blocks and markdown code fences from a model response."""
    stripped = _THINK_RE.sub("", raw).strip()
    match = _FENCE_RE.search(stripped)
    if match:
        return match.group(1).strip()
    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace and not stripped.startswith("{"):
        return stripped[first_brace : last_brace + 1].strip()
    return stripped


class EpisodeRanker(Protocol):
    """Protocol for pluggable Tier 6 episodic memory ranking.

    Rankers receive only :class:`ProjectedEpisode` candidates: POV redaction has
    already been applied, so custom implementations cannot accidentally leak
    ground-truth summaries, locations, or embeddings.
    """

    def rank_episodes(
        self,
        *,
        current_step: int,
        query_text: str,
        candidates: Sequence[ProjectedEpisode],
        scene_entity_ids: set[str],
        pinned_episode_ids: set[str] | None = None,
        policy: EpisodicScoringPolicy = DEFAULT_EPISODIC_POLICY,
        top_k: int = 5,
    ) -> list[EpisodeRecord]: ...


class DefaultEpisodeRanker:
    """Hybrid 4-signal Tier 6 episodic memory scorer over pre-projected candidates:
    1. Causal provenance pinning (why an active entity/edge is in its current state)
    2. Entity / Location / Artifact cue overlap (with dyadic co-occurrence boost)
    3. Semantic cue similarity over the already-redacted summary/embedding
    4. Salience-modulated recency decay anchored at witnessed/reported step
    """

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder: Embedder = embedder or OfflineNgramEmbedder()

    def rank_episodes(
        self,
        *,
        current_step: int,
        query_text: str,
        candidates: Sequence[ProjectedEpisode],
        scene_entity_ids: set[str],
        pinned_episode_ids: set[str] | None = None,
        policy: EpisodicScoringPolicy = DEFAULT_EPISODIC_POLICY,
        top_k: int = 5,
    ) -> list[EpisodeRecord]:
        if not candidates or top_k <= 0:
            return []

        q_vec = self.embedder.embed_text(query_text) if query_text else None
        q_norm = float(np.linalg.norm(q_vec)) if q_vec is not None else 0.0
        pinned = pinned_episode_ids or set()

        scored: list[tuple[float, int, int, EpisodeRecord]] = []

        for cand in candidates:
            ep = cand.episode

            # 1. Causal provenance pin
            provenance_bonus = (
                policy.provenance_bonus if (ep.episode_id and ep.episode_id in pinned) else 0.0
            )

            # 2. Entity / Location / Artifact overlap
            ep_entities = set(ep.participants.keys()) | set(ep.witnesses)
            overlap = scene_entity_ids & ep_entities
            if len(overlap) >= 2:
                overlap_score = policy.multi_entity_overlap_score
            elif len(overlap) == 1:
                overlap_score = policy.single_entity_overlap_score
            else:
                overlap_score = 0.0

            location_bonus = (
                policy.location_bonus
                if (
                    not cand.suppress_location_bonus
                    and ep.location_id
                    and ep.location_id in scene_entity_ids
                )
                else 0.0
            )

            # 3. Semantic cue similarity (0% ground-truth leakage: embedding/summary are projected)
            if q_vec is not None and q_norm > 1e-6:
                sim = cosine_similarity(
                    self.embedder, q_vec, q_norm, cand.embedding, ep.summary
                )
                semantic_score = policy.semantic_weight * max(0.0, sim)
            else:
                semantic_score = 0.0

            # 4. Salience & Salience-Modulated Recency Decay
            salience_norm = max(0.0, min(1.0, ep.salience / 10.0))
            salience_score = policy.salience_weight * salience_norm

            delta_steps = max(0, current_step - cand.recency_anchor_step)
            decay_rate = policy.base_decay_rate * (
                1.0 - policy.salience_decay_resistance * salience_norm
            )
            recency_score = policy.recency_weight * math.exp(-decay_rate * delta_steps)

            total_score = (
                provenance_bonus
                + overlap_score
                + location_bonus
                + semantic_score
                + salience_score
                + recency_score
            )
            ep_copy = ep.model_copy()
            ep_copy.match_score = round(total_score, 4)
            scored.append((total_score, ep.step, ep.seq, ep_copy))

        scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        return [item[3] for item in scored[:top_k]]


# --- Tier 6 Episode Consolidation ---

@dataclass(frozen=True)
class ConsolidationSummary:
    """Structured output produced by an EpisodeConsolidator."""

    summary: str
    salience: float | None = None
    key_participant_ids: tuple[str, ...] = ()
    location_id: str | None = None


_EMPTY_ENTITY_NAMES: Mapping[str, str] = MappingProxyType({})


class EpisodeConsolidator(Protocol):
    """Protocol for summarizing a batch of Tier 6 episodes into a single compacted episode."""

    def summarize_episodes(
        self,
        episodes: Sequence[EpisodeRecord],
        *,
        entity_names: Mapping[str, str] = ...,
        chapter_id: str | None = None,
    ) -> ConsolidationSummary: ...


def _parse_consolidation_summary(
    raw: ConsolidationSummary | Mapping[str, Any] | str,
    episodes: Sequence[EpisodeRecord],
    *,
    min_salience: float = 4.5,
    max_salience: float = 7.5,
    strict_json: bool = False,
) -> ConsolidationSummary:
    """Validates and normalizes a consolidator response against the source episodes."""
    if isinstance(raw, ConsolidationSummary):
        summary_text = raw.summary.strip()
        if not summary_text:
            raise ValueError("ConsolidationSummary.summary must be non-empty.")
        clamped_salience = (
            max(min_salience, min(max_salience, float(raw.salience)))
            if raw.salience is not None
            else None
        )
        return ConsolidationSummary(
            summary=summary_text,
            salience=clamped_salience,
            key_participant_ids=tuple(raw.key_participant_ids),
            location_id=raw.location_id,
        )

    parsed: Any = raw
    if isinstance(raw, str):
        cleaned = _strip_json_fences(raw).strip()
        if not cleaned:
            raise ValueError("Consolidation response was empty.")
        if cleaned.startswith("{") or strict_json:
            parsed = json.loads(cleaned)
        else:
            # Plain-text summary fallback when a callable returns raw prose
            return ConsolidationSummary(summary=cleaned)

    if not isinstance(parsed, Mapping):
        raise ValueError(f"Unsupported consolidation response type: {type(parsed).__name__}")

    summary_val = parsed.get("summary")
    if not isinstance(summary_val, str) or not summary_val.strip():
        raise ValueError("Consolidation JSON must contain a non-empty 'summary' string.")
    summary_text = summary_val.strip()

    salience_val: float | None = None
    raw_salience = parsed.get("salience")
    if raw_salience is not None:
        try:
            salience_val = max(min_salience, min(max_salience, float(raw_salience)))
        except (TypeError, ValueError):
            salience_val = None

    valid_entities: set[str] = set()
    valid_locations: set[str] = set()
    for ep in episodes:
        valid_entities.update(ep.participants.keys())
        valid_entities.update(ep.witnesses)
        if ep.location_id:
            valid_locations.add(ep.location_id)

    key_participants: list[str] = []
    seen_parts: set[str] = set()
    raw_parts = parsed.get("key_participant_ids") or parsed.get("participants") or []
    if isinstance(raw_parts, (list, tuple)):
        for item in raw_parts:
            if isinstance(item, str):
                eid = item.strip()
                if eid and eid in valid_entities and eid not in seen_parts:
                    seen_parts.add(eid)
                    key_participants.append(eid)

    location_id: str | None = None
    raw_loc = parsed.get("location_id")
    if isinstance(raw_loc, str):
        loc_clean = raw_loc.strip()
        if loc_clean and (not valid_locations or loc_clean in valid_locations):
            location_id = loc_clean

    return ConsolidationSummary(
        summary=summary_text,
        salience=salience_val,
        key_participant_ids=tuple(key_participants),
        location_id=location_id,
    )


class CallableEpisodeConsolidator:
    """Adapter turning any Python callable into an EpisodeConsolidator."""

    def __init__(
        self,
        fn: Callable[..., ConsolidationSummary | Mapping[str, Any] | str],
        *,
        min_salience: float = 4.5,
        max_salience: float = 7.5,
    ) -> None:
        self.fn = fn
        self.min_salience = float(min_salience)
        self.max_salience = float(max_salience)
        try:
            self._params = tuple(inspect.signature(fn).parameters.values())
        except (TypeError, ValueError):
            self._params = ()

    def summarize_episodes(
        self,
        episodes: Sequence[EpisodeRecord],
        *,
        entity_names: Mapping[str, str] = _EMPTY_ENTITY_NAMES,
        chapter_id: str | None = None,
    ) -> ConsolidationSummary:
        if not episodes:
            raise ValueError("Cannot consolidate an empty sequence of episodes.")
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in self._params)
        kw_names = {
            p.name
            for p in self._params
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        kwargs: dict[str, Any] = {}
        if accepts_var_kw or "entity_names" in kw_names:
            kwargs["entity_names"] = dict(entity_names) if isinstance(entity_names, Mapping) else {}
        if accepts_var_kw or "chapter_id" in kw_names:
            kwargs["chapter_id"] = chapter_id
        raw = self.fn(episodes, **kwargs)
        return _parse_consolidation_summary(
            raw,
            episodes,
            min_salience=self.min_salience,
            max_salience=self.max_salience,
        )


class HeuristicEpisodeConsolidator:
    """Zero-LLM deterministic episode consolidator for offline runs and tests."""

    def __init__(
        self,
        *,
        max_chars: int = 600,
        default_salience: float = 6.0,
        max_participants: int = 5,
    ) -> None:
        self.max_chars = max(80, int(max_chars))
        self.default_salience = float(default_salience)
        self.max_participants = max(1, int(max_participants))

    def summarize_episodes(
        self,
        episodes: Sequence[EpisodeRecord],
        *,
        entity_names: Mapping[str, str] = _EMPTY_ENTITY_NAMES,
        chapter_id: str | None = None,
    ) -> ConsolidationSummary:
        if not episodes:
            raise ValueError("Cannot consolidate an empty sequence of episodes.")

        seen_summaries: set[str] = set()
        snippets: list[str] = []
        participant_counts: Counter[str] = Counter()
        location_counts: Counter[str] = Counter()

        for ep in episodes:
            clean = " ".join(ep.summary.strip().split())
            if clean and clean.lower() not in seen_summaries:
                seen_summaries.add(clean.lower())
                snippets.append(clean.rstrip(".") + ".")
            for eid in ep.participants:
                participant_counts[eid] += 1
            if ep.location_id:
                location_counts[ep.location_id] += 1

        prefix = f"[{chapter_id}] " if chapter_id else ""
        joined = prefix + " ".join(snippets)
        if len(joined) > self.max_chars:
            joined = joined[: self.max_chars - 3].rstrip() + "..."

        top_participants = tuple(
            eid for eid, _ in participant_counts.most_common(self.max_participants)
        )
        top_location = location_counts.most_common(1)[0][0] if location_counts else None
        return ConsolidationSummary(
            summary=joined,
            salience=self.default_salience,
            key_participant_ids=top_participants,
            location_id=top_location,
        )

__all__ = [
    "CallableEpisodeConsolidator",
    "ConsolidationSummary",
    "DefaultEpisodeRanker",
    "EpisodeConsolidator",
    "EpisodeRanker",
    "HeuristicEpisodeConsolidator",
]
