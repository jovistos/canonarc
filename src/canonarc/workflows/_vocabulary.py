"""Opt-in causal vocabulary registry for Layer 3 extraction.

This module owns the declarative :class:`VocabularyConfig`, the causal
:class:`VocabularySnapshot` harvested from a :class:`TimelineSnapshot`, the terse
``user_prompt`` block renderer, and the deterministic token canonicalizer.

It is deliberately dependency-light and Layer 3 only: state is read exclusively
through :class:`TimelineSnapshot`, never through a store backend.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from ..engine.snapshot import TimelineSnapshot
from ..keys import is_masked_entity_id
from ..policy import GraphPolicy

VocabularyMode = Literal["off", "reuse_or_mint", "fixed"]

_VOCABULARY_MODES: tuple[str, ...] = ("off", "reuse_or_mint", "fixed")

_GLOBAL_STATE_KIND = "*"

VOCABULARY_BLOCK_HEADER = (
    "### Active Vocabulary (reuse existing kinds, relation_types, and state keys "
    "whenever semantically equivalent; mint a new snake_case name ONLY if none fit):"
)

_STATE_KEYS_HEADER = "### Canonical State Keys by Entity Kind:"


def _validate_cap(name: str, value: int | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a non-negative integer or None.")
    if value < 0:
        raise ValueError(f"{name} must be a non-negative integer or None.")


def _normalize_seed_tokens(values: Any, *, field_name: str) -> tuple[str, ...]:
    if isinstance(values, str):
        values = (values,)
    normalized: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            raise ValueError(
                f"{field_name} entries must be strings, got {type(value).__name__}."
            )
        token = value.strip()
        if not token:
            raise ValueError(f"{field_name} entries must be non-empty strings.")
        if token not in seen:
            seen.add(token)
            normalized.append(token)
    return tuple(normalized)


def _normalize_seed_state_keys(
    values: Any,
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    if values is None:
        return ()
    items: Sequence[Any]
    if isinstance(values, Mapping):
        items = list(values.items())
    else:
        items = list(values)

    merged: dict[str, list[str]] = {}
    for item in items:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError(
                "seed_state_keys entries must be (entity_kind, (key, ...)) pairs."
            )
        kind, keys = item
        if not isinstance(kind, str):
            raise ValueError(
                "seed_state_keys entity kinds must be strings, got "
                f"{type(kind).__name__}."
            )
        kind_token = kind.strip()
        if not kind_token:
            raise ValueError("seed_state_keys entity kinds must be non-empty strings.")
        if isinstance(keys, str):
            keys = (keys,)
        normalized_keys = merged.setdefault(kind_token, [])
        for key in keys:
            if not isinstance(key, str):
                raise ValueError(
                    "seed_state_keys entries must be strings, got "
                    f"{type(key).__name__}."
                )
            key_token = key.strip()
            if not key_token:
                raise ValueError(
                    "seed_state_keys entries must be non-empty strings."
                )
            if key_token not in normalized_keys:
                normalized_keys.append(key_token)

    return tuple(
        (kind, tuple(keys)) for kind, keys in sorted(merged.items(), key=lambda kv: kv[0])
    )


@dataclass(frozen=True, slots=True)
class VocabularyConfig:
    """Opt-in causal vocabulary controls for Layer 3 extraction.

    ``mode="off"`` (the default) is a strict no-op: no prompt changes, no schema
    changes, and no extra snapshot edge loads. ``mode="reuse_or_mint"`` renders
    the causal vocabulary block in the dynamic ``user_prompt`` only, preserving a
    byte-for-byte static ``system_prompt``. ``mode="fixed"`` additionally emits
    static JSON-schema ``enum`` constraints from the ``seed_*`` tokens.
    """

    mode: VocabularyMode = "off"
    seed_entity_kinds: tuple[str, ...] = ()
    seed_relation_types: tuple[str, ...] = ()
    seed_episode_predicates: tuple[str, ...] = ()
    seed_state_keys: tuple[tuple[str, tuple[str, ...]], ...] = ()
    include_state_keys: bool = True
    include_episode_predicates: bool = False
    max_entity_kinds: int | None = None
    max_relation_types: int | None = None
    max_state_keys_per_kind: int | None = 20
    normalize_tokens: bool = True

    def __post_init__(self) -> None:
        if self.mode not in _VOCABULARY_MODES:
            raise ValueError(
                f"Unsupported vocabulary mode: {self.mode!r}. "
                f"Expected one of {_VOCABULARY_MODES}."
            )
        _validate_cap("max_entity_kinds", self.max_entity_kinds)
        _validate_cap("max_relation_types", self.max_relation_types)
        _validate_cap("max_state_keys_per_kind", self.max_state_keys_per_kind)

        object.__setattr__(
            self,
            "seed_entity_kinds",
            _normalize_seed_tokens(self.seed_entity_kinds, field_name="seed_entity_kinds"),
        )
        object.__setattr__(
            self,
            "seed_relation_types",
            _normalize_seed_tokens(
                self.seed_relation_types, field_name="seed_relation_types"
            ),
        )
        object.__setattr__(
            self,
            "seed_episode_predicates",
            _normalize_seed_tokens(
                self.seed_episode_predicates, field_name="seed_episode_predicates"
            ),
        )
        object.__setattr__(
            self,
            "seed_state_keys",
            _normalize_seed_state_keys(self.seed_state_keys),
        )

    @property
    def enabled(self) -> bool:
        """True when any vocabulary mode other than ``"off"`` is configured."""
        return self.mode != "off"


@dataclass(frozen=True, slots=True)
class VocabularySnapshot:
    """Causal vocabulary observed at (or before) a single timeline step."""

    entity_kinds: tuple[str, ...] = ()
    relation_types: tuple[str, ...] = ()
    episode_predicates: tuple[str, ...] = ()
    state_keys_by_kind: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Returns a JSON-friendly inspection/debug view of this snapshot."""
        return {
            "entity_kinds": list(self.entity_kinds),
            "relation_types": list(self.relation_types),
            "episode_predicates": list(self.episode_predicates),
            "state_keys_by_kind": {
                kind: list(keys) for kind, keys in self.state_keys_by_kind
            },
        }


def _ordered_tokens(counts: Mapping[str, int]) -> list[str]:
    return [token for token, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]


def _merge_tokens(
    seeds: Sequence[str],
    discovered: Sequence[str],
    cap: int | None,
) -> tuple[str, ...]:
    """Pins seeds at the front and fills the remaining cap by discovered frequency."""
    merged: list[str] = []
    seen: set[str] = set()
    for token in seeds:
        if token not in seen:
            seen.add(token)
            merged.append(token)
    if cap is None:
        for token in discovered:
            if token not in seen:
                seen.add(token)
                merged.append(token)
        return tuple(merged)

    remaining = max(0, cap - len(merged))
    added = 0
    for token in discovered:
        if added >= remaining:
            break
        if token in seen:
            continue
        seen.add(token)
        merged.append(token)
        added += 1
    return tuple(merged)


def _entity_kind_counts(snapshot: TimelineSnapshot) -> dict[str, int]:
    counts: dict[str, int] = {}
    for entity in snapshot.entities:
        if is_masked_entity_id(entity.entity_id):
            continue
        kind = entity.kind.strip() if isinstance(entity.kind, str) else ""
        if kind:
            counts[kind] = counts.get(kind, 0) + 1
    return counts


def _relation_type_counts(snapshot: TimelineSnapshot) -> dict[str, int]:
    counts: dict[str, int] = {}
    for edge in snapshot.edges:
        relation = edge.relation_type.strip() if isinstance(edge.relation_type, str) else ""
        if relation:
            counts[relation] = counts.get(relation, 0) + 1
    return counts


def _episode_predicate_counts(snapshot: TimelineSnapshot) -> dict[str, int]:
    counts: dict[str, int] = {}
    for episode in snapshot.episodes:
        predicate = episode.predicate.strip() if isinstance(episode.predicate, str) else ""
        if predicate:
            counts[predicate] = counts.get(predicate, 0) + 1
    return counts


def _state_key_counts(snapshot: TimelineSnapshot) -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for entity in snapshot.entities:
        if is_masked_entity_id(entity.entity_id):
            continue
        kind = entity.kind.strip() if isinstance(entity.kind, str) else ""
        if not kind:
            continue
        kind_counts = counts.setdefault(kind, {})
        for key in entity.state:
            if isinstance(key, str) and key.strip() and not key.startswith("_"):
                key_token = key.strip()
                kind_counts[key_token] = kind_counts.get(key_token, 0) + 1
    return counts


def extract_vocabulary_from_snapshot(
    snapshot: TimelineSnapshot,
    config: VocabularyConfig,
    *,
    graph: GraphPolicy | None = None,
) -> VocabularySnapshot:
    """Harvests the causally available vocabulary from ``snapshot``.

    Seeds are always pinned first and are never evicted by the soft caps. In
    ``mode="fixed"`` only seeds are returned, so discovered tokens can never
    widen a locked vocabulary. In ``mode="reuse_or_mint"`` discovered tokens are
    ordered deterministically by ``(-usage_count, token_name)``.
    """
    eff_graph = graph
    if eff_graph is None:
        eff_graph = (
            snapshot.policy.graph if snapshot.policy is not None else GraphPolicy()
        )

    harvest_discovered = config.mode == "reuse_or_mint"

    discovered_kinds = (
        _entity_kind_counts(snapshot) if harvest_discovered else {}
    )
    discovered_relations = (
        _relation_type_counts(snapshot)
        if harvest_discovered and eff_graph.has_tier(2)
        else {}
    )
    discovered_predicates = (
        _episode_predicate_counts(snapshot)
        if harvest_discovered
        and config.include_episode_predicates
        and eff_graph.has_tier(6)
        else {}
    )
    discovered_state_keys = (
        _state_key_counts(snapshot)
        if harvest_discovered and config.include_state_keys
        else {}
    )

    entity_kinds = _merge_tokens(
        config.seed_entity_kinds,
        _ordered_tokens(discovered_kinds),
        config.max_entity_kinds,
    )
    relation_types = _merge_tokens(
        config.seed_relation_types if eff_graph.has_tier(2) else (),
        _ordered_tokens(discovered_relations),
        config.max_relation_types,
    )
    episode_predicates = _merge_tokens(
        config.seed_episode_predicates if eff_graph.has_tier(6) else (),
        _ordered_tokens(discovered_predicates),
        None,
    )

    seed_state_map = dict(config.seed_state_keys)
    state_kinds: list[str] = list(seed_state_map.keys())
    state_kinds.extend(kind for kind in sorted(discovered_state_keys) if kind not in seed_state_map)
    state_keys_by_kind: list[tuple[str, tuple[str, ...]]] = []
    for kind in state_kinds:
        discovered = _ordered_tokens(discovered_state_keys.get(kind, {}))
        merged_keys = _merge_tokens(
            seed_state_map.get(kind, ()),
            discovered,
            config.max_state_keys_per_kind,
        )
        if merged_keys:
            state_keys_by_kind.append((kind, merged_keys))

    return VocabularySnapshot(
        entity_kinds=entity_kinds,
        relation_types=relation_types,
        episode_predicates=episode_predicates,
        state_keys_by_kind=tuple(state_keys_by_kind),
    )


def _cap_label(label: str, cap: int | None) -> str:
    return f"{label} (soft cap {cap})" if cap is not None else label


def format_vocabulary_block(
    vocab: VocabularySnapshot,
    config: VocabularyConfig,
    *,
    graph: GraphPolicy | None = None,
) -> tuple[str, str] | None:
    """Renders the terse dynamic vocabulary block for ``user_prompt``.

    Returns ``None`` outside ``mode="reuse_or_mint"`` and when there is no active
    vocabulary to show, so step 1 with empty seeds/snapshot emits no noisy header.
    """
    _ = graph  # Reserved for future tier-aware rendering; keeps the sibling API stable.
    if config.mode != "reuse_or_mint":
        return None

    lines: list[str] = []
    if vocab.entity_kinds:
        lines.append(
            f"- {_cap_label('entity_kinds', config.max_entity_kinds)}: "
            f"{', '.join(vocab.entity_kinds)}"
        )
    if vocab.relation_types:
        lines.append(
            f"- {_cap_label('relation_types', config.max_relation_types)}: "
            f"{', '.join(vocab.relation_types)}"
        )
    if vocab.episode_predicates and (
        config.include_episode_predicates or config.seed_episode_predicates
    ):
        lines.append(f"- episode_predicates: {', '.join(vocab.episode_predicates)}")
    if config.include_state_keys:
        state_lines = [
            f"  - {_GLOBAL_STATE_KIND} (all kinds): {', '.join(keys)}"
            if kind == _GLOBAL_STATE_KIND
            else f"  - {kind}: {', '.join(keys)}"
            for kind, keys in vocab.state_keys_by_kind
            if keys
        ]
        if state_lines:
            lines.append("- state_keys by kind:")
            lines.extend(state_lines)

    if not lines:
        cap_notes: list[str] = []
        if config.max_entity_kinds is not None:
            cap_notes.append(f"entity_kinds<={config.max_entity_kinds}")
        if config.max_relation_types is not None:
            cap_notes.append(f"relation_types<={config.max_relation_types}")
        if not cap_notes:
            return None
        return (
            VOCABULARY_BLOCK_HEADER,
            "- No active vocabulary yet — mint snake_case names, respecting "
            + ", ".join(cap_notes)
            + ".",
        )

    return VOCABULARY_BLOCK_HEADER, "\n".join(lines)


def format_fixed_state_keys_block(
    config: VocabularyConfig,
) -> tuple[str, str] | None:
    """Renders the static ``system_prompt`` state-key note for ``mode="fixed"``.

    Only ``seed_state_keys`` are rendered, so the note is strictly step-invariant
    and cannot break prefix-cache stability (``sys1 == sys2``).
    """
    if config.mode != "fixed" or not config.include_state_keys:
        return None
    lines: list[str] = []
    for kind, keys in config.seed_state_keys:
        if not keys:
            continue
        label = f"{_GLOBAL_STATE_KIND} (all kinds)" if kind == _GLOBAL_STATE_KIND else kind
        lines.append(f"- {label}: {', '.join(keys)}")
    if not lines:
        return None
    return _STATE_KEYS_HEADER, "\n".join(lines)


_SEPARATOR_RE = re.compile(r"[\s\-_]+")
_CAMEL_ACRONYM_RE = re.compile(r"(?<=[A-Z])(?=[A-Z][a-z])")
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_NON_ALNUM_RE = re.compile(r"[^0-9A-Za-z]+")
_REPEATED_UNDERSCORE_RE = re.compile(r"_+")


def _fold_token(value: str) -> str:
    return _SEPARATOR_RE.sub("_", value.strip()).lower()


def _to_snake_case(value: str) -> str:
    text = value.strip()
    text = _CAMEL_ACRONYM_RE.sub("_", text)
    text = _CAMEL_BOUNDARY_RE.sub("_", text)
    text = _NON_ALNUM_RE.sub("_", text)
    text = _REPEATED_UNDERSCORE_RE.sub("_", text).strip("_")
    return text.lower()


def canonicalize_vocabulary_token(raw: str, known: Sequence[str]) -> str:
    """Deterministically canonicalizes a vocabulary token against ``known``.

    1. Exact known match is returned unchanged (preserves custom-cased seeds).
    2. A case/separator-folded match returns the exact canonical known token.
    3. Otherwise CamelCase/spaces/hyphens are converted to lowercase snake_case.
    """
    if raw in known:
        return raw

    folded = _fold_token(raw)
    for token in known:
        if _fold_token(token) == folded:
            return token

    snake = _to_snake_case(raw)
    return snake or folded


__all__ = [
    "VOCABULARY_BLOCK_HEADER",
    "VocabularyConfig",
    "VocabularyMode",
    "VocabularySnapshot",
    "canonicalize_vocabulary_token",
    "extract_vocabulary_from_snapshot",
    "format_fixed_state_keys_block",
    "format_vocabulary_block",
]
