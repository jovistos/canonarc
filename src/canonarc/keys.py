from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

_MASKED_PREFIX = "masked:"


def edge_subject_key(source_id: str, target_id: str, relation_type: str = "stance") -> str:
    """Builds the canonical subject_key for a directed graph edge."""
    return f"{source_id}:{relation_type}->{target_id}"


@dataclass(frozen=True, slots=True)
class ParsedAliasKey:
    """Structured representation of a canonical alias subject_key."""

    entity_id: str
    alias: str


@dataclass(frozen=True, slots=True)
class ParsedEdgeKey:
    """Structured representation of a canonical edge subject_key."""

    source_id: str
    relation_type: str
    target_id: str


def parse_edge_subject_key(key: str) -> ParsedEdgeKey | None:
    """Parses ``source:relation->target`` (or legacy ``source->target``) into typed parts."""
    if "->" not in key:
        return None
    left, target_id = key.rsplit("->", 1)
    if not target_id:
        return None
    if ":" in left:
        source_id, relation_type = left.split(":", 1)
    else:
        source_id, relation_type = left, "stance"
    if not source_id:
        return None
    return ParsedEdgeKey(
        source_id=source_id,
        relation_type=relation_type or "stance",
        target_id=target_id,
    )


def alias_subject_key(entity_id: str, alias: str) -> str:
    """Builds the canonical subject_key for an entity alias."""
    return f"{entity_id}:{alias.strip().lower()}"


def parse_alias_subject_key(key: str) -> ParsedAliasKey | None:
    """Parses ``entity_id:alias`` into typed parts."""
    entity_id, sep, alias = key.partition(":")
    if not sep or not entity_id or not alias:
        return None
    return ParsedAliasKey(entity_id=entity_id, alias=alias)


def masked_entity_id(real_entity_id: str) -> str:
    """Builds the synthetic entity_id used for a POV-masked (disguised) entity view."""
    return f"{_MASKED_PREFIX}{real_entity_id}"


def is_masked_entity_id(entity_id: str) -> bool:
    """True when ``entity_id`` is a synthetic POV-masked disguise view id."""
    return entity_id.startswith(_MASKED_PREFIX)


def unmask_entity_id(entity_id: str) -> str:
    """Returns the real entity_id underlying a synthetic POV-masked view id."""
    return entity_id[len(_MASKED_PREFIX):] if is_masked_entity_id(entity_id) else entity_id


def canonical_observer_chain(chain: Sequence[str]) -> str:
    """Serializes an observer_chain into its canonical '>' delimited key."""
    return ">".join(c.strip() for c in chain if isinstance(c, str) and c.strip())


def parse_observer_chain(chain_str: str) -> list[str]:
    """Parses a canonical '>' delimited observer_chain string back into a list of entity IDs."""
    if not chain_str:
        return []
    return [part for part in chain_str.split(">") if part]


__all__ = [
    "ParsedAliasKey",
    "ParsedEdgeKey",
    "alias_subject_key",
    "canonical_observer_chain",
    "edge_subject_key",
    "is_masked_entity_id",
    "masked_entity_id",
    "parse_alias_subject_key",
    "parse_edge_subject_key",
    "parse_observer_chain",
    "unmask_entity_id",
]
