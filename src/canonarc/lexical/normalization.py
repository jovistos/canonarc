"""Canonical entity ID prefix, slug, label, and duplicate-exemption helpers."""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from ..models import ENTITY_KIND_PREFIXES

_prefix_to_kind: dict[str, str] = {}
for _kind_name, _prefix in ENTITY_KIND_PREFIXES.items():
    _prefix_to_kind.setdefault(f"{_prefix}_", _kind_name)
PREFIX_TO_KIND: Mapping[str, str] = MappingProxyType(_prefix_to_kind)

ENTITY_ID_PREFIXES: tuple[str, ...] = (
    *dict.fromkeys(f"{prefix}_" for prefix in ENTITY_KIND_PREFIXES.values()),
    "ent_",
)
LEADING_ARTICLES_RE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)


def infer_entity_kind_from_id(entity_id: str) -> str | None:
    """Infers entity kind from standard ID prefixes (e.g. ``char_`` -> ``character``)."""
    low = entity_id.strip().lower()
    for prefix, kind in PREFIX_TO_KIND.items():
        if low.startswith(prefix):
            return kind
    return None


def normalize_entity_label(text: str) -> str:
    """Lowercases, collapses whitespace/underscores/hyphens, and strips leading English articles."""
    cleaned = re.sub(r"[\s_\-]+", " ", text.strip().lower()).strip()
    return LEADING_ARTICLES_RE.sub("", cleaned).strip()


def strip_entity_id_slug(entity_id: str) -> str:
    """Strips standard ``char_``/``loc_``/``ent_`` prefixes and normalizes the remaining slug."""
    low = entity_id.strip().lower()
    for prefix in ENTITY_ID_PREFIXES:
        if low.startswith(prefix):
            low = low[len(prefix) :]
            break
    return normalize_entity_label(low)


def ignored_duplicate_targets(
    base_attributes: Mapping[str, Any] | None,
) -> set[str]:
    """Extracts explicit ``ignore_duplicate_of`` entity ID exemptions from ``base_attributes``."""
    if not base_attributes:
        return set()
    raw = base_attributes.get("ignore_duplicate_of")
    if isinstance(raw, str) and raw.strip():
        return {raw.strip()}
    if isinstance(raw, (list, tuple, set)):
        return {str(x).strip() for x in raw if str(x).strip()}
    return set()


__all__ = [
    "ENTITY_ID_PREFIXES",
    "LEADING_ARTICLES_RE",
    "PREFIX_TO_KIND",
    "ignored_duplicate_targets",
    "infer_entity_kind_from_id",
    "normalize_entity_label",
    "strip_entity_id_slug",
]
