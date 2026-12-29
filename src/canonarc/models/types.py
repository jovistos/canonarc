from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal

EpistemicScope = Literal["chain", "group", "public"]
EpistemicStatus = Literal["active", "forgotten", "suppressed"]
EpistemicSource = Literal["perception", "testimony", "inference", "memory", "imagination", "narration"]
EpistemicRepresentation = Literal["explicit", "implicit"]
TruthStatus = Literal["aligned", "stale", "deceived", "false", "unknown"]
TargetType = Literal["entity", "edge", "alias", "episode"]
RecapCompleteness = Literal["full", "partial"]

ENTITY_KIND_PREFIXES: Mapping[str, str] = MappingProxyType(
    {
        "character": "char",
        "location": "loc",
        "artifact": "item",
        "item": "item",
        "faction": "fac",
        "organization": "org",
        "term": "term",
    }
)

ENTITY_KIND_HEADINGS: Mapping[str, str] = MappingProxyType(
    {
        "character": "Characters",
        "location": "Locations",
        "faction": "Factions",
        "organization": "Organizations",
        "artifact": "Artifacts",
        "item": "Items",
        "term": "Terms & Glossary",
        "terminology": "Terminology",
    }
)
