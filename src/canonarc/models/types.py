from __future__ import annotations

from typing import Literal

EpistemicScope = Literal["chain", "group", "public"]
EpistemicStatus = Literal["active", "forgotten", "suppressed"]
EpistemicSource = Literal["perception", "testimony", "inference", "memory", "imagination", "narration"]
EpistemicRepresentation = Literal["explicit", "implicit"]
TruthStatus = Literal["aligned", "stale", "deceived", "false", "unknown"]
TargetType = Literal["entity", "edge", "alias", "episode"]
RecapCompleteness = Literal["full", "partial"]

ENTITY_KIND_PREFIXES: dict[str, str] = {
    "character": "char",
    "location": "loc",
    "artifact": "item",
    "item": "item",
    "faction": "fac",
    "organization": "org",
    "term": "term",
}

ENTITY_KIND_HEADINGS: dict[str, str] = {
    "character": "Characters",
    "location": "Locations",
    "faction": "Factions",
    "organization": "Organizations",
    "artifact": "Artifacts",
    "item": "Items",
    "term": "Terms & Glossary",
    "terminology": "Terminology",
}
