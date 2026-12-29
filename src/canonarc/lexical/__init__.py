"""Layer-2 lexical mention resolution, proper-noun stem inflections, and fuzzy duplicate guards."""

from __future__ import annotations

from .fuzzy_guard import emit_continuity_warning, find_fuzzy_entity_match
from .inflections import (
    CallableInflectionGenerator,
    InflectionGenerator,
    InflectionRequest,
    coerce_inflection_request,
    find_inflected_name_spans,
    generate_inflections_batch,
    inflected_name_variants,
    parse_batch_inflection_forms,
    parse_inflection_forms,
)
from .normalization import (
    ENTITY_ID_PREFIXES,
    LEADING_ARTICLES_RE,
    PREFIX_TO_KIND,
    ignored_duplicate_targets,
    infer_entity_kind_from_id,
    normalize_entity_label,
    strip_entity_id_slug,
)
from .resolver import DefaultLexicalResolver, MentionResolver
from .stems import build_name_stems
from .suffixes import SHORT_INFLECTION_SUFFIXES, TWO_CHAR_STEM_SUFFIXES, VOWELS

__all__ = [
    "ENTITY_ID_PREFIXES",
    "LEADING_ARTICLES_RE",
    "PREFIX_TO_KIND",
    "SHORT_INFLECTION_SUFFIXES",
    "TWO_CHAR_STEM_SUFFIXES",
    "VOWELS",
    "CallableInflectionGenerator",
    "DefaultLexicalResolver",
    "InflectionGenerator",
    "InflectionRequest",
    "MentionResolver",
    "build_name_stems",
    "coerce_inflection_request",
    "emit_continuity_warning",
    "find_fuzzy_entity_match",
    "find_inflected_name_spans",
    "generate_inflections_batch",
    "ignored_duplicate_targets",
    "infer_entity_kind_from_id",
    "inflected_name_variants",
    "normalize_entity_label",
    "parse_batch_inflection_forms",
    "parse_inflection_forms",
    "strip_entity_id_slug",
]
