"""Unified proper-noun stem builder shared across lexical resolution, inflection span matching, and localization QA."""

from __future__ import annotations

from ..text_units import has_cjk
from .suffixes import SHORT_INFLECTION_SUFFIXES, TWO_CHAR_STEM_SUFFIXES, VOWELS


def build_name_stems(
    name: str,
    *,
    max_length: int | None = None,
) -> list[tuple[str, frozenset[str]]]:
    """Builds candidate ``(stem, allowed_suffixes)`` pairs for a single-word proper name.

    Supports vowel-final stem truncation (e.g. ``Ana -> an-``, ``Elena -> elen-``) and
    Slavic fleeting vowels in penultimate position (e.g. ``Petar -> petr-``, ``Mitar -> mitr-``),
    while skipping multi-word phrases and CJK/Hangul scripts.
    """
    phrase = name.strip().casefold()
    n = len(phrase)
    if n < 3 or " " in phrase:
        return []
    if max_length is not None and n > max_length:
        return []
    if has_cjk(phrase):
        return []

    stems: list[tuple[str, frozenset[str]]] = []
    if phrase[-1] in VOWELS:
        stem = phrase[:-1]
        if len(stem) >= 2:
            suffix_set = (
                TWO_CHAR_STEM_SUFFIXES
                if len(stem) <= 2
                else SHORT_INFLECTION_SUFFIXES
            )
            stems.append((stem, suffix_set))
    else:
        stems.append((phrase, SHORT_INFLECTION_SUFFIXES))
        if n >= 5 and phrase[-2] in VOWELS and phrase[-3] not in VOWELS:
            fleeting_stem = phrase[:-2] + phrase[-1]
            if len(fleeting_stem) >= 4:
                stems.append((fleeting_stem, SHORT_INFLECTION_SUFFIXES))
    return stems


__all__ = ["build_name_stems"]
