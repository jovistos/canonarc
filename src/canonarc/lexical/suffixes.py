"""Morphological vowel and suffix inventories for Slavic, Romance, Germanic, and Uralic proper nouns."""

from __future__ import annotations

VOWELS: frozenset[str] = frozenset("aeiouáéíóúàèìòùäëïöüâêîôûāēīōū")

TWO_CHAR_STEM_SUFFIXES: frozenset[str] = frozenset(
    {
        "a",
        "e",
        "i",
        "o",
        "u",
        "om",
        "em",
        "oj",
        "ej",
        "in",
        "ina",
        "ino",
        "ine",
        "inu",
        "ov",
        "ova",
        "ovo",
        "ove",
        "ovu",
        "ev",
        "eva",
        "evo",
        "eve",
        "evu",
    }
)

SHORT_INFLECTION_SUFFIXES: frozenset[str] = TWO_CHAR_STEM_SUFFIXES | frozenset(
    {
        "y",
        "s",
        "n",
        "im",
        "am",
        "um",
        "aj",
        "ih",
        "ah",
        "uh",
        "an",
        "en",
        "oy",
        "ey",
        "ou",
        "au",
        "iu",
        "ia",
        "ie",
        "io",
        "owi",
        "iem",
        "ami",
        "ach",
        "ego",
        "emu",
        "ych",
        "ymi",
    }
)

__all__ = [
    "SHORT_INFLECTION_SUFFIXES",
    "TWO_CHAR_STEM_SUFFIXES",
    "VOWELS",
]
