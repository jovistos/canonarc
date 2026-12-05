from __future__ import annotations

_VOWELS: frozenset[str] = frozenset("aeiouáéíóúàèìòùäëïöüâêîôûāēīōū")

# Conservative inflectional & possessive suffix inventory for 2-char stems (e.g. Ana -> an + i/e/om/in/ina)
_TWO_CHAR_STEM_SUFFIXES: frozenset[str] = frozenset(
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

# Inflectional & possessive suffix inventory for 3-6 char stems (Slavic, Germanic, Romance, Uralic)
_SHORT_INFLECTION_SUFFIXES: frozenset[str] = _TWO_CHAR_STEM_SUFFIXES | frozenset(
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
