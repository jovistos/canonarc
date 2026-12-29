"""Pure Layer-0 CJK detection, linguistic unit tokenization, and CJK-aware phrase boundaries."""

from __future__ import annotations

import re

# CJK Unified Ideographs, Extension A, Hiragana, Katakana, Hangul Syllables
CJK_CHAR_RE = re.compile(
    r"[\u3040-\u309f\u30a0-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]"
)
TOKEN_UNIT_RE = re.compile(
    r"[\u3040-\u309f\u30a0-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]"
    r"|[^\W\u3040-\u309f\u30a0-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]+"
)


def has_cjk(text: str) -> bool:
    """Returns True when ``text`` contains at least one CJK or Hangul character."""
    return bool(text and CJK_CHAR_RE.search(text))


def tokenize_units(text: str) -> tuple[list[str], bool]:
    """Tokenizes text into linguistic units (CJK characters individually, non-CJK words via ``\\w+``).

    Returns ``(lowercased_units, is_cjk_dominant)``.
    """
    units = [m.lower() for m in TOKEN_UNIT_RE.findall(text)]
    if not units:
        return [], False
    cjk_count = sum(1 for u in units if len(u) == 1 and CJK_CHAR_RE.match(u))
    return units, (cjk_count / len(units)) >= 0.5


def phrase_boundary_regex(phrase: str) -> str:
    """Builds a Unicode word-boundary regex string that relaxes boundaries at CJK edges."""
    clean = phrase.strip()
    if not clean:
        return ""
    prefix = "" if CJK_CHAR_RE.match(clean[0]) else r"(?<!\w)"
    suffix = "" if CJK_CHAR_RE.match(clean[-1]) else r"(?!\w)"
    return rf"{prefix}{re.escape(clean)}{suffix}"


def phrase_boundary_pattern(
    phrase: str,
    *,
    flags: int = re.IGNORECASE,
) -> re.Pattern[str]:
    """Compiles a Unicode + CJK-aware whole-phrase regex pattern."""
    return re.compile(phrase_boundary_regex(phrase), flags)


__all__ = [
    "CJK_CHAR_RE",
    "TOKEN_UNIT_RE",
    "has_cjk",
    "phrase_boundary_pattern",
    "phrase_boundary_regex",
    "tokenize_units",
]
