"""Small, dependency-free helpers shared inside :mod:`canonarc.analysis`."""

from __future__ import annotations

from collections.abc import Sequence


def dedup_ids(ids: Sequence[str]) -> list[str]:
    """Strips, drops empties/non-strings, and de-duplicates while preserving order."""
    return list(dict.fromkeys(i.strip() for i in ids if isinstance(i, str) and i.strip()))


__all__ = ["dedup_ids"]
