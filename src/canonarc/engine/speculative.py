"""Speculative timeline public module.

The concrete :class:`SpeculativeTimeline` class lives in
:mod:`canonarc.engine.timeline` so ``Timeline.speculate`` can return it with a
precise type without introducing a static import cycle between the two modules.
This module keeps the documented ``canonarc.engine.speculative`` import path.
"""

from __future__ import annotations

from .timeline import SpeculativeTimeline

__all__ = ["SpeculativeTimeline"]
