"""Backward-compatible facade for conversational analysis.

Implementation is split across cohesive modules:

* :mod:`canonarc.analysis.types` — value types and aliases
* :mod:`canonarc.analysis.presence` — presence/absence/cohort queries
* :mod:`canonarc.analysis.recap` — recap & overhearing linking
* :mod:`canonarc.analysis.service` — timeline-bound facade

This module re-exports the original names so existing imports keep working.
"""

from __future__ import annotations

from ._util import dedup_ids as _dedup_ids  # noqa: F401  (re-exported for compatibility)
from .presence import (  # noqa: F401  (private helpers re-exported for compatibility)
    _discover_timeline_step_bounds,
    _resolve_step_presence,
    _validate_presence_source,
    detect_joining_participants,
    detect_recently_joined_participants,
    find_unobserved_episodes,
    get_absence_intervals,
    get_presence_segments,
    get_segment_cohort,
)
from .recap import (  # noqa: F401  (private helpers re-exported for compatibility)
    _LINKER_SYSTEM_PROMPT,
    _invoke_linker_client,
    _parse_linker_payload,
    build_recap_overhearing_prompt,
    link_recap_or_overhearing,
)
from .service import ConversationalAnalysisService
from .types import (
    AbsenceInterval,
    PresenceSegment,
    PresenceSource,
    RecapLinkerClient,
    SegmentCohort,
)

__all__ = [
    "AbsenceInterval",
    "ConversationalAnalysisService",
    "PresenceSegment",
    "PresenceSource",
    "RecapLinkerClient",
    "SegmentCohort",
    "build_recap_overhearing_prompt",
    "detect_joining_participants",
    "detect_recently_joined_participants",
    "find_unobserved_episodes",
    "get_absence_intervals",
    "get_presence_segments",
    "get_segment_cohort",
    "link_recap_or_overhearing",
]
