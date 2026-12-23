"""Theory-of-Mind Layer 3 toolkit.

Domain-general primitives for conversational presence/absence analysis, recap
and overhearing linking, exact finite constraint-space inference, POV-grounded
abductive goal inversion, and commitment/facade contradiction detection.
"""

from __future__ import annotations

from ..models import (
    CommitmentPolarity,
    CommitmentRecord,
    ContradictionRecord,
    ObservedBehavior,
)
from .commitments import (
    ContradictionDetector,
    detect_contradictions,
    find_intervening_episode_ids,
)
from .constraints import (
    ConstraintSpace,
    BeliefSpace,
    JointAssignmentSpace,
    SubsetCountConstraint,
    revise_edge_credence,
)
from .goals import GoalInferenceClient, GoalInferenceResult, infer_actor_goals
from .presence import (
    detect_joining_participants,
    detect_recently_joined_participants,
    find_unobserved_episodes,
    get_absence_intervals,
    get_presence_segments,
    get_segment_cohort,
)
from .recap import build_recap_overhearing_prompt, link_recap_or_overhearing
from .service import ToMService
from .types import (
    AbsenceInterval,
    PresenceSegment,
    PresenceSource,
    RecapLinkerClient,
    SegmentCohort,
)

__all__ = [
    "AbsenceInterval",
    "CommitmentPolarity",
    "BeliefSpace",
    "CommitmentRecord",
    "ConstraintSpace",
    "ContradictionDetector",
    "ContradictionRecord",
    "GoalInferenceClient",
    "GoalInferenceResult",
    "JointAssignmentSpace",
    "ObservedBehavior",
    "PresenceSegment",
    "PresenceSource",
    "RecapLinkerClient",
    "SegmentCohort",
    "SubsetCountConstraint",
    "ToMService",
    "build_recap_overhearing_prompt",
    "detect_contradictions",
    "detect_joining_participants",
    "detect_recently_joined_participants",
    "find_intervening_episode_ids",
    "find_unobserved_episodes",
    "get_absence_intervals",
    "get_presence_segments",
    "get_segment_cohort",
    "infer_actor_goals",
    "link_recap_or_overhearing",
    "revise_edge_credence",
]
