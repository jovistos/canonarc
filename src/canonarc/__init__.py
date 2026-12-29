"""CanonArc: temporal, branching, epistemic world-state engine for narrative and agentic AI.

The package root exposes the core Layer 0-2 entrypoints. Layer 3 toolkits live in their
cohesive subpackages (``canonarc.verify``, ``canonarc.bible``, ``canonarc.tom``,
``canonarc.presets``, ``canonarc.workflows``).
"""

from __future__ import annotations

__version__ = "0.5.0"

from .engine import (
    POVSpec,
    RetrievalQuery,
    SnapshotOverlay,
    SpeculativeTimeline,
    StepCoordinates,
    StepTransaction,
    TextProcessor,
    Timeline,
    TimelineSnapshot,
    World,
    WorldPlugins,
    WorldPolicy,
)
from .epistemics import PrefixSupport, PrefixSupportTrace
from .hooks import EngineHooks
from .models import (
    AliasRecord,
    CommitmentRecord,
    CommitmentStatus,
    CommitResult,
    DirectedEdgeRecord,
    EntityRecord,
    EpisodeEpistemicMeta,
    EpisodeInput,
    EpisodeRecord,
    EpistemicUpdate,
    FuzzyEntityMatch,
    ResolvedBelief,
    StepContext,
    StepDelta,
    VerificationDimension,
    VerificationExportFormat,
    VerificationIssue,
    VerificationScorecard,
    VerificationSeverity,
    VoiceExemplar,
)
from .observability import ObservabilityPolicy
from .policy import VerificationPolicy
from .store import InMemoryBackend, SQLiteStore, StorageBackend

__all__ = [
    "AliasRecord",
    "CommitResult",
    "CommitmentRecord",
    "CommitmentStatus",
    "DirectedEdgeRecord",
    "EngineHooks",
    "EntityRecord",
    "EpisodeEpistemicMeta",
    "EpisodeInput",
    "EpisodeRecord",
    "EpistemicUpdate",
    "FuzzyEntityMatch",
    "InMemoryBackend",
    "ObservabilityPolicy",
    "POVSpec",
    "PrefixSupport",
    "PrefixSupportTrace",
    "ResolvedBelief",
    "RetrievalQuery",
    "SQLiteStore",
    "SnapshotOverlay",
    "SpeculativeTimeline",
    "StepContext",
    "StepCoordinates",
    "StepDelta",
    "StepTransaction",
    "StorageBackend",
    "TextProcessor",
    "Timeline",
    "TimelineSnapshot",
    "VerificationDimension",
    "VerificationExportFormat",
    "VerificationIssue",
    "VerificationPolicy",
    "VerificationScorecard",
    "VerificationSeverity",
    "VoiceExemplar",
    "World",
    "WorldPlugins",
    "WorldPolicy",
    "__version__",
]
