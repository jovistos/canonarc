from __future__ import annotations

from ..embedders import Embedder, OfflineNgramEmbedder
from .bank import VoiceBank
from .gate import DIALOGUE_PATTERNS, IngestionGate
from .scoring import (
    CallableVoiceQualityScorer,
    HeuristicVoiceQualityScorer,
    VoiceQualityScorer,
    VoiceScoreResult,
    coerce_voice_score_result,
    score_voice_candidates_batch,
)
from .targets import VoiceTarget, resolve_speaker_voice_targets

__all__ = [
    "DIALOGUE_PATTERNS",
    "CallableVoiceQualityScorer",
    "Embedder",
    "HeuristicVoiceQualityScorer",
    "IngestionGate",
    "OfflineNgramEmbedder",
    "VoiceBank",
    "VoiceQualityScorer",
    "VoiceScoreResult",
    "VoiceTarget",
    "coerce_voice_score_result",
    "resolve_speaker_voice_targets",
    "score_voice_candidates_batch",
]
