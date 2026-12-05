from __future__ import annotations

from pydantic import BaseModel, Field


class DialogueCandidate(BaseModel):
    """Candidate dialogue span extracted deterministically."""

    candidate_id: str
    text: str
    source_text: str = ""
    word_count: int
    distinctiveness_score: float
    lexical_diversity: float
    speaker_id: str | None = None
    addressee_id: str | None = None
    speaker_surface: str | None = None

    def to_voice_exemplar(
        self,
        *,
        step: int,
        speaker_id: str | None = None,
        addressee_id: str | None = None,
        metadata: dict[str, str] | None = None,
        quality_score: float = 10.0,
        timeline_id: str = "main",
    ) -> VoiceExemplar:
        """Converts this candidate into a VoiceExemplar ready for index_voice_exemplars()."""
        resolved_speaker = speaker_id or self.speaker_id
        if not resolved_speaker:
            raise ValueError(
                "Cannot convert DialogueCandidate to VoiceExemplar without speaker_id."
            )
        resolved_addressee = addressee_id if addressee_id is not None else self.addressee_id
        return VoiceExemplar(
            timeline_id=timeline_id,
            step=step,
            speaker_id=resolved_speaker,
            addressee_id=resolved_addressee,
            text=self.text,
            source_text=self.source_text,
            metadata=dict(metadata) if metadata else {},
            quality_score=quality_score,
            distinctiveness_score=self.distinctiveness_score,
        )


class VoiceExemplar(BaseModel):
    """Empirical dialogue exemplar stored in the Tier 5 Voice Bank."""

    exemplar_id: str = ""
    timeline_id: str = "main"
    step: int
    speaker_id: str
    addressee_id: str | None = None
    text: str
    source_text: str = ""
    metadata: dict[str, str] = Field(
        default_factory=dict,
        description="e.g. {'register': 'ti', 'tone': 'angry'}",
    )
    quality_score: float = Field(default=10.0, ge=0.0, le=10.0)
    distinctiveness_score: float = 0.0
    match_score: float = 0.0
