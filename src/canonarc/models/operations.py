from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from .episodes import EpisodeRecord
from .voice import VoiceExemplar


class StepCheckpoint(BaseModel):
    """Recorded proof that a discrete step was committed on a timeline."""

    timeline_id: str = "main"
    step: int
    content_hash: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ResumePlan(BaseModel):
    """Structured resume and invalidation plan produced by Timeline.checkpoints.plan_resume."""

    timeline_id: str = "main"
    causal: bool = True
    reusable_steps: list[int] = Field(default_factory=list)
    pending_steps: list[int] = Field(default_factory=list)
    missing_steps: list[int] = Field(default_factory=list)
    stale_steps: list[int] = Field(default_factory=list)
    invalidated_steps: list[int] = Field(default_factory=list)
    orphaned_steps: list[int] = Field(default_factory=list)
    first_stale_step: int | None = None
    rollback_to_step: int | None = None
    fork_conflict_step: int | None = None
    rollback_applied: bool = False
    deleted_rows: int = 0

    @property
    def steps_to_purge(self) -> list[int]:
        """Sorted union of stale, causally invalidated, and orphaned steps whose external outputs should be purged."""
        return sorted(set(self.stale_steps) | set(self.invalidated_steps) | set(self.orphaned_steps))

    @property
    def is_up_to_date(self) -> bool:
        """True when all planned steps are reusable and no rollback or purge is pending."""
        return not self.pending_steps and self.rollback_to_step is None and not self.orphaned_steps

    @property
    def needs_rollback(self) -> bool:
        """True when a database rollback or targeted step purge is required and has not yet been applied."""
        if self.rollback_applied:
            return False
        if self.causal:
            return self.rollback_to_step is not None
        return bool(self.stale_steps or self.orphaned_steps)


class CommitResult(BaseModel):
    """Structured return value of a committed step."""

    timeline_id: str
    step: int
    episodes: list[EpisodeRecord] = Field(default_factory=list)
    exemplars: list[VoiceExemplar] = Field(default_factory=list)
    checkpoint: StepCheckpoint | None = None


class ContinuityWarning(UserWarning):
    """Warning emitted when a continuity guard detects a near-duplicate or ambiguous entity."""


class FuzzyEntityMatch(BaseModel):
    """Structured record of a near-duplicate entity guard hit during normalization or registration."""

    raw_entity_id: str
    raw_name: str | None = None
    matched_entity_id: str
    matched_name: str
    matched_on: str
    edit_distance: int
    action: Literal["canonicalized", "warned", "ambiguous"]
    alias_recorded: str | None = None
    ambiguous_candidates: list[str] = Field(default_factory=list)


class EntityMergeReport(BaseModel):
    """Structured summary of an atomic entity merge operation."""

    timeline_id: str
    step: int
    duplicate_id: str
    canonical_id: str
    dry_run: bool = False
    aliases_added: list[str] = Field(default_factory=list)
    aliases_tombstoned: list[str] = Field(default_factory=list)
    base_attributes_merged: list[str] = Field(default_factory=list)
    state_keys_merged: list[str] = Field(default_factory=list)
    edges_migrated: list[str] = Field(default_factory=list)
    edges_merged_on_collision: list[str] = Field(default_factory=list)
    edges_tombstoned: list[str] = Field(default_factory=list)
    self_loops_dropped: list[str] = Field(default_factory=list)
    location_refs_updated: list[str] = Field(default_factory=list)
    voice_exemplars_migrated: int = 0
    episodes_migrated: int = 0
    epistemics_migrated: int = 0
    warnings: list[str] = Field(default_factory=list)

    def summary(self) -> str:
        prefix = "[DRY RUN] " if self.dry_run else ""
        lines = [
            (
                f"{prefix}Merged '{self.duplicate_id}' -> '{self.canonical_id}' "
                f"(timeline={self.timeline_id}, step={self.step})"
            ),
            f"  Aliases promoted: {len(self.aliases_added)}, tombstoned: {len(self.aliases_tombstoned)}",
            f"  Attributes merged: {len(self.base_attributes_merged)}, state keys merged: {len(self.state_keys_merged)}",
            (
                f"  Edges migrated: {len(self.edges_migrated)}, merged on collision: {len(self.edges_merged_on_collision)}, "
                f"tombstoned: {len(self.edges_tombstoned)}, self-loops dropped: {len(self.self_loops_dropped)}"
            ),
        ]
        if self.location_refs_updated:
            lines.append(f"  Location refs updated: {len(self.location_refs_updated)}")
        if self.voice_exemplars_migrated or self.episodes_migrated or self.epistemics_migrated:
            lines.append(
                f"  Voice exemplars migrated: {self.voice_exemplars_migrated}, "
                f"episodes migrated: {self.episodes_migrated}, "
                f"epistemics migrated: {self.epistemics_migrated}"
            )
        if self.warnings:
            lines.append("  Warnings:")
            for w in self.warnings:
                lines.append(f"    - {w}")
        return "\n".join(lines)
