from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from ...models import (
    AliasInput,
    AliasRecord,
    EntityInput,
    EntityMergeReport,
)
from ..merging import merge_entities_impl
from ..runtime import EngineContext
from ..seeding import (
    expand_entity_inflections_impl,
    register_entity_impl,
    seed_entities_impl,
)


class EntityService:
    """Timeline-bound Tier 1 entity seeding, inflection expansion, and entity merging."""

    def __init__(self, runtime: EngineContext, timeline_id: str) -> None:
        self._runtime = runtime
        self._timeline_id = timeline_id

    def register(
        self,
        entity: EntityInput,
        *,
        aliases: Sequence[str | AliasInput] = (),
        step: int = 0,
        target_lang: str | None = None,
        auto_inflect: bool = True,
    ) -> None:
        register_entity_impl(
            self._runtime,
            self._timeline_id,
            entity,
            aliases=aliases,
            step=step,
            target_lang=target_lang,
            auto_inflect=auto_inflect,
        )

    def seed(
        self,
        entities: Sequence[EntityInput],
        *,
        step: int = 0,
        target_lang: str | None = None,
        auto_inflect: bool = True,
        batch_size: int = 25,
        apply_fuzzy_guard: bool = True,
    ) -> None:
        seed_entities_impl(
            self._runtime,
            self._timeline_id,
            entities,
            step=step,
            target_lang=target_lang,
            auto_inflect=auto_inflect,
            batch_size=batch_size,
            apply_fuzzy_guard=apply_fuzzy_guard,
        )

    def expand_inflections(
        self,
        entity_id: str,
        *,
        target_lang: str | None = None,
        step: int | None = None,
    ) -> list[AliasRecord]:
        return expand_entity_inflections_impl(
            self._runtime,
            self._timeline_id,
            entity_id,
            target_lang=target_lang,
            step=step,
        )

    def merge(
        self,
        duplicate_id: str,
        canonical_id: str,
        *,
        step: int | None = None,
        merge_attributes: bool = True,
        migrate_edges: bool = True,
        migrate_voice: bool = True,
        migrate_episodes: bool = True,
        conflict_strategy: Literal["canonical_wins", "duplicate_wins"] = "canonical_wins",
        allow_kind_mismatch: bool = False,
        reason: str | None = None,
        dry_run: bool = False,
    ) -> EntityMergeReport:
        report = merge_entities_impl(
            self._runtime,
            self._timeline_id,
            duplicate_id,
            canonical_id,
            step=step,
            merge_attributes=merge_attributes,
            migrate_edges=migrate_edges,
            migrate_voice=migrate_voice,
            migrate_episodes=migrate_episodes,
            conflict_strategy=conflict_strategy,
            allow_kind_mismatch=allow_kind_mismatch,
            reason=reason,
            dry_run=dry_run,
        )
        if not dry_run:
            for hook in self._runtime.hooks:
                hook.on_entities_merged(report)
        return report


__all__ = ["EntityService"]
