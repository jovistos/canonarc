"""Shared pytest fixtures and live-LLM gating for CanonArc tests."""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence

import pytest

from canonarc import EntityRecord, InMemoryBackend, SQLiteStore, StorageBackend, World
from canonarc.models import AliasInput, EntityPatch, GraphPatch


def seed_store_entity(
    store: StorageBackend,
    timeline_id: str,
    entity: EntityRecord,
    *,
    aliases: Sequence[str | AliasInput] = (),
    step: int = 0,
) -> None:
    """Seeds one entity directly onto a raw StorageBackend via GraphPatch."""
    store.graph.apply_patch(
        timeline_id,
        step,
        GraphPatch(
            entities=[
                EntityPatch(
                    entity_id=entity.entity_id,
                    canonical_name=entity.canonical_name,
                    kind=entity.kind,
                    base_attributes=dict(entity.base_attributes),
                    state=dict(entity.state),
                    private_state=dict(entity.private_state),
                    add_aliases=list(aliases),
                    caused_by_episode_id=entity.caused_by_episode_id,
                    reason=entity.reason,
                )
            ]
        ),
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Deselect ``live_llm`` tests unless ``-m live_llm`` or ``CANONARC_RUN_LIVE_LLM=1``."""
    markexpr = str(config.option.markexpr or "")
    run_live = os.environ.get("CANONARC_RUN_LIVE_LLM", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    if run_live or "live_llm" in markexpr:
        return
    kept: list[pytest.Item] = []
    deselected: list[pytest.Item] = []
    for item in items:
        if item.get_closest_marker("live_llm") is not None:
            deselected.append(item)
        else:
            kept.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept


@pytest.fixture
def sqlite_world() -> Iterator[World]:
    with World(SQLiteStore(":memory:")) as world:
        yield world


@pytest.fixture
def memory_world() -> Iterator[World]:
    with World(InMemoryBackend()) as world:
        yield world
