from __future__ import annotations

import ast
import threading
from pathlib import Path
from typing import Any, Literal

from tests.conftest import seed_store_entity as register_entity

from canonarc import EntityRecord, EpisodeInput, EpisodeRecord, StepDelta, World, WorldPlugins
from canonarc.epistemics import CoLocationObservabilityPolicy
from canonarc.extractors import (
    CachedDeltaExtractor,
    CallableExtractor,
    TokenUsage,
    UsageCollector,
)
from canonarc.models import EdgePatch, EntityPatch, EpistemicUpdate, GraphPatch
from canonarc.observability import ExplicitWitnessPolicy
from canonarc.store import EpisodeQuery, ObserverFilter, SQLiteStore
from canonarc.store.protocols import GraphRepo

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PACKAGE_ROOT = _REPO_ROOT / "src" / "canonarc"

# ---------------------------------------------------------------------------
# 4A: GraphRepo is a narrow, backend-agnostic apply_patch boundary
# ---------------------------------------------------------------------------


def test_apply_patch_is_the_only_graph_mutation_contract() -> None:
    store = SQLiteStore(":memory:")
    register_entity(store, 
        "main",
        EntityRecord(entity_id="char_alice", canonical_name="Alice", state={"mood": "calm"}),
        step=0,
    )
    register_entity(store, 
        "main",
        EntityRecord(entity_id="char_bob", canonical_name="Bob"),
        step=0,
    )

    patch = GraphPatch(
        entities=[EntityPatch(entity_id="char_alice", state={"mood": "furious"})],
        edges=[
            EdgePatch(
                source_id="char_alice",
                target_id="char_bob",
                state={"trust": 1},
            )
        ],
    )
    assert not patch.is_empty

    store.graph.apply_patch("main", 3, patch)

    alice = store.graph.get_entity("main", "char_alice", cutoff_step=3)
    assert alice is not None
    assert alice.state == {"mood": "furious"}
    edge = store.graph.get_edge("main", "char_alice", "char_bob", cutoff_step=3)
    assert edge is not None
    assert edge.state == {"trust": 1}

    # Empty patches are valid and write nothing.
    store.graph.apply_patch("main", 4, GraphPatch())
    empty_patch = StepDelta(episodes=[EpisodeInput(summary="episode-only write")]).to_graph_patch()
    assert empty_patch.is_empty
    store.graph.apply_patch("main", 4, empty_patch)

    assert hasattr(GraphRepo, "apply_patch")
    assert not hasattr(GraphRepo, "apply_graph_delta")
    store.close()


def test_store_layer_never_imports_step_delta() -> None:
    offenders: list[str] = []
    for path in sorted((_PACKAGE_ROOT / "store").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.ImportFrom, ast.Import)):
                imported.update(alias.name for alias in node.names)
        if "StepDelta" in imported or "StepDelta" in source:
            offenders.append(str(path.relative_to(_REPO_ROOT)))
    assert offenders == []


# ---------------------------------------------------------------------------
# 4B: EpisodeCandidateQuery at the EpisodeRepo boundary
# ---------------------------------------------------------------------------

_FILLER_COUNT = 40


def _candidate_store() -> SQLiteStore:
    store = SQLiteStore(":memory:")
    store.episodes.insert(
        "main",
        [
            (
                _episode(
                    "ep_alpha",
                    step=5,
                    summary="Arthur drew the enchanted broadsword in the smithy",
                    participants={"char_arthur": "actor"},
                    location_id="loc_smithy",
                    salience=9.0,
                ),
                b"",
            ),
            (
                _episode(
                    "ep_beta",
                    step=6,
                    summary="Merlin hid the vault key in the tower",
                    participants={"char_merlin": "actor"},
                    location_id="loc_tower",
                    salience=2.0,
                ),
                b"",
            ),
            (
                _episode(
                    "ep_gamma",
                    step=7,
                    summary="Guinevere announced the enchanted broadsword tournament",
                    participants={"char_guinevere": "actor"},
                    location_id="loc_castle",
                    salience=1.0,
                ),
                b"",
            ),
        ],
    )
    store.episodes.insert(
        "main",
        [(_filler_episode(i), b"") for i in range(_FILLER_COUNT)],
    )
    store.epistemics.record_updates(
        "main",
        5,
        [
            _belief("chain", "ep_alpha", observer_chain=["char_arthur"]),
            _belief("chain", "ep_beta", observer_chain=["char_merlin"]),
            _belief("public", "ep_gamma"),
            *[
                _belief("public", f"ep_fill_{i}")
                for i in range(_FILLER_COUNT)
            ],
        ],
    )
    return store


def _episode(
    episode_id: str,
    *,
    step: int,
    summary: str,
    participants: dict[str, str] | None = None,
    location_id: str | None = None,
    salience: float = 5.0,
) -> EpisodeRecord:
    return EpisodeRecord(
        episode_id=episode_id,
        step=step,
        summary=summary,
        participants=participants or {},
        location_id=location_id,
        salience=salience,
    )


def _filler_episode(index: int) -> EpisodeRecord:
    return _episode(
        f"ep_fill_{index}",
        step=10 + index,
        summary=f"Routine filler event number {index}",
        salience=5.0,
    )


def _belief(
    scope: Literal["chain", "group", "public"],
    target_key: str,
    *,
    observer_chain: list[str] | None = None,
) -> EpistemicUpdate:
    return EpistemicUpdate(
        scope=scope,
        observer_chain=observer_chain or [],
        target_type="episode",
        target_key=target_key,
        source="perception",
    )


def test_episode_candidate_query_filters_ids_pov_cues_pinned_fts_and_limit() -> None:
    store = _candidate_store()
    try:
        total = store.episodes.get_lineage_candidates("main", 10_000)
        assert len(total) == 3 + _FILLER_COUNT

        by_id = store.episodes.get_lineage_candidates(
            "main",
            10_000,
            EpisodeQuery(episode_ids=("ep_gamma",)),
        )
        assert [ep.episode_id for ep, _ in by_id] == ["ep_gamma"]

        by_ids = store.episodes.get_lineage_candidates(
            "main",
            10_000,
            EpisodeQuery(episode_ids=("ep_beta",)),
        )
        assert [ep.episode_id for ep, _ in by_ids] == ["ep_beta"]

        empty_ids = store.episodes.get_lineage_candidates(
            "main",
            10_000,
            EpisodeQuery(episode_ids=()),
        )
        assert empty_ids == []

        # POV "any": Arthur sees his own episode plus the public one, never Merlin's secret.
        pov_any = store.episodes.get_lineage_candidates(
            "main",
            10_000,
            EpisodeQuery(
                episode_ids=("ep_alpha", "ep_beta", "ep_gamma"),
                observer_filter=ObserverFilter(observer_chains=(("char_arthur",),)),
            ),
        )
        assert {ep.episode_id for ep, _ in pov_any} == {"ep_alpha", "ep_gamma"}

        # POV "all": only the public episode is visible to both observers.
        pov_all = store.episodes.get_lineage_candidates(
            "main",
            10_000,
            EpisodeQuery(
                episode_ids=("ep_alpha", "ep_beta", "ep_gamma"),
                observer_filter=ObserverFilter(
                    observer_chains=(("char_arthur",), ("char_guinevere",)),
                    mode="all",
                ),
            ),
        )
        assert {ep.episode_id for ep, _ in pov_all} == {"ep_gamma"}

        # Cue matching outranks pure salience even when the SQL limit is tight.
        cued = store.episodes.get_lineage_candidates(
            "main",
            10_000,
            EpisodeQuery(limit=3, cue_entity_ids=("char_arthur",)),
        )
        assert len(cued) == 3
        assert "ep_alpha" in {ep.episode_id for ep, _ in cued}

        # FTS summary matching lets a low-salience episode outrank high-salience fillers.
        fts = store.episodes.get_lineage_candidates(
            "main",
            10_000,
            EpisodeQuery(limit=1, query_text="vault"),
        )
        assert [ep.episode_id for ep, _ in fts] == ["ep_beta"]

        # Pinned provenance outranks salience.
        pinned = store.episodes.get_lineage_candidates(
            "main",
            10_000,
            EpisodeQuery(limit=1, pinned_episode_ids=("ep_alpha",)),
        )
        assert [ep.episode_id for ep, _ in pinned] == ["ep_alpha"]

        bounded = store.episodes.get_lineage_candidates(
            "main",
            10_000,
            EpisodeQuery(limit=5),
        )
        assert len(bounded) == 5
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 4C: apply_delta and episodes.index share one write pipeline
# ---------------------------------------------------------------------------


def _snapshot(store: SQLiteStore) -> dict[str, list[tuple[Any, ...]]]:
    conn = store.conn
    episodes = [
        tuple(row)
        for row in conn.execute(
            """
            SELECT episode_id, timeline_id, step, seq, predicate, summary, location_id,
                   salience, participants, witnesses, metadata, embedding
            FROM episodes
            ORDER BY episode_id
            """
        ).fetchall()
    ]
    beliefs = [
        tuple(row)
        for row in conn.execute(
            """
            SELECT timeline_id, step, scope, observer_chain, belief_order, target_type,
                   target_key, status, source, representation, as_of_step,
                   believed_payload, is_deceptive, believed_embedding, metadata
            FROM epistemic_states
            ORDER BY target_key, scope, observer_chain
            """
        ).fetchall()
    ]
    members = [
        tuple(row)
        for row in conn.execute(
            """
            SELECT es.target_key, es.scope, es.observer_chain, gm.entity_id
            FROM epistemic_group_members gm
            JOIN epistemic_states es ON es.id = gm.epistemic_id
            ORDER BY es.target_key, es.scope, es.observer_chain, gm.entity_id
            """
        ).fetchall()
    ]
    return {"episodes": episodes, "beliefs": beliefs, "members": members}


def _assert_identical(store_a: SQLiteStore, store_b: SQLiteStore) -> None:
    snap_a = _snapshot(store_a)
    snap_b = _snapshot(store_b)
    assert snap_a["episodes"] == snap_b["episodes"]
    assert snap_a["beliefs"] == snap_b["beliefs"]
    assert snap_a["members"] == snap_b["members"]
    assert snap_a["episodes"], "parity test must exercise at least one episode write"


def test_episodes_index_and_apply_delta_write_identical_state() -> None:
    episode = EpisodeInput(
        episode_id="ep_parity",
        summary="Alice and Bob recovered the relic inside the hall.",
        participants={"char_alice": "actor"},
        witnesses=["char_bob"],
        location_id="loc_hall",
    )

    with World(":memory:") as world_a, World(":memory:") as world_b:
        timeline_a = world_a.timeline("main")
        timeline_b = world_b.timeline("main")

        indexed = timeline_a.episodes.index(3, [episode])
        applied = timeline_b.commit_step(3, delta=StepDelta(episodes=[episode]), record_checkpoint=False).episodes

        assert [ep.episode_id for ep in indexed] == [ep.episode_id for ep in applied]
        _assert_identical(world_a.store, world_b.store)  # type: ignore[arg-type]


def test_episodes_index_and_apply_delta_match_under_colocation_policy() -> None:
    policy = CoLocationObservabilityPolicy()
    with World(":memory:", plugins=WorldPlugins(observability=policy)) as world_a, World(":memory:", plugins=WorldPlugins(observability=policy)) as world_b:
        for world in (world_a, world_b):
            timeline = world.timeline("main")
            timeline.entities.register(
                EntityRecord(
                    entity_id="char_alice",
                    canonical_name="Alice",
                    kind="character",
                    state={"location": "loc_hall"},
                ),
                step=0,
            )
            timeline.entities.register(
                EntityRecord(
                    entity_id="char_bob",
                    canonical_name="Bob",
                    kind="character",
                    state={"location": "loc_hall"},
                ),
                step=0,
            )

        episode = EpisodeInput(
            episode_id="ep_colocated",
            summary="Alice and Bob argued in the hall.",
            participants={"char_alice": "actor"},
            witnesses=["char_bob"],
            location_id="loc_hall",
        )
        world_a.timeline("main").episodes.index(2, [episode])
        world_b.timeline("main").commit_step(2, delta=StepDelta(episodes=[episode]), record_checkpoint=False)

        _assert_identical(world_a.store, world_b.store)  # type: ignore[arg-type]


class _EpisodeOverridePolicy(ExplicitWitnessPolicy):
    """Test policy that layers an explicit deceptive episode override onto the default edits."""

    def derive_epistemics(
        self,
        *,
        step: int,
        delta: StepDelta,
        active_entities: Any,
        active_edges: Any,
    ) -> list[EpistemicUpdate]:
        updates = super().derive_epistemics(
            step=step,
            delta=delta,
            active_entities=active_entities,
            active_edges=active_edges,
        )
        updates.append(
            EpistemicUpdate(
                scope="chain",
                observer_chain=["char_alice"],
                target_type="episode",
                target_key="ep_override",
                source="testimony",
                believed_payload={"summary": "Alice heard an entirely different cover story."},
                is_deceptive=True,
            )
        )
        return updates


def test_episodes_index_and_apply_delta_embed_overrides_identically() -> None:
    episode = EpisodeInput(
        episode_id="ep_override",
        summary="The ground-truth episode summary about the stolen crown.",
        participants={"char_alice": "actor"},
    )
    policy = _EpisodeOverridePolicy()

    with World(":memory:", plugins=WorldPlugins(observability=policy)) as world_a, World(":memory:", plugins=WorldPlugins(observability=policy)) as world_b:
        world_a.timeline("main").episodes.index(4, [episode])
        world_b.timeline("main").commit_step(4, delta=StepDelta(episodes=[episode]), record_checkpoint=False)

        _assert_identical(world_a.store, world_b.store)  # type: ignore[arg-type]

        override_rows = world_a.store.conn.execute(  # type: ignore[attr-defined]
            """
            SELECT believed_payload, believed_embedding
            FROM epistemic_states
            WHERE target_type = 'episode' AND target_key = 'ep_override'
            """
        ).fetchall()
        overrides = [row for row in override_rows if row["believed_payload"]]
        assert len(overrides) == 1
        assert "cover story" in overrides[0]["believed_payload"]
        assert bytes(overrides[0]["believed_embedding"])


# ---------------------------------------------------------------------------
# 4D: concurrent cache misses isolate per-transaction usage without shared diffs
# ---------------------------------------------------------------------------


def test_concurrent_cached_cache_misses_isolate_usage(tmp_path: Path) -> None:
    barrier = threading.Barrier(2, timeout=10.0)

    def _inner(prompt: str, schema: dict[str, Any]) -> tuple[StepDelta, TokenUsage]:
        del schema
        barrier.wait(timeout=10.0)
        token_count = 300 if "alpha-scene" in prompt else 700
        return (
            StepDelta(),
            TokenUsage(
                prompt_tokens=token_count,
                completion_tokens=10,
                total_tokens=token_count + 10,
                api_calls=1,
                latency_ms=5.0,
            ),
        )

    inner = CallableExtractor(_inner, model="deepseek-chat")
    cached = CachedDeltaExtractor(
        inner,
        cache_dir=tmp_path / "shared_cache",
        model_id="deepseek-chat",
    )

    results: dict[str, list[Any]] = {}
    errors: list[BaseException] = []

    def _run(label: str, scene: str) -> None:
        try:
            collector = UsageCollector()
            with collector.stage("extraction"):
                cached.extract_delta("SYS", scene, scene)
            results[label] = collector.events
        except BaseException as exc:  # noqa: BLE001 - surfaced by assertion below
            errors.append(exc)

    threads = [
        threading.Thread(target=_run, args=("alpha", "alpha-scene opening line")),
        threading.Thread(target=_run, args=("beta", "beta-scene opening line")),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15.0)

    assert errors == []
    assert cached.cache_misses == 2

    alpha_events = results["alpha"]
    beta_events = results["beta"]
    assert len(alpha_events) == 1
    assert len(beta_events) == 1

    alpha_usage = alpha_events[0].usage
    beta_usage = beta_events[0].usage

    # Each transaction observes only its own inner emission and cache-miss marker.
    assert alpha_usage.prompt_tokens == 300
    assert alpha_usage.total_tokens == 310
    assert alpha_usage.api_calls == 1
    assert alpha_usage.cache_misses == 1
    assert beta_usage.prompt_tokens == 700
    assert beta_usage.total_tokens == 710
    assert beta_usage.api_calls == 1
    assert beta_usage.cache_misses == 1
