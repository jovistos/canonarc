from __future__ import annotations

import ast
import threading
from pathlib import Path
from typing import Any

import pytest

from canonarc import EntityRecord, POVSpec, StepDelta, World, WorldPlugins, WorldPolicy
from canonarc.engine import RetrievalQuery
from canonarc.extractors import CachedDeltaExtractor, CallableExtractor, TokenUsage
from canonarc.hooks import BaseEngineHooks
from canonarc.models import EntityDelta
from canonarc.voice import CallableVoiceQualityScorer, VoiceScoreResult
from compat import extract_and_commit, harvest_voice, trace

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PACKAGE_ROOT = _REPO_ROOT / "src" / "canonarc"


# ---------------------------------------------------------------------------
# Import-graph helpers
# ---------------------------------------------------------------------------

def _module_name(path: Path) -> str:
    rel = path.relative_to(_PACKAGE_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return "canonarc" + ("." + ".".join(parts) if parts else "")


def _resolve_import(
    module: str | None,
    level: int,
    current: str,
    *,
    is_package: bool = False,
) -> str:
    if level == 0:
        return module or ""
    base = current.split(".") if is_package else current.split(".")[:-1]
    for _ in range(level - 1):
        base = base[:-1] if base else base
    if not module:
        return ".".join(base)
    return ".".join([*base, module])


def _module_imports(
    path: Path,
    module: str,
    known_modules: set[str],
    *,
    is_package: bool = False,
) -> set[str]:
    found: set[str] = set()
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = _resolve_import(node.module, node.level, module, is_package=is_package)
            found.add(base)
            if node.module is None:
                for alias in node.names:
                    candidate = f"{base}.{alias.name}" if base else alias.name
                    if candidate in known_modules:
                        found.add(candidate)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
    return {item for item in found if item in known_modules}


def _build_import_graph() -> dict[str, set[str]]:
    modules = {_module_name(path): path for path in _PACKAGE_ROOT.rglob("*.py")}
    known = set(modules)
    return {
        module: _module_imports(path, module, known, is_package=path.name == "__init__.py")
        for module, path in modules.items()
    }


def _find_cycles(graph: dict[str, set[str]], nodes: set[str]) -> list[list[str]]:
    """Tarjan SCC-based cycle detection over the selected module nodes."""
    index = 0
    indices: dict[str, int] = {}
    lowlinks: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[list[str]] = []

    def _strong_connect(node: str) -> None:
        nonlocal index
        indices[node] = index
        lowlinks[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)

        for neighbor in graph.get(node, set()):
            if neighbor not in nodes:
                continue
            if neighbor not in indices:
                _strong_connect(neighbor)
                lowlinks[node] = min(lowlinks[node], lowlinks[neighbor])
            elif neighbor in on_stack:
                lowlinks[node] = min(lowlinks[node], indices[neighbor])

        if lowlinks[node] == indices[node]:
            component: list[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                component.append(member)
                if member == node:
                    break
            if len(component) > 1 or component[0] in graph.get(component[0], set()):
                components.append(sorted(component))

    for node in sorted(nodes):
        if node not in indices:
            _strong_connect(node)
    return components


@pytest.mark.parametrize(
    "prefix",
    ["canonarc", "canonarc.engine", "canonarc.models"],
)
def test_package_has_zero_internal_import_cycles(prefix: str) -> None:
    graph = _build_import_graph()
    nodes = {
        module
        for module in graph
        if module == prefix or module.startswith(prefix + ".")
    }
    assert _find_cycles(graph, nodes) == []


def test_world_is_not_imported_by_engine_implementation_modules() -> None:
    graph = _build_import_graph()
    implementation_modules = {
        "canonarc.engine.retrieval",
        "canonarc.engine.mutations",
        "canonarc.engine.seeding",
        "canonarc.engine.merging",
        "canonarc.engine.embeddings",
        "canonarc.engine.resume",
        "canonarc.engine.services.entities",
        "canonarc.engine.services.episodes",
        "canonarc.engine.services.epistemics",
        "canonarc.engine.services.voice",
        "canonarc.engine.services.checkpoints",
        "canonarc.engine.timeline",
        "canonarc.engine.transaction",
    }
    for module in implementation_modules:
        assert "canonarc.engine.world" not in graph[module], module


# ---------------------------------------------------------------------------
# Concurrency-safe per-transaction usage telemetry
# ---------------------------------------------------------------------------

def test_concurrent_step_transactions_isolate_usage_traces() -> None:
    barrier = threading.Barrier(2, timeout=10.0)

    def _extract(prompt: str, schema: dict[str, Any]) -> tuple[StepDelta, TokenUsage]:
        del schema
        barrier.wait()
        token_count = 100 if "alpha-scene" in prompt else 200
        return (
            StepDelta(
                entities=[
                    EntityDelta(
                        entity_id=f"char_{token_count}",
                        canonical_name=f"Character{token_count}",
                    )
                ]
            ),
            TokenUsage(
                prompt_tokens=token_count,
                completion_tokens=10,
                total_tokens=token_count + 10,
                api_calls=1,
                latency_ms=5.0,
            ),
        )

    extractor = CallableExtractor(_extract, model="deepseek-chat")

    with World(":memory:") as world:
        world.branch("main", 0, "alt")
        results: dict[str, Any] = {}
        errors: list[BaseException] = []

        def _run(timeline_id: str, scene: str) -> None:
            try:
                tl = world.timeline(timeline_id)
                with tl.step(1, RetrievalQuery(text=scene)) as tx:
                    extract_and_commit(tl, tx, scene, extractor=extractor)
                    results[timeline_id] = trace(tx)
            except BaseException as exc:  # noqa: BLE001 - surfaced by assertion below
                errors.append(exc)

        threads = [
            threading.Thread(target=_run, args=("main", "alpha-scene opening line")),
            threading.Thread(target=_run, args=("alt", "beta-scene opening line")),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15.0)

    assert errors == []
    alpha_usage = results["main"].usage
    beta_usage = results["alt"].usage

    assert alpha_usage.stages["extraction"].model == "deepseek-chat"
    assert beta_usage.stages["extraction"].model == "deepseek-chat"

    # Each transaction captures only its own tokens, calls, and cost.
    assert alpha_usage.stages["extraction"].prompt_tokens == 100
    assert alpha_usage.stages["extraction"].api_calls == 1
    assert alpha_usage.total_tokens == 110
    assert beta_usage.stages["extraction"].prompt_tokens == 200
    assert beta_usage.stages["extraction"].api_calls == 1
    assert beta_usage.total_tokens == 210

    assert alpha_usage.stages["extraction"].estimated_cost_usd == pytest.approx(
        TokenUsage(
            prompt_tokens=100, completion_tokens=10, total_tokens=110
        ).estimate_cost_usd(model="deepseek-chat")["total_cost_usd"]
    )
    assert beta_usage.stages["extraction"].estimated_cost_usd == pytest.approx(
        TokenUsage(
            prompt_tokens=200, completion_tokens=10, total_tokens=210
        ).estimate_cost_usd(model="deepseek-chat")["total_cost_usd"]
    )


def test_concurrent_cached_extractor_cache_misses_isolate_usage(
    tmp_path: Path,
) -> None:
    """Concurrent cache misses through one CachedDeltaExtractor must not diff shared totals."""
    barrier = threading.Barrier(2, timeout=10.0)

    def _inner(prompt: str, schema: dict[str, Any]) -> tuple[StepDelta, TokenUsage]:
        del schema
        barrier.wait()
        token_count = 300 if "cached-alpha-scene" in prompt else 700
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

    with World(":memory:") as world:
        world.branch("main", 0, "alt")
        results: dict[str, Any] = {}
        errors: list[BaseException] = []

        def _run(timeline_id: str, scene: str) -> None:
            try:
                tl = world.timeline(timeline_id)
                with tl.step(1, RetrievalQuery(text=scene)) as tx:
                    extract_and_commit(tl, tx, scene, extractor=cached)
                    results[timeline_id] = trace(tx)
            except BaseException as exc:  # noqa: BLE001 - surfaced by assertion below
                errors.append(exc)

        threads = [
            threading.Thread(
                target=_run, args=("main", "cached-alpha-scene opening line")
            ),
            threading.Thread(
                target=_run, args=("alt", "cached-beta-scene opening line")
            ),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15.0)

    assert errors == []
    alpha_stage = results["main"].usage.stages["extraction"]
    beta_stage = results["alt"].usage.stages["extraction"]

    # Each miss measures only its own inner emission, never the other thread's tokens.
    assert alpha_stage.prompt_tokens == 300
    assert alpha_stage.total_tokens == 310
    assert alpha_stage.api_calls == 1
    assert alpha_stage.cache_misses == 1
    assert beta_stage.prompt_tokens == 700
    assert beta_stage.total_tokens == 710
    assert beta_stage.api_calls == 1
    assert beta_stage.cache_misses == 1


def test_cached_extractor_legacy_extractor_falls_back_to_call_count(
    tmp_path: Path,
) -> None:
    """Custom extractors without record_usage events bill one call per miss, never shared totals."""
    import time

    class _LegacyExtractor:
        model = "legacy-model"
        system_prompt = "Legacy extractor."

        def __init__(self) -> None:
            self.total_usage = TokenUsage()

        def extract_delta(
            self, system_prompt: str, user_prompt: str, scene_text: str
        ) -> StepDelta:
            del system_prompt, user_prompt, scene_text
            time.sleep(0.005)
            self.total_usage.add(
                TokenUsage(
                    prompt_tokens=100,
                    completion_tokens=10,
                    total_tokens=110,
                    api_calls=1,
                )
            )
            return StepDelta()

    cached = CachedDeltaExtractor(
        _LegacyExtractor(),
        cache_dir=tmp_path / "legacy_cache",
        model_id="legacy-model",
    )
    errors: list[BaseException] = []

    def _run(index: int) -> None:
        try:
            cached.extract_delta("SYS", f"prompt-{index}", f"scene-{index}")
        except BaseException as exc:  # noqa: BLE001 - surfaced by assertion below
            errors.append(exc)

    threads = [threading.Thread(target=_run, args=(index,)) for index in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15.0)

    assert errors == []
    assert cached.cache_misses == 6
    # No shared-total diffing: only the isolated per-miss call count is billable.
    assert cached.billable_usage.prompt_tokens == 0
    assert cached.billable_usage.completion_tokens == 0
    assert cached.billable_usage.total_tokens == 0
    assert cached.billable_usage.api_calls == 6
    assert cached.billable_usage.latency_ms > 0.0


def test_cached_extractor_emits_one_billable_event_per_miss_and_zero_on_hit(
    tmp_path: Path,
) -> None:
    inner_calls = 0

    def _inner(prompt: str, schema: dict[str, Any]) -> tuple[StepDelta, TokenUsage]:
        nonlocal inner_calls
        del prompt, schema
        inner_calls += 1
        return (
            StepDelta(),
            TokenUsage(
                prompt_tokens=1_000_000,
                completion_tokens=0,
                total_tokens=1_000_000,
                api_calls=1,
                latency_ms=25.0,
            ),
        )

    inner = CallableExtractor(_inner, model="gemini-2.5-pro")
    cached = CachedDeltaExtractor(
        inner,
        cache_dir=tmp_path / "cache",
        model_id="gemini-2.5-pro",
    )
    scene = "A quiet hall where nothing changes."

    with World(":memory:") as world:
        tl = world.timeline("main")
        with tl.step(1, RetrievalQuery(text=scene)) as miss_tx:
            extract_and_commit(tl, miss_tx, scene, extractor=cached)
        miss_trace = trace(miss_tx)

        # Miss: exactly one authoritative event, no double-counting of the wrapped extractor.
        miss_stage = miss_trace.usage.stages["extraction"]
        assert inner_calls == 1
        assert miss_stage.prompt_tokens == 1_000_000
        assert miss_stage.completion_tokens == 0
        assert miss_stage.total_tokens == 1_000_000
        assert miss_stage.api_calls == 1
        assert miss_stage.cache_misses == 1
        assert miss_stage.cache_hits == 0
        assert miss_trace.usage.estimated_cost_usd == pytest.approx(1.25, abs=1e-6)
        assert cached.billable_usage.prompt_tokens == 1_000_000
        assert inner.total_usage.prompt_tokens == 1_000_000

        # Hit: zero tokens/calls billed, but one cache hit is recorded.
        with tl.step(1, RetrievalQuery(text=scene)) as hit_tx:
            extract_and_commit(tl, hit_tx, scene, extractor=cached)
        hit_trace = trace(hit_tx)
        hit_stage = hit_trace.usage.stages["extraction"]
        assert inner_calls == 1
        assert hit_stage.cache_hits == 1
        assert hit_stage.cache_misses == 0
        assert hit_stage.api_calls == 0
        assert hit_stage.total_tokens == 0
        assert hit_trace.usage.estimated_cost_usd == 0.0


# ---------------------------------------------------------------------------
# VoiceService.harvest parity + hook emission
# ---------------------------------------------------------------------------

class _RecordingHooks(BaseEngineHooks):
    def __init__(self) -> None:
        self.gate_rejections: list[tuple[str, str, str, dict[str, Any]]] = []

    def on_gate_rejected(
        self,
        stage: str,
        text: str,
        reason: str,
        metadata: dict[str, Any],
    ) -> None:
        self.gate_rejections.append((stage, text, reason, dict(metadata)))


def test_voice_service_harvest_matches_transaction_and_emits_hooks() -> None:
    hooks = _RecordingHooks()
    scene = (
        'Merlin whispered, "The ancient parchment reveals an ominous portent that '
        'threatens the sovereign destiny of Camelot!" '
        'A stranger whispered, "Watch the eastern gate carefully until the bells ring '
        'twice at midnight!"'
    )
    scorer = CallableVoiceQualityScorer(
        lambda cand: VoiceScoreResult(
            score=9.2 if "parchment" in cand.text.lower() else 4.0,
            reason="distinctive" if "parchment" in cand.text.lower() else "generic",
        )
    )

    with World(":memory:", plugins=WorldPlugins(hooks=[hooks])) as world:  # type: ignore[arg-type]
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(entity_id="char_merlin", canonical_name="Merlin"),
            step=0,
        )
        ctx = tl.retrieve_context(1, RetrievalQuery(text=scene))

        standalone = tl.voice.harvest(scene, step=1, context=ctx, scorer=scorer)
        assert len(standalone.exemplars) == 1
        assert standalone.candidates_extracted >= 2
        assert standalone.gate1_rejected >= 1
        assert standalone.gate2_rejected == 0
        assert standalone.exemplars[0].speaker_id == "char_merlin"
        assert any(rej[0] == "gate1" for rej in hooks.gate_rejections)

        with tl.step(1, RetrievalQuery(text=scene)) as tx:
            tx_exemplars = harvest_voice(tl, tx, scene, scorer=scorer)

        def _signature(exemplars: list[Any]) -> list[tuple[str, str]]:
            return [(ex.text, ex.speaker_id) for ex in exemplars]

        assert _signature(tx_exemplars) == _signature(standalone.exemplars)

        # Gate-2 rejection hooks fire from the standalone service exactly as from the transaction.
        low = tl.voice.harvest(
            scene,
            step=1,
            context=ctx,
            scorer=CallableVoiceQualityScorer(lambda cand: 5.5),
        )
        assert low.exemplars == []
        assert low.gate2_rejected >= 1
        gate2_hooks = [rej for rej in hooks.gate_rejections if rej[0] == "gate2"]
        assert gate2_hooks
        assert "quality_score" in gate2_hooks[-1][2]


# ---------------------------------------------------------------------------
# Phase 2 regression: no episode query for epistemic gaps when Tier 6 is disabled
# ---------------------------------------------------------------------------

def test_state_only_world_with_epistemic_gaps_never_queries_episodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = World(":memory:", policy=WorldPolicy.state_only())
    try:
        tl = world.timeline("main")
        tl.entities.register(
            EntityRecord(entity_id="char_a", canonical_name="Alice"),
            step=0,
        )
        episode_queries: list[tuple[str, int | None]] = []

        def _spy(timeline_id: str, cutoff_step: int | None, **kwargs: Any) -> list[Any]:
            del kwargs
            episode_queries.append((timeline_id, cutoff_step))
            return []

        monkeypatch.setattr(world.store.episodes, "get_lineage_candidates", _spy)

        ctx = tl.retrieve_context(
            1,
            RetrievalQuery(
                text="Alice waited in the empty hall.",
                pov=POVSpec.single("char_a", include_epistemic_gaps=True),
            ),
        )

        assert episode_queries == []
        assert ctx.episodes == []
    finally:
        world.close()
