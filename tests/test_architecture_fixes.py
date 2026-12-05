from __future__ import annotations

from dataclasses import replace

import pytest

from canonarc import StepDelta, World, WorldPlugins, WorldPolicy
from canonarc.engine.pipeline import StepCommitBatch
from canonarc.extractors import CallableExtractor, TokenUsage
from canonarc.models import EntityDelta, EntityPatch, GraphPatch
from canonarc.policy import TextPolicy, VoicePolicy
from canonarc.presets import InteractiveFictionAdapter
from canonarc.voice import IngestionGate
from canonarc.workflows import StepRunner


def test_with_overrides_rebuilds_ingestion_gate_when_config_changes() -> None:
    base = WorldPolicy(voice=VoicePolicy(min_quality=8.0))
    world = World(":memory:", policy=base)
    assert world.voice_bank.gate.min_quality == 8.0

    # A config override changes the policy the gate is derived from.
    new_config = replace(base, voice=replace(base.voice, min_quality=6.0))
    derived = world.with_policy(new_config)
    assert derived.voice_bank.gate.min_quality == 6.0
    assert derived.voice_bank.gate is not world.voice_bank.gate

    # A runtime text normalizer is a plugin (not serializable policy), and it is
    # preserved when the policy changes (rebuilding the gate).
    world_norm = World(
        ":memory:", policy=base, plugins=WorldPlugins(text_normalizer=str.lower)
    )
    assert world_norm.text_normalizer is str.lower
    assert world_norm.voice_bank.gate.text_normalizer is str.lower

    text_config = replace(base, text=TextPolicy(ignore_patterns=(r"<x>",)))
    text_derived = world_norm.with_policy(text_config)
    assert text_derived.text_normalizer is str.lower
    assert text_derived.voice_bank.gate.text_normalizer is str.lower
    assert text_derived.voice_bank.gate is not world_norm.voice_bank.gate

    # Non-config overrides preserve the existing gate instance.
    preserved = world.with_plugins(voice_scorer=world.voice_scorer)
    assert preserved.voice_bank.gate is world.voice_bank.gate

    # An explicitly supplied gate always wins, even alongside a config override.
    custom_gate = IngestionGate(min_quality=4.0)
    explicit = world.with_policy(new_config).with_plugins(gate=custom_gate)
    assert explicit.voice_bank.gate is custom_gate


def test_with_policy_preserves_custom_gate_installed_via_with_plugins() -> None:
    """Regression: ``with_policy`` must not clobber a custom ``IngestionGate``."""
    base = WorldPolicy(voice=VoicePolicy(min_quality=8.0))
    new_policy = replace(base, voice=replace(base.voice, min_quality=6.0))
    custom_gate = IngestionGate(min_quality=4.0)

    world = World(":memory:", policy=base).with_plugins(gate=custom_gate)
    rebuilt = world.with_policy(new_policy)

    assert rebuilt.plugins.gate is custom_gate
    assert rebuilt.voice_bank.gate is custom_gate
    assert rebuilt.policy is new_policy


def test_with_plugins_normalizer_rebuilds_policy_derived_gate() -> None:
    """Regression: replacing ``text_normalizer`` must not keep the stale default gate."""
    world = World(":memory:")
    original_gate = world.voice_bank.gate
    assert original_gate.text_normalizer is None

    rebuilt = world.with_plugins(text_normalizer=str.lower)
    assert rebuilt.text_normalizer is str.lower
    assert rebuilt.voice_bank.gate.text_normalizer is str.lower
    assert rebuilt.voice_bank.gate is not original_gate

    # Unrelated plugin overrides still preserve the existing default gate instance.
    preserved = rebuilt.with_plugins(voice_scorer=rebuilt.voice_scorer)
    assert preserved.voice_bank.gate is rebuilt.voice_bank.gate

    # A custom gate is never replaced by a normalizer change.
    custom_gate = IngestionGate(min_quality=4.0)
    custom_world = World(":memory:").with_plugins(gate=custom_gate)
    refreshed = custom_world.with_plugins(text_normalizer=str.lower)
    assert refreshed.text_normalizer is str.lower
    assert refreshed.voice_bank.gate is custom_gate


def test_step_commit_batch_rejects_delta_and_graph_patch_together() -> None:
    with pytest.raises(ValueError, match="either `delta` or `graph_patch`"):
        StepCommitBatch(
            delta=StepDelta(entities=[EntityDelta(entity_id="char_a")]),
            graph_patch=GraphPatch(),
        )

    # An empty delta plus a direct patch is the supported toolkit path.
    batch = StepCommitBatch(graph_patch=GraphPatch())
    assert batch.graph_patch is not None


def test_timeline_apply_graph_patch_bypasses_delta_gating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import canonarc.engine.pipeline as pipeline_module

    def _fail_gate(*args: object, **kwargs: object) -> None:
        raise AssertionError("a direct GraphPatch must bypass delta gating")

    monkeypatch.setattr(pipeline_module, "gate_delta", _fail_gate)

    world = World(":memory:")
    timeline = world.timeline("main")
    result = timeline.apply_graph_patch(
        1,
        GraphPatch(entities=[EntityPatch(entity_id="char_a", canonical_name="Alice")]),
    )

    assert result.timeline_id == "main"
    assert result.step == 1
    assert {e.entity_id for e in timeline.snapshot(1).entities} == {"char_a"}


def test_timeline_info_exposes_head_step_without_store_access() -> None:
    world = World(":memory:")
    timeline = world.timeline("main")
    timeline.commit_step(step=3, delta=StepDelta())
    info = timeline.info()
    assert info.timeline_id == "main"
    assert info.head_step == 3


def test_step_runner_usage_is_not_mislabeled_as_inflection() -> None:
    def _extract(prompt: str, schema: dict) -> tuple[StepDelta, TokenUsage]:
        return StepDelta(), TokenUsage(
            prompt_tokens=10,
            completion_tokens=2,
            total_tokens=12,
            api_calls=1,
        )

    world = World(":memory:")
    timeline = world.timeline("main")
    runner = StepRunner(
        timeline,
        adapter=InteractiveFictionAdapter(),
        extractor=CallableExtractor(_extract, model="usage-test-model"),
    )
    result = runner.run_step(1, "Nothing changes in the quiet hall.")

    assert "extraction" in result.trace.usage.stages
    assert "inflection" not in result.trace.usage.stages
    assert result.trace.usage.stages["extraction"].total_tokens == 12
