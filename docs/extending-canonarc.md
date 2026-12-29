# Extending `canonarc`: Plugins, Protocols, Keys & Text Processing

> **Learning Objectives:** Understand the `WorldPlugins` dependency-injection model, implement custom `EpisodeRanker`, `ObservabilityPolicy`, `MentionResolver`, `EngineHooks`, and `StorageBackend` plugins, use canonical key helpers in `canonarc.keys`, and leverage `TextProcessor` and the sliding-window `prev_text` halo.

---

## 1. Policy vs. Plugins (`WorldPolicy` vs. `WorldPlugins`)

`canonarc` enforces a strict separation between **serializable configuration** and **runtime behavior**:

- **`WorldPolicy` (Layer 0):** Frozen, JSON-serializable dataclasses (tiers, thresholds, weights, regex strings). No callables, no I/O.
- **`WorldPlugins` (Layer 2):** Non-serializable runtime objects injected into `World(..., plugins=WorldPlugins(...))` or swapped via `world.with_plugins(...)` without mutating the original `World`:

| `WorldPlugins` Slot | Protocol | Default Implementation |
| :--- | :--- | :--- |
| `embedder` | `Embedder` | `OfflineNgramEmbedder(dim=128)` |
| `gate` | `IngestionGate` | Built from `policy.voice` + `policy.text` |
| `voice_scorer` | `VoiceQualityScorer` | `HeuristicVoiceQualityScorer()` |
| `episode_ranker` | `EpisodeRanker` | `DefaultEpisodeRanker(embedder)` |
| `episode_consolidator` | `EpisodeConsolidator` | `None` (pass `HeuristicEpisodeConsolidator` or `LLMEpisodeConsolidator`) |
| `mention_resolver` | `MentionResolver` | `DefaultLexicalResolver(fuzzy_threshold=88.0)` |
| `inflection_generator` | `InflectionGenerator` | `None` (pass `CallableInflectionGenerator` or `LLMInflectionGenerator`) |
| `observability` | `ObservabilityPolicy` | `ExplicitWitnessPolicy()` |
| `text_normalizer` | `TextNormalizer` | `None` |
| `hooks` | `tuple[EngineHooks, ...]` | `()` |

---

## 2. Canonical Key Helpers (`canonarc.keys`)

Whenever you write a custom `ObservabilityPolicy`, `StorageBackend`, or direct epistemic query, **never hand-concatenate key strings**. Use `canonarc.keys` so your plugin stays compatible across storage backends (`SQLiteStore` and custom implementations) and POV masking:

```python
from canonarc.keys import (
    alias_subject_key,
    canonical_observer_chain,
    edge_subject_key,
    is_masked_entity_id,
    masked_entity_id,
    parse_alias_subject_key,
    parse_edge_subject_key,
    parse_observer_chain,
    unmask_entity_id,
)

assert edge_subject_key("char_arthur", "char_merlin", "stance") == "char_arthur:stance->char_merlin"
assert parse_edge_subject_key("char_arthur:stance->char_merlin").relation_type == "stance"

assert alias_subject_key("char_odysseus", "The Old Beggar") == "char_odysseus:the old beggar"
assert parse_alias_subject_key("char_odysseus:the old beggar").entity_id == "char_odysseus"

masked = masked_entity_id("char_odysseus")
assert masked == "masked:char_odysseus"
assert is_masked_entity_id(masked) is True
assert unmask_entity_id(masked) == "char_odysseus"

assert canonical_observer_chain(["char_bob", "char_alice"]) == "char_bob>char_alice"
assert parse_observer_chain("char_bob>char_alice") == ["char_bob", "char_alice"]
```

---

## 3. Text Masking & the Sliding-Window Halo (`prev_text`)

### 3.1 Offset-Preserving Masking vs. Prose Stripping (`TextProcessor`)

When prose contains inline markup or placeholders (`<i>...</i>`, `[[IMG_1]]`, `{player_name}`), configure `TextPolicy(ignore_patterns=...)` (for example using `COMMON_MARKUP_PATTERNS` or `COMMON_PLACEHOLDER_PATTERNS` from `canonarc.text_masking`). `timeline.text_processor` exposes two distinct modes:

| Method | Behavior | Used By |
| :--- | :--- | :--- |
| **`mask(text)`** | Replaces ignored spans with equal-length spaces, preserving exact character offsets. | `DefaultLexicalResolver` mention spans, `VerificationService` rules. |
| **`strip(text)`** | Removes ignored spans completely and collapses whitespace. | `IngestionGate` dialogue extraction, query embeddings for Voice Bank & Tier 6 ranking. |

### 3.2 Sliding-Window Halo (`RetrievalQuery.prev_text`)

In serialized fiction or book translation, a chunk often opens with pronouns (*"He drew his blade and glared at her."*) whose antecedents were named in the **previous chunk**. Passing `RetrievalQuery(text=current_chunk, prev_text=previous_chunk)` activates the **sliding-window halo**:

- If `text` + `mentions` resolves **fewer than 2 primary characters** (`len(primary_char_ids) < 2`), `retrieve_context()` automatically scans `prev_text` through the same `TextProcessor` and `EpistemicProjector`.
- Halo-resolved entities are merged into the active scene so their states, directed registers, and voice exemplars stay in context — **without** leaking disguises (halo mentions go through POV projection just like primary mentions).
- If `text` already names 2+ characters, `prev_text` is not needed and is skipped.

---

## 4. Plugin Recipes

### 4.1 Custom `EpisodeRanker` (Zero-Leak Guarantee)

Custom rankers receive **`Sequence[ProjectedEpisode]`** — `EpistemicProjector` has already substituted deceived/relayed summaries and `believed_embedding`, so a custom ranker can never accidentally leak hidden ground truth:

```python
from collections.abc import Sequence

from canonarc import EpisodeInput, RetrievalQuery, World, WorldPlugins
from canonarc.models import EpisodeRecord, ProjectedEpisode
from canonarc.policy import DEFAULT_EPISODIC_POLICY, EpisodicScoringPolicy

class RecencyOnlyRanker:
    """Simple ranker that prioritizes the most recently witnessed/reported episodes."""

    def rank_episodes(
        self,
        *,
        current_step: int,
        query_text: str,
        candidates: Sequence[ProjectedEpisode],
        scene_entity_ids: set[str],
        pinned_episode_ids: set[str] | None = None,
        policy: EpisodicScoringPolicy = DEFAULT_EPISODIC_POLICY,
        top_k: int = 5,
    ) -> list[EpisodeRecord]:
        ranked = sorted(
            candidates,
            key=lambda c: (c.recency_anchor_step, c.episode.step, c.episode.seq),
            reverse=True,
        )
        return [c.episode.model_copy() for c in ranked[:top_k]]

with World(":memory:", plugins=WorldPlugins(episode_ranker=RecencyOnlyRanker())) as world:
    tl = world.timeline("main")
    tl.episodes.index(1, [EpisodeInput(episode_id="ep_1", summary="First beat.")])
    tl.episodes.index(5, [EpisodeInput(episode_id="ep_5", summary="Latest beat.")])
    ctx = tl.retrieve_context(6, RetrievalQuery(text="beat", top_k_episodes=1))
    assert ctx.episodes[0].episode_id == "ep_5"
```

### 4.2 Custom `ObservabilityPolicy` (Write-Side Domain Physics)

Implement `ObservabilityPolicy` to derive `EpistemicUpdate` rows automatically from every committed `StepDelta`. Set `requires_active_state = False` if you don't need a pre-commit graph read (avoids an extra query in `WritePipeline.prepare()`):

```python
from collections.abc import Sequence

from canonarc import EpistemicUpdate, StepDelta, World, WorldPlugins
from canonarc.models import DirectedEdgeRecord, EntityRecord
from canonarc.observability import ExplicitWitnessPolicy

class OmniscientNarratorAgentPolicy:
    """Extends ExplicitWitnessPolicy so a designated 'oracle' agent observes every episode."""

    requires_active_state: bool = False

    def __init__(self, oracle_id: str) -> None:
        self._oracle_id = oracle_id
        self._base = ExplicitWitnessPolicy()

    def derive_epistemics(
        self,
        *,
        step: int,
        delta: StepDelta,
        active_entities: Sequence[EntityRecord],
        active_edges: Sequence[DirectedEdgeRecord],
    ) -> list[EpistemicUpdate]:
        updates = self._base.derive_epistemics(
            step=step,
            delta=delta,
            active_entities=active_entities,
            active_edges=active_edges,
        )
        for ep in delta.episodes:
            if ep.episode_id:
                updates.append(
                    EpistemicUpdate(
                        scope="chain",
                        observer_chain=[self._oracle_id],
                        target_type="episode",
                        target_key=ep.episode_id,
                        source="perception",
                    )
                )
        return updates

world = World(":memory:", plugins=WorldPlugins(observability=OmniscientNarratorAgentPolicy("char_oracle")))
```

### 4.3 Custom `EngineHooks` (Metrics, Logging & Telemetry)

Subclass `BaseEngineHooks` so you only override the events you care about. Commit hooks always fire **outside** the storage transaction after a clean commit:

```python
from canonarc import World, WorldPlugins
from canonarc.hooks import BaseEngineHooks

class MetricsHook(BaseEngineHooks):
    def __init__(self) -> None:
        self.events: list[str] = []

    def on_after_commit(self, step, timeline_id, committed_episodes, indexed_exemplars) -> None:
        self.events.append(f"commit:{timeline_id}@{step}:eps={len(committed_episodes)}")

    def on_rollback(self, step, timeline_id, deleted_count) -> None:
        self.events.append(f"rollback:{timeline_id}@{step}:deleted={deleted_count}")

    def on_gate_rejected(self, stage, text, reason, metadata) -> None:
        self.events.append(f"gate_reject:{stage}:{reason}")

hook = MetricsHook()
world = World(":memory:", plugins=WorldPlugins(hooks=(hook,)))
```

### 4.4 Custom `MentionResolver`

Implement `resolve(text, explicit_mentions, entities, aliases, *, lang=None) -> list[ResolvedMention]` (for example to plug in a spaCy/LLM NER model alongside `DefaultLexicalResolver`) and inject it via `WorldPlugins(mention_resolver=...)`.

### 4.5 Custom `StorageBackend` (Alternative Databases)

To back `canonarc` with PostgreSQL, DuckDB, or a remote store instead of SQLite:

1. Implement the `StorageBackend` protocol from `canonarc.store.protocols`:
   - 8 typed repositories: `timelines` (`TimelineRepo`), `graph` (`GraphRepo`), `epistemics` (`EpistemicRepo`, including `resolve_watermarked_graph`), `episodes` (`EpisodeRepo`), `voice` (`VoiceRepo`), `commitments` (`CommitmentRepo`), `checkpoints` (`CheckpointRepo`), `metadata` (`MetadataRepo`).
   - `revision_stamp()` and `list_mutation_steps(...)` directly on `StorageBackend`.
   - `transaction()` — atomic, **non-nested** context manager.
   - `close()` — releases connections.
2. Optionally implement capability protocols:
   - `SnapshotExportableRepo` (enables `timeline.export_snapshot()`).
   - `ReindexableRepo` (enables `world.reindex_embeddings()`).
3. Pass your instance directly to `World(my_backend)`. The storage layer never imports `StepDelta`, `World`, or `Timeline` — all writes arrive as normalized `GraphPatch`, `EpisodeRecord`, `VoiceExemplar`, and `EpistemicUpdate` values.

---

## 5. Key Takeaways

- Inject runtime behavior through `WorldPlugins` (or `world.with_plugins(...)`) while keeping `WorldPolicy` pure and serializable.
- Always use `canonarc.keys` for canonical edge, alias, masked entity, and observer-chain keys.
- Pass `prev_text` on `RetrievalQuery` for cross-chunk pronoun continuity in serialized prose.
- Custom `EpisodeRanker` plugins are guaranteed zero-leak because they operate strictly on pre-projected `ProjectedEpisode` candidates.

**Next Steps:** [Architecture & Storage Philosophy](architecture.md) · [Troubleshooting](troubleshooting.md) · [API Reference](api-reference.md#extension-protocols-plugins--adapters)
