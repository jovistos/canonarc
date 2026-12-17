# Tier 6: Episodic Event Ledger & Automated Consolidation

> **Learning Objectives:** Understand why discrete plot events live outside entity state, how N-ary episodes and `seq` ordering work, how SQLite FTS5 pre-filtering and the 4-signal `DefaultEpisodeRanker` score candidates (with a worked numerical example), and how to compact long histories safely via `ConsolidationConfig`.

---

## 1. Why a Separate Episodic Event Ledger?

A state-only graph suffers from the **Markovian trap**: when Arthur's mood changes from `"furious"` back to `"calm"`, the current state dictionary forgets *why* he was furious. Conversely, stuffing every past event into a character's `state` dict causes unbounded prompt bloat and schema decay.

Tier 6 solves this by storing discrete, **N-ary plot events** (`EpisodeInput` → `EpisodeRecord`) in a dedicated `episodes` table, linked back to Tier 1–3 state mutations via **causal provenance** (`caused_by_episode_id` and `reason`).

```mermaid
flowchart LR
    subgraph Retrieval["Tier 6 Retrieval Funnel (Step 100)"]
        DB["All Lineage Episodes<br/>(step <= cutoff_step)"] --> SQL["1. Bounded SQL Pre-Filter<br/>(POV filter + pinned provenance +<br/>participant/location cues + FTS5 summary)"]
        SQL --> Proj["2. EpistemicProjector<br/>(Substitutes deceived/relayed summaries<br/>& believed_embedding -> ProjectedEpisode)"]
        Proj --> Rank["3. DefaultEpisodeRanker<br/>(4-Signal Hybrid Score -> top_k_episodes)"]
        Rank --> Ctx["StepContext.episodes<br/>(with match_score)"]
    end
```

---

## 2. Modeling N-ary Events (`EpisodeInput` vs. `EpisodeRecord`)

Write-side payloads use **`EpisodeInput`**; the engine assigns `timeline_id` and `step`, and `EpisodeRepo` assigns a monotonic `seq: int` (0, 1, 2, ...) to preserve **same-step insertion order** when multiple events happen in a single scene.

```python
from canonarc import EpisodeInput, RetrievalQuery, StepDelta, World
from canonarc.models import EdgeDelta, EntityDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    for eid, name, kind in [
        ("char_arthur", "Arthur", "character"),
        ("char_merlin", "Merlin", "character"),
        ("loc_council", "Council Chamber", "location"),
    ]:
        tl.entities.register(EntityInput(entity_id=eid, canonical_name=name, kind=kind), step=0)

    # Commit an N-ary episode and link entity/edge mutations to it via caused_by_episode_id
    tl.commit_step(
        step=20,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="char_arthur",
                    state={"mood": "furious", "location_id": "loc_council"},
                    caused_by_episode_id="ep_prophecy_clash",
                    reason="Merlin concealed the dragon prophecy",
                )
            ],
            edges=[
                EdgeDelta(
                    source_id="char_arthur",
                    target_id="char_merlin",
                    relation_type="stance",
                    state={"register": "informal", "tone": "furious", "trust": -0.5},
                    caused_by_episode_id="ep_prophecy_clash",
                    reason="Broken trust over the prophecy",
                )
            ],
            episodes=[
                EpisodeInput(
                    episode_id="ep_prophecy_clash",
                    predicate="argument",
                    summary="Arthur confronted Merlin in the Council Chamber over the concealed dragon prophecy.",
                    participants={"char_arthur": "actor", "char_merlin": "target"},
                    witnesses=["char_arthur", "char_merlin"],
                    location_id="loc_council",
                    story_time="Day 4, dusk",
                    chapter_id="ch_02",
                    scene_id="council_argument",
                    salience=9.0,  # 0.0 (trivial) to 10.0 (climactic)
                )
            ],
        ),
    )

    ctx = tl.retrieve_context(25, RetrievalQuery(text="Arthur meets Merlin in the Council Chamber."))
    print(ctx.episodes[0].episode_id, ctx.episodes[0].match_score)
```

Key design rules:
- **`participants` vs. `witnesses`:** `participants` is a `dict[entity_id, role]` (e.g., `{"char_arthur": "giver", "item_excalibur": "instrument", "char_lancelot": "recipient"}`). `witnesses` lists every agent who physically observed the event (including silent bystanders). Under `ExplicitWitnessPolicy`, `participants ∪ witnesses` automatically generates a Tier 6 perception belief.
- **Diegetic coordinates (`story_time`, `chapter_id`, `scene_id`):** Stored in episode metadata (`_story_time`, `_chapter_id`, `_scene_id`) and transparently unpacked onto `EpisodeRecord`. Delta-level coordinates act as fallbacks for episodes that leave them `None`.
- **Direct indexing:** To index episodes outside a full `StepDelta`, call `tl.episodes.index(step, [EpisodeInput(...)])` — it runs through the exact same `WritePipeline` (batch embedding, observability, hooks, and tier gating).

---

## 3. Bounded SQL Pre-Filtering (`episodes_fts`)

On a 1,500-step campaign, loading and embedding-scoring every historical episode in Python would scale linearly. Before ranking, `retrieve_context()` calls `SQLiteStore.episodes.get_lineage_candidates(timeline_id, cutoff_step, EpisodeQuery(limit=...))`, which narrows candidates inside SQLite by taking the union of:
1. **Causal provenance pins** (`pinned_episode_ids` referenced by active scene entities/edges).
2. **Entity & location cues** (`participants`, `witnesses`, or `location_id` matching the scene).
3. **Full-text search** against the trigger-synced `episodes_fts` FTS5 virtual table (`query_text`).
4. **Recent high-salience fallback** up to `limit`, all pre-filtered by the active `ObserverFilter` when a POV is set.

Every surviving candidate is passed through `EpistemicProjector.project_episodes()` to produce a `ProjectedEpisode` (with any deceived or relayed summary and `believed_embedding` already substituted) **before** any ranker runs.

---

## 4. The 4-Signal Hybrid Ranker (Formula & Worked Example)

`DefaultEpisodeRanker` scores each `ProjectedEpisode` using `EpisodicScoringPolicy`:

$$\text{Score}(e) = \underbrace{w_{\text{prov}} \cdot \mathbb{I}(e \in P)}_{\text{1. Causal Pin}} + \underbrace{S_{\text{overlap}}(e) + w_{\text{loc}} \cdot \mathbb{I}(\text{loc}_e \in E_{\text{scene}})}_{\text{2. Entity \& Location Cue}} + \underbrace{w_{\text{sem}} \cdot \max(0, \cos(q, e_{\text{eff}}))}_{\text{3. Semantic Sim}} + \underbrace{w_{\text{sal}} \cdot \hat{s} + w_{\text{rec}} \cdot e^{-\lambda(\hat{s}) \cdot \Delta\text{step}}}_{\text{4. Salience \& Modulated Recency}}$$

where $\hat{s} = \text{clamp}(\text{salience} / 10, 0, 1)$, $\Delta\text{step} = \max(0, \text{current\_step} - \text{recency\_anchor\_step})$, and:

$$\lambda(\hat{s}) = \lambda_0 \cdot (1 - \rho \cdot \hat{s})$$

Default weights (`DEFAULT_EPISODIC_POLICY`):
- $w_{\text{prov}} = 1.00$ (`provenance_bonus`)
- $S_{\text{overlap}} = 0.60$ ($\ge 2$ scene entities), $0.30$ ($1$ scene entity), $0.00$ ($0$ entities)
- $w_{\text{loc}} = 0.25$ (`location_bonus`, suppressed to `0.0` for testimony-only POV episodes)
- $w_{\text{sem}} = 0.40$ (`semantic_weight`)
- $w_{\text{sal}} = 0.25$ (`salience_weight`)
- $w_{\text{rec}} = 0.20$ (`recency_weight`), $\lambda_0 = 0.04$ (`base_decay_rate`), $\rho = 0.90$ (`salience_decay_resistance`)

### Worked Numerical Example (`current_step = 100`)

Suppose Arthur and Merlin are talking in the **Council Chamber** at `step = 100`. Arthur's active edge to Merlin is still pinned to `ep_prophecy` (`caused_by_episode_id = "ep_prophecy"`). Compare three candidate episodes:

| Signal | **A. `ep_prophecy`** (Step 20, salience `9.0`, pinned, both present, in Council Chamber, $\cos = 0.50$) | **B. `ep_oath`** (Step 50, salience `8.0`, not pinned, both present, elsewhere, $\cos = 0.40$) | **C. `ep_tea`** (Step 99, salience `2.0`, not pinned, both present, elsewhere, $\cos = 0.10$) |
| :--- | :---: | :---: | :---: |
| **1. Causal Pin** ($w_{\text{prov}} = 1.0$) | `+1.000` | `0.000` | `0.000` |
| **2a. Entity Overlap** ($\ge 2 \Rightarrow 0.60$) | `+0.600` | `+0.600` | `+0.600` |
| **2b. Location Bonus** ($0.25$) | `+0.250` | `0.000` | `0.000` |
| **3. Semantic Sim** ($0.40 \cdot \cos$) | `+0.200` | `+0.160` | `+0.040` |
| **4a. Salience** ($0.25 \cdot \hat{s}$) | `+0.225` ($\hat{s}=0.9$) | `+0.200` ($\hat{s}=0.8$) | `+0.050` ($\hat{s}=0.2$) |
| **Decay Rate** $\lambda(\hat{s}) = 0.04(1 - 0.9\hat{s})$ | `0.0076 / step` ($\Delta=80$) | `0.0112 / step` ($\Delta=50$) | `0.0328 / step` ($\Delta=1$) |
| **4b. Recency** ($0.20 \cdot e^{-\lambda \Delta}$) | `+0.109` | `+0.114` | `+0.194` |
| **Total Score & Rank** | **`2.384` (#1)** | **`1.074` (#2)** | **`0.884` (#3)** |

**Why this works intuitively:**
- **A (`ep_prophecy`)** is 80 steps old, yet wins #1 decisively because causal provenance pins it (`+1.0`) and its high salience slows its decay half-life from ~19 steps to ~91 steps.
- **B (`ep_oath`)** is 50 steps old, yet beats **C (`ep_tea`)** from *yesterday* because a climactic oath (`salience=8.0`) resists decay while trivial small talk (`salience=2.0`) fades rapidly.
- Tie-breaking is deterministic: `(total_score, ep.step, ep.seq)` descending.

---

## 5. Structured Analytics Queries (`timeline.episodes.query`)

Query the episodic ledger directly without constructing a full `StepContext` or running embeddings:

```python
betrayals = tl.episodes.query(
    cutoff_step=100,
    participants=("char_arthur", "char_mordred"),
    match_all_participants=True,
    predicate="betrayal",
    min_salience=7.0,
    step_range=(10, 100),
    known_to=("char_arthur",),  # applies POV visibility filter
)
```

---

## 6. Episode Consolidation (Manual, Automatic & Chapter-Scoped)

Over 300–1,000+ steps, low-salience routine events accumulate. Compaction merges old, low-salience episodes into a single higher-salience summary episode with `consolidated_from=[...]` provenance — shrinking SQLite save files by up to **78.5%** and accelerating retrieval by ~21% (see [Benchmarks](benchmarks.md#42-retrieval-scaling-n60-queries-5-warmup--episode-consolidation-speedup)).

### Choosing a Consolidator

| Implementation | Module | Best For |
| :--- | :--- | :--- |
| `HeuristicEpisodeConsolidator()` | `canonarc.episodic` | Offline / zero-LLM compaction (concatenates bullet points up to `max_chars=600`). |
| `CallableEpisodeConsolidator(fn)` | `canonarc.episodic` | Custom summarizer function `(episodes, entity_names, chapter_id) -> str | ConsolidationSummary`. |
| `LLMEpisodeConsolidator(client)` | `canonarc.workflows` | Production LLM summarization via any `JsonCompletionClient` (shares `CachedDeltaExtractor` & `UsageCollector`). |

Inject a default consolidator via `WorldPlugins(episode_consolidator=...)`, or pass `consolidator=` per call:

```python
from canonarc import EpisodeInput, World, WorldPlugins
from canonarc.episodic import HeuristicEpisodeConsolidator
from canonarc.policy import ConsolidationConfig

with World(":memory:", plugins=WorldPlugins(episode_consolidator=HeuristicEpisodeConsolidator())) as world:
    tl = world.timeline("main")
    for s in range(1, 6):
        tl.episodes.index(
            s,
            [
                EpisodeInput(
                    episode_id=f"ep_patrol_{s}",
                    predicate="patrol",
                    summary=f"Guards patrolled the northern wall on watch {s}.",
                    participants={"char_guard": "actor"},
                    witnesses=["char_guard"],
                    chapter_id="ch_1",
                    salience=2.5,
                )
            ],
        )

    # 1. Zero-LLM readiness check
    eligible = tl.episodes.count_consolidatable(step=10, before_step=6, chapter_id="ch_1")
    print("Eligible episodes:", eligible)  # 5

    # 2. Automatic chapter compaction
    compacted = tl.episodes.consolidate_chapter(
        step=10,
        chapter_id="ch_1",
        config=ConsolidationConfig(
            max_salience=4.0,
            min_episodes=3,
            max_participants=5,
            epistemic_merge="intersection",  # strict POV isolation
        ),
    )
    print(compacted[0].episode_id, compacted[0].step, compacted[0].consolidated_from)
```

For manual compaction with an explicit summary string, use `tl.episodes.consolidate(step, before_step=..., summary="...", config=...)`. For sliding windows across chapters, use `tl.episodes.consolidate_auto(step, before_step=..., config=...)`.

### Built-In Safety Guards (`ConsolidationConfig`)

| Field | Default | What It Protects |
| :--- | :--- | :--- |
| `preserve_provenance` | `True` | Skips any episode referenced by an active entity or edge `caused_by_episode_id` pin, preventing dangling causal links. |
| `preserve_deceived` | `True` | Skips episodes carrying active `"deceived"` false beliefs so cover stories are never collapsed into ground truth. |
| `epistemic_merge` | `"union"` | `"union"` grants the compacted summary to anyone who knew any source episode; `"intersection"` restricts it to observers who knew **all** source episodes (strict anti-metagaming). |
| `anchor_step` | `"last_target"` | Stamps the compacted episode at the last compacted episode's step instead of `current_step`, preventing an Act I summary from outranking fresh Act V events on recency. |
| `max_participants` | `5` | Caps participants on the summary episode by frequency so cameos don't cause false entity-overlap flooding. |
| `force` | `False` | Raises `TimelineBranchConflictError` *before* calling the LLM if a child timeline forked after the target episodes. |

> [!TIP]
> **Zero-LLM Non-Destructive Phase Digests:** For round-based or hidden-role games where raw discussion should be condensed per phase without deleting underlying rows or dropping mechanical action records, use `PhaseDigestConsolidator` and `build_phase_digest_episode()` from `canonarc.presets` (paired with `SocialDeductionAdapter(include_phase_digests=True, exclude_consolidated_discussion=True)`). See [Prompt Adapters & World Policies](presets.md#17-socialdeductionadapter--zero-llm-phase-digests).

---

## 7. Common Pitfalls & Key Takeaways

> [!WARNING]
> - **Don't set `salience=10.0` on every episode.** If every event is climactic, salience loses discriminative power and nothing becomes eligible for `max_salience=4.0` consolidation. Reserve `8.0–10.0` for plot turning points, `4.5–7.5` for meaningful beats, and `1.0–4.0` for routine texture.
> - **Never pass ground-truth `EpisodeRecord`s to custom rankers.** `EpisodeRanker` receives `ProjectedEpisode` so deceived summaries and `believed_embedding` are already substituted.

**Key Takeaways:**
- Tier 6 decouples plot history from mutable entity state via N-ary `EpisodeInput` records and `caused_by_episode_id` pins.
- Retrieval stays fast and leak-free through `episodes_fts` pre-filtering → `EpistemicProjector` → 4-signal `DefaultEpisodeRanker`.
- Automated consolidation keeps long-horizon campaigns compact while protecting causal pins, deceived POVs, chronological anchoring, and child branches.

**Next Steps:** [Epistemic State & POV Projection](epistemics-and-pov.md) · [Extending `canonarc`](extending-canonarc.md) · [API Reference](api-reference.md#episodeservice-timelineepisodes)
