# Tier 5 Voice Bank & Anti-Drift Architecture

## The Problem: Error Compounding & Generation Drift

In sequential LLM generation, feeding past outputs back into the prompt without filtering creates a dangerous feedback loop:
1. In Chapter 1, the LLM generates a slightly awkward or generic dialogue line.
2. In Chapter 4, this awkward line is retrieved as a few-shot exemplar.
3. The LLM mimics the awkward phrasing, reinforcing the error until character voice collapses.

---

## The Solution: Two-Stage Anti-Drift Gate

`canonarc` guards the Voice Bank behind two strict gates:

```
Raw Output Prose
       │
       ▼
[Gate 1: Pre-LLM Deterministic Gate]
  - Extract quoted & dash dialogue across typographic styles:
    "...", “...”, „...“ / „...” (Serbian/Croatian/Polish/German),
    «...» / »...« (guillemets), 「...」 / 『...』 (CJK), and — / – / ― dash lines
  - Strip inline narrator interjections from dash dialogue
    (e.g. "– Ne znam – reče Artur – šta da radim.")
    and route stripped beats into speaker attribution windows
  - Unit count: min_words <= N <= max_words (CJK-dominant spans get a larger cap)
  - Distinctiveness: composite Root-TTR / long-word / bigram score >= min_distinctiveness
       │
   (Passes)
       ▼
DialogueCandidate
       │
       ▼
[Gate 2: Post-Polish / Quality Gate]
  - Candidate line is scored by the configured VoiceQualityScorer
  - Quality score >= min_quality (on the 0.0 - 10.0 scale)
       │
   (Passes)
       ▼
Indexed into Tier 5 Voice Bank
```

The defaults live in `VoicePolicy`: `min_words=12`, `max_words=60`, `min_distinctiveness=0.40`, and `min_quality=8.0`.

Gate 1 measures **units**, not whitespace words. `_tokenize_units` emits Unicode word units for non-CJK prose and individual CJK ideographs, Hiragana/Katakana, and Hangul syllables otherwise. A span is CJK-dominant when at least half of its units are single CJK characters; such spans use `int(max_words * 1.8)` as their upper bound (`60 -> 108`) because CJK dialogue is denser per unit.

For `N` units, `V` unique units, `B` unique adjacent unit bigrams, and (non-CJK only) `L` units of 6 or more characters, Gate 1 computes:

$$
D_{\text{non-CJK}} = \min\left(1,\; 0.55 \cdot \frac{|V|/\sqrt{N}}{5} + 0.25 \cdot \frac{L}{N} + 0.20 \cdot \frac{|B|}{N-1}\right)
$$

$$
D_{\text{CJK}} = \min\left(1,\; 0.60 \cdot \frac{|V|/\sqrt{N}}{5} + 0.40 \cdot \frac{|B|}{N-1}\right)
$$

A candidate passes Gate 1 when:
1. Its unit count lies in `[min_words, effective_max]` (Gate 1a).
2. Its composite distinctiveness satisfies `D >= VoicePolicy.min_distinctiveness` (Gate 1b — Root-TTR is one weighted component, not the whole threshold; long-word density applies only to non-CJK spans).
3. *(Optional, when `max_similarity < 1.0`)* Its maximum normalized lexical similarity (`IngestionGate.text_similarity(span, prev)`) against `existing_texts` (and earlier accepted spans in the same call) does not exceed `VoicePolicy.max_similarity` (Gate 1c). Similarity uses `rapidfuzz.fuzz.token_set_ratio` over tokenized units (falling back to unigram/bigram Jaccard if `rapidfuzz` is unavailable), catching near-duplicate catchphrases or repeated boilerplate before they flood a speaker's Voice Bank.

### Worked Numerical Example (Gate 1)

Compare three English dialogue lines against the default `VoicePolicy` (`min_words=12`, `max_words=60`, `min_distinctiveness=0.40`):

| Candidate Line | $N$ (units) | $|V|$ (unique) | $L$ ($\ge 6$ chars) | $|B|$ (bigrams) | Root-TTR | $D_{\text{non-CJK}}$ | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| *"Yes, my lord, I will do it now."* | `8` | `8` | `0` | `7` | `2.828` | `0.511` | **Reject (Gate 1a):** $N = 8 < 12$ |
| *"I know that you know that I know that we know what they know now."* | `15` | `8` | `0` | `11` | `2.066` | `0.384` | **Reject (Gate 1b):** $D = 0.384 < 0.40$ |
| *"I beseech your counsel, venerable wizard, for the realm stands upon a treacherous precipice."* | `14` | `14` | `7` | `13` | `3.742` | **`0.737`** | **Pass Gate 1** $\to$ sent to Gate 2 scorer |

Notice how Gate 1 catches all three failure modes deterministically with zero LLM calls: short filler fails the length bound, repetitive padding fails the distinctiveness threshold, and near-duplicate lines fail `max_similarity` when configured.

Rejected Gate 1 / Gate 2 candidates can be observed for diagnostics via `IngestionGate.extract_candidates(..., existing_texts=..., on_rejected=callback)`, `IngestionGate.evaluate_utterance(..., existing_texts=..., on_rejected=callback)`, or the `on_gate_rejected` hook in `EngineHooks`/`BaseEngineHooks`. Span-level length, distinctiveness, and similarity rejections fire `on_gate_rejected("gate1", span, reason, metadata)` — for similarity rejections, `reason` is `"similarity <max_sim> > <max_similarity>"` with metadata `{"similarity": ..., "max_similarity": ...}` (plus `"speaker_id"` on commit-time checks). Gate 2 rejections fire `on_gate_rejected("gate2", ...)` with score and threshold metadata.

### Text Masking & Normalization

If your localization input contains inline markup or placeholders (`[[IMG_1]]`, `<i>...</i>`, `![alt](path)`), configure the masking policy once on the `World`:

```python
from canonarc import World, WorldPolicy
from canonarc.policy import TextPolicy, VoicePolicy
from canonarc.text_masking import COMMON_MARKUP_PATTERNS

world = World(
    ":memory:",  # or a SQLite path such as "novel.sqlite"
    policy=WorldPolicy(
        text=TextPolicy(ignore_patterns=COMMON_MARKUP_PATTERNS),
        voice=VoicePolicy(
            min_words=12,
            max_words=60,
            min_distinctiveness=0.40,
            min_quality=8.0,
        ),
    ),
)
timeline = world.timeline("main")
```

`World` compiles `TextPolicy.ignore_patterns`, builds the default `IngestionGate` from `policy.voice` + `policy.text`, and passes any `WorldPlugins(text_normalizer=...)` into it. `TextPolicy` keeps regexes as strings so the policy tree stays JSON-serializable; the callable normalizer is a runtime plugin. Masked spans and the normalizer are applied **before** quote extraction, attribution-window slicing, Gate-1 length/distinctiveness scoring, and source-text alignment. This prevents HTML attribute quotes (`class="..."`) from colliding with dialogue quotes and keeps stored `VoiceExemplar.text` clean, while unexpected LLM artifacts (`TODO`, `[TRANSLATOR NOTE]`) still trigger `HeuristicVoiceQualityScorer`'s artifact penalty.

---

## Layered API & Gate Configuration

The Voice Bank is wired through the layered runtime: `WorldPolicy` is the serializable configuration tree, `World` is the runtime composition root, and `Timeline` exposes the per-timeline services.

| Layer | Entry point | Responsibility |
| :--- | :--- | :--- |
| Layer 0 (pure policy) | `WorldPolicy(graph=..., voice=VoicePolicy(...), episodic=..., text=TextPolicy(...))` | Serializable configuration: `graph`, `voice`, `episodic`, `text`, `epistemic_default`, `fuzzy_guard`, `on_embedder_mismatch`. |
| Layer 2 (runtime) | `World(store, policy=..., plugins=WorldPlugins(...))` | Immutable composition root owning the store, embedder, gate, `voice_bank`, and default scorer. |
| Layer 2 (timeline) | `timeline = world.timeline("main")` | Timeline-bound services: `timeline.voice`, `timeline.entities`, `timeline.episodes`, and `timeline.step(...)`. |
| Layer 3 (workflow) | `StepRunner(timeline, adapter=..., extractor=...)` | Retrieval + extraction + voice harvesting + atomic commit orchestration. |

`WorldPlugins` carries the non-serializable pieces: `embedder`, `gate`, `voice_scorer`, `text_normalizer`, `episode_ranker`, `episode_consolidator`, `mention_resolver`, `inflection_generator`, `observability`, and `hooks`.

Gate configuration is `WorldPolicy.voice: VoicePolicy`:

| `VoicePolicy` field | Default | Purpose |
| :--- | :--- | :--- |
| `min_words` / `max_words` | `12` / `60` | Gate-1 unit bounds (CJK upper bound is multiplied by 1.8). |
| `min_distinctiveness` | `0.40` | Gate-1 composite distinctiveness threshold. |
| `min_quality` | `8.0` | Default Gate-2 acceptance threshold. |
| `hard_filter_keys` | `("register",)` | Retrieval attributes that exclude mismatches. |
| `soft_boost_weights` | `(("tone", 0.15),)` | Retrieval additive boosts for matching attributes. |
| `addressee_boost` | `0.10` | Boost for exemplars matching the target addressee. |
| `quality_weight` | `0.05` | Weight of the normalized quality term. |
| `fallback_on_empty_hard_filter` | `True` | Retry with mismatched attributes when strict filtering returns nothing. |
| `hard_filter_mismatch_penalty` | `0.25` | Penalty applied per mismatched hard-filter key in fallback mode. |
| `hard_filter_fallback_note` | `"[Note: different {keys}]"` | Template written to `metadata["fallback_note"]` on fallback. |
| `max_similarity` | `1.0` | Maximum allowed Gate-1 lexical similarity against a speaker's existing exemplars (`1.0` disables similarity rejection; values in `(0.0, 1.0)` drop near-duplicates). |
| `enforce_gate1_on_commit` | `False` | When `True`, `commit_step()` / `voice.index()` runs full Gate 1 (length, distinctiveness, and similarity) on directly committed `VoiceExemplar`s unless `bypass_gate=True`. (When `False`, similarity is still enforced on commit if `max_similarity < 1.0`.) |

The default gate is built for you. Supply a custom one through `WorldPlugins(gate=...)`, preferably by deriving it from the same pure policy so thresholds stay in one place:

```python
from canonarc import World, WorldPlugins, WorldPolicy
from canonarc.policy import TextPolicy, VoicePolicy
from canonarc.voice import IngestionGate

policy = WorldPolicy(voice=VoicePolicy(min_distinctiveness=0.45), text=TextPolicy())

def normalize(text: str) -> str:
    return text.replace("\u00a0", " ")

gate = IngestionGate.from_policy(
    policy.voice,
    policy.text,
    text_normalizer=normalize,
)
world = World(
    ":memory:",
    policy=policy,
    plugins=WorldPlugins(gate=gate, text_normalizer=normalize),
)
```

Tier 5 activation is controlled by `GraphPolicy`, not by a `TierProfile` equality check: use `timeline.policy.graph.has_tier(5)`. `GraphPolicy` supports `TierProfile.LEXICON_ONLY`, `STATE_ONLY`, and `FULL`, explicit `enabled_tiers`, and helpers such as `GraphPolicy.full()`, `GraphPolicy.state_only()`, and `GraphPolicy.with_tiers(...)`. `WorldPolicy.state_only()` therefore disables the Voice Bank while keeping Tiers 1-4. `World.with_policy(...)` and `World.with_plugins(...)` derive variants that share the same store; a policy-derived gate is rebuilt from the new policy, while an explicitly injected gate is preserved.

---

## Harvesting: `timeline.voice.harvest` & `harvest_utterance`

Harvesting is a Timeline service. `StepTransaction` is only a staging and atomic-commit surface; orchestration and tracing live in `StepRunner`.

`timeline.voice.harvest(text, *, step, context, ...)` extracts quoted dialogue from prose, runs Gate 1 -> dyadic metadata resolution -> Gate 2 batch scoring, and returns a `VoiceHarvestResult`. It never commits; staging is explicit.

For **already-attributed or unquoted speech** (chat turns, multi-agent transcripts, or dialogue scripts where you already know `speaker_id`), use **`timeline.voice.harvest_utterance(text, *, speaker_id, step, context=None, addressee_id=None, ...)`** (backed by `IngestionGate.evaluate_utterance(...)`). It skips quote-regex scanning, loads the speaker's existing lineage texts at `step - 1` for Gate-1 similarity deduplication, applies Gate 1 + dyadic metadata resolution + Gate 2 scoring, and returns a `VoiceHarvestResult` without committing.

### Retrieval Scoping & Performance Switches

When retrieving voice exemplars via `timeline.retrieve_context(step, query)`:

- **`RetrievalQuery.voice_speakers`**: pass `"pov_only"` to fetch voice exemplars only for the active POV root speaker, or an explicit tuple of entity IDs (e.g. `("char_arthur",)`). Default `None` preserves mention-driven speaker selection.
- **`RetrievalQuery.skip_semantic_scoring=True`**: skips embedder calls during voice and episode ranking (ranking on hard/soft metadata filters, addressee boost, and quality score alone) for zero-embedder-call lookahead or analysis queries.
- **`Timeline.commit_step(..., skip_embeddings=True)`**: commits voice exemplars and episodes with empty embedding bytes (zero embedder calls), useful on temporary lookahead branches.

| Parameter | Meaning |
| :--- | :--- |
| `text` | Target-language prose to extract dialogue from. |
| `step` (required) | Current step; also sets the exemplar `step` and the Gate-1 cutoff. |
| `context` (required) | The active `StepContext` from `tx.context`; supplies scene entities for addressee inference. |
| `source_text` | Source-language text for source alignment and Gate-2 scoring. |
| `lang` | Language hint for alias/inflection resolution. |
| `prev_text` / `next_text` | Adjacent chunks used to widen attribution windows at scene boundaries. |
| `staged_delta` | Same-step `StepDelta`; overlays new entities, aliases, and edges during extraction/metadata resolution. |
| `scorer` | Per-call `VoiceQualityScorer` override; defaults to the world's configured scorer. |
| `min_quality` | Per-call Gate-2 threshold override; defaults to `world.voice_bank.gate.min_quality`. |
| `require_speaker` | Default `True`; candidates with no resolvable speaker are dropped. |
| `infer_addressee` | Default `True`; in a scene with exactly one other character, that character becomes the addressee. |
| `extra_metadata` | Extra string metadata merged into every passing exemplar. |

| `VoiceHarvestResult` field | Meaning |
| :--- | :--- |
| `exemplars` | Passing `VoiceExemplar`s, not yet committed. |
| `candidates_extracted` | Number of Gate-1 survivors that reached speaker validation. |
| `gate1_rejected` | Candidates dropped for an unresolved speaker. Span-level Gate-1 rejects are reported through hooks instead. |
| `gate2_rejected` | Candidates whose quality score fell below the effective threshold. |
| `requires_bypass_gate` | `True` when a passing exemplar is below `world.voice_bank.gate.min_quality` (possible only with a lower per-call `min_quality`); stage with `bypass_gate=...` so the write pipeline does not re-reject it. |

What `harvest` does:

1. **Tier-5 short-circuit**: Returns `VoiceHarvestResult(exemplars=[])` when `timeline.policy.graph.has_tier(5)` is false or `text` is blank.
2. **Cutoff + staged overlay**: Extracts candidates at `max(0, step - 1)`, executing Gate 1 over the active entity/alias graph and overlaying `staged_delta` so entities, aliases, and edges introduced earlier in the same step resolve immediately. If you staged a delta yourself, pass that same `StepDelta` as `staged_delta=`; `StepTransaction` does not expose its staged delta publicly.
3. **Dyadic metadata**: Looks up the active `(speaker_id -> addressee_id)` edges across `GraphPolicy.edge_layer_order` (default `("stance", "facade")`), with non-layer edges merged first and later layers overriding earlier ones. A speaker `disguise` becomes `metadata["persona"]`; a speaker `mood` is a `tone` fallback. `extra_metadata` wins last.
4. **Gate 2 batch scoring**: Scores all eligible candidates through `scorer or world.voice_scorer` (batch dispatch when supported), applies `metadata_updates` from `VoiceScoreResult`, and emits `on_gate_rejected("gate2", ...)` for failures.

### Lean loop (`timeline.step`)

```python
from canonarc import RetrievalQuery, StepDelta, World
from canonarc.models import EdgeDelta, EntityInput

world = World(":memory:")
timeline = world.timeline("main")

timeline.entities.register(
    EntityInput(entity_id="char_elena", canonical_name="Elena", kind="character"),
    aliases=["Eleni", "Elenu"],
    step=0,
)
timeline.entities.register(
    EntityInput(entity_id="char_marko", canonical_name="Marko", kind="character"),
    aliases=["Marku"],
    step=0,
)
timeline.commit_step(
    step=0,
    delta=StepDelta(
        edges=[
            EdgeDelta(
                source_id="char_elena",
                target_id="char_marko",
                relation_type="stance",
                state={"register": "Vi", "tone": "cold"},
            )
        ]
    ),
    record_checkpoint=False,
)

scene = (
    "Elena oštro pogleda Marku u oči. "
    "„Ne mešajte se u stvari koje ne razumete, gospodine, "
    "inače ćete gorko zažaliti zbog svoje radoznalosti!“"
)

with timeline.step(1, RetrievalQuery(text=scene, lang="sr")) as tx:
    harvest = timeline.voice.harvest(
        scene,
        step=1,
        context=tx.context,
        source_text='Elena looked sharply at Marko. "Do not meddle..."',
        lang="sr",
        # scorer=..., min_quality=..., extra_metadata={...} are optional.
    )
    tx.stage_exemplars(
        harvest.exemplars,
        bypass_gate=harvest.requires_bypass_gate,
    )
# The transaction commits staged exemplars atomically on clean exit.

print(harvest.candidates_extracted, harvest.gate1_rejected, harvest.gate2_rejected)
for exemplar in harvest.exemplars:
    print(exemplar.speaker_id, exemplar.addressee_id, exemplar.metadata)

context = timeline.retrieve_context(
    2,
    RetrievalQuery(text="Elena i Marko razgovaraju u biblioteci.", lang="sr"),
)
print([(exemplar.speaker_id, exemplar.metadata) for exemplar in context.voice_exemplars])
```

On clean exit, `StepTransaction` commits the staged delta, episodes, exemplars, and checkpoint in one transaction; on an exception it rolls back. `tx` exposes only `context`, `status`, `result`, `error` and the mutation methods `stage_delta`, `stage_episodes`, `stage_exemplars`, and `set_checkpoint`. It has no harvesting or extraction orchestration methods; those belong to `Timeline.voice` and `StepRunner`.

Related service methods:

- `timeline.voice.extract_candidates(text, *, source_text="", step=None, prev_text="", next_text="", lang=None, staged_delta=None) -> list[DialogueCandidate]` runs Gate 1 only.
- `timeline.voice.resolve_harvest_metadata(*, speaker_id, addressee_id, context, staged_delta, cutoff_step, infer_addressee=True) -> tuple[str | None, dict[str, str]]` resolves the addressee and dyadic metadata in isolation.
- `timeline.voice.rank_for_targets(speaker_id, targets, *, at_step, query_text="", persona=None, top_k=3) -> list[VoiceExemplar]` performs read-only dyadic exemplar re-ranking for one speaker at `at_step` (zero DB writes, zero LLM calls)—used by `apply_intent_to_context()` to synchronize Tier 5 exemplars when [Situated Intent Synthesis](situated-intent.md) shifts register or tone.
- `timeline.voice.index(step, exemplars, *, bypass_gate=False) -> list[VoiceExemplar]` indexes exemplars directly through the write pipeline (Gate 2 is enforced unless `bypass_gate=True`).

### Recommended full loop (`StepRunner`)

For an LLM-backed step, `canonarc.workflows.StepRunner` composes retrieval, extraction, harvesting, and the atomic commit:

```python
from canonarc import RetrievalQuery, StepDelta, World
from canonarc.extractors import CallableExtractor
from canonarc.models import EdgeDelta, EntityInput
from canonarc.workflows import StepRunner

world = World(":memory:")
timeline = world.timeline("main")
timeline.entities.register(
    EntityInput(entity_id="char_elena", canonical_name="Elena"), step=0
)
timeline.entities.register(
    EntityInput(entity_id="char_marko", canonical_name="Marko"), step=0
)
timeline.commit_step(
    step=0,
    delta=StepDelta(
        edges=[
            EdgeDelta(
                source_id="char_elena",
                target_id="char_marko",
                relation_type="stance",
                state={"register": "formal", "tone": "cold"},
            )
        ]
    ),
    record_checkpoint=False,
)

scene = (
    'Elena looked sharply at Marko. "Do not meddle in matters you do not '
    'understand, or you will regret your curiosity!"'
)

def extract(prompt: str, schema: dict) -> StepDelta:
    return StepDelta()  # Replace with a real LLM-backed extractor.

runner = StepRunner(timeline, extractor=CallableExtractor(extract))
result = runner.run_step(
    1,
    scene,
    query=RetrievalQuery(text=scene),
    harvest_voice=True,
)
print(result.trace.voice_harvest)
print(result.commit.exemplars if result.commit else [])
```

`run_step(..., harvest_voice=True)` opens `timeline.step`, optionally verifies a draft, extracts and normalizes a `StepDelta`, calls `timeline.voice.harvest(scene_text, step=..., context=..., source_text=scene_text, staged_delta=outcome.normalized_delta)`, and stages the results with `bypass_gate=harvest.requires_bypass_gate`. `StepRunResult` exposes `commit` (including committed `exemplars`) and `trace` (including `voice_harvest` counts and per-stage usage). `harvest_voice` defaults to `False`. A `DeltaExtractor` is required when Tier 3 is enabled, which is the default `FULL` profile; the snippet's `CallableExtractor` returns an empty delta for demonstration.

---

## Pluggable `VoiceQualityScorer` Implementations

- **`HeuristicVoiceQualityScorer`** *(default, zero-LLM)*: Deterministic scorer combining normalized Gate-1 distinctiveness, lexical diversity, a length sweet spot, attribution/metadata completeness, dialogue expressiveness, and template/markup artifact penalties. It is the world's fallback scorer when no plugin is supplied.
- **`CallableVoiceQualityScorer(fn)`**: Wraps any 1-, 2-, or 3-argument Python callable `(candidate[, metadata[, context]]) -> float | VoiceScoreResult`.
- **`LLMVoiceQualityScorer(extractor, *, batch_size=15, max_tokens=None, temperature=0.0, max_retries=1, system_prompt=..., fallback_scorer=None)`** *(Layer 3, `canonarc.workflows`)*: Batched LLM judge backed by any `JsonCompletionClient` (`OpenAICompatibleExtractor`, `CallableExtractor`, `CachedDeltaExtractor`, or a custom client). It evaluates all Gate-1 candidates from a scene in JSON batches, merges optional `metadata_updates`, and delegates failed or missing entries to `fallback_scorer` when configured.
- **`VoiceScoreResult(score, reason="", metadata_updates={})`**: Structured result returned by scorers; scores are clamped to `[0.0, 10.0]`.

Configure a default scorer through `WorldPlugins(voice_scorer=...)`, or override it per call with `timeline.voice.harvest(..., scorer=...)`.

```python
from canonarc import World, WorldPlugins
from canonarc.extractors import CallableExtractor
from canonarc.voice import (
    CallableVoiceQualityScorer,
    HeuristicVoiceQualityScorer,
    VoiceScoreResult,
)
from canonarc.workflows import LLMVoiceQualityScorer

def score(candidate, metadata, context):
    if metadata.get("register") == "formal":
        return VoiceScoreResult(score=9.1, reason="formal register")
    return 6.0

world = World(
    ":memory:",
    plugins=WorldPlugins(voice_scorer=CallableVoiceQualityScorer(score)),
)

# Any JsonCompletionClient works as the transport for the batched LLM judge.
client = CallableExtractor(lambda prompt, schema: "{}")
judge = LLMVoiceQualityScorer(
    client,
    batch_size=15,
    fallback_scorer=HeuristicVoiceQualityScorer(),
)
print(type(world.voice_scorer).__name__, judge.batch_size)
```

LLM scorers emit token usage through `record_usage(...)` into the active `UsageCollector`. `StepRunner` wraps the harvest in a `UsageCollector.stage("voice_scoring")`, so when the configured scorer emits events, the per-step snapshot is available under `result.trace.usage.stages["voice_scoring"]`. There is no shared engine-level `last_usage` / `total_usage` snapshot; the per-step `UsageCollector` trace is authoritative. Individual adapters may still expose their own local counters, but the `World` does not aggregate them.

---

## Voice Bank Retrieval: Policy-Driven Hard-Filter / Soft-Boost Cascade

When retrieving exemplars for a character or agent, `timeline.retrieve_context(step, RetrievalQuery(...))` drives Tier 5 and returns them on `StepContext.voice_exemplars`. `world.voice_bank` exposes the configured `VoiceBank`; both `rank_exemplars(...)` and `rank_exemplars_for_targets(...)` take `policy=world.policy.voice` (falling back to `VoicePolicy()` when omitted). The cascade is driven by `VoicePolicy` (defaulting to a `register` hard-filter and a `tone` soft-boost):

1. **Lineage Filter**: Only exemplars visible along the timeline lineage with `exemplar.step <= cutoff_step` are candidates. The cutoff is `step - 1` unless the query is `inclusive`.
2. **Hard Attribute Filter** (`policy.hard_filter_keys`, default `("register",)`):
   - If the active directed edge specifies a value for a hard-filter key (e.g. `register`: `formal` vs. `informal`, `ti` vs. `Vi`; or `channel`: `slack` vs. `email`), exemplars with a conflicting value are **excluded**.
   - **Sparse Fallback**: If strict filtering leaves zero candidates and `policy.fallback_on_empty_hard_filter=True`, the ranker falls back to mismatched candidates with a configurable penalty (`policy.hard_filter_mismatch_penalty`) rather than returning an empty voice bank. A `fallback_note` formatted from `policy.hard_filter_fallback_note` is added to the exemplar metadata.
3. **Composite Scoring**:
   For candidate exemplars:
   $$\text{Score} = \text{CosineSim}(q, e) + \sum_{k \in \text{soft\_boost\_weights}} w_k \cdot \mathbb{I}(\text{match}_k) + w_{\text{addr}} \cdot \mathbb{I}(\text{addressee match}) + w_{\text{qual}} \cdot \left(\frac{\text{quality}}{10}\right) - \text{penalty}$$

   `CosineSim` is `0.5` when the query text is empty; `penalty` is the sum of hard-filter mismatch penalties in fallback mode. The final value is stored on `VoiceExemplar.match_score`.

`RetrievalQuery.top_k_voice` defaults to `3` when Tier 5 is enabled and `0` disables voice retrieval. `RetrievalQuery.voice_constraints` overlays per-call constraints on top of the edge-derived attributes (for example `{"channel": "radio", "urgency": "high"}`). The query text is stripped through the same `TextProcessor` used by harvesting before it becomes the cosine query, and `prev_text` is masked for mention/halo resolution, so markup cannot dominate retrieval.

---

## Multi-Party Dyadic Voice Resolution

In scenes with multiple co-present characters (e.g., Arthur in a room with both Merlin in `ti`/`furious` and the Queen in `Vi`/`reverent`), collapsing a speaker's outgoing edges to a single arbitrary target would lock the speaker into one register and hard-filter out all other co-present registers.

`timeline.retrieve_context` and `VoiceBank.rank_exemplars_for_targets` resolve voice targets **per dyad** instead, using `resolve_speaker_voice_targets(...)` from `canonarc.voice.targets` (with `graph=` and `voice=` policy arguments):

1. **In-Scene Target Prioritization**: Outgoing edges directed to co-present characters in the scene (`in_scene_ids`) are prioritized over off-screen 1-hop neighbors. An active `facade` toward an absent character never overrides an in-scene `stance`. When no in-scene targets exist, all outgoing edges are considered.
2. **Per-Pair Layer Merging (`base < stance < facade`)**: Edges are grouped by `(speaker_id, target_id)` and merged from lowest to highest priority (`kinship`/base $\to$ `stance` $\to$ `facade`, per `GraphPolicy.edge_layer_order`).
   - Split attributes (e.g., `register` on a `kinship` edge and `tone` on a `stance` edge) combine cleanly for that pair.
   - A `facade` edge overrides outward `register`/`tone` **only for that specific addressee**, without contaminating the speaker's `stance` toward other characters in the room.
   - Masked speakers (`masked:<id>`) are restricted to outward `facade` edges only so hidden `stance` state is never leaked.
   - Per-call `RetrievalQuery.voice_constraints` override the merged edge attributes for every target.
3. **Deterministic Dyad Ordering**: Co-present targets are ordered by first mention position in `text`, then edge `valid_from_step` recency, then canonical `target_id`.
4. **Round-Robin Exemplar Allocation**: When multiple dyads are active, `VoiceBank.rank_exemplars_for_targets` scores each `(addressee_id, register, tone)` target independently, tags returned copies with `metadata["for_addressee"]`, and interleaves them via Round-Robin (deduplicated by `exemplar_id` or text) up to `top_k_voice`. Single-target scenes use `rank_exemplars` directly.
5. **Disguise Persona Filtering**: For a masked speaker whose state carries a `disguise`, retrieval first narrows candidates to exemplars whose `metadata["persona"]` matches that disguise (falling back to all candidates if none match), then retags the returned exemplars with the masked speaker id.

---

## Embedders & Adapters (`canonarc.embedders`)

By default, `canonarc` ships with `OfflineNgramEmbedder`:
- **Zero external dependencies**, 128-dimensional L2-normalized `float32` vectors.
- **Unicode & CJK-aware tokenization** (`_tokenize_units`): Tokenizes Latin/Cyrillic alphanumeric words as well as CJK ideographs, Hiragana/Katakana, and Hangul syllables, plus adjacent CJK character bigrams and character 3-grams so non-space-delimited languages work out of the box.
- **Weinberger signed CRC32 feature hashing**: Uses `zlib.crc32` for both bucket index and a `±1` sign bit to cancel hash-collision bias cleanly across Python processes. Character 3-grams are added with a smaller weight.
- **Batch Embedding**: Implements `embed_batch(texts)` (with the `embed_texts_batch()` helper) so committing batches of voice exemplars or episodes uses a single vectorized call when backed by remote/GPU embedders.
- **Embedder provenance & mismatch detection**: `SQLiteStore` (the `StorageBackend` implementation) records `embedder_id` and `embedding_dim` in `store_metadata` on first write, and infers `embedding_dim` from stored BLOB lengths for legacy databases. Compatibility is checked when Tier 5 or Tier 6 is enabled. Reopening a database with a different embedder or dimension is governed by `WorldPolicy(on_embedder_mismatch=...)`:
  - `"warn"` *(default)*: Emits a `UserWarning` advising migration.
  - `"raise"`: Raises `EmbedderMismatchError` immediately (catches both dimension mismatches and same-dimension model swaps).
  - `"reindex"`: Automatically runs `world.reindex_embeddings()` in batches on startup.
  - `"ignore"`: Suppresses the startup check (`VoiceBank` and `DefaultEpisodeRanker` still fall back to on-the-fly re-embedding on shape mismatch).
- **Batched migration**: Call `world.reindex_embeddings(batch_size=128)` at any time to re-embed all stored episodes, voice exemplars, and epistemic overrides in batches and update `store_metadata`. It returns `{"episodes": n, "voice_exemplars": n, "epistemic_overrides": n}`.

```python
from canonarc import World, WorldPolicy, WorldPlugins
from canonarc.embedders import OfflineNgramEmbedder

with World(
    "story.sqlite",
    policy=WorldPolicy(on_embedder_mismatch="reindex"),
    plugins=WorldPlugins(embedder=OfflineNgramEmbedder(dim=256)),
) as world:
    counts = world.reindex_embeddings(batch_size=128)
    print(counts)
```

### Built-in Adapters
- `CallableEmbedder(fn, batch_fn=..., embedder_id=..., dim=...)`: Wrap any custom Python function or local Sentence-Transformers model.
- `OpenAICompatibleEmbedder(model=..., base_url=..., api_key=..., dim=...)`: Zero-dependency `urllib.request` client for OpenAI, LM Studio, vLLM, or OpenRouter `/v1/embeddings` endpoints.
- `OllamaEmbedder(model=..., base_url=..., dim=...)`: Local Ollama `/api/embed` client with batch support.
- Or implement the `Embedder` protocol directly (`embed_text(str) -> np.ndarray`, optionally `embed_batch(Sequence[str]) -> list[np.ndarray]`).
