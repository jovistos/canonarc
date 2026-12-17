[← Previous: Chapter 9](ch09-character-voice-and-anti-drift-gates.md) | [Book Home](index.md) | [Next: Chapter 11 →](ch11-under-the-hood-storage-and-recursive-sql.md)

---

# Chapter 10: Closing the Neuro-Symbolic Loop — Prompts, Transactions, and Schemas

> *"A developer finally connects their 6-tier Camelot engine to a live LLM—and hits three bugs before lunch. First, the extractor LLM outputs `'the old wizard'` instead of `'char_merlin'`, spawning a duplicate ghost character. Second, an HTTP timeout halfway through Turn 85 leaves half-written state in the database. Third, calling `retrieve_context()` to write the scene and then calling an ingestion helper queries the database twice on every single turn!"*

> [!NOTE]
> **Chapter Roadmap**
> - **Prerequisites:** Chapters 1–9 (`World`, `Timeline`, `StepContext`, `StepDelta`, `POVSpec`, `VoiceExemplar`, `timeline.voice.harvest()`).
> - **Learning Objectives:**
>   1. Choose cleanly between **Pattern A (`StepRunner.run_step`)** for pre-existing text ingestion and **Pattern B (`with timeline.step(...) as tx:`)** for single-pass live generation—eliminating double retrieval.
>   2. Rely on **atomic step transactions** (`rerun_clean=True`, rollback on exception) and automatic **surface-name ID normalization**.
>   3. Render the same `StepContext` through all **6 built-in `PromptAdapter`s** (`InteractiveFictionAdapter`, `TranslationAdapter`, `SimulationAdapter`, `ConversationalAdapter`, `NarrativeToMAdapter`, and the composable `SituatedPromptAdapter`).
>   4. Add an optional pre-generation **Situated Intent Synthesis** layer (`StepRunner.prepare_turn`, `LLMIntentSynthesizer`, `apply_intent_to_context`) and stabilize extracted tokens with the **Causal Vocabulary Registry** (`VocabularyConfig`).
>   5. Cut LLM token bills and latency with `CachedDeltaExtractor` and **`TierProfile` schema pruning** (`LEXICON_ONLY`, `STATE_ONLY`, `FULL`, `GraphPolicy.with_tiers`).
> - **Theoretical Concepts:** Neuro-Symbolic Architecture (System 1 vs. System 2); ACID Step Transactions; Ingestion vs. Live Generation Loops; Pre-Generation Situated Intent Synthesis; Surface-Name Normalization & Causal Vocabulary Control; Adapter/Policy Orthogonality; Declarative Tier Pruning.
> - **New `canonarc` API Unlocked:** `timeline.step()` (`StepTransaction`), `StepRunner` (`prepare_turn`, `extract_delta`, `run_step`), `StepTrace`, `SituatedDigest`, `SituatedIntent`, `LLMIntentSynthesizer`, `apply_intent_to_context()`, `CallableExtractor` / `OpenAICompatibleExtractor` / `CachedDeltaExtractor`, all 6 `PromptAdapter`s (incl. `SituatedPromptAdapter`) & `*_config` policy factories, `TierProfile`, `GraphPolicy.with_tiers()`, `WorldPolicy.lexicon_only()` / `state_only()`, `ExtractionConfig`, `VocabularyConfig`.

---

## 10.1 The Problem: Three Classic Glue-Code Bugs

Chapters 1–9 gave us a complete 6-tier symbolic world engine (`World` + `Timeline`). Now we need to connect that deterministic world to a real (or mocked) LLM.

Watch what happens when developers write ad-hoc glue code between an LLM and a world store:

```python
# Ad-hoc glue code simulating 3 common LLM integration bugs
store = {"char_merlin": {"mood": "calm"}}
query_count = 0

def naive_turn(llm_emitted_id: str, crash_mid_turn: bool = False) -> None:
    global query_count
    # Bug 1 (Double Retrieval): Fetching context once to generate, then again to extract!
    query_count += 1
    _prompt_ctx = dict(store)
    query_count += 1
    _extract_ctx = dict(store)

    # Bug 2 (Ghost Entity Split): LLM writes surface alias "the old wizard" instead of "char_merlin"!
    store[llm_emitted_id] = {"mood": "guarded"}

    # Bug 3 (Half-Committed Crash): Error midway leaves partial mutations stranded in store!
    if crash_mid_turn:
        raise RuntimeError("LLM API timeout!")

try:
    naive_turn("the old wizard", crash_mid_turn=True)
except RuntimeError:
    pass

assert query_count == 2                     # Wasted double read!
assert "the old wizard" in store            # Duplicate ghost entity created AND left behind after crash!
```

We need a clean, rock-solid bridge between our symbolic **World** and any neural **LLM**.

---

## 10.2 Conceptual Foundations: The Bank Vault, Two Loops, Six Lenses, Situated Intent, and Vocabulary Control

### 1. The Bank Vault and the Translator's Desk (Layer 2 vs. Layer 3)

Recall Chapter 1's strict separation of concerns:
- **Layer 2 (`Timeline.step`) is the Bank Vault:** It manages an **atomic transaction**—reading `tx.context` on entry, staging deltas/exemplars inside the `with` block, and committing everything together on clean exit. If *any* unhandled exception fires inside the `with` block (API timeout, JSON error, bug in your app), **zero rows touch the database**! And with `rerun_clean=True` *(default)*, re-running Turn 85 cleanly rewinds any stale Turn 85 attempt before committing the new one.
- **Layer 3 (`PromptAdapter` + `StepRunner` + `DeltaExtractor`) is the Translator's Desk:** It sits *outside* the vault, formatting `StepContext` into clean LLM prompts, calling your LLM extractor, normalizing surface names (`"the old wizard"` $\to$ `"char_merlin"`), caching responses on disk (`CachedDeltaExtractor`), and recording a JSON-ready `StepTrace`.

### 2. Two Canonical Loops — Never Mix Them!

Pick the loop that matches *when* the scene text exists so you **never** run `retrieve_context()` twice for the same step:

```mermaid
flowchart TB
    Q{"Does scene_text ALREADY exist\nbefore this step starts?"}
    Q -- "YES (Translation, book ingestion,\nbenchmark replay)" --> PA["Pattern A: StepRunner.run_step()\n1 call: retrieve -> extract -> optional voice harvest -> commit"]
    Q -- "NO (RPG, visual novel,\nlive AI agent turn)" --> PB["Pattern B: with timeline.step(step, query) as tx:\n1. Render adapter.render(tx.context)\n2. Call generator LLM -> generated_scene\n3. runner.extract_delta(tx.context, generated_scene)\n4. tx.stage_delta(...) -> atomic commit on exit!"]
```

> [!IMPORTANT]
> **Conceptual Law 10.1 — Transactional Atomicity & Single-Pass Retrieval**
> Any unhandled exception inside `with timeline.step(...) as tx:` aborts cleanly without modifying storage. Live generation loops use `with timeline.step()` to retrieve `tx.context` **once**, while `StepRunner.run_step()` is reserved for ingesting pre-existing text in one pass.

### 3. One `StepContext`, Six Domain Lenses (`PromptAdapter`s)

`PromptAdapter`s own **zero** world rules—they simply render `StepContext` in the exact dialect your downstream LLM expects:

| PromptAdapter | Paired Policy Factory | Best For | Signature Formatting Feature |
| :--- | :--- | :--- | :--- |
| **`InteractiveFictionAdapter`** | `interactive_fiction_config()` | RPGs & visual novels | Rich Markdown with `(was: furious at step 82)` trajectories, `[facade]` tags, and dyadic voice anchors. |
| **`TranslationAdapter`** | `translation_config()` | Literary & game localization | Hides raw `char_*` IDs (`show_entity_ids=False`), emphasizes exonyms/gender/declension & `Vi`/`ti`, and supports priority-ordered `max_context_chars` trimming. |
| **`SimulationAdapter`** | `simulation_config()` | Multi-agent simulations | Compact tick-based `Agent <id> (<name>): state={...}` and numerical affinity edges. |
| **`ConversationalAdapter`** | `conversational_config()` | Multi-party dialogues / FANToM | Chronological turns with `[Turns 2–4: ... absent/unobserved]` gap markers, secondhand testimony tags, and `deduplicate_voice_against_episodes=True` *(default)*. |
| **`NarrativeToMAdapter`** | `narrative_tom_config()` | Closed-world prose Theory of Mind | Tiers `{1,2,3,4,6}` (no Tier 5 voice), slim extraction schema, and `[inferred private: ...]` mental state blocks. |
| **`SituatedPromptAdapter`** | Wraps any `PromptAdapter` | High-stakes character turns with pre-generation intent | Composes any inner adapter with a `SituatedIntent` / `SituatedDigest` block (`render_turn(ctx, digest=..., intent=...)`). |

### 4. Situated Intent Synthesis (Optional Pre-Generation Mind Layer)

Even with perfect POV retrieval, a generator LLM reading raw state fields can forget to connect a `facade` split, a `prior_state` shift, and a bystander's ignorance into a concrete social strategy. **Situated Intent Synthesis** adds a lightweight, read-only planning step *before* prose generation:

1. **`build_situated_digest(timeline, ctx)`** deterministically distills the focal character's POV state, trajectories, `facade` vs. `stance` divergences, and subjective bystander epistemic gaps (`epistemic_diff`) into a `SituatedDigest`.
2. **`LLMIntentSynthesizer`** (or any custom `IntentSynthesizer`) turns the digest + incoming stimulus into a structured **`SituatedIntent`** (`stance_mode`, `appraisal`, `behavioral_goals`, `must_conceal_or_avoid`, `relevant_episode_ids`, and dyadic `voice_overrides`).
3. **`apply_intent_to_context(timeline, ctx, intent)`** prunes irrelevant episodes (keeping causal pins) and re-ranks Tier 5 voice exemplars per addressee (`timeline.voice.rank_for_targets(...)`) to match the chosen behavioral overrides.
4. **`StepRunner.prepare_turn(step, stimulus="", *, query, mode="auto")`** orchestrates all three steps cleanly and returns a `PreparedTurn` (`raw_context`, `context`, `digest`, `intent`, `rendered_prompt`, `synthesizer_invoked`, `usage`)—also enabling counterfactual intent branching without mutating the timeline.

### 5. Paying Only for What You Use (`TierProfile`) & Causal Vocabulary Control (`VocabularyConfig`)

Not every project needs all 6 tiers! `WorldPolicy` lets you pick a declarative **`TierProfile`**—which automatically skips unused retrieval passes *and* prunes disabled tiers out of the JSON schema sent to your extractor LLM:
- **`WorldPolicy.lexicon_only()`** (`TierProfile.LEXICON_ONLY` — Tiers **1 + 4**): Glossary, exonyms, aliases, inflections. Zero delta extraction cost!
- **`WorldPolicy.state_only()`** (`TierProfile.STATE_ONLY` — Tiers **1–4**): Entities, aliases, directed edges, rolling trajectories.
- **`GraphPolicy.with_tiers((1, 2, 3, 4, 6))`**: Custom subset (e.g., `narrative_tom_config()` skips Tier 5 Voice Bank).
- **`WorldPolicy.full()`** (`TierProfile.FULL` — Tiers **1–6**): Complete narrative, voice, and epistemic engine.

To stop extractors from drifting across synonymous edge labels (`"trusts"` vs. `"ally_of"` vs. `"allied_with"`) over long runs, attach a **`VocabularyConfig`** to `ExtractionConfig(vocabulary=...)`:
- **`mode="off"` *(default)*:** Zero overhead, no prompt or schema changes.
- **`mode="reuse_or_mint"`:** Harvests active `entity_kinds`, `relation_types`, `state_keys` (and optionally `episode_predicates`) from the causal `TimelineSnapshot` at `step - 1` (`extract_vocabulary_from_snapshot()`), renders a terse active-vocabulary block in `user_prompt` only (`format_vocabulary_block()`—keeping `system_prompt` byte-for-byte static for prefix caching), and canonicalizes extracted tokens via `canonicalize_vocabulary_token()`.
- **`mode="fixed"`:** Locks extraction strictly to `seed_*` tokens and injects static JSON-schema `enum` constraints into the `StepDelta` schema.

> [!NOTE]
> **Foundations — AI Systems (Neuro-Symbolic Architecture — System 1 & System 2)**
> Cognitive scientist Daniel Kahneman (*Thinking, Fast and Slow*, 2011) contrasted fast, associative **System 1** intuition with slow, rule-consistent **System 2** reasoning—a framing widely adopted in modern **neuro-symbolic AI** (Kautz, 2022). In `canonarc`, the LLM provides fluent System 1 prose and semantic reading, while `World` provides deterministic System 2 temporal, causal, and epistemic consistency.

> [!IMPORTANT]
> **Conceptual Law 10.2 — Adapter/Policy Orthogonality & Tier Pruning**
> `PromptAdapter`s format `StepContext` without owning world policy; `WorldPolicy` (`TierProfile`) governs active tiers and automatically prunes disabled tiers from extraction prompts and schemas.

---

## 10.3 Worked Pencil-and-Paper Trace

Trace what happens inside a single live turn at **`step = 85`** when the extractor LLM emits messy natural names:

| Stage | Input / Output | What `canonarc` Does |
| :-: | :--- | :--- |
| 1 | `with tl.step(85, query) as tx:` | Retrieves `tx.context` **once** (`step < 85`) through Arthur's POV. |
| 2 | `adapter.render(tx.context)` | Renders clean prompt for the generator LLM (with Arthur's `prior_state` & voice anchors). |
| 3 | Raw LLM JSON: `{"entities": [{"entity_id": "the old wizard", "state": {"mood": "solemn"}}]}` | Notice the LLM wrote `"the old wizard"` instead of `"char_merlin"`! |
| 4 | `runner.extract_delta(tx.context, scene)` | `normalize_delta_for_timeline()` automatically maps `"the old wizard"` $\to$ **`"char_merlin"`**! |
| 5 | Exit `with` block cleanly | Atomically commits `char_merlin` at Step 85 (or rolls back completely if any exception occurred). |

> **Pause & Predict:** Why does `TranslationAdapter` hide raw `char_arthur` IDs (`show_entity_ids=False` by default) in the **translation prompt**, while `StepRunner.extract_delta()` still includes canonical `char_arthur` IDs in the **extraction prompt**?
>
> <details>
> <summary>Check Answer</summary>
>
> Putting raw `char_arthur` strings into a literary translation prompt risks the translator LLM accidentally leaking `char_arthur` into the published Serbian or French novel! Meanwhile, the JSON extractor *never* outputs user-facing prose—it outputs `StepDelta` JSON and needs exact `char_arthur` IDs so graph updates land on the right node.
>
> </details>

---

## 10.4 Engineering It in `canonarc`: Live Transactions, Ingestion Caching & Adapter Lenses

### Example 1 — Single-Pass Live Generation, Surface-Name Normalization & Crash Safety

```python
from canonarc import AliasRecord, POVSpec, RetrievalQuery, World
from canonarc.extractors import CallableExtractor
from canonarc.models import EntityInput
from canonarc.presets import InteractiveFictionAdapter
from canonarc.workflows import StepRunner

# Deterministic stand-in for OpenAICompatibleExtractor.from_gemini() / from_deepseek() / from_lmstudio()
def mock_messy_extractor(prompt: str, schema: dict) -> str:
    # Deliberately emits the surface alias "the old wizard" instead of "char_merlin"!
    return '{"entities": [{"entity_id": "the old wizard", "state": {"mood": "solemn"}}]}'

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.register(EntityInput(entity_id="char_arthur", canonical_name="Arthur"), step=0)
    tl.entities.register(
        EntityInput(entity_id="char_merlin", canonical_name="Merlin", state={"mood": "calm"}),
        aliases=[AliasRecord(alias="the old wizard", entity_id="char_merlin", kind="epithet")],
        step=0,
    )

    adapter = InteractiveFictionAdapter()
    runner = StepRunner(tl, adapter=adapter, extractor=CallableExtractor(mock_messy_extractor))
    query = RetrievalQuery(text="Arthur turned to the old wizard.", pov=POVSpec.single("char_arthur"))

    # Pattern B: Single-pass live generation transaction (zero double-retrieval!)
    with tl.step(85, query) as tx:
        prompt = adapter.render(tx.context)
        assert "Arthur" in prompt and "Merlin" in prompt
        generated_scene = "The old wizard lowered his staff and spoke solemnly."
        outcome = runner.extract_delta(tx.context, generated_scene)
        tx.stage_delta(outcome.normalized_delta)

    # Surface alias "the old wizard" was automatically normalized to "char_merlin"!
    merlin = next(e for e in tl.snapshot(85).entities if e.entity_id == "char_merlin")
    assert merlin.state["mood"] == "solemn"

    # Crash safety: an exception inside `with tl.step(...)` aborts without modifying the DB!
    try:
        with tl.step(86, query) as tx:
            tx.stage_delta(outcome.normalized_delta)
            raise RuntimeError("Simulated LLM outage!")
    except RuntimeError:
        pass
    assert tl.info().head_step == 85  # Step 86 never committed!
```

### Example 2 — Pre-Existing Text Ingestion (`StepRunner.run_step`), Disk Cache, Adapters & `TierProfile`

```python
import tempfile

from canonarc import RetrievalQuery, World, WorldPolicy
from canonarc.extractors import CachedDeltaExtractor, CallableExtractor
from canonarc.models import EntityInput
from canonarc.presets import InteractiveFictionAdapter, TranslationAdapter
from canonarc.workflows import StepRunner

call_count = 0

def counted_extractor(prompt: str, schema: dict) -> str:
    global call_count
    call_count += 1
    return '{"entities": [{"entity_id": "char_arthur", "state": {"mood": "resolute"}}]}'

with tempfile.TemporaryDirectory() as cache_dir, World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.register(
        EntityInput(
            entity_id="char_arthur",
            canonical_name="Arthur",
            base_attributes={"target_name": "Artur", "gender": "M", "declension": "type_1"},
        ),
        step=0,
    )

    cached = CachedDeltaExtractor(CallableExtractor(counted_extractor, model="mock-v1"), cache_dir=cache_dir)
    runner = StepRunner(tl, adapter=InteractiveFictionAdapter(), extractor=cached)

    # Pattern A: Pre-existing scene ingestion (1 call: retrieve -> extract -> voice harvest -> commit)
    scene = 'Arthur stepped forward and declared, "We shall fortify every northern watchtower before winter storms descend upon Camelot."'
    result = runner.run_step(10, scene, query=RetrievalQuery(text=scene), harvest_voice=True)
    assert result.commit is not None
    assert call_count == 1
    assert result.trace.step == 10

    # Re-running the exact same step hits the SHA-256 disk cache (zero extra LLM calls!)
    runner.run_step(10, scene, query=RetrievalQuery(text=scene))
    assert call_count == 1

    # Compare two PromptAdapter lenses over the exact same StepContext
    ctx = tl.retrieve_context(11, RetrievalQuery(text="Arthur inspected the walls."))
    if_prompt = InteractiveFictionAdapter().render(ctx)
    tr_prompt = TranslationAdapter().render(ctx)
    assert "char_arthur" in if_prompt
    assert "char_arthur" not in tr_prompt and "Artur" in tr_prompt  # Clean human names for translation!

# TierProfile pruning: LEXICON_ONLY skips Tier 3 delta extraction automatically
with World(":memory:", policy=WorldPolicy.lexicon_only()) as lex_world:
    lex_tl = lex_world.timeline("main")
    lex_runner = StepRunner(lex_tl, extractor=CallableExtractor(counted_extractor))
    lex_ctx = lex_tl.retrieve_context(1, RetrievalQuery(text="Arthur"))
    skipped = lex_runner.extract_delta(lex_ctx, "Arthur rode north.")
    assert skipped.skipped_by_policy is True
```

### Example 3 — Situated Intent Synthesis (`prepare_turn`) & Causal Vocabulary Registry (`VocabularyConfig`)

```python
from canonarc import POVSpec, RetrievalQuery, StepDelta, World
from canonarc.models import EdgeDelta, EntityDelta, EntityInput
from canonarc.presets import InteractiveFictionAdapter, SituatedPromptAdapter
from canonarc.workflows import (
    ExtractionConfig,
    SituatedIntent,
    StepRunner,
    VocabularyConfig,
    canonicalize_vocabulary_token,
    extract_vocabulary_from_snapshot,
    format_vocabulary_block,
)

class StubIntentSynthesizer:
    def synthesize(self, ctx, digest, *, stimulus=""):
        return SituatedIntent(
            focal_entity_id=digest.focal_entity_id,
            stance_mode="guarded",
            appraisal="Keep the facade polite while hiding private distrust.",
            behavioral_goals=["Deflect Mordred's question about the border."],
            must_conceal_or_avoid=["dragon prophecy"],
        )

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur", state={"mood": "calm"}),
            EntityInput(entity_id="char_mordred", canonical_name="Mordred", state={"mood": "calm"}),
        ],
        step=0,
    )
    tl.commit_step(
        1,
        delta=StepDelta(
            edges=[
                EdgeDelta(source_id="char_arthur", target_id="char_mordred", relation_type="stance", state={"trust": "low"}),
                EdgeDelta(source_id="char_arthur", target_id="char_mordred", relation_type="facade", state={"register": "Vi"}),
            ]
        ),
    )

    # 1. Situated Intent Synthesis via StepRunner.prepare_turn + SituatedPromptAdapter
    situated_adapter = SituatedPromptAdapter(InteractiveFictionAdapter())
    runner = StepRunner(tl, adapter=situated_adapter, intent_synthesizer=StubIntentSynthesizer())
    turn = runner.prepare_turn(
        2,
        "Mordred asked about the northern patrol.",
        query=RetrievalQuery(text="Arthur faced Mordred.", pov=POVSpec.single("char_arthur")),
        mode="always",
    )
    assert turn.intent is not None and turn.intent.stance_mode == "guarded"
    assert "dragon prophecy" in turn.rendered_prompt

    # 2. Causal Vocabulary Registry (reuse_or_mint + deterministic token canonicalization)
    vocab_cfg = VocabularyConfig(
        mode="reuse_or_mint",
        seed_relation_types=("stance", "facade"),
        max_relation_types=8,
    )
    vocab_snap = extract_vocabulary_from_snapshot(tl.snapshot(1, include_edges=True), vocab_cfg)
    header, body = format_vocabulary_block(vocab_snap, vocab_cfg)
    assert "stance" in body and "facade" in body
    assert canonicalize_vocabulary_token("Stance", vocab_snap.relation_types) == "stance"
    assert canonicalize_vocabulary_token("SecretAlly", vocab_snap.relation_types) == "secret_ally"
    assert ExtractionConfig(vocabulary=vocab_cfg).vocabulary.enabled is True
```

---

## 10.5 Design Trade-Offs: Built-in Zero-Dep HTTP Extractors vs. Custom SDK Callbacks

- **Zero-Dependency Built-In Clients:** `OpenAICompatibleExtractor.from_gemini()`, `.from_deepseek()`, and `.from_lmstudio()` use Python's stdlib `urllib.request` with automatic `<think>` stripping, Markdown fence cleanup, `429`/`5xx` retries, and Pydantic validation-error repair loops—zero extra `pip` packages needed.
- **Wrapping Existing SDKs (`CallableExtractor(messages_fn=...)`):** If your stack already uses LangChain, Anthropic, or Google GenAI, pass `messages_fn(system_prompt, user_prompt, schema)` so `canonarc` keeps the static `system_prompt` separate from the dynamic `user_prompt` (preserving provider prompt prefix caching!).

---

## 10.6 Running Case Study: *The Chronicles of Camelot* (Part 10 — Part III Finale)

Let us run a complete, end-to-end **neuro-symbolic Camelot turn** uniting Parts I, II, and III: Arthur's POV projection (with trajectory + facade shielding + dyadic voice), prompt rendering, dialogue generation, vetted voice harvesting, and normalized delta extraction inside a single atomic transaction:

```python
from canonarc import EpisodeInput, POVSpec, RetrievalQuery, StepDelta, VoiceExemplar, World
from canonarc.extractors import CallableExtractor
from canonarc.models import EdgeDelta, EntityDelta, EntityInput
from canonarc.presets import InteractiveFictionAdapter
from canonarc.workflows import StepRunner

def camelot_extractor(prompt: str, schema: dict) -> str:
    return (
        '{"entities": [{"entity_id": "Arthur", "state": {"mood": "composed"}}],'
        ' "episodes": [{"episode_id": "ep_truce_95", "predicate": "truce",'
        ' "summary": "Arthur and Merlin agreed to inspect the northern border together.",'
        ' "participants": {"char_arthur": "actor", "char_merlin": "ally"},'
        ' "witnesses": ["char_arthur", "char_merlin"], "salience": 8.0}]}'
    )

with World(":memory:") as world:
    camelot = world.timeline("main")
    camelot.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur", state={"mood": "calm"}),
            EntityInput(entity_id="char_merlin", canonical_name="Merlin", state={"mood": "calm"}),
        ],
        step=0,
    )
    camelot.commit_step(
        82,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="char_arthur", state={"mood": "furious"}, caused_by_episode_id="ep_arg_82")],
            edges=[EdgeDelta(source_id="char_arthur", target_id="char_merlin", relation_type="stance", state={"register": "Vi", "tone": "guarded"})],
            episodes=[
                EpisodeInput(
                    episode_id="ep_arg_82",
                    predicate="argument",
                    summary="Arthur confronted Merlin over the concealed dragon prophecy.",
                    participants={"char_arthur": "actor", "char_merlin": "target"},
                    witnesses=["char_arthur", "char_merlin"],
                    salience=9.0,
                )
            ],
        ),
        exemplars=[
            VoiceExemplar(
                step=82,
                speaker_id="char_arthur",
                addressee_id="char_merlin",
                text="I beseech your wise counsel, venerable wizard, for the realm stands upon a razor edge.",
                metadata={"register": "Vi", "tone": "guarded"},
                quality_score=9.4,
            )
        ],
    )
    camelot.commit_step(90, delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "calm"})]))

    adapter = InteractiveFictionAdapter()
    runner = StepRunner(camelot, adapter=adapter, extractor=CallableExtractor(camelot_extractor))
    query = RetrievalQuery(text="Arthur faced Merlin in the council hall.", pov=POVSpec.single("char_arthur"))

    with camelot.step(95, query) as tx:
        prompt = adapter.render(tx.context)
        assert "(was: furious at step 82)" in prompt
        assert "venerable wizard" in prompt

        generated_scene = 'Arthur told Merlin, "Ride beside me at daybreak so we may inspect the northern watchtowers and restore trust across Camelot."'
        outcome = runner.extract_delta(tx.context, generated_scene)
        harvest = camelot.voice.harvest(generated_scene, step=95, context=tx.context, staged_delta=outcome.normalized_delta)
        tx.stage_delta(outcome.normalized_delta)
        tx.stage_exemplars(harvest.exemplars)

    assert camelot.info().head_step == 95
    assert any(ep.episode_id == "ep_truce_95" for ep in camelot.episodes.query())
    print("Part III complete! Neuro-symbolic Camelot turn committed cleanly at Step 95.")
```

### Cliffhanger — Ready to Open the Black Box?

You have now mastered every conceptual layer of stateful narrative intelligence—from discrete clocks and social multigraphs to branching multiverses, computational Theory of Mind, salience forgetting curves, character voice gates, and live neuro-symbolic loops!

Only two big engineering questions remain for **Part IV — Systems Internals, Production Engineering, and Research Evaluation**:
1. **Under the Hood (Chapter 11):** How does a single zero-server SQLite file resolve branching trees, `prior_state` trajectories, FTS5 search, and resumable crash checkpoints (`plan_resume`) in milliseconds?
2. **Engineering at Scale (Chapter 12):** How do production teams bootstrap 500-chapter **Series Bibles**, catch translation/continuity/epistemic/fact bugs automatically *before* commit with **14 deterministic QA rules** (5 default + 9 opt-in), prevent duplicate entities, and benchmark narrative AI?

---

## 10.7 Chapter Summary & Core Laws

- **Conceptual Law 10.1 (Transactional Atomicity & Single-Pass Retrieval):** Unhandled exceptions inside `with timeline.step(...) as tx:` leave storage untouched; use `with timeline.step()` for live generation (single read) and `StepRunner.run_step()` for pre-existing text ingestion.
- **Conceptual Law 10.2 (Adapter/Policy Orthogonality & Tier Pruning):** `PromptAdapter`s format `StepContext` without owning policy; `WorldPolicy` (`TierProfile`) controls active tiers and automatically prunes disabled tiers from extraction schemas.
- **Normalization & Caching:** `StepRunner.extract_delta()` resolves LLM-emitted surface aliases back to canonical IDs, and `CachedDeltaExtractor` makes dev/CI runs reproducible and zero-cost on cache hits.

---

## 10.8 Exercises

*(Check your answers in [Appendix D](appendices.md#chapter-10-solutions).)*

### Tier A — Conceptual & Pencil-and-Paper

1. **Exercise 10.1 (Choosing the Right Loop):** For each application below, state whether you should use **Pattern A (`StepRunner.run_step`)** or **Pattern B (`with timeline.step(...) as tx:`)**, and why:
   - (a) Translating a finished 400-page fantasy novel chapter by chapter.
   - (b) Running a live interactive RPG where an LLM narrates the player's next turn.
   - (c) Replaying a saved FANToM dialogue transcript to test Theory-of-Mind recall.
2. **Exercise 10.2 (Matching `(TierProfile, PromptAdapter)` to Domains):** Pick the best `(policy factory, PromptAdapter)` pair for: (a) a static localization glossary checker with zero LLM extraction, (b) a closed-world Sally–Anne prose ToM benchmark, and (c) a tick-based multi-agent resource negotiation sim.
3. **Exercise 10.3 (Why `rerun_clean=True` Matters):** Suppose Turn 40 committed an episode `ep_40`, and then you tweak your prompt and re-run Turn 40 with `rerun_clean=True`. What does `Timeline.step()` do automatically on exit, and what safety guard fires if a child branch forked at Step 40?

### Tier B — Guided Coding Labs

4. **Exercise 10.4 (Crash Rollback & Clean Rerun Idempotency):** Seed `char_arthur` (`mood="calm"`) at `step=0`. First, open `with tl.step(10, RetrievalQuery(text="Arthur")) as tx:`, stage `mood="panicked"`, and raise `ValueError("abort")`—asserting Arthur is still `"calm"` at `step=11`. Next, commit `mood="tense"` at `step=10`, then re-run `step=10` inside `with tl.step(10, ..., rerun_clean=True) as tx:` staging `mood="resolute"`, and assert Arthur's final mood at `step=11` is `"resolute"`.
5. **Exercise 10.5 (One Context, Three Adapter Lenses):** Build a Camelot `StepContext` at Step 10 containing `char_arthur` (`target_name="Artur"`, `gender="M"`, `mood="calm"`) and `ep_council` witnessed by Arthur. Render the exact same `ctx` with `InteractiveFictionAdapter()`, `TranslationAdapter()`, and `ConversationalAdapter()`, asserting that `"char_arthur"` appears in `InteractiveFictionAdapter`, `"Artur"` appears (and `"char_arthur"` does **not** appear!) in `TranslationAdapter`, and `"Conversation Context"` appears in `ConversationalAdapter`.

### Tier C — Open-Ended Design Challenge

6. **Exercise 10.6 (Two-Model Cost Architecture):** Design a production pipeline that uses a frontier reasoning model only for creative dialogue generation, while routing `StepDelta` extraction and Gate-2 voice scoring through a fast, cheap local or flash model wrapped in `CachedDeltaExtractor`—and explain how `StepTrace` lets you audit cost per chapter.

---

[← Previous: Chapter 9](ch09-character-voice-and-anti-drift-gates.md) | [Book Home](index.md) | [Next: Chapter 11 →](ch11-under-the-hood-storage-and-recursive-sql.md)
