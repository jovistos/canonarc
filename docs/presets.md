# Prompt Adapters & World Policies

CanonArc keeps domain behavior in three separate layers instead of one engine facade:

| Layer | Object | Owns | Serializable? |
| :--- | :--- | :--- | :--- |
| **0 — policy** | `WorldPolicy` (and its `GraphPolicy`, `VoicePolicy`, `EpisodicPolicy`, `TextPolicy`, `FuzzyEntityGuardConfig` children) | *What* the world is allowed to do: active tiers, edge layering, voice gate thresholds, episodic scoring, fuzzy-name matching, text ignore patterns. | Yes — frozen dataclasses, no I/O, no runtime objects. |
| **3 — prompt rendering** | `PromptAdapter` (built-ins: `InteractiveFictionAdapter`, `TranslationAdapter`, `SimulationAdapter`, `ConversationalAdapter`, `NarrativeToMAdapter`, `SocialDeductionAdapter`, `SituatedPromptAdapter`) | *How* a retrieved `StepContext` becomes prompt text, plus extraction instructions and the extraction JSON schema. | No runtime state; adapters own **no** policy, storage, or LLM client. |
| **3 — orchestration** | `StepRunner(timeline, adapter=..., extractor=...)` | Retrieve → render/extract → normalize → atomic commit. | Holds a `Timeline` handle and optional plugins. |

`World` is the composition root: `World(store=":memory:", *, policy=None, plugins=None)` accepts a path, a `SQLiteStore`, or any `StorageBackend`, and hands out `Timeline` handles through `world.timeline(timeline_id="main")`. It also exposes `world.with_policy(policy)` and `world.with_plugins(**overrides)`. Changing the domain prompt format never mutates the policy, and changing the policy never requires a new adapter class.

```python
from canonarc import RetrievalQuery, World
from canonarc.presets import InteractiveFictionAdapter, interactive_fiction_config

world = World(":memory:", policy=interactive_fiction_config())
timeline = world.timeline("main")
adapter = InteractiveFictionAdapter()

ctx = timeline.retrieve_context(1, RetrievalQuery(text="Arthur confronts Merlin."))
prompt = adapter.render(ctx)
```

Runtime-only dependencies (embedder, ingestion gate, episode ranker/consolidator, mention resolver, inflection generator, voice scorer, observability policy, text normalizer, hooks) belong to `WorldPlugins`, not to a policy:

```python
from canonarc import World
from canonarc.presets import simulation_config

world = World(":memory:", policy=simulation_config())
world = world.with_policy(simulation_config(epistemic_default="closed"))
world = world.with_plugins(embedder=None)  # None falls back to the default plugin
```

---

## 1. Built-In Prompt Adapters

Every built-in adapter implements:

- `render(ctx: StepContext) -> str`
- `extraction_instructions() -> str`
- `extraction_schema(config: WorldPolicy) -> dict[str, Any]` (inherited from `BasePromptAdapter`)

The inherited schema builder calls `build_extraction_schema(config.graph, ExtractionConfig(schema=self.schema_options))`, so the JSON schema follows the **World's** active tiers while each adapter can declare its own `ExtractionSchemaOptions` (`schema_options` class attribute). Episodes render in retrieval-score order for `InteractiveFictionAdapter`, `TranslationAdapter`, and `SimulationAdapter` (`order_episodes_by="score"`); `ConversationalAdapter` and `NarrativeToMAdapter` default to chronological order (`"step"`). `show_awareness` / `show_ignorant` only add tags when the context carries an omniscient view — POV contexts suppress ground-truth awareness by design.

### 1.1 `InteractiveFictionAdapter`

Designed for visual novels (Ren'Py), RPGs, and text adventures.

```python
from canonarc.presets import InteractiveFictionAdapter

InteractiveFictionAdapter(
    include_background_edges=False,
    order_episodes_by="score",
    show_awareness=True,
    show_ignorant=False,
)
```

- Renders only co-present `ctx.entities` (no off-screen roster) under `#### Characters Present & State:`, including mood, active disguise (`disguised as: ...`, plus `(pierced)` when the POV pierces it), `status`, private state, and the prior-mood trail (`was: furious at step 82`).
- Renders `ctx.active_edges` under `#### Interpersonal Stances & Register:`. `stance` / `facade` edges use `register`, `tone`, and `trust` defaults; other relation types fall back to `[relation_type]` plus their state pairs.
- `include_background_edges=True` adds `ctx.background_edges` under `#### Off-Screen Ties (Not Present in Scene):`.
- `| ignorant: ...` annotations are restricted to co-present scene characters/agents (`kind` `"character"` or `"agent"`, excluding masked entities).
- Voice exemplars render with their `[register, tone]` tag and any fallback note.

`InteractiveFictionAdapter(show_ignorant=True)` output:

```markdown
### Active Scene Narrative Context (Step: 95)

#### Characters Present & State:
- **Arthur** (char_arthur): mood: calm (was: furious at step 82)
- **Merlin** (char_merlin): mood: calm, disguised as: beggar (pierced) [private: intent=guard_crown]
- **Mordred** (char_mordred): mood: neutral

#### Interpersonal Stances & Register:
- char_arthur → char_merlin: register=formal, tone=neutral, trust=0.2 (because: Reconciled in the council chamber)
- char_mordred → char_arthur [facade]: register=formal, tone=devoted, trust=0.8

#### Episodic Memory (Relevant Past Events):
- [Step 82 | argument @ loc_council_chamber | witnessed by: char_arthur, char_merlin | ignorant: char_mordred] Arthur and Merlin had a bitter argument over the stolen crown.

#### Voice Bank (Historical Dialogue Anchors):
- char_arthur [formal, calm]: "I beseech your counsel, venerable wizard, for the kingdom stands upon the precipice."
```

### 1.2 `TranslationAdapter`

Designed for literary and video-game localization pipelines (for example the [blebel-ai-book-translator](https://github.com/jovistos/blebel-ai-book-translator)). It emphasizes declension/gender, target exonyms, entity kinds, translator notes, T–V register, and historical episodic context.

```python
from canonarc.presets import TranslationAdapter

TranslationAdapter(
    lexicon_only=False,
    include_background_edges=False,
    show_entity_ids=False,
    include_kind=True,
    extra_attributes=("notes",),
    max_attr_chars=160,
    empty_text="",
    max_voice_per_speaker=None,
    max_context_chars=None,
    entity_grouping="flat",
    section_headers=None,
    order_episodes_by="score",
    show_awareness=True,
    show_ignorant=False,
)
```

- By default it renders **human-readable display names** with no raw `char_*` / `loc_*` IDs, which can otherwise leak into translated output. Extraction messages always pass canonical `entity_id`s to the extractor, regardless of this adapter setting. Colliding canonical names are disambiguated automatically with `[kind]` (when the kinds differ) or `({entity_id})` (when name and kind both collide).
- `show_entity_ids=True` restores raw IDs on entities, edges, episodes, and voice exemplars.
- `include_kind` is `True`, `"non_character"`, or `False`; `extra_attributes` are appended per entity and capped by `max_attr_chars` at a word boundary (`None` disables the cap).
- `entity_grouping`:
  - `"flat"` *(default)* renders all scene entities in one block.
  - `"cast_and_glossary"` separates characters + active register edges (state header) from non-character entities (glossary header), omitting whichever section is empty.
  - `"by_kind"` groups non-character entities into deterministic `### <Kind>` subsections (`Locations`, `Organizations`, `Artifacts`, `Items`, `Terms & Glossary`, ...) and suppresses redundant inline `[kind]` tags. In `lexicon_only` mode all entities — including characters — are grouped by kind.
- `lexicon_only=True` renders the Tier 1 glossary block only: no mood values and no active-edge lines (background edges still render only if you explicitly enable them). Pair it with a World policy that also disables those tiers (see [One Schema, Many Tier Profiles](#6-one-schema-many-tier-profiles)).
- `section_headers` overrides any subset of `DEFAULT_TRANSLATION_SECTION_HEADERS` keys: `"state"`, `"glossary"`, `"background_edges"`, `"episodes"`, `"voice"`.
- `max_voice_per_speaker` caps exemplars per speaker while preserving rank order. `max_context_chars` trims whole lines (never mid-line) in reverse priority order: **background edges → episodes → voice exemplars → active edges → glossary entities → character entities**, pruning emptied `### <Kind>` subheadings and logging a warning when binding lines are dropped.
- Empty sections omit their headers; a completely empty `StepContext` returns `empty_text` (default `""`).
- Episodes render as `- [Step N | <awareness tags>] <summary>` — deliberately without predicate or location, to keep the translation prompt focused.

`TranslationAdapter()` output:

```markdown
## Scene character state & register — binding
- Arthur [character]: target='Artur', M, type_1 [mood: calm]; notes: clipped royal cadence
- Merlin [character]: target='Merlin', M, type_1 [mood: calm]
- Iron Citadel [location]: target='Gvozdena citadela', F
- Arthur → Merlin: register=Vi, tone=calm

## Relevant narrative episodes — context
- [Step 82 | witnessed by: Arthur, Merlin] Arthur and Merlin argued fiercely over the war plans.

## Character voice bank — stylistic anchor
- Arthur (Vi): "Molim vas da me saslušate pažljivo, jer kraljevstvo visi o koncu sudbine."
```

`TranslationAdapter(lexicon_only=True)` output for the same context:

```markdown
## Terminology & glossary — binding
- Arthur [character]: target='Artur', M, type_1; notes: clipped royal cadence
- Merlin [character]: target='Merlin', M, type_1
- Iron Citadel [location]: target='Gvozdena citadela', F

## Relevant narrative episodes — context
- [Step 82 | witnessed by: Arthur, Merlin] Arthur and Merlin argued fiercely over the war plans.

## Character voice bank — stylistic anchor
- Arthur (Vi): "Molim vas da me saslušate pažljivo, jer kraljevstvo visi o koncu sudbine."
```

### 1.3 `SimulationAdapter`

Designed for multi-agent autonomous simulations and social-dynamics runs. Surfaces observable agent state, directed affinity/stance edges, shared episodic events, and past utterance anchors. Voice exemplars appear as plain `speaker: text` anchors — this adapter does not render register/tone tags.

```python
from canonarc.presets import SimulationAdapter

SimulationAdapter(
    include_background_edges=False,
    order_episodes_by="score",
    show_awareness=True,
    show_ignorant=False,
)
```

`SimulationAdapter()` output:

```markdown
=== Agent Simulation State (Tick 120) ===
Agent agent_01 (Alice): state={'energy': 80, 'morale': 'optimistic'}
Agent agent_02 (Bob): state={'energy': 55}
Relation [stance] agent_01 -> agent_02: {'affinity': 0.85, 'stance': 'cooperative'}
Episodic Memory:
  [Tick 42 | item_transfer] Alice shared her medical supplies with Bob
Past Utterance Anchors:
  agent_01: We should pool our rations before crossing the mountain pass.
```

Entities render as `Agent <id> (<name>): state={...}`, edges as `Relation [<type>] <source> -> <target>: <state dict>`, episodes as `[Tick N | predicate] summary`, and voice exemplars as `speaker: text`. `include_background_edges=True` adds an `Off-Screen Relations:` block.

### 1.4 `ConversationalAdapter`

Designed for multi-party dialogues, meetings, and Theory-of-Mind transcripts (for example FANToM). It defaults to chronological ordering (`order_episodes_by="step"`) and epistemic-safe rendering, so POV-scoped prompts are not polluted by omniscient awareness or ignorance tags.

```python
from canonarc.presets import ConversationalAdapter

ConversationalAdapter(
    include_background_edges=False,
    order_episodes_by="step",
    show_awareness=False,
    show_ignorant=False,
    default_location_id="room",
    away_location_id="away",
    deduplicate_voice_against_episodes=True,
)
```

- Renders participants, active (and optionally background) relations, `#### Conversation History:` for episodes and gap markers, and `#### Prior Utterances:` for Tier 5 voice exemplars.
- `deduplicate_voice_against_episodes=True` *(default)* omits rendered Tier 5 voice exemplars whose normalized text is already contained inside a rendered episode summary, preventing duplicate quotes from consuming prompt budget. Set `False` to always render all retrieved voice exemplars.
- When `order_episodes_by="step"` and `ctx.view` is a `POVView` with `episode_gaps`, unobserved step ranges are interleaved chronologically as `[Turns 2–4: 3 turns occurred while absent/unobserved]` without revealing hidden content.
- When `len(ctx.pov_chain) >= 2`, renders a perspective header from `ctx.entity_names`. Directly co-witnessed turns are annotated `| co-present`; turns known only through secondhand testimony render as `[Turn 6 | reported at Turn 7 (secondhand by Bob)]` (or `| shared briefing` for group briefings) and never leak the original room witnesses or deception status.
- Omniscient contexts additionally render `#### Character Beliefs & Misconceptions:`.
- `default_location_id` / `away_location_id` are used by `extraction_instructions()` to describe presence transitions (`state["location_id"]="room"` vs `"away"`).
- For recap/overhearing ingestion, the helpers moved to `canonarc.analysis`: `ConversationalAnalysisService`, `link_recap_or_overhearing(timeline, ...)`, `detect_joining_participants`, `find_unobserved_episodes`, `get_presence_segments`, `get_absence_intervals`, and `get_segment_cohort`.

`ConversationalAdapter()` output:

```markdown
### Conversation Context (Turn 8)
Perspective: What Alice knows about Bob's knowledge
Co-presence: Alice and Bob were co-present and directly heard the turns marked `co-present` together.

#### Participants:
- **Alice** (char_alice) (location_id=loc_room)
- **Bob** (char_bob) (location_id=loc_room)

#### Conversation History:
- [Turns 2–4: 3 turns occurred while absent/unobserved]
- [Turn 5 | disclosure @ loc_room | co-present] Alice says the dinner is at 8pm.
- [Turn 6 | reported at Turn 7 (secondhand by Bob)] Bob told Charlie that the keys are under the mat.
```

### 1.5 `NarrativeToMAdapter`

Designed for prose narratives and social/pragmatic Theory-of-Mind reasoning (OpenToM, ToMi, Faux Pas, BigToM, white lies, sarcasm, insincere praise). It distinguishes observable state from private mental state and renders beliefs, facades, and provenance without leaking ground truth through a POV.

```python
from canonarc.presets import NarrativeToMAdapter

NarrativeToMAdapter(
    include_background_edges=False,
    order_episodes_by="step",
    show_awareness=False,
    show_ignorant=False,
)
```

- Pair it with `narrative_tom_config()`, whose `GraphPolicy` activates tiers `{1, 2, 3, 4, 6}` (Tier 5 Voice Bank disabled).
- It overrides the class-level `schema_options` with `DEFAULT_NARRATIVE_TOM_SCHEMA_OPTIONS` — a compact schema without aliases, base attributes, entity removal, flashbacks, hierarchy, salience, metadata, or advanced epistemic fields.
- `private_state` renders as `[inferred private: ...]`; genuine attitudes use `stance` edges and outward contradictions use `facade` edges.
- Narrative events share the conversational formatting: chronological order by default, `| co-present`, secondhand provenance lines, and interleaved `EpisodeGap` markers, all from POV-projected metadata.

`NarrativeToMAdapter()` output:

```markdown
### Narrative Context (Step 5)
Perspective: What Anne knows about Sally's knowledge

#### Entities & Mental States:
- **Anne** (char_anne) (location_id=loc_kitchen) [inferred private: true_feeling=anxious]
- **Sally** (char_sally) (location_id=loc_garden)

#### Interpersonal Relations & Facades:
- Anne → Sally [facade]: tone=polite

#### Narrative Events:
- [Step 3 | item_transfer @ Kitchen] Anne hid the marble in the basket while Sally was outside.
```

### 1.6 `SituatedPromptAdapter` (Composable Subtext & Intent Decorator)

`SituatedPromptAdapter` wraps **any** `PromptAdapter` (`InteractiveFictionAdapter`, `ConversationalAdapter`, `NarrativeToMAdapter`, `SimulationAdapter`, or a custom adapter) without changing the `ContextRenderer.render(ctx) -> str` protocol:

```python
from canonarc.presets import InteractiveFictionAdapter, SituatedPromptAdapter

adapter = SituatedPromptAdapter(
    InteractiveFictionAdapter(),
    include_digest_when_no_intent=True,
    section_header="#### Situated Subtext & Response Directives:",
)
```

- `render(ctx)` delegates cleanly to `base.render(ctx)` for full `ContextRenderer` compatibility.
- `extraction_instructions()` and `extraction_schema(config)` delegate to `base`.
- `render_turn(ctx, *, digest=None, intent=None)` renders `base.render(ctx)` and appends a compact behavioral directive section via `format_situated_block(...)` when `intent` is present or when `digest` contains actionable cues (`digest.requires_synthesis` or `digest.unobserved_gap_count`). On routine turns with no actionable cues, it returns `base.render(ctx)` unchanged.

See [Situated Intent Synthesis](situated-intent.md) for the full `StepRunner.prepare_turn()` + `LLMIntentSynthesizer` workflow.

### 1.7 `SocialDeductionAdapter` & Zero-LLM Phase Digests

Designed for hidden-role games (Avalon, Mafia/Werewolf, Secret Hitler), courtroom trials, and multi-party negotiations. It renders a strict **private knowledge vs. public mechanical ledger vs. discussion** split while keeping the leading prompt prefix stable across turns for LLM KV-cache / prefix caching:

```python
from canonarc.presets import (
    DEFAULT_DIGEST_PREDICATES,
    PhaseDigestConsolidator,
    SocialDeductionAdapter,
    build_phase_digest_episode,
    social_deduction_config,
)

adapter = SocialDeductionAdapter(
    focal_entity_id="char_merlin",
    max_discussion_episodes=10,
    include_background_edges=False,
    order_episodes_by="step",
    deduplicate_voice_against_episodes=True,
    include_tentative_turn_plan=True,
    include_board_invariants=True,
    include_phase_digests=True,
    exclude_consolidated_discussion=True,
)
```

- **Stable cacheable prefix:** Static/append-only blocks (private role & secrets, public mechanical action ledger, prior phase digests) render *before* rapidly changing per-turn blocks (current discussion window, board invariants, tentative turn plan) so provider prompt-prefix caches achieve high hit rates across rounds.
- **Mechanical ledger vs. discussion split:** Episodes whose `predicate` is in `action_predicates` (`team_proposal`, `team_vote`, `quest_outcome`, `vote`, `proposal`, `outcome`, `verdict`, `elimination`) render separately from `private_predicates` (`night_reveal`, `private`, `secret`, `whisper`, `private_message`) and bounded recent discussion (`max_discussion_episodes`).
- **Board invariants & tentative turn plans:** Set `include_board_invariants=True` and/or `include_tentative_turn_plan=True` (consuming `StepContext.board_invariants` / `StepContext.tentative_turn_plan` or explicit adapter overrides) to ground the LLM in active slot counts, pass rules, and pre-computed zero-LLM strategic plans before speaking.
- **Zero-LLM non-destructive phase digests (`PhaseDigestConsolidator`, `build_phase_digest_episode`):** Condense a completed round/phase's discussion into a single compact `phase_digest` episode (preserving stance shifts via `CanonicalSpeechActParser` while never dropping mechanical actions or private knowledge). When `include_phase_digests=True` and `exclude_consolidated_discussion=True`, `SocialDeductionAdapter` automatically renders the digest and omits the already-digested raw discussion turns.

---

## 2. `WorldPolicy` and Its Tree

`WorldPolicy` is the single, frozen, serializable description of a world's behavior. It contains no callables and no I/O; runtime behavior is injected through `WorldPlugins`.

```python
from canonarc.policy import (
    EpisodicPolicy,
    FuzzyEntityGuardConfig,
    GraphPolicy,
    TextPolicy,
    VoicePolicy,
    WorldPolicy,
)

policy = WorldPolicy(
    graph=GraphPolicy(),
    epistemic_default="open",
    voice=VoicePolicy(),
    episodic=EpisodicPolicy(),
    fuzzy_guard=FuzzyEntityGuardConfig(),
    text=TextPolicy(),
    on_embedder_mismatch="warn",
)
```

| Field | Type | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `graph` | `GraphPolicy` | `GraphPolicy()` | Active tiers, edge layering, facade/disguise/persona keys. |
| `epistemic_default` | `Literal["closed", "open"]` | `"open"` | Default visibility when a POV is active and `POVSpec.epistemic_default` is `None` (unscoped queries without a POV are always omniscient). |
| `voice` | `VoicePolicy` | `VoicePolicy()` | Tier 5 ingestion gate thresholds and exemplar-ranking weights. |
| `episodic` | `EpisodicPolicy` | `EpisodicPolicy()` | Tier 6 ranking (`scoring`) and consolidation (`consolidation`). |
| `fuzzy_guard` | `FuzzyEntityGuardConfig` | `FuzzyEntityGuardConfig()` | Opt-in near-duplicate entity-name canonicalization/warning. |
| `text` | `TextPolicy` | `TextPolicy()` | Regex ignore patterns for text pre-processing. |
| `on_embedder_mismatch` | `Literal["raise", "warn", "reindex", "ignore"]` | `"warn"` | What to do when stored embeddings were produced by a different embedder. |

Classmethod shortcuts apply overrides with `dataclasses.replace` semantics:

```python
from canonarc.policy import VoicePolicy, WorldPolicy

full_policy = WorldPolicy.full()
state_policy = WorldPolicy.state_only()
lexicon_policy = WorldPolicy.lexicon_only(
    voice=VoicePolicy(hard_filter_keys=("register", "formality"))
)

assert full_policy.graph.active_tiers == frozenset({1, 2, 3, 4, 5, 6})
assert state_policy.graph.active_tiers == frozenset({1, 2, 3, 4})
assert lexicon_policy.graph.active_tiers == frozenset({1, 4})
```

The module-level defaults are `DEFAULT_WORLD_POLICY` and `DEFAULT_EPISODIC_POLICY`, both in `canonarc.policy` (`DEFAULT_WORLD_POLICY` is re-exported from `canonarc.presets`).

### 2.1 `GraphPolicy` and `TierProfile`

```python
from canonarc.policy import GraphPolicy, TierProfile

GraphPolicy(
    profile=TierProfile.FULL,
    enabled_tiers=None,
    edge_layer_order=("stance", "facade"),
    facade_relation="facade",
    entity_disguise_key="disguise",
    exemplar_persona_key="persona",
    masked_entity_kind="character",
)
```

| Field | Default | Meaning |
| :--- | :--- | :--- |
| `profile` | `TierProfile.FULL` | Built-in tier set (see below). |
| `enabled_tiers` | `None` | Explicit tier subset; when set it **overrides** `profile`. Tier 1 is mandatory and invalid values raise `ValueError`. |
| `edge_layer_order` | `("stance", "facade")` | Relation layers that override one another on the same pair. |
| `facade_relation` | `"facade"` | Relation type used for a deceptive public posture. |
| `entity_disguise_key` | `"disguise"` | State key holding an entity disguise. |
| `exemplar_persona_key` | `"persona"` | Metadata key holding a voice exemplar's persona. |
| `masked_entity_kind` | `"character"` | Kind used for masked entities. |

`GraphPolicy` exposes `.active_tiers` (a `frozenset[int]`) and `.has_tier(tier)`, plus `GraphPolicy.full()`, `GraphPolicy.state_only()`, `GraphPolicy.lexicon_only()`, and `GraphPolicy.with_tiers((1, 2, 3, 4, 5))`.

| `TierProfile` | Active tiers | Behavior |
| :--- | :--- | :--- |
| `TierProfile.LEXICON_ONLY` | **1, 4** | Glossary/base attributes, bilingual aliases & inflections, temporal cutoffs, checkpoints. No extraction (`StepRunner` returns a `skipped_by_policy` outcome), no voice or episode retrieval, and no Tier 5/6 embeddings. |
| `TierProfile.STATE_ONLY` | **1–4** | Adds directed edges (Tier 2) and rolling state deltas (Tier 3), with Tier 5/6 fields pruned from the extraction schema and no Tier 5/6 embeddings. |
| `TierProfile.FULL` *(default)* | **1–6** | Complete narrative memory including the Voice Bank (Tier 5) and Episodic Ledger / POV epistemics (Tier 6). |

### 2.2 `VoicePolicy`

```python
from canonarc.policy import VoicePolicy

VoicePolicy(
    min_words=12,
    max_words=60,
    min_distinctiveness=0.40,
    min_quality=8.0,
    hard_filter_keys=("register",),
    soft_boost_weights=(("tone", 0.15),),
    addressee_boost=0.10,
    quality_weight=0.05,
    fallback_on_empty_hard_filter=True,
    hard_filter_mismatch_penalty=0.25,
    hard_filter_fallback_note="[Note: different {keys}]",
    max_similarity=1.0,
    enforce_gate1_on_commit=False,
)
```

`soft_boost_weights` accepts either a mapping or a sequence of `(key, weight)` pairs; it is normalized to a tuple. `hard_filter_keys` is normalized to a tuple, and `soft_boost_weight_map` returns a `dict` view for scoring code. `hard_filter_fallback_note` is a format string using `{keys}`. `max_similarity` (`(0.0, 1.0]`, default `1.0` = disabled) enables Gate-1 lexical deduplication against a speaker's existing exemplars; `enforce_gate1_on_commit=True` enforces full Gate 1 on direct commits unless `bypass_gate=True`.

### 2.3 `EpisodicPolicy`

```python
from canonarc.policy import ConsolidationConfig, EpisodicPolicy, EpisodicScoringPolicy

episodic = EpisodicPolicy(
    scoring=EpisodicScoringPolicy(
        provenance_bonus=1.0,
        multi_entity_overlap_score=0.60,
        single_entity_overlap_score=0.30,
        location_bonus=0.25,
        semantic_weight=0.40,
        salience_weight=0.25,
        recency_weight=0.20,
        base_decay_rate=0.04,
        salience_decay_resistance=0.90,
        testimony_without_summary="omit",
    ),
    consolidation=ConsolidationConfig(
        max_salience=4.0,
        min_episodes=3,
        max_episodes_per_batch=30,
        predicate="consolidated_summary",
        salience=None,
        default_salience=6.0,
        max_participants=5,
        preserve_provenance=True,
        preserve_deceived=True,
        epistemic_merge="union",
        anchor_step="last_target",
        force=False,
    ),
)
```

`EpisodicScoringPolicy` is the tunable 4-signal Tier 6 ranker: causal provenance pinning (`provenance_bonus`), entity/location overlap, semantic similarity, salience, and recency with decay. `ConsolidationConfig` is shared by manual, automatic, and chapter episode consolidation.

### 2.4 `TextPolicy` and `FuzzyEntityGuardConfig`

```python
from canonarc.policy import FuzzyEntityGuardConfig, TextPolicy

text = TextPolicy(ignore_patterns=(r"^\s*\[illustration\]\s*$",))
guard = FuzzyEntityGuardConfig(
    max_edit_distance=0,
    mode="canonicalize",
    min_length=5,
    same_initial=True,
    same_kind=True,
    record_alias=True,
)
```

`ignore_patterns` accepts `str` or `re.Pattern` entries and normalizes them to regex **strings**, keeping the policy JSON-serializable. Callables such as a `text_normalizer` are runtime plugins passed through `WorldPlugins`, not policy fields. `FuzzyEntityGuardConfig` is disabled when `max_edit_distance=0` (the default); positive distances turn on near-duplicate name detection in `"canonicalize"` or `"warn"` mode.

### 2.5 Causal Vocabulary Registry (`VocabularyConfig` on `ExtractionConfig`)

Layer 3 extraction supports an opt-in **causal vocabulary registry** (`canonarc.workflows.VocabularyConfig`) attached to `ExtractionConfig(vocabulary=...)` so extractors reuse canonical `entity_kinds`, `relation_types`, `episode_predicates`, and `state_keys` across chapters without mutating the static `system_prompt` (preserving prompt prefix-cache hits):

- **`mode="off"` *(default)*:** Strict no-op — no extra snapshot edge/episode loads, no prompt changes, and no schema changes.
- **`mode="reuse_or_mint"`:** Harvests active tokens from the causal `TimelineSnapshot` at `step - 1` (ordered by `(-usage_count, token_name)` after pinned `seed_*` tokens, respecting soft caps `max_entity_kinds`, `max_relation_types`, `max_state_keys_per_kind=20`), renders a terse `### Active Vocabulary ...` block into `user_prompt` only, and canonicalizes extracted tokens via `canonicalize_vocabulary_token()` when `normalize_tokens=True`.
- **`mode="fixed"`:** Locks the vocabulary strictly to `seed_*` tokens, emits static JSON-schema `enum` constraints on `EntityDelta.kind` (preserving `null`), `EdgeDelta.relation_type`, and `EpisodeInput.predicate`, and renders any `seed_state_keys` as a step-invariant note in `system_prompt`.

```python
from canonarc.workflows import ExtractionConfig, VocabularyConfig

extraction_cfg = ExtractionConfig(
    vocabulary=VocabularyConfig(
        mode="reuse_or_mint",
        seed_entity_kinds=("character", "location", "item"),
        seed_relation_types=("stance", "facade", "located_at"),
        seed_state_keys=(("character", ("mood", "location_id")),),
        max_relation_types=12,
        normalize_tokens=True,
    )
)
# Pass into StepRunner(..., extraction=extraction_cfg) or
# build_extraction_messages_for_timeline(..., extraction=extraction_cfg) /
# normalize_delta_for_timeline(..., vocabulary=extraction_cfg.vocabulary)
```

---

## 3. Domain Policy Factories

`canonarc.presets.configs` provides pure `WorldPolicy` factories. They never create a store, world, or adapter; every keyword override is applied to the returned `WorldPolicy`.

| Factory | Graph tiers | Voice overrides | Typical pairing |
| :--- | :--- | :--- | :--- |
| `interactive_fiction_config(**overrides)` | `FULL` (1–6) | none (uses `VoicePolicy` defaults) | `InteractiveFictionAdapter` |
| `translation_config(**overrides)` | `FULL` (1–6) | none (uses `VoicePolicy` defaults) | `TranslationAdapter` |
| `simulation_config(**overrides)` | `FULL` (1–6) | `hard_filter_keys=()`, `soft_boost_weights=(("stance", 0.15), ("tone", 0.10))` | `SimulationAdapter` |
| `conversational_config(**overrides)` | `FULL` (1–6) | `hard_filter_keys=()`, `soft_boost_weights=(("tone", 0.10),)` | `ConversationalAdapter` |
| `narrative_tom_config(**overrides)` | `{1, 2, 3, 4, 6}` (no Tier 5) | `hard_filter_keys=()`, `soft_boost_weights=(("tone", 0.10),)` | `NarrativeToMAdapter` |
| `social_deduction_config(**overrides)` | `FULL` (1–6) | `hard_filter_keys=()`, `soft_boost_weights=(("tone", 0.10), ("stance", 0.08))` | `SocialDeductionAdapter` |

```python
from canonarc import WorldPolicy
from canonarc.presets import (
    conversational_config,
    interactive_fiction_config,
    narrative_tom_config,
    simulation_config,
    social_deduction_config,
    translation_config,
)

for factory in (
    interactive_fiction_config,
    translation_config,
    simulation_config,
    conversational_config,
    narrative_tom_config,
    social_deduction_config,
):
    assert isinstance(factory(), WorldPolicy)
```

`interactive_fiction_config()` and `translation_config()` are currently aliases of `WorldPolicy.full()`; the difference between those domains lives entirely in the adapter.

---

## 4. Complete Example: `World` + Adapter + `StepRunner`

`StepRunner` owns the live loop: `StepRunner(timeline, *, adapter=None, extractor=None, auditor=None, extraction=None)`. It renders through the adapter, calls the extractor, normalizes IDs against the timeline, and commits atomically. The extractor below is a deterministic stand-in; swap it for `OpenAICompatibleExtractor` or another `DeltaExtractor` in production.

```python
from canonarc import RetrievalQuery, StepDelta, World
from canonarc.extractors import CallableExtractor
from canonarc.presets import SimulationAdapter, simulation_config
from canonarc.workflows import StepRunner

world = World(":memory:", policy=simulation_config())
timeline = world.timeline("main")  # SQLiteStore creates the "main" timeline
adapter = SimulationAdapter()

def fake_llm(prompt: str, schema: dict) -> StepDelta:
    return StepDelta(
        entities=[
            {"entity_id": "agent_alice", "kind": "agent", "canonical_name": "Alice",
             "state": {"energy": 80, "morale": "optimistic"}},
            {"entity_id": "agent_bob", "kind": "agent", "canonical_name": "Bob",
             "state": {"energy": 55}},
        ],
        edges=[
            {"source_id": "agent_alice", "target_id": "agent_bob",
             "relation_type": "stance",
             "state": {"affinity": 0.6, "stance": "cooperative"}},
        ],
        episodes=[
            {"predicate": "item_transfer",
             "summary": "Alice shared her medical supplies with Bob.",
             "participants": {"agent_alice": "actor", "agent_bob": "target"},
             "witnesses": ["agent_alice", "agent_bob"]},
        ],
    )

runner = StepRunner(timeline, adapter=adapter, extractor=CallableExtractor(fake_llm))
result = runner.run_step(1, "Alice: We should pool our rations before the pass.")

ctx = timeline.retrieve_context(
    2, RetrievalQuery(text="Alice and Bob discuss supplies", mentions=("Alice", "Bob"))
)
print(adapter.render(ctx))
```

The adapter also supplies the extraction side of the loop. `StepRunner` calls `adapter.extraction_instructions()` and `adapter.extraction_schema(timeline.policy)` while building the extraction messages, so the schema automatically reflects the World's active tiers. To build prompt messages outside `StepRunner`:

```python
from canonarc import World
from canonarc.presets import SimulationAdapter, simulation_config
from canonarc.workflows.extraction import build_extraction_messages_for_timeline

world = World(":memory:", policy=simulation_config())
timeline = world.timeline("main")
adapter = SimulationAdapter()
ctx = timeline.retrieve_context(1)

system_prompt, user_prompt = build_extraction_messages_for_timeline(
    timeline, ctx, "Alice: We should pool our rations.", adapter=adapter
)
```

Changing the policy later is just as cheap:

```python
from canonarc import World
from canonarc.policy import WorldPolicy

world = World(":memory:", policy=WorldPolicy.state_only())
world = world.with_policy(WorldPolicy.full())  # same store, richer tiers
```

---

## 5. Custom Adapters and Policy Overrides

Adapters own no policy. A custom adapter only needs the `PromptAdapter` protocol: `render(ctx)`, `extraction_instructions()`, and `extraction_schema(config)`. Subclass `BasePromptAdapter` to inherit a tier-aware schema derived from `build_extraction_schema()`.

```python
from canonarc import StepContext, World
from canonarc.presets import BasePromptAdapter, PromptAdapter
from canonarc.workflows import StepRunner

class DomainAdapter(BasePromptAdapter):
    """Custom renderer that inherits extraction_schema() from BasePromptAdapter."""

    def __init__(self, *, max_entities: int = 5) -> None:
        self.max_entities = max_entities

    def render(self, ctx: StepContext) -> str:
        lines = [f"### Domain Snapshot (Step {ctx.step})"]
        for entity in ctx.entities[: self.max_entities]:
            lines.append(f"- {entity.canonical_name} ({entity.entity_id})")
        return "\n".join(lines)

    def extraction_instructions(self) -> str:
        return "Return a StepDelta JSON object with entities, directed edges, and episodes."

adapter = DomainAdapter(max_entities=3)
assert isinstance(adapter, PromptAdapter)

world = World(":memory:")
runner = StepRunner(world.timeline("main"), adapter=adapter)
```

Policies are tuned the same way: override the factory output. This example turns on a `channel` hard filter for a financial simulation, boosts urgency/stance, and retunes Tier 6 scoring:

```python
from canonarc import World
from canonarc.policy import EpisodicPolicy, EpisodicScoringPolicy, VoicePolicy
from canonarc.presets import SimulationAdapter, simulation_config

sim_policy = simulation_config(
    voice=VoicePolicy(
        hard_filter_keys=("channel",),
        soft_boost_weights=(("urgency", 0.25), ("stance", 0.15)),
        fallback_on_empty_hard_filter=True,
    ),
    episodic=EpisodicPolicy(
        scoring=EpisodicScoringPolicy(
            provenance_bonus=1.2,
            semantic_weight=0.5,
            base_decay_rate=0.02,
        )
    ),
)

world = World(":memory:", policy=sim_policy)
adapter = SimulationAdapter()
```

Overrides replace whole sub-policies (`voice=...`, `episodic=...`), not individual fields. To preserve the factory's other voice settings, read them first or use `dataclasses.replace` on the factory result.

---

## 6. One Schema, Many Tier Profiles

All tier profiles share a single unified SQLite schema. A database created while running `TierProfile.LEXICON_ONLY` or `TierProfile.STATE_ONLY` can be reopened with `WorldPolicy.full()` (and vice versa) with **no migration** — tiers change what is read, extracted, and retrieved, not the storage shape.

```python
from canonarc import World
from canonarc.policy import WorldPolicy

world = World("book.sqlite", policy=WorldPolicy.lexicon_only())
timeline = world.timeline("main")

# Later, same file, complete narrative memory:
world = World("book.sqlite", policy=WorldPolicy.full())
timeline = world.timeline("main")
```

The previously stored Tier 1–4 entities, aliases, and checkpoints remain valid; Tier 5/6 data simply starts being populated on subsequent commits.

> [!NOTE]
> **Tier profile vs. `TranslationAdapter` rendering:** Tier profiles are enforced by `WorldPolicy`; `TranslationAdapter(lexicon_only=True)` is a rendering flag. When switching a translation World to `LEXICON_ONLY`, set both, because `World` never mutates or inspects the adapter.
>
> Upgrading from the pre-refactor `CanonArcEngine` / `SchemaPolicy` / `DomainPreset` API? See the [Migration Guide](migration.md).
