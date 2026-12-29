[← Previous: Chapter 11](ch11-under-the-hood-storage-and-recursive-sql.md) | [Book Home](index.md) | [Appendices →](appendices.md)

---

# Chapter 12: Engineering & Evaluating at Scale — Series Bibles, Deterministic QA, Entity Hygiene, and Benchmarks

> *"A localization studio runs an LLM translator across a 120-chapter fantasy novel. By Chapter 70, two kinds of slow rot creep in: Output Drift (the LLM occasionally slips an untranslated English name `'Arthur'` instead of `'Artur'` or drops an `[[IMG_4]]` markup tag) and Graph Drift (a returning wizard gets minted under `'char_merlyn'` alongside `'char_merlin'`, splitting his history across two IDs)."*

> [!NOTE]
> **Chapter Roadmap**
> - **Prerequisites:** Chapters 1–11 (all 6 tiers, transactions, adapters, hooks, and storage).
> - **Learning Objectives:**
>   1. Bootstrap, export (Excel-ready CSV / JSON / Markdown), and idempotently sync human-edited **Series Bibles** via `BibleService`.
>   2. Wire **14 verification rules** (9 default + 5 opt-in, including dual-POV spoilers, voice alignment, commitment/fact continuity, and an optional isolated observer probe) via `VerificationService.verify_draft` plus custom `CallableVerificationRule`s into a pre-commit repair loop.
>   3. Configure **`TextPolicy` & `TextProcessor`** offset-preserving masking (`ignore_patterns`) and sliding-window `prev_text` halos so markup never corrupts quote extraction, mention resolution, or audits.
>   4. Defend multi-hundred-chapter graphs against duplicate entities using **morphological inflections**, write-time **`FuzzyEntityGuardConfig`**, and atomic **`timeline.entities.merge()`**.
>   5. Debug `.sqlite` saves from the terminal (`canonarc` CLI) and evaluate narrative engines scientifically across scaling, extraction, and Theory-of-Mind benchmarks.
> - **Theoretical Concepts:** Human-in-the-Loop Series Bibles; Pre-Commit Deterministic Verification (Localization, Continuity & Epistemic Plausibility); Offset-Preserving Text Masking; Three-Layer Entity Hygiene; Atomic Referential Merging; Narrative & Theory-of-Mind Evaluation Methodology.
> - **New `canonarc` API Unlocked:** `BibleService`, `BibleSection`, `BibleConflict` (`canonarc.bible`); `VerificationService`, `default_verification_rules`, opt-in verification rules (`PlaceholderPreservationRule`, `ScriptConsistencyRule`, `ObserverInferenceProbeRule`, etc.), `CallableVerificationRule`, `VerifyContext`, `VerificationIssue` (`canonarc.verify`); `TextPolicy`, `TextProcessor`, `COMMON_MARKUP_PATTERNS`; `CallableInflectionGenerator` / `LLMInflectionGenerator`; `FuzzyEntityGuardConfig` (`WorldPolicy(fuzzy_guard=...)`), `timeline.entities.merge()`; and the 11-command `canonarc` CLI.

---

## 12.1 The Problem: Output Drift and Graph Drift Over Hundreds of Chapters

Across 10 test turns, almost any AI pipeline looks impressive. Across **500 chapters**, two subtle forms of rot inevitably appear:

```python
# Output Drift: Translator slips source name "Arthur" instead of "Artur" and drops [[IMG_4]]
source_chunk = "Arthur crossed the bridge. [[IMG_4]]"
bad_translation = "Arthur je prešao most."
assert "Arthur" in bad_translation and "[[IMG_4]]" not in bad_translation

# Graph Drift: Returning wizard gets minted twice under slightly different IDs
graph_ids = {"char_merlin", "char_merlyn"}
assert len(graph_ids) == 2  # Relationship and episode history are now split in half!
```

Fixing these by hand in Chapter 95 is miserable—and paying a frontier LLM judge to proofread every paragraph is slow and non-deterministic. Production teams need **deterministic, human-friendly guardrails** around the engine.

---

## 12.2 Conceptual Foundations: Showrunner Binders, Prose Type-Checkers & Graph Hygiene

### 1. The Living Showrunner's Binder (`BibleService`)

In television writers' rooms and game localization studios, the **Series Bible** (cast sheet, exonyms, grammatical genders, translator notes) is both the starting blueprint and a living spreadsheet edited by humans.

`BibleService(timeline)` turns any `Timeline` into a lossless bidirectional workflow:

```mermaid
flowchart LR
    Raw["Raw Source Chapters\n(BibleSection)"] -->|"bible.bootstrap()\n(logs BibleConflict on clashes)"| TL["Timeline @ Step 0\n(Entities, Aliases, Edges)"]
    TL -->|"bible.export(excel_bom=True)\nCSV / JSON / Markdown"| Sheet["Human Spreadsheet\n(Excel / Google Sheets / Git)"]
    Sheet -->|"Human edits"| Sync["bible.sync_if_changed()\n(SHA-256 watermark skips no-ops)"]
    Sync -->|"upsert / merge / replace"| TL
```

If Chapter 1 says an entity's gender is `"M"` and Chapter 9 suggests `"F"`, `BibleService.bootstrap()` preserves Chapter 1's canonical value and logs a structured **`BibleConflict`** for human review rather than silently flipping attributes.

### 2. Compiler Type-Checking for Prose (`VerificationService.verify_draft`)

Before committing any generated or translated draft inside `with timeline.step(...) as tx:`, run **`VerificationService(tl).verify_draft(tx.context, draft, source_text=source)`**. It is **100% pure and deterministic** (zero LLM calls, `<1ms`). `VerificationService` ships **14 built-in rules**—**9 enabled by default** via `default_verification_rules()` plus **5 opt-in rules**—all automatically filtered to your active `TierProfile`:

| Rule Name | Default? | What It Catches |
| :--- | :-: | :--- |
| `exonym_leak` | Yes | Source name (`"Arthur"`) leaked into target text when `target_name="Artur"` is set. |
| `target_term_compliance` | Yes | Entity mentioned in `source_text` is missing its `target_name` (or any inflection/alias) in `target_text`. |
| `near_duplicate_entity` | Yes | Newly created entity closely matches an existing entity by fuzzy string similarity. |
| `unexplained_register_flip` | Yes | Directed edge `register` (`Vi` $\leftrightarrow$ `ti`) changed without a causal `caused_by_episode_id` or `reason`. |
| `register_vocabulary_drift` | Yes | Directed edge `register` drifted outside the timeline's established vocabulary. |
| `script_consistency` | Opt-in | Mixed alphabets (e.g., stray Latin characters inside Cyrillic prose). |
| `placeholder_preservation` | Opt-in | Markup/placeholders (`{name}`, `%s`, `[[IMG_1]]`) dropped, duplicated, or mangled. |
| `untranslated_source` | Opt-in | Long verbatim spans copied unchanged from `source_text`. |
| `omission_guard` | Opt-in | Target text suspiciously shorter than source text (dropped sentences/paragraphs). |
| `voice_target_alignment` | Yes | Draft dialogue drifts below the speaker's dyadic voice target (facade/stance) cosine alignment threshold. |
| `deterministic_pov_leak` | Yes | Draft reveals a disguise real name, masked gender/title morphology, private state, or a hidden episode anchor to an observer POV. |
| `ledger_fact_consistency` | Yes | Staged fact episodes contradict committed facts or author-visible active entity/edge state. |
| `commitment_continuity` | Yes | Staged commitments contradict committed behaviors or facade history without POV-visible intervening evidence. |
| `observer_inference_probe` | Opt-in | A strictly isolated observer model moves beyond `max_posterior_shift` toward a hidden belief-gap target. |

### 2b. Offset-Preserving Text Masking (`TextPolicy` / `TextProcessor`) & `prev_text` Halos

Real-world localization and narrative inputs contain markup (`<i>...</i>`, `[[IMG_1]]`, `{player_name}`). If you naively delete markup with regex before auditing or mention resolution, character offsets shift and snippets point to the wrong characters; if you leave markup untouched, HTML attribute quotes (`class="foo"`) get harvested as dialogue!

`canonarc` separates the two operations inside `TextProcessor` (`timeline.text_processor`), driven by `WorldPolicy(text=TextPolicy(ignore_patterns=COMMON_MARKUP_PATTERNS))`:
- **`timeline.text_processor.mask(text)`** replaces ignored spans with **equal-length spaces** (preserving every character offset) for `DefaultLexicalResolver` and `VerificationService` rules.
- **`timeline.text_processor.strip(text)`** removes ignored spans and collapses whitespace for `IngestionGate` dialogue harvesting and query embeddings.
- **`RetrievalQuery(text=chunk, prev_text=prev_chunk)`** activates a sliding-window mention halo whenever `< 2` characters match in `text`, so pronoun-heavy paragraphs (*"He drew his blade and answered her quietly."*) still pull the active scene cast without leaking markup or future text.

If `report.passed` is `False`, **`format_repair_instructions(report)`** (from `canonarc.verify`) generates a concise, targeted repair prompt you feed back to your generator LLM for an automatic retry *before* `tx.stage_delta(...)` ever commits! And you can add project-specific checks in 5 lines with `CallableVerificationRule`.

> [!IMPORTANT]
> **Conceptual Law 12.1 — Pre-Commit Deterministic Verification**
> Pure deterministic verification rules (`verify_draft`) evaluate candidate outputs against `tx.context` *before* staging, preventing exonym leaks, broken placeholders, and unexplained register flips from ever entering persistent history.

### 3. Three-Layer Defense Against Duplicate Entities

1. **Layer 1 — Recognition:** Plug `CallableInflectionGenerator` (or batched `LLMInflectionGenerator`) into `WorldPlugins(inflection_generator=...)` so `register(..., target_lang=...)` automatically populates `kind="inflection"` aliases (`"Artura"`, `"Arturu"`, `"Arturom"`), and pass `known_entity_scope="characters_compact"` on long-book extraction calls so the extractor sees a terse 1-line cast roster.
2. **Layer 2 — Write-Time Prevention (`FuzzyEntityGuardConfig`):** Set `WorldPolicy(fuzzy_guard=FuzzyEntityGuardConfig(max_edit_distance=2, mode="canonicalize", min_length=5, same_initial=True))` so minor typos (`"Merlyn"`) auto-canonicalize to `"char_merlin"` on arrival—while safely refusing to guess on ambiguous ties (`action="ambiguous"`).
3. **Layer 3 — Post-Hoc Atomic Surgery (`find_duplicate_candidates` + `timeline.entities.merge`):** Whenever a multi-word duplicate slips through (`"char_sir_merlin"` alongside `"char_merlin"`), preview with `dry_run=True` and merge atomically!

> [!IMPORTANT]
> **Conceptual Law 12.2 — Atomic Referential Merge Integrity**
> `timeline.entities.merge(duplicate_id, canonical_id)` atomically migrates aliases, attributes, directed edges, Tier 5 voice exemplars, Tier 6 episode participants/witnesses, and `epistemic_states` in one transaction while tombstoning the duplicate.

### 4. Terminal Save Debugging (`canonarc` CLI) & Scientific Evaluation

Every `.sqlite` save file can be inspected, audited, or repaired directly from the terminal (append `--json` for scripts, or `--fail-on error` for CI pipelines):

| CLI Command | Purpose |
| :--- | :--- |
| `canonarc tree <db>` | Visualize the branching timeline DAG (`head` & `fork@step`). |
| `canonarc inspect <db> --step N [--pov ...]` | Render world state or POV projection (`--pov-chain a>b`) at Step `N`. |
| `canonarc epistemic-diff <db> <a> <b>` | Compare subjective or omniscient belief gaps between two characters. |
| `canonarc trace-gaps <db> ...` | Trace epistemic trajectory gaps and how beliefs diverged across steps. |
| `canonarc diff <db> <tl_a> <tl_b>` | Inspect counterfactual state/edge divergence between two timelines. |
| `canonarc history <db> <subject_key>` | Print the full revision trajectory (`valid_from_step`, payloads, tombstones). |
| `canonarc export` / `canonarc import` | Export Series Bible (`.csv`, `.json`, `.md`) and sync human edits (`--dry-run`, `--if-changed`). |
| `canonarc verify` / `duplicates` / `merge` | Run continuity QA (`--fail-on error`), scan near-duplicates, and merge atomically. |

**How to Evaluate Stateful Narrative Intelligence Scientifically:**
- **Algorithmic Scaling Envelope ([`docs/benchmarks.md`](../benchmarks.md)):** Measure commit latency (~1 ms/step), zero-copy `branch()` & 1-step `rollback_to()` (`<0.1 ms`), P50 `retrieve_context()` (~4–21 ms across 100–1,500 steps), and SQLite compaction savings (up to **-78.5%** after consolidation).
- **Long-Horizon Extraction Accuracy:** Run 3K–12K multi-chapter synthetic stories measuring mood/edge accuracy, flashback safety, provenance recall, and zero witness leaks.
- **Computational Theory of Mind (FANToM):** Evaluate false-belief QA, presence/absence awareness, and information-asymmetry reasoning using closed-world POV projection.

> [!NOTE]
> **Foundations — Reliable AI Engineering & ToM Evaluation (Kim et al., FANToM, EMNLP 2023)**
> Modern Theory-of-Mind benchmarks such as **FANToM** (*A Benchmark for Stress-Testing Machine Theory of Mind in Interactions*, Kim et al., 2023) revealed that frontier LLMs routinely fail when characters leave a room, miss key facts, and later receive partial recaps. Pairing deterministic world models (`canonarc`) with pre-commit verification rules turns fragile prompt engineering into measurable, testable software engineering.

---

## 12.3 Worked Pencil-and-Paper Trace

Trace a flawed Step 12 localization turn where the source text is `"Arthur entered with Merlyn. [[IMG_1]]"` and the LLM produces `"Arthur je ušao sa Merlynom."`:

| Stage | Subsystem | What Fires | Outcome |
| :-: | :--- | :--- | :--- |
| 1 | `VerificationService.verify_draft()` | `ExonymLeakRule` (`"Arthur"` $\neq$ `"Artur"`) + `PlaceholderPreservationRule` (dropped `[[IMG_1]]`) | `report.passed == False`; generates repair instructions for automatic retry! |
| 2 | `FuzzyEntityGuardConfig` | `"Merlyn"` is edit-distance `1` from `"Merlin"` (`len >= 5`, same initial `"M"`) | Auto-canonicalized to `"char_merlin"` + `"Merlyn"` saved as alias! |
| 3 | `timeline.entities.merge()` | Later, `"char_sir_merlin"` (`"Sir Merlin"`) exceeds edit-distance `2` | Spotted by `find_duplicate_candidates()`, merged atomically into `"char_merlin"` across all 6 tiers! |

> **Pause & Predict:** Why does `FuzzyEntityGuardConfig` default to `min_length=5` and `same_initial=True` rather than applying `max_edit_distance=2` to short 3- and 4-letter names?
>
> <details>
> <summary>Check Answer</summary>
>
> On 3-letter names, an edit distance of `2` matches almost anything—merging completely distinct characters like `"Dan"`, `"Sam"`, and `"Ben"` into one corrupted entity! Requiring `min_length >= 5` and `same_initial=True` keeps automatic canonicalization safe.
>
> </details>

---

## 12.4 Engineering It in `canonarc`: Bibles, QA Repair Loops & Entity Hygiene

### Example 1 — Bidirectional Series Bible (`bootstrap` $\to$ CSV Export $\to$ `sync_if_changed`)

```python
import tempfile
from pathlib import Path

from canonarc import World
from canonarc.bible import BibleSection, BibleService
from canonarc.extractors import CallableExtractor


def mock_bible_llm(prompt: str, schema: dict) -> str:
    return (
        '{"entities": ['
        '  {"entity_id": "char_arthur", "kind": "character", "canonical_name": "Arthur",'
        '   "base_attributes": {"target_name": "Artur", "gender": "M", "declension": "type_1"},'
        '   "aliases": ["King Arthur"]}'
        '], "edges": []}'
    )


with tempfile.TemporaryDirectory() as tmp, World(":memory:") as world:
    tl = world.timeline("main")
    bible = BibleService(tl)

    report = bible.bootstrap(
        [BibleSection(section_id="ch_01", title="Chapter 1", text="King Arthur rode to Camelot.")],
        client=CallableExtractor(mock_bible_llm),
        source_lang="en",
        target_lang="sr",
        step=0,
        commit=True,
    )
    assert len(report.draft.entities) == 1 and report.draft.conflicts == []

    csv_path = Path(tmp) / "camelot_bible.csv"
    bible.export(csv_path, include_provenance=True, excel_bom=True)

    # First sync records the file's SHA-256 watermark; second unchanged sync short-circuits!
    first_sync = bible.sync_if_changed(csv_path, step=0, mode="upsert")
    second_sync = bible.sync_if_changed(csv_path, step=0, mode="upsert")
    assert first_sync.skipped is False
    assert second_sync.skipped is True
```

### Example 2 — Pre-Commit `VerificationService.verify_draft()` Repair Loop + Custom Rule

```python
from canonarc import RetrievalQuery, StepDelta, World
from canonarc.verify import (
    VerifyContext,
    VerificationIssue,
    VerificationService,
    CallableVerificationRule,
    PlaceholderPreservationRule,
    default_verification_rules,
    format_repair_instructions,
)
from canonarc.models import EntityInput


def forbid_todo(ctx: VerifyContext) -> list[VerificationIssue]:
    if "TODO" in ctx.target_text:
        return [
            VerificationIssue(
                rule_id="no_todo",
                code="TODO_MARKER",
                dimension="script_and_structure",
                severity="error",
                step=ctx.step,
                message="Unresolved TODO marker.",
            )
        ]
    return []


with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.register(
        EntityInput(entity_id="char_arthur", canonical_name="Arthur", base_attributes={"target_name": "Artur", "gender": "M"}),
        step=0,
    )

    rules = [*default_verification_rules(), PlaceholderPreservationRule(), CallableVerificationRule(name="no_todo", fn=forbid_todo)]
    verifier = VerificationService(tl, rules=rules)

    source = "Arthur entered the hall. [[IMG_1]]"
    bad_draft = "Arthur je ušao u dvoranu. TODO"  # Exonym leak + dropped [[IMG_1]] + TODO!

    with tl.step(1, RetrievalQuery(text=source)) as tx:
        scorecard = verifier.verify_draft(tx.context, bad_draft, source_text=source)
        assert not scorecard.passed
        repair_prompt = format_repair_instructions(scorecard)
        assert "no_todo" in repair_prompt or "TODO" in repair_prompt

        fixed_draft = "Artur je ušao u dvoranu. [[IMG_1]]"
        assert verifier.verify_draft(tx.context, fixed_draft, source_text=source).passed
        tx.stage_delta(StepDelta())
```

### Example 3 — Inflections, `FuzzyEntityGuardConfig` & Atomic `entities.merge()`

```python
from canonarc import EpisodeInput, RetrievalQuery, StepDelta, World, WorldPlugins, WorldPolicy
from canonarc.verify import VerificationService
from canonarc.lexical import CallableInflectionGenerator
from canonarc.models import EntityInput
from canonarc.policy import FuzzyEntityGuardConfig

inflector = CallableInflectionGenerator(
    lambda name, lang, **kw: ["Artura", "Arturu", "Arturom"] if name == "Artur" else []
)
policy = WorldPolicy(
    fuzzy_guard=FuzzyEntityGuardConfig(max_edit_distance=2, mode="canonicalize", min_length=5)
)

with World(":memory:", policy=policy, plugins=WorldPlugins(inflection_generator=inflector)) as world:
    tl = world.timeline("main")

    # 1. Auto-inflection on register() lets Serbian "Arturu" resolve cleanly
    tl.entities.register(
        EntityInput(entity_id="char_arthur", canonical_name="Arthur", base_attributes={"target_name": "Artur", "gender": "M"}),
        step=0,
        target_lang="sr",
    )
    assert [e.entity_id for e in tl.retrieve_context(1, RetrievalQuery(text="Predao je mač Arturu.")).entities] == ["char_arthur"]

    # 2. Write-time fuzzy guard auto-canonicalizes minor 1-char typo ("Merlyn" -> "char_merlin")
    tl.entities.register(EntityInput(entity_id="char_merlin", canonical_name="Merlin"), step=0)
    tl.entities.register(EntityInput(entity_id="char_merlyn", canonical_name="Merlyn"), step=1)
    assert len(tl.snapshot(1).entities) == 2

    # 3. Post-hoc duplicate scan + atomic merge across episodes for a title-prefixed duplicate
    tl.entities.register(EntityInput(entity_id="char_sir_merlin", canonical_name="Sir Merlin"), step=1)
    tl.commit_step(
        2,
        delta=StepDelta(
            episodes=[
                EpisodeInput(
                    episode_id="ep_council_2",
                    predicate="meeting",
                    summary="Sir Merlin advised Arthur.",
                    participants={"char_sir_merlin": "advisor", "char_arthur": "king"},
                    witnesses=["char_sir_merlin", "char_arthur"],
                    salience=7.0,
                )
            ]
        ),
    )

    dups = VerificationService(tl).find_duplicate_candidates(at_step=2, fuzzy_threshold=70.0)
    assert len(dups) == 1
    report = tl.entities.merge("char_sir_merlin", "char_merlin", step=3, conflict_strategy="canonical_wins")
    assert "Sir Merlin" in report.aliases_added

    # Episode participant & witness migrated automatically to char_merlin!
    ep = tl.episodes.query()[0]
    assert "char_merlin" in ep.participants and "char_sir_merlin" not in ep.participants
```

---

## 12.5 Design Trade-Offs: Deterministic Rules vs. LLM Judges

- **Always run deterministic `VerificationService` rules first:** They cost zero tokens, run in under a millisecond, never hallucinate false positives on markup tags, and serve as rock-solid CI gates (`canonarc verify --fail-on error`).
- **Reserve LLM judges for subjective literary craft** (pacing, metaphor, poetic flow) only *after* deterministic rules confirm names, placeholders, and register grammar are spotless.

---

## 12.6 Running Case Study: *The Chronicles of Camelot* (Part 12 — Grand Series Finale!)

Here is our complete journey across all twelve chapters—**Series Bible bootstrapping, disguises & facades, branching counterfactuals, secret arguments, deceived-POV cover stories, vetted voice anchors, pre-commit deterministic QA, and lifecycle telemetry**—running together offline in one unified Camelot production script:

```python
from canonarc import (
    AliasRecord,
    EpisodeInput,
    POVSpec,
    RetrievalQuery,
    StepDelta,
    VoiceExemplar,
    World,
    WorldPlugins,
)
from canonarc.verify import VerificationService, PlaceholderPreservationRule, default_verification_rules
from canonarc.hooks import BaseEngineHooks
from canonarc.models import EdgeDelta, EntityDelta, EntityInput
from canonarc.presets import InteractiveFictionAdapter


class FinaleHooks(BaseEngineHooks):
    def __init__(self) -> None:
        self.commits = 0
        self.branches = 0

    def on_after_commit(self, step, timeline_id, committed_episodes, indexed_exemplars):
        self.commits += 1

    def on_branch(self, timeline_info):
        self.branches += 1


hooks = FinaleHooks()
with World(":memory:", plugins=WorldPlugins(hooks=(hooks,))) as world:
    main = world.timeline("main")
    adapter = InteractiveFictionAdapter()

    # Parts I & II: Seed cast, exonyms, disguises, facades, and non-spoiler voice anchors
    main.entities.register(
        EntityInput(
            entity_id="char_arthur",
            canonical_name="Arthur",
            base_attributes={"target_name": "Artur", "gender": "M", "title": "King"},
            state={"mood": "calm"},
            private_state={"suspicion": "merlin_hiding_prophecy"},
        ),
        step=0,
    )
    main.entities.register(
        EntityInput(entity_id="char_merlin", canonical_name="Merlin", base_attributes={"title": "Court Wizard"}, state={"mood": "calm"}),
        aliases=[AliasRecord(alias="the grey pilgrim", entity_id="char_merlin", kind="disguise", persona_name="The Grey Pilgrim")],
        step=0,
    )
    main.entities.register(EntityInput(entity_id="char_mordred", canonical_name="Mordred", state={"mood": "watchful"}), step=0)
    main.epistemics.record_common_knowledge(step=0, group_members=["char_arthur", "char_merlin"], target_type="alias", target_key="char_merlin:the grey pilgrim")

    main.commit_step(
        10,
        delta=StepDelta(
            edges=[
                EdgeDelta(source_id="char_arthur", target_id="char_merlin", relation_type="stance", state={"register": "Vi", "tone": "respectful"}),
                EdgeDelta(source_id="char_mordred", target_id="char_arthur", relation_type="stance", state={"register": "ti", "tone": "hostile"}),
                EdgeDelta(source_id="char_mordred", target_id="char_arthur", relation_type="facade", state={"register": "Vi", "tone": "devoted"}),
            ]
        ),
        exemplars=[
            VoiceExemplar(
                step=10,
                speaker_id="char_arthur",
                addressee_id="char_merlin",
                text="I beseech your wise counsel, venerable wizard, for the realm stands upon a razor edge.",
                metadata={"register": "Vi", "tone": "respectful"},
                quality_score=9.5,
            )
        ],
    )

    # Branch counterfactual peaceful route BEFORE Step 82
    peaceful = main.branch(at_step=50, name="peaceful_council")

    # Step 82 secret argument, Step 90 composure recovery, Step 92 Mordred cover story
    main.commit_step(
        82,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="char_arthur", state={"mood": "furious"}, caused_by_episode_id="ep_arg_82")],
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
    )
    main.commit_step(90, delta=StepDelta(entities=[EntityDelta(entity_id="char_arthur", state={"mood": "calm"}, reason="Composed before court")]))
    main.epistemics.record_belief(
        92,
        observer_chain=["char_mordred"],
        target_type="episode",
        target_key="ep_arg_82",
        source="testimony",
        believed_payload={"summary": "Arthur reprimanded Merlin over a missing grain ledger."},
        is_deceptive=True,
    )

    # Parts III & IV: Pre-commit QA + POV projection + counterfactual diff + telemetry
    verifier = VerificationService(main, rules=[*default_verification_rules(), PlaceholderPreservationRule()])
    scene_cue = "Arthur addressed the grey pilgrim while Mordred bowed. [[SCENE_95]]"

    with main.step(95, RetrievalQuery(text=scene_cue, pov=POVSpec.single("char_arthur"))) as tx:
        arthur_prompt = adapter.render(tx.context)
        assert "dragon prophecy" in arthur_prompt and "The Grey Pilgrim (pierced)" in arthur_prompt
        draft_sr = "Artur se obratio Sivom hodočasniku dok je Mordred naklonio glavu. [[SCENE_95]]"
        assert verifier.verify_draft(tx.context, draft_sr, source_text=scene_cue).passed
        tx.stage_delta(StepDelta())

    mordred_prompt = adapter.render(main.retrieve_context(96, RetrievalQuery(text=scene_cue, pov=POVSpec.single("char_mordred"))))
    assert "dragon prophecy" not in mordred_prompt
    assert "missing grain ledger" in mordred_prompt
    assert "masked:char_merlin" in mordred_prompt
    assert hooks.branches == 1 and hooks.commits >= 4
    print("The Chronicles of Camelot — Complete 12-Chapter Production Run Succeeded!")
```

---

### Epilogue: Where to Go Next

Congratulations—you have journeyed from a blank Python dictionary in Chapter 1 all the way to a zero-server, branching, multi-POV, anti-drift, QA-verified narrative engine! From here:
- **Get hands-on in Jupyter:** Explore the 4 runnable domain notebooks in [`examples/`](../../examples/README.md) (Interactive Fiction/RPG, Literary Translation, Multi-Agent Simulation, and Mystery/Social Deduction).
- **Use the Practitioner's Playbook:** Keep [`docs/handbook.md`](../handbook.md) open as a compact architectural cheat-sheet.
- **Build Custom Plugins:** Read [`docs/extending-canonarc.md`](../extending-canonarc.md) to write custom `StorageBackend`s, `EpisodeRanker`s, or `ObservabilityPolicy` rules.
- **Look Up Any Signature:** Consult [`docs/api-reference.md`](../api-reference.md) for exhaustive Layer 0–3 contracts.

---

## 12.7 Chapter Summary & Core Laws

- **Human-in-the-Loop Series Bibles:** `BibleService` bootstraps cast sheets with `BibleConflict` logging, exports Excel-safe CSV/JSON/Markdown, and syncs edits idempotently via `sync_if_changed()`.
- **Conceptual Law 12.1 (Pre-Commit Deterministic Verification):** `VerificationService.verify_draft()` catches exonym leaks, broken placeholders, and unexplained register flips in `<1ms` before staging.
- **Conceptual Law 12.2 (Atomic Referential Merge Integrity):** `timeline.entities.merge()` migrates all 6 tiers atomically while tombstoning duplicates, backed proactively by inflections and `FuzzyEntityGuardConfig`.
- **Inspect & Benchmark Rigorously:** Pair the 11-command `canonarc` CLI with latency, long-horizon extraction, and FANToM Theory-of-Mind benchmarks.

---

## 12.8 Exercises

*(Check your answers in [Appendix D](appendices.md#chapter-12-solutions).)*

### Tier A — Conceptual & Pencil-and-Paper

1. **Exercise 12.1 (Handling a `BibleConflict`):** During `BibleService.bootstrap()`, Chapter 1 classifies `char_morgan` with `gender="F"`, while Chapter 9 emits `gender="M"`. What value does `BibleBuilder` keep on the draft, and how does the human editor resolve it?
2. **Exercise 12.2 (Matching Bugs to Audit Rules):** Name which of the 14 built-in `VerificationRule`s catches each bug:
   - (a) A Serbian translation drops `{player_name}` from the English UI string.
   - (b) A character's edge flips from `Vi` to `ti` at Step 40 with `caused_by_episode_id=None` and `reason=None`.
   - (c) A translator accidentally leaves `"Excalibur"` untranslated when `target_name="Ekskalibur"`.
   - (d) A 200-word source paragraph is translated into a 12-word summary.
   - (e) A translated line exposes the real name of a disguised character to a reader who should still see only the persona.
3. **Exercise 12.3 (Merge Migration Scope):** When you run `timeline.entities.merge("char_pilgrim", "char_merlin", step=50)`, list all 5 subsystems/tiers that are updated atomically in the same transaction.

### Tier B — Guided Coding Labs

4. **Exercise 12.4 (Custom Anachronism Audit Rule):** Write a `CallableVerificationRule` named `"no_modern_tech"` that flags `"smartphone"` or `"internet"` in `ctx.target_text` as an `"error"`. Test it with `VerificationService.verify_draft()` inside `with tl.step(1, ...) as tx:`, assert `not report.passed`, verify `format_repair_instructions(report)` mentions `"no_modern_tech"` or `"smartphone"`, and confirm a clean medieval draft passes.
5. **Exercise 12.5 (End-to-End Duplicate Scan & Atomic Merge):** Register `char_arthur`, `char_merlin`, and `char_lord_merlin` (`"Lord Merlin"`). Commit an edge `char_arthur -> char_lord_merlin` and an episode witnessed by `char_lord_merlin`. Run `VerificationService(tl).find_duplicate_candidates(at_step=2, fuzzy_threshold=70.0)` (assert 1 candidate), preview `tl.entities.merge("char_lord_merlin", "char_merlin", step=3, dry_run=True)`, execute the merge, and assert both the edge target and episode witness now point to `"char_merlin"`.

### Tier C — Capstone Research Project

6. **Exercise 12.6 (Three-Way Narrative Ablation Study):** Design a reproducible 30-scene mystery benchmark comparing three memory architectures on identical prompts: (1) Flat cosine-similarity RAG, (2) Omniscient `canonarc` (`pov=None`), and (3) Full POV-projected `canonarc` (`POVSpec.single`, `CoLocationObservabilityPolicy`, `VerificationService`). Define quantitative metrics for **spoiler rate**, **metagaming rate**, **voice distinctiveness**, and **per-turn latency**.

---

[← Previous: Chapter 11](ch11-under-the-hood-storage-and-recursive-sql.md) | [Book Home](index.md) | [Appendices →](appendices.md)
