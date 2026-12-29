# Verification, Repair Loops & Entity Hygiene

> **Learning Objectives:** Run deterministic continuity and localization QA checks with `VerificationService`, build a pre-commit LLM draft repair loop using `verify_draft()`, prevent duplicate entities with `FuzzyEntityGuardConfig`, expand morphological inflections, and atomically merge duplicates with `timeline.entities.merge()`.

---

## 1. The Entity Hygiene & QA Pipeline

Over hundreds of scenes or chapters, two kinds of drift threaten narrative and localization quality:
1. **Output drift** — Untranslated exonyms, broken placeholders (`{0}`, `[[IMG_1]]`), unexplained register flips (`Vi` $\leftrightarrow$ `ti`), script mixing, or omitted paragraphs.
2. **Graph drift** — The extractor invents a duplicate entity (`char_poirot` alongside `char_hercule_poirot`), or fails to recognize inflected names (`"Arturu"`, `"Jelenom"`).

`canonarc` addresses both deterministically (zero LLM calls required):

```mermaid
flowchart LR
    Seed["Seed / Bootstrap<br/>entities.seed()"] --> Inflect["Morphological Inflections<br/>auto_inflect / expand_inflections()"]
    Inflect --> Guard["Write-Time Fuzzy Guard<br/>FuzzyEntityGuardConfig"]
    Guard --> Draft["Pre-Commit Draft QA<br/>VerificationService.verify_draft()<br/>(format_repair_instructions)"]
    Draft --> Commit["Atomic Commit"]
    Commit --> Post["Post-Commit / CI Audit<br/>verify_timeline() & duplicates"]
    Post --> Merge["Atomic Deduplication<br/>timeline.entities.merge()"]
```

---

## 2. Deterministic QA Engine (`canonarc.verify`)

### 2.1 Built-In Verification Rules (14 Rules: 9 default + 5 opt-in)

Rules whose `required_tiers` are disabled by the active `GraphPolicy` are skipped automatically.

| Rule Class | Rule Name (`include_rules`) | Included in `default_verification_rules()`? | What It Detects |
| :--- | :--- | :---: | :--- |
| `ExonymLeakRule` | `exonym_leak` | Yes | Source-language canonical name appears in `target_text` when a distinct `target_name` is configured. |
| `TargetTermComplianceRule` | `target_term_compliance` | Yes | Entity mentioned in `source_text` is missing its configured `target_name` (or any inflection/alias) in `target_text`. |
| `NearDuplicateEntityRule` | `near_duplicate_entity` | Yes | Newly created entity closely matches an existing entity by fuzzy string similarity. |
| `UnexplainedRegisterFlipRule` | `unexplained_register_flip` | Yes | Directed edge `register` changed between revisions without a causal `caused_by_episode_id` or `reason` (or pointing to a dangling episode ID). |
| `RegisterVocabularyDriftRule` | `register_vocabulary_drift` | Yes | Directed edge `register` drifts outside the established vocabulary for the timeline. |
| `VoiceTargetAlignmentRule` | `voice_target_alignment` | Yes | Draft dialogue falls below the focal speaker's active dyadic voice alignment threshold. |
| `DeterministicPOVLeakRule` | `deterministic_pov_leak` | Yes | Disguise real-name, masked gender/title, private-state, or hidden-episode leaks against observer POVs. |
| `LedgerFactConsistencyRule` | `ledger_fact_consistency` | Yes | Staged fact episodes contradict committed facts or active author-visible state. |
| `CommitmentContinuityRule` | `commitment_continuity` | Yes | Unexplained commitment breaches or facade reversals without POV-visible intervening evidence. |
| `ScriptConsistencyRule` | `script_consistency` | Opt-in | Mixed scripts (e.g., stray Latin characters inside a Cyrillic target text, after masking ignored markup). |
| `PlaceholderPreservationRule` | `placeholder_preservation` | Opt-in | Markup/format placeholders (`{name}`, `%s`, `[[IMG_1]]`, HTML tags) present in `source_text` were dropped, duplicated, or corrupted in `target_text`. |
| `UntranslatedSourceRule` | `untranslated_source` | Opt-in | `target_text` contains long verbatim spans copied unchanged from `source_text`. |
| `OmissionGuardRule` | `omission_guard` | Opt-in | `target_text` is suspiciously shorter than `source_text` (e.g., dropped sentences or paragraphs). |
| `ObserverInferenceProbeRule` | `observer_inference_probe` | Opt-in | Isolated observer model shifts toward hidden belief-gap targets beyond `max_posterior_shift` (requires `JsonCompletionClient`). |

### 2.2 Pre-Commit Draft Repair Loop (`verify_draft`)

`VerificationService.verify_draft()` is **pure**: it evaluates a candidate draft against `tx.context` (at `step - 1`) without mutating the transaction, forwarding `StepContext.view`, `background_edges`, and (lazily when a Tier-6 rule is active) `all_episodes` onto `VerifyContext`. If errors are found, `format_repair_instructions(scorecard)` (from `canonarc.verify`) produces a concise prompt block you can feed back to your generator LLM before committing:

```python
from canonarc import RetrievalQuery, StepDelta, World
from canonarc.verify import (
    PlaceholderPreservationRule,
    VerificationService,
    default_verification_rules,
    format_repair_instructions,
)
from canonarc.models import EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.register(
        EntityInput(
            entity_id="char_arthur",
            canonical_name="Arthur",
            base_attributes={"target_name": "Artur", "gender": "M"},
        ),
        step=0,
    )

    rules = [*default_verification_rules(), PlaceholderPreservationRule()]
    verifier = VerificationService(tl, rules=rules)

    source = "Arthur entered the hall. [[IMG_1]]"
    bad_draft = "Arthur je ušao u dvoranu."  # Leaked English exonym + dropped [[IMG_1]]

    with tl.step(1, RetrievalQuery(text=source)) as tx:
        scorecard = verifier.verify_draft(tx.context, bad_draft, source_text=source)
        if not scorecard.passed:
            # Feed directly back to your LLM for a targeted retry:
            repair_prompt = format_repair_instructions(scorecard)
            print(repair_prompt)

            # Suppose the LLM returns a fixed draft:
            fixed_draft = "Artur je ušao u dvoranu. [[IMG_1]]"
            retry_report = verifier.verify_draft(tx.context, fixed_draft, source_text=source)
            assert retry_report.passed
            tx.stage_delta(StepDelta())
```

You can also pass `verifier=VerificationService(tl)` directly into `StepRunner(tl, verifier=...)` and call `runner.run_step(..., draft_text=..., verify_draft=True)`. Each attempt is recorded on `StepTrace.verification_traces` (a list of `DraftVerificationTrace` embeddings the full `VerificationScorecard`). A failed draft aborts the transaction with `VerificationBlockedError`; with `on_verify_failure="sanitize"` a `DraftSanitizer` may repair the draft and re-run verification before any commit.

### 2.3 Custom Verification Rules (`CallableVerificationRule`)

Wrap any pure function `(VerifyContext) -> Sequence[VerificationIssue]` as a custom rule:

```python
from canonarc.verify import VerifyContext, VerificationIssue, CallableVerificationRule

def forbid_todo_markers(ctx: VerifyContext) -> list[VerificationIssue]:
    if "TODO" in ctx.target_text:
        return [
            VerificationIssue(
                rule_id="no_todo_markers",
                code="todo_marker",
                dimension="script_and_structure",
                severity="error",
                step=ctx.step,
                timeline_id=ctx.timeline_id,
                message="Draft contains an unresolved TODO marker.",
            )
        ]
    return []

todo_rule = CallableVerificationRule(name="no_todo_markers", fn=forbid_todo_markers)
issues = todo_rule.check(VerifyContext(timeline_id="main", step=1, target_text="Finish TODO later."))
assert len(issues) == 1 and issues[0].code == "todo_marker"
```

### 2.4 Post-Commit Verification & CI Gating (`verify_timeline` & CLI)

Verify an entire committed range in Python (`verifier.verify_timeline(from_step=0, to_step=50, texts=...)`) or from CI using the CLI (exits with status code `1` when `--fail-on` is breached):

```bash
# Verify committed graph continuity across steps 0..50 and fail CI on any error
canonarc verify novel.sqlite --from-step 0 --to-step 50 --fail-on error

# Verify a single step with source/target text files and export a CSV scorecard
canonarc verify novel.sqlite --step 12 --source ch12_en.txt --target ch12_sr.txt \
  --format csv -o verification_ch12.csv --excel-bom --fail-on warning
```

### 2.5 Dimension-Weighted Scorecards (`VerificationScorecard`)

Every entry point (`verify_draft`, `verify_step`, `verify_timeline`) returns a
`VerificationScorecard` instead of a flat issue list:

- `scores` maps each `VerificationDimension` (`terminology_fidelity`,
  `script_and_structure`, `register_compliance`, `voice_similarity`,
  `epistemic_safety`, `ledger_consistency`) to a normalized `[0.0, 1.0]` score.
- `overall_score` is the weight-normalized blend from
  `WorldPolicy.verification.dimension_weights`; `passed` is false when any issue
  reaches `WorldPolicy.verification.fail_on` (default `"error"`).
- `issues` carries structured `VerificationIssue` records (`rule_id`, `code`,
  `dimension`, `severity`, `step`, `entity_ids`, `target_key`, `span`,
  `repair_hint`, `evidence`), and `repair_brief` is a deterministic summary.
- Export with `render("text" | "json" | "jsonl" | "csv" | "markdown")`,
  `to_json()` / `to_csv()` / `to_markdown()`, or `export(path, format="auto")`.

```python
from canonarc import RetrievalQuery, StepDelta, World
from canonarc.models import EntityInput
from canonarc.verify import (
    VerificationService,
    default_verification_rules,
    format_repair_instructions,
)

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.register(
        EntityInput(
            entity_id="char_arthur",
            canonical_name="Arthur",
            base_attributes={"target_name": "Artur"},
        ),
        step=0,
    )
    verifier = VerificationService(tl, rules=default_verification_rules())
    with tl.step(1, RetrievalQuery(text="Arthur entered the hall.")) as tx:
        scorecard = verifier.verify_draft(
            tx.context,
            "Arthur je ušao u dvoranu.",  # source-language exonym leaked
            source_text="Arthur entered the hall.",
        )
        assert not scorecard.passed
        assert scorecard.error_count >= 1
        assert "terminology_fidelity" in scorecard.scores
        assert format_repair_instructions(scorecard)
        tx.stage_delta(StepDelta())
```

### 2.6 Speculative Verification, Audience POVs & Trajectory Tracing

Verification is designed to run against **cheap counterfactual branches** and
**audience-specific POVs**:

- `timeline.speculate()` creates a full Tier 1–6 in-memory overlay. Run
  `verify_draft()` / `run_step()` inside it, then call `promote()`, `persist()`,
  or `discard()` (a `with` block discards on exit unless the overlay was already
  promoted or persisted). `StepRunner.run_best_of_n(candidate_texts=...)` uses this to
  rank candidates by `overall_score` and promote only the winning clean branch
  (see [Causal Time Travel](time-travel.md)).
- `VerificationPolicy.default_observer_povs` selects the Dual-POV leak gate's
  observers: `"co_present"` (`POVSpec.single(...)` for bystanders),
  `"public"` (`POVSpec.public()`), `"reader"` (`POVSpec.reader()`), or
  `"co_present_and_public"`. `POVSpec.public()` matches only public belief rows
  and never reveals private state; `POVSpec.reader()` keeps dramatic-irony
  disguise masks while letting narrated scene events through.
- `timeline.epistemics.trace_gaps(observer_a, observer_b, from_step=..., to_step=...)`
  reports `gap_opened` / `gap_closed` / `deception_started` /
  `deception_pierced` / `stale_diverged` turning points, which is useful for
  auditing when a spoiler gap enters or leaves the narrative. The same report is
  available as `canonarc trace-gaps --json` (see [Epistemics & POV](epistemics-and-pov.md#71-trajectory-wide-gap-tracing-trace_gaps)).

```python
from canonarc import POVSpec, RetrievalQuery, World

with World(":memory:") as world:
    tl = world.timeline("main")
    with tl.speculate(label="verify-what-if") as spec:
        public = spec.retrieve_context(
            0, RetrievalQuery(text="", pov=POVSpec.public(), top_k_episodes=0)
        )
        assert public.is_pov
        report = spec.epistemics.trace_gaps("public", POVSpec.reader(), from_step=0, to_step=0)
        assert report.start_step == 0
        spec.discard()
```

---

## 3. Entity Hygiene: Seeding, Inflections, Fuzzy Guard & Atomic Merge

### 3.1 Batch Seeding & Morphological Inflections (`seed` & `expand_inflections`)

When initializing a world in a morphologically rich language (Serbian, Russian, German, Polish, Finnish), characters appear under inflected case forms (`"Artura"`, `"Arturu"`, `"Arturom"`). Configure an `InflectionGenerator` on `WorldPlugins`:

- `CallableInflectionGenerator(fn, use_cache=True)` (`canonarc.lexical`) — wrap any local morphology library or lookup table.
- `LLMInflectionGenerator(client, cache_dir=".canonarc_inflections")` (`canonarc.workflows.inflection`) — batched LLM inflection generation (`batch_size=25`) with per-item disk caching.

When `auto_inflect=True` (the default on `register()` and `seed()`):
1. `base_attributes["target_name"]` is automatically registered as a `kind="permanent"` alias.
2. Generated inflections are registered as `kind="inflection"` aliases in batches so `DefaultLexicalResolver` recognizes every grammatical case without fuzzy-matching false positives.
3. To generate inflections later for an existing entity, call `tl.entities.expand_inflections("char_arthur", target_lang="sr")`.

### 3.2 Write-Time Fuzzy Entity Guard (`FuzzyEntityGuardConfig`)

LLMs occasionally misspell an existing character's name (`"Arther"` instead of `"Arthur"`) and mint a brand-new `entity_id`. Enable the opt-in `FuzzyEntityGuardConfig` on `WorldPolicy` (`max_edit_distance > 0`):

```python
from canonarc import World, WorldPolicy
from canonarc.policy import FuzzyEntityGuardConfig

policy = WorldPolicy(
    fuzzy_guard=FuzzyEntityGuardConfig(
        max_edit_distance=2,       # 0 disables the guard (default)
        mode="canonicalize",       # "canonicalize" rewrites ID; "warn" logs match only
        min_length=5,              # short names (< 5 chars) are never fuzzy-merged
        same_initial=True,         # prevents merging unrelated names with different initials
        same_kind=True,            # never merge a character into a location
        record_alias=True,         # records the typo/variant as an alias on the canonical entity
    )
)
world = World(":memory:", policy=policy)
```

During `StepRunner.extract_delta()` or `normalize_delta_for_timeline()`, every fuzzy match is returned in `ExtractionOutcome.fuzzy_matches` (and recorded on `StepTrace.fuzzy_entity_matches`) with `action="canonicalized" | "warned" | "ambiguous"`. If two existing entities tie at the same edit distance, the guard safely refuses to guess (`action="ambiguous"`).

### 3.3 Duplicate Scanning & Atomic Entity Merging (`duplicates` & `merge`)

If a duplicate entity already entered the database (e.g., `char_poirot` and `char_hercule_poirot`), scan for candidates and merge them atomically:

```python
from canonarc import World
from canonarc.verify import VerificationService
from canonarc.models import EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.register(EntityInput(entity_id="char_hercule_poirot", canonical_name="Hercule Poirot"), step=0)
    tl.entities.register(EntityInput(entity_id="char_poirot", canonical_name="Poirot"), step=1)

    # 1. Scan for near-duplicates
    dups = VerificationService(tl).find_duplicate_candidates(fuzzy_threshold=70.0)
    print([(d.duplicate_id, d.canonical_id, d.score) for d in dups])

    # 2. Preview merge without writing (dry_run=True)
    preview = tl.entities.merge("char_poirot", "char_hercule_poirot", step=2, dry_run=True)
    print(preview.summary())

    # 3. Execute atomic merge
    report = tl.entities.merge(
        "char_poirot",
        "char_hercule_poirot",
        step=2,
        conflict_strategy="canonical_wins",  # or "duplicate_wins"
        reason="Consolidated surname-only duplicate",
    )
    print("Aliases added:", report.aliases_added)
```

**What `timeline.entities.merge()` migrates atomically in one transaction:**
1. Adds the duplicate's `canonical_name` and aliases onto the canonical entity and tombstones the duplicate's aliases.
2. Merges `base_attributes` and `state` according to `conflict_strategy` (`"canonical_wins"` or `"duplicate_wins"`).
3. Rewrites incoming/outgoing directed edges (merging colliding edges and dropping self-loops) and updates other entities' `location_id` references if merging locations.
4. Migrates Tier 5 voice exemplars (`speaker_id`, `addressee_id`), Tier 6 episodes (`participants`, `witnesses`, `location_id`), and `epistemic_states` / `epistemic_group_members`.
5. Tombstones `duplicate_id` at `step` and emits `hooks.on_entities_merged(report)`.

**CLI equivalents:**
```bash
canonarc duplicates novel.sqlite --threshold 88.0
canonarc merge novel.sqlite char_poirot char_hercule_poirot --dry-run
canonarc merge novel.sqlite char_poirot char_hercule_poirot --reason "Duplicate surname"
```

---

## 4. Common Pitfalls & Key Takeaways

> [!WARNING]
> - **Keep `min_length >= 5` and `same_initial=True` on `FuzzyEntityGuardConfig`.** Setting `max_edit_distance=2` on short 3–4 letter names can accidentally merge distinct characters like `"Dan"` and `"Sam"`.
> - **Always `--dry-run` before merging** in production saves so you can inspect `edges_merged_on_collision` and `warnings` first.

**Key Takeaways:**
- `VerificationService.verify_draft()` lets you catch and repair exonym leaks, missing placeholders, and register drift *before* committing a step.
- Combine `LLMInflectionGenerator`, `FuzzyEntityGuardConfig`, and `timeline.entities.merge()` to keep multi-hundred-chapter entity graphs clean without manual SQL surgery.

**Next Steps:** [Series Bible](series-bible.md) · [Extending `canonarc`](extending-canonarc.md) · [Troubleshooting](troubleshooting.md)
