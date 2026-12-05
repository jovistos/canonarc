# Auditing, Repair Loops & Entity Hygiene

> **Learning Objectives:** Run deterministic continuity and localization QA checks with `AuditService`, build a pre-commit LLM draft repair loop using `audit_draft()`, prevent duplicate entities with `FuzzyEntityGuardConfig`, expand morphological inflections, and atomically merge duplicates with `timeline.entities.merge()`.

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
    Guard --> Draft["Pre-Commit Draft QA<br/>AuditService.audit_draft()<br/>(format_repair_instructions)"]
    Draft --> Commit["Atomic Commit"]
    Commit --> Post["Post-Commit / CI Audit<br/>audit_timeline() & duplicates"]
    Post --> Merge["Atomic Deduplication<br/>timeline.entities.merge()"]
```

---

## 2. Deterministic QA Engine (`canonarc.audit`)

### 2.1 Built-In Audit Rules (9 Rules)

Rules whose `required_tiers` are disabled by the active `GraphPolicy` are skipped automatically.

| Rule Class | Rule Name (`include_rules`) | Included in `default_audit_rules()`? | What It Detects |
| :--- | :--- | :---: | :--- |
| `ExonymLeakRule` | `exonym_leak` | Yes | Source-language canonical name appears in `target_text` when a distinct `target_name` is configured. |
| `TargetTermComplianceRule` | `target_term_compliance` | Yes | Entity mentioned in `source_text` is missing its configured `target_name` (or any inflection/alias) in `target_text`. |
| `NearDuplicateEntityRule` | `near_duplicate_entity` | Yes | Newly created entity closely matches an existing entity by fuzzy string similarity. |
| `UnexplainedRegisterFlipRule` | `unexplained_register_flip` | Yes | Directed edge `register` changed between revisions without a causal `caused_by_episode_id` or `reason` (or pointing to a dangling episode ID). |
| `RegisterVocabularyDriftRule` | `register_vocabulary_drift` | Yes | Directed edge `register` drifts outside the established vocabulary for the timeline. |
| `ScriptConsistencyRule` | `script_consistency` | Opt-in | Mixed scripts (e.g., stray Latin characters inside a Cyrillic target text, after masking ignored markup). |
| `PlaceholderPreservationRule` | `placeholder_preservation` | Opt-in | Markup/format placeholders (`{name}`, `%s`, `[[IMG_1]]`, HTML tags) present in `source_text` were dropped, duplicated, or corrupted in `target_text`. |
| `UntranslatedSourceRule` | `untranslated_source` | Opt-in | `target_text` contains long verbatim spans copied unchanged from `source_text`. |
| `OmissionGuardRule` | `omission_guard` | Opt-in | `target_text` is suspiciously shorter than `source_text` (e.g., dropped sentences or paragraphs). |

### 2.2 Pre-Commit Draft Repair Loop (`audit_draft`)

`AuditService.audit_draft()` is **pure**: it evaluates a candidate draft against `tx.context` (at `step - 1`) without mutating the transaction. If errors are found, `report.format_repair_instructions()` produces a concise prompt block you can feed back to your generator LLM before committing:

```python
from canonarc import RetrievalQuery, StepDelta, World
from canonarc.audit import AuditService, PlaceholderPreservationRule, default_audit_rules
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

    rules = [*default_audit_rules(), PlaceholderPreservationRule()]
    auditor = AuditService(tl, rules=rules)

    source = "Arthur entered the hall. [[IMG_1]]"
    bad_draft = "Arthur je ušao u dvoranu."  # Leaked English exonym + dropped [[IMG_1]]

    with tl.step(1, RetrievalQuery(text=source)) as tx:
        report = auditor.audit_draft(tx.context, bad_draft, source_text=source)
        if not report.passed:
            # Feed directly back to your LLM for a targeted retry:
            repair_prompt = report.format_repair_instructions()
            print(repair_prompt)

            # Suppose the LLM returns a fixed draft:
            fixed_draft = "Artur je ušao u dvoranu. [[IMG_1]]"
            retry_report = auditor.audit_draft(tx.context, fixed_draft, source_text=source)
            assert retry_report.passed
            tx.stage_delta(StepDelta())
```

You can also pass `auditor=AuditService(tl)` directly into `StepRunner(tl, auditor=...)` and call `runner.run_step(..., draft_text=..., audit_draft=True)` to record audit attempts automatically on `StepTrace.audit_reports`.

### 2.3 Custom Audit Rules (`CallableAuditRule`)

Wrap any pure function `(AuditContext) -> Sequence[AuditIssue]` as a custom rule:

```python
from canonarc.audit import AuditContext, AuditIssue, CallableAuditRule

def forbid_todo_markers(ctx: AuditContext) -> list[AuditIssue]:
    if "TODO" in ctx.target_text:
        return [
            AuditIssue(
                rule="no_todo_markers",
                severity="error",
                step=ctx.step,
                message="Draft contains an unresolved TODO marker.",
            )
        ]
    return []

todo_rule = CallableAuditRule(name="no_todo_markers", fn=forbid_todo_markers)
```

### 2.4 Post-Commit Audits & CI Gating (`audit_timeline` & CLI)

Audit an entire committed range in Python (`auditor.audit_timeline(from_step=0, to_step=50, texts=...)`) or from CI using the CLI (exits with status code `1` when `--fail-on` is breached):

```bash
# Audit committed graph continuity across steps 0..50 and fail CI on any error
canonarc audit novel.sqlite --from-step 0 --to-step 50 --fail-on error

# Audit a single step with source/target text files and export CSV report
canonarc audit novel.sqlite --step 12 --source ch12_en.txt --target ch12_sr.txt \
  --format csv -o audit_ch12.csv --excel-bom --fail-on warning
```

---

## 3. Entity Hygiene: Seeding, Inflections, Fuzzy Guard & Atomic Merge

### 3.1 Batch Seeding & Morphological Inflections (`seed` & `expand_inflections`)

When initializing a world in a morphologically rich language (Serbian, Russian, German, Polish, Finnish), characters appear under inflected case forms (`"Artura"`, `"Arturu"`, `"Arturom"`). Configure an `InflectionGenerator` on `WorldPlugins`:

- `CallableInflectionGenerator(fn, use_cache=True)` (`canonarc.inflections`) — wrap any local morphology library or lookup table.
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
from canonarc.audit import AuditService
from canonarc.models import EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.register(EntityInput(entity_id="char_hercule_poirot", canonical_name="Hercule Poirot"), step=0)
    tl.entities.register(EntityInput(entity_id="char_poirot", canonical_name="Poirot"), step=1)

    # 1. Scan for near-duplicates
    dups = AuditService(tl).find_duplicate_candidates(fuzzy_threshold=70.0)
    print([(d.entity_a_id, d.entity_b_id, d.similarity) for d in dups])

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
- `AuditService.audit_draft()` lets you catch and repair exonym leaks, missing placeholders, and register drift *before* committing a step.
- Combine `LLMInflectionGenerator`, `FuzzyEntityGuardConfig`, and `timeline.entities.merge()` to keep multi-hundred-chapter entity graphs clean without manual SQL surgery.

**Next Steps:** [Series Bible](series-bible.md) · [Extending `canonarc`](extending-canonarc.md) · [Troubleshooting](troubleshooting.md)
