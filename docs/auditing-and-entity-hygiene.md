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

### 2.1 Built-In Audit Rules (14 Rules)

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
| `PublicEvidencePlausibilityRule` | `public_evidence_plausibility` | Opt-in | Public draft leaks private knowledge via an ungrounded accusation (`ungrounded_private_accusation`) or an exclusive all-ally roster partition (`selective_private_partition`) before shared public evidence exists. |
| `PrivateEpisodeLeakRule` | `private_episode_leak` | Opt-in | Public draft echoes protected/forbidden terms (`forbidden_public_terms`, `secret_tokens`, etc.) from a non-common-knowledge episode known only to the focal speaker (`private_episode_leak`). |
| `SelfContradictionRule` | `self_contradiction` | Opt-in | Public draft abruptly reverses the focal speaker's prior public stance without intervening public evidence (including public ballots). |
| `CounterfactualInformationLeakRule` | `counterfactual_information_leak` | Opt-in | Public speech acts move the common public posterior (`DualEpistemicSpace`) toward a speaker's private secret beyond `max_exposure_delta` (unless waived by urgency). |
| `StateAndLedgerFactRule` | `state_and_ledger_fact` | Opt-in | Public draft violates active board slot invariants, contradicts the committed public action ledger (proposals, votes, outcomes), or makes a non-deductive clearance claim. |

### 2.2 Pre-Commit Draft Repair Loop (`audit_draft`)

`AuditService.audit_draft()` is **pure**: it evaluates a candidate draft against `tx.context` (at `step - 1`) without mutating the transaction, forwarding `StepContext.view`, `background_edges`, and (lazily when a Tier-6 rule is active) `all_episodes` onto `AuditContext`. If errors are found, `report.format_repair_instructions()` produces a concise prompt block you can feed back to your generator LLM before committing:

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

### 2.3 Epistemic Plausibility, Contradiction & Board-Fact Rules (Opt-In)

When generating public dialogue for a character who holds private knowledge (a detective, a spy, a social-deduction role, or a secret-keeper), five opt-in Layer 3 rules catch *knowledge leaks*, *unexplained stance flips*, and *board/ledger hallucinations* deterministically before a draft is committed:

1. **`PublicEvidencePlausibilityRule`** (`name="public_evidence_plausibility"`, `required_tiers={1, 2, 6}`)
   - Infers privately known adversaries and allies from the focal speaker's `stance` edges (or accepts explicit `private_adversary_ids` / `private_ally_ids`), excluding targets whose stance is already public via a `facade` edge or shared public evidence.
   - Emits **`ungrounded_private_accusation`** (`accusation_severity="error"`) when a non-question clause makes a negative claim about a privately suspected adversary who has no shared public evidence (`common_knowledge_episode_ids` / `min_public_witnesses`, incriminating predicates/roles/metadata, or custom `public_grounds_predicate`).
   - Emits **`selective_private_partition`** (`partition_severity="warning"`, controlled by `check_selective_partitions=True`, `min_partition_ally_mentions=2`) when a clause endorses an exclusive roster of privately known allies while omitting unburned privately known adversaries without differentiating public evidence (ignoring bare game nouns that are not endorsements).
2. **`PrivateEpisodeLeakRule`** (`name="private_episode_leak"`, `required_tiers={1, 6}`)
   - Inspects episodes visible to the focal speaker that are **not** common knowledge and have at most one witness.
   - Checks `ctx.target_text` (case-insensitively) against protected terms listed in episode metadata keys (`forbidden_public_terms`, `protected_terms`, `secret_tokens`, `secret_terms`, `leak_terms`, plus any `extra_secret_metadata_keys`, filtered by `min_term_chars=3`).
   - Emits **`private_episode_leak`** (`severity="error"`) with the matched `leaked_terms` and a concrete rewrite suggestion.
3. **`SelfContradictionRule`** (`name="self_contradiction"`, `required_tiers={1, 2, 6}`)
   - Flags drafts that abruptly reverse the focal speaker's prior public stance (`flip_threshold=0.6`, `min_prior_stance=0.2`) when no intervening public evidence — including newly cast public ballots — justifies the flip.
4. **`CounterfactualInformationLeakRule`** (`name="counterfactual_information_leak"`, `required_tiers={1, 2, 6}`)
   - Pairs a `DualEpistemicSpace` (or `common_public_space` + `focal_space`) with `CanonicalSpeechActParser` (or pre-parsed `ctx.speech_acts`) to compute the counterfactual public-posterior shift `exposure_delta` toward a speaker's private secret (`secret_entity_id` / `secret_labels` / `secret_predicate` / `secret_exposure_fn`).
   - Flags drafts whose `exposure_delta` exceeds `max_exposure_delta` (default `0.1`), with an optional urgency waiver (`allow_urgency_waiver=True`, `urgency` / `urgency_provider`).
5. **`StateAndLedgerFactRule`** (`name="state_and_ledger_fact"`, `required_tiers={1, 2, 6}`, in `canonarc.audit.rules_facts`)
   - Deterministically validates board slot invariants (`active_constraints`), public action-history claims against committed ledger episodes (`public_action_predicates`), and non-deductive clearance claims (e.g., claiming a player is "proven clean" when hidden passes are legal, `allow_hidden_pass=False`).
   - Provides the static rewrite helper `StateAndLedgerFactRule.soften_non_deductive_clearance(text, *, allow_hidden_pass=True)` for deterministic post-hoc repair.

These rules consume four `AuditContext` fields forwarded automatically by `run_audit_draft()` / `AuditService.audit_draft()`:
- `ctx.view`: the `POVView` or `OmniscientView` from `StepContext.view` (used to read `common_knowledge_episode_ids` and `episode_provenance`, and to resolve `focal_entity_id` from `view.pov_chain[0]` on nested POVs; pass `focal_entity_id=...` explicitly for 1st-order `POVSpec.single(...)` contexts).
- `ctx.all_episodes`: the full episode snapshot up to `cutoff_step` (loaded lazily when a Tier-6 rule is active, so rules see private and public episodes even if they were not in `top_k_episodes`).
- `ctx.background_edges`: 1-hop off-screen edges from `StepContext.background_edges`.
- `ctx.speech_acts`: optional pre-parsed `SpeechAct` records forwarded via `audit_draft(..., speech_acts=...)` or `build_audit_context(..., speech_acts=...)`.

```python
from canonarc import EpisodeInput, POVSpec, RetrievalQuery, StepDelta, World
from canonarc.audit import AuditService, PrivateEpisodeLeakRule, PublicEvidencePlausibilityRule
from canonarc.models import EdgeDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    for eid, name in [("char_merlin", "Merlin"), ("char_morgana", "Morgana"), ("char_percival", "Percival")]:
        tl.entities.register(EntityInput(entity_id=eid, canonical_name=name), step=0)

    # Merlin privately knows Morgana is evil and has a private vision with a protected term
    tl.commit_step(
        1,
        delta=StepDelta(
            edges=[
                EdgeDelta(
                    source_id="char_merlin",
                    target_id="char_morgana",
                    relation_type="stance",
                    state={"known_side": "evil", "suspicion": 0.95},
                ),
            ],
            episodes=[
                EpisodeInput(
                    episode_id="ep_vision",
                    predicate="private_vision",
                    summary="Merlin foresaw the obsidian seal.",
                    participants={"char_merlin": "seer"},
                    witnesses=["char_merlin"],
                    metadata={"forbidden_public_terms": ["obsidian seal"]},
                ),
            ],
        ),
    )

    auditor = AuditService(
        tl,
        rules=[
            PublicEvidencePlausibilityRule(focal_entity_id="char_merlin"),
            PrivateEpisodeLeakRule(focal_entity_id="char_merlin"),
        ],
    )
    ctx = tl.retrieve_context(2, RetrievalQuery(text="Merlin faced Morgana.", pov=POVSpec.single("char_merlin")))
    draft = "Morgana is evil — I saw the obsidian seal!"
    report = auditor.audit_draft(ctx, draft)
    assert not report.passed
    assert {"ungrounded_private_accusation", "private_episode_leak"} <= {i.code for i in report.issues}
```

### 2.4 Custom Audit Rules (`CallableAuditRule`)

Wrap any pure function `(AuditContext) -> Sequence[AuditIssue]` as a custom rule:

```python
from canonarc.audit import AuditContext, AuditIssue, CallableAuditRule

def forbid_todo_markers(ctx: AuditContext) -> list[AuditIssue]:
    if "TODO" in ctx.target_text:
        return [
            AuditIssue(
                code="todo_marker",
                rule_name="no_todo_markers",
                severity="error",
                step=ctx.step,
                timeline_id=ctx.timeline_id,
                message="Draft contains an unresolved TODO marker.",
            )
        ]
    return []

todo_rule = CallableAuditRule(name="no_todo_markers", fn=forbid_todo_markers)
issues = todo_rule.check(AuditContext(timeline_id="main", step=1, target_text="Finish TODO later."))
assert len(issues) == 1 and issues[0].code == "todo_marker"
```

### 2.5 Post-Commit Audits & CI Gating (`audit_timeline` & CLI)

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
- `AuditService.audit_draft()` lets you catch and repair exonym leaks, missing placeholders, and register drift *before* committing a step.
- Combine `LLMInflectionGenerator`, `FuzzyEntityGuardConfig`, and `timeline.entities.merge()` to keep multi-hundred-chapter entity graphs clean without manual SQL surgery.

**Next Steps:** [Series Bible](series-bible.md) · [Extending `canonarc`](extending-canonarc.md) · [Troubleshooting](troubleshooting.md)
