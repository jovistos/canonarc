# Series Bible: Bootstrapping, Export & Idempotent Sync

> **Learning Objectives:** Bootstrap a structured cast & glossary from raw source chapters via `BibleService.bootstrap()`, review `BibleConflict` reports, export lossless CSV/JSON/Markdown Bibles (with provenance and Excel BOM), and sync human edits back idempotently using `sync_if_changed()`.

---

## 1. The Series Bible Lifecycle

In long-form literary translation, RPG production, and writers' rooms, a **Series Bible** (cast sheet, glossary, exonyms, grammatical gender/declension, and initial relationships) is both an *input* to the engine and a *living artifact* edited by humans in spreadsheets or editors.

`canonarc.bible` provides a lossless, bidirectional workflow over any `Timeline`:

```mermaid
flowchart LR
    Raw["Raw Chapters / Lore Docs<br/>(BibleSection)"] -->|"BibleService.bootstrap()<br/>(sequential LLM + disk cache)"| Draft["BibleDraft +<br/>BibleConflict Report"]
    Draft -->|"commit=True"| TL["Timeline (Step 0)<br/>Entities, Aliases, Edges"]
    TL -->|"BibleService.export()<br/>CSV / JSON / Markdown"| File["Editable Bible File<br/>(Excel / Git / Editor)"]
    File -->|"Human edits"| Sync["BibleService.sync_if_changed()<br/>(SHA-256 watermark + diff)"]
    Sync -->|"upsert / merge / replace"| TL
```

Every operation is available through `BibleService(timeline)` (recommended) or as module-level functions (`bootstrap_bible`, `export_bible`, `render_bible`, `sync_bible`, `sync_bible_if_changed`) in `canonarc.bible`, plus the `canonarc export` and `canonarc import` CLI commands.

---

## 2. Bootstrapping a Bible from Prose (`BibleService.bootstrap`)

`BibleService.bootstrap()` processes a sequence of `BibleSection` items sequentially with a `JsonCompletionClient`, accumulating a growing entity roster so later chapters reuse IDs discovered in earlier chapters:

```python
from canonarc import World
from canonarc.bible import BibleSection, BibleService
from canonarc.extractors import CallableExtractor

# Deterministic stand-in for any JsonCompletionClient (OpenAICompatibleExtractor, CachedDeltaExtractor, ...)
def mock_llm(prompt: str, schema: dict) -> str:
    return (
        '{"entities": ['
        '  {"entity_id": "char_arthur", "kind": "character", "canonical_name": "Arthur",'
        '   "base_attributes": {"target_name": "Artur", "gender": "M", "declension": "type_1"},'
        '   "aliases": ["King Arthur"]},'
        '  {"entity_id": "loc_camelot", "kind": "location", "canonical_name": "Camelot",'
        '   "base_attributes": {"target_name": "Kamelot", "gender": "M"}}'
        '], "edges": []}'
    )

with World(":memory:") as world:
    tl = world.timeline("main")
    bible = BibleService(tl)

    sections = [
        BibleSection(section_id="ch_01", title="Chapter 1", text="King Arthur rode toward Camelot."),
    ]
    report = bible.bootstrap(
        sections,
        client=CallableExtractor(mock_llm),
        source_lang="en",
        target_lang="sr",
        step=0,
        commit=True,              # commits directly to timeline at step=0
        check_duplicates=True,    # runs near-duplicate scan on the resulting draft
        # cache_dir=".bible_cache", # optional per-section SHA-256 disk cache
    )

    print("Entities:", len(report.draft.entities))
    print("Conflicts:", len(report.draft.conflicts))
    print("Duplicate candidates:", len(report.duplicate_candidates))
```

### Handling Conflicts & Customizing Bootstrapping
- **Conflict logging (`BibleConflict`):** If Chapter 1 assigns `gender="M"` to an entity and Chapter 5 proposes `gender="F"`, `BibleBuilder` preserves the earlier canonical value and logs a structured `BibleConflict` on `report.draft.conflicts` for human review rather than silently flipping attributes.
- **Per-section disk caching:** Pass `cache_dir=".bible_cache"` so re-running a 30-chapter bootstrap after fixing Chapter 12 reuses cached responses for unchanged chapters.
- **Dry-run / draft-only mode:** Pass `commit=False` (or `dry_run=True`) to inspect `report.draft` or export it to `export_path="draft_bible.csv"` for human editing before committing to SQLite.
- **Filtering kinds:** `allowed_kinds` defaults to `DEFAULT_ALLOWED_KINDS` (`character`, `location`, `faction`, `organization`, `artifact`, `item`, `term`).

---

## 3. Exporting the Series Bible (`export` & `render`)

`BibleService.export()` writes to disk; `BibleService.render()` returns `(rendered_text, BibleExportResult)` in memory. Three formats are supported:

| Format | Extension | Best For | Default `include_inflections` |
| :--- | :--- | :--- | :---: |
| **CSV** | `.csv` | Translators & editors working in Excel / Google Sheets (use `excel_bom=True` for UTF-8 BOM so Excel preserves Cyrillic/CJK/diacritics). | `False` |
| **JSON** | `.json` | Lossless machine-readable round-tripping, Git diffs, and full graph backup (entities + edges + typed aliases + inflections). | `True` |
| **Markdown** | `.md` | Human-readable lore docs grouped by entity kind (`## Characters`, `## Locations`, ...). | `False` |

```python
from pathlib import Path
import tempfile

from canonarc import World
from canonarc.bible import BibleService
from canonarc.models import EntityInput

with tempfile.TemporaryDirectory() as tmp:
    csv_path = Path(tmp) / "bible.csv"
    json_path = Path(tmp) / "bible.json"

    with World(":memory:") as world:
        tl = world.timeline("main")
        tl.entities.register(
            EntityInput(
                entity_id="char_elena",
                canonical_name="Elena",
                base_attributes={"target_name": "Jelena", "gender": "F", "notes": "formal noblewoman"},
            ),
            aliases=["Lady Elena"],
            step=0,
        )

        bible = BibleService(tl)
        res_csv = bible.export(csv_path, include_provenance=True, excel_bom=True)
        res_json = bible.export(json_path, include_state=True)
        md_text, _ = bible.render(format="md")

        print(res_csv.entity_count, res_json.format)
        print(md_text)
```

> [!TIP]
> **Read-Only Provenance Columns (`include_provenance=True`):** Adds `first_seen_step` and `first_seen_source` to exported tables so translators can see *where* a term first appeared. During `sync()`, provenance columns are automatically ignored so they never trigger spurious diffs.

---

## 4. Idempotent Sync & Change Detection (`sync` & `sync_if_changed`)

When a human edits `bible.csv` or `bible.json`, sync it back into the timeline without clobbering untouched data.

### Sync Modes (`mode=...`)

| Mode | New Entities | Modified Entities | Missing Entities (in DB, absent from file) |
| :--- | :--- | :--- | :--- |
| **`"upsert"`** *(default)* | Added | Updated (fields in file overwrite DB fields) | **Kept** untouched |
| **`"merge"`** | Added | Additive merge (fills missing attributes/aliases without erasing existing keys) | **Kept** untouched |
| **`"replace"`** | Added | Overwritten | **Tombstoned** at `step` |

### Column Mapping & Change-Aware Short-Circuiting

If a translator's spreadsheet uses custom headers (e.g., `English Name` instead of `canonical_name`, or a scratchpad `Reviewer Comment` column), pass `column_map` and `ignore_columns`:

```python
from pathlib import Path
import tempfile

from canonarc import World
from canonarc.bible import BibleService

with tempfile.TemporaryDirectory() as tmp:
    csv_path = Path(tmp) / "glossary.csv"
    csv_path.write_text(
        "entity_id,kind,English Name,Target,Gender,Reviewer Comment\n"
        "char_arthur,character,Arthur,Artur,M,verified by editor\n",
        encoding="utf-8",
    )

    with World(":memory:") as world:
        tl = world.timeline("main")
        bible = BibleService(tl)

        # 1. Preview changes without mutating SQLite
        preview = bible.sync(
            csv_path,
            step=0,
            mode="upsert",
            column_map={"English Name": "canonical_name", "Target": "target_name", "Gender": "gender"},
            ignore_columns=["Reviewer Comment"],
            dry_run=True,
        )
        print("Dry-run created:", preview.created_entities)

        # 2. First sync applies changes and stores a SHA-256 + parameter watermark in timeline.metadata
        first = bible.sync_if_changed(
            csv_path,
            step=0,
            mode="upsert",
            column_map={"English Name": "canonical_name", "Target": "target_name", "Gender": "gender"},
            ignore_columns=["Reviewer Comment"],
        )
        print("First sync skipped?", first.skipped, "created:", first.created_entities)  # False

        # 3. Second sync with identical file and parameters short-circuits immediately
        second = bible.sync_if_changed(
            csv_path,
            step=0,
            mode="upsert",
            column_map={"English Name": "canonical_name", "Target": "target_name", "Gender": "gender"},
            ignore_columns=["Reviewer Comment"],
        )
        print("Second sync skipped?", second.skipped)  # True
```

> [!NOTE]
> **Rollback Safety:** Calling `timeline.rollback_to(step)` automatically invalidates `bible_sync:<timeline_id>:*` metadata watermarks for rolled-back steps, so a subsequent `sync_if_changed()` will re-apply the Bible cleanly.

---

## 5. CLI Workflows (`canonarc export` & `canonarc import`)

```bash
# Export an Excel-friendly CSV glossary with provenance columns
canonarc export novel.sqlite glossary.csv --step 0 --include-provenance --excel-bom

# Export full Markdown Bible to stdout
canonarc export novel.sqlite - --format md --include-state

# Dry-run import with custom spreadsheet column mapping
canonarc import novel.sqlite glossary.csv --step 0 --column-map "English Name=canonical_name" --dry-run

# Apply idempotently (skips if file SHA-256 and options haven't changed)
canonarc import novel.sqlite glossary.csv --step 0 --mode upsert --if-changed
```

*(Note: CLI `import` runs strictly offline with `auto_inflect=False`. To generate morphological inflections automatically on sync, call `BibleService(tl).sync(..., auto_inflect=True)` in Python with an `InflectionGenerator` configured on `WorldPlugins`.)*

---

## 6. Drift Proposals from Verification (`propose_drift_rules`)

Repeated verification findings can be turned into Bible patches instead of
manually editing the glossary after every chapter. `canonarc.bible.propose_drift_rules(scorecards, *, min_occurrences=2)` aggregates:

- repeated `terminology_fidelity` issues into **glossary/exonym lock suggestions** (`glossary` / `exonym_locks`), and
- repeated `register_compliance` issues with edge evidence into **dyadic register edge patches** (`register_edges` / `edge_patches`).

A suggestion is emitted only when the same target (or `source -> target` edge)
appears in at least `min_occurrences` **distinct scorecards** (duplicate issues
within one scorecard count once). `BibleDriftProposal.at_step` is the latest step
scanned.

```python
from canonarc.bible import propose_drift_rules
from canonarc.models import VerificationIssue, VerificationScorecard

def drift_card(step: int) -> VerificationScorecard:
    return VerificationScorecard(
        passed=False,
        overall_score=0.5,
        scores={"terminology_fidelity": 0.5},
        issues=(
            VerificationIssue(
                rule_id="exonym_leak",
                code="exonym_leak",
                dimension="terminology_fidelity",
                severity="error",
                message="Untranslated canonical_name 'Phoebe' leaked.",
                step=step,
                target_key="char_phoebe",
                entity_ids=("char_phoebe",),
                evidence={
                    "canonical_name": "Phoebe",
                    "expected_target_name": "Fibi",
                    "entity_kind": "character",
                },
            ),
        ),
        steps_audited=(step,),
    )

proposal = propose_drift_rules([drift_card(1), drift_card(2)], min_occurrences=2)
assert proposal.glossary[0].target_name == "Fibi"
assert proposal.has_changes
```

`BibleService.propose_drift_rules(...)` / `propose_drift_rules(...)` are available
from `canonarc.bible`; `proposal.write_bible_patch(path)` (or
`BibleService.write_drift_proposal(proposal, path)`) writes a JSON Bible patch that
can be applied with `BibleService.sync_if_changed(path, mode="merge")`.

---

## 7. Common Pitfalls & Key Takeaways

> [!WARNING]
> - **Don't use `mode="replace"` with a filtered export.** If you exported only `--kinds character`, importing that partial file with `mode="replace"` will tombstone all locations and artifacts. Use `mode="upsert"` for partial edits.
> - **Always pass `excel_bom=True` for Windows Excel CSVs** containing non-ASCII scripts (Cyrillic, accented Latin, CJK); otherwise Excel misinterprets UTF-8 bytes as Windows-1252.

**Key Takeaways:**
- `BibleService.bootstrap()` builds a conflict-checked draft sequentially across chapters with optional disk caching.
- `export()` / `render()` support CSV (human spreadsheets), JSON (lossless round-trip), and Markdown (readable docs).
- `sync_if_changed()` makes spreadsheet-driven localization loops fast, idempotent, and rollback-safe.
- `propose_drift_rules()` turns repeated terminology or register verification issues into syncable Bible patches.

**Next Steps:** [Verification & Entity Hygiene](auditing-and-entity-hygiene.md) · [Prompt Adapters & World Policies](presets.md) · [API Reference](api-reference.md#layer-3--series-bible-canonarcbible)
