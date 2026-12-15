# Quickstart: 5 Minutes to Stateful Narrative Memory

> **Goal:** Run a complete, zero-infrastructure (no database server or API key), offline `canonarc` example covering all 6 tiers — entities, directed stances, episodic memory, anti-metagaming POV projection, and zero-copy timeline branching — in under 50 lines of Python.

---

## 1. Install

```bash
pip install canonarc
# Or editable from source:
pip install -e .
```

No database server, no vector DB, and no API key are required to get started (`SQLiteStore` + `OfflineNgramEmbedder` run locally out of the box).

---

## 2. How Retrieval Works at a Glance

Every call to `timeline.retrieve_context(step, query)` executes a deterministic pipeline strictly bounded to `cutoff_step = step - 1` (preventing future spoilers):

```mermaid
flowchart LR
    Q["RetrievalQuery<br/>(text, prev_text, mentions, pov)"] --> G["1. Load Active Graph<br/>(Recursive Lineage CTE <= cutoff_step)"]
    G --> M["2. Resolve Mentions<br/>(+ prev_text Halo if < 2 chars)"]
    M --> P["3. Partition Scene<br/>(Co-present vs. 1-hop Neighbors)"]
    P --> E["4. EpistemicProjector<br/>(Mask disguises, redact private_state,<br/>substitute deceived/relayed episodes)"]
    E --> R["5. Rank & Allocate<br/>(FTS5 + 4-Signal Episodes,<br/>Dyadic Voice Bank)"]
    R --> C["StepContext<br/>(Ready for adapter.render)"]
```

---

## 3. Complete Runnable Example (Offline)

Save and run this script — it exercises entities, directed asymmetric edges, an episodic secret, anti-metagaming POV projection, and zero-copy branching:

```python
from canonarc import (
    EpisodeInput,
    POVSpec,
    RetrievalQuery,
    StepDelta,
    World,
)
from canonarc.models import EdgeDelta, EntityDelta, EntityInput
from canonarc.presets import InteractiveFictionAdapter

with World(":memory:") as world:
    main = world.timeline("main")
    adapter = InteractiveFictionAdapter()

    # 1. Seed characters at Step 0 (Tier 1)
    for eid, name in [("char_arthur", "Arthur"), ("char_merlin", "Merlin"), ("char_mordred", "Mordred")]:
        main.entities.register(EntityInput(entity_id=eid, canonical_name=name, state={"mood": "calm"}), step=0)

    # 2. Commit a secret council argument at Step 10 (Tiers 2, 3 & 6)
    # Only Arthur and Merlin are witnesses — Mordred is absent!
    main.commit_step(
        step=10,
        delta=StepDelta(
            entities=[
                EntityDelta(
                    entity_id="char_arthur",
                    state={"mood": "furious"},
                    caused_by_episode_id="ep_secret_clash",
                    reason="Merlin hid the prophecy",
                )
            ],
            edges=[
                EdgeDelta(
                    source_id="char_arthur",
                    target_id="char_merlin",
                    relation_type="stance",
                    state={"register": "informal", "tone": "furious"},
                    caused_by_episode_id="ep_secret_clash",
                )
            ],
            episodes=[
                EpisodeInput(
                    episode_id="ep_secret_clash",
                    predicate="argument",
                    summary="Arthur confronted Merlin over the concealed dragon prophecy.",
                    participants={"char_arthur": "actor", "char_merlin": "target"},
                    witnesses=["char_arthur", "char_merlin"],
                    salience=9.0,
                )
            ],
        ),
    )

    # 3. Retrieve at Step 11 through two different POVs
    scene = "Arthur, Merlin, and Mordred met in the courtyard."

    ctx_arthur = main.retrieve_context(11, RetrievalQuery(text=scene, pov=POVSpec.single("char_arthur")))
    ctx_mordred = main.retrieve_context(11, RetrievalQuery(text=scene, pov=POVSpec.single("char_mordred")))

    # Arthur knows the secret argument; Mordred does NOT (anti-metagaming!)
    assert [ep.episode_id for ep in ctx_arthur.episodes] == ["ep_secret_clash"]
    assert ctx_mordred.episodes == []

    print(adapter.render(ctx_arthur))

    # 4. Zero-copy branch BEFORE Step 10 to explore a peaceful alternate route
    peaceful = main.branch(at_step=5, name="peaceful_route")
    diff = world.diff_timelines("main", "peaceful_route", at_step=11)
    print("Diverged keys:", [c.subject_key for c in diff.changed])
```

---

## 4. What Just Happened?

1. **No spoilers:** Querying at `step = 11` sees history up to `cutoff_step = 10` (`inclusive=False`). Querying at `step = 5` would never see `ep_secret_clash`.
2. **No metagaming:** `POVSpec.single("char_mordred")` automatically hides `ep_secret_clash` and redacts Arthur's `reason` / `caused_by_episode_id` because Mordred was not a witness.
3. **Zero-copy branching:** `main.branch(at_step=5, name="peaceful_route")` inserts a single row into `timelines` without copying any graph or episode data, and `world.diff_timelines()` shows the exact divergence.

---

## 5. Next Steps

- **Want automated LLM extraction?** Wire `StepRunner` + `OpenAICompatibleExtractor` (see [Handbook Ch. 6](handbook.md#chapter-6-the-live-llm-loop--transactions-extractors-adapters--hooks)).
- **Want the full Arthur & Merlin walkthrough with disguises, facades, deception, and CLI debugging?** See [Handbook Ch. 8](handbook.md#chapter-8-end-to-end-capstone--cli-debugging--the-arthur--merlin-case-study).
- **Want to explore by domain or subsystem?** Open the [Documentation Hub](index.md).
