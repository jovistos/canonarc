[← Previous: Chapter 7](ch07-epistemic-logic-2-deception-disguises-and-nested-minds.md) | [Book Home](index.md) | [Next: Chapter 9 →](ch09-character-voice-and-anti-drift-gates.md)

---

# Chapter 8: Remembering What Matters — Salience, Forgetting Curves, and Consolidation

> *"By Scene 300 of a long Camelot campaign, Arthur and Merlin have shared forty routine morning greetings, twenty remarks about rain, and one explosive betrayal over the dragon prophecy back at Scene 82. When Scene 301 opens with 'Arthur sat across from Merlin at the morning table,' a naive vector search retrieves five old breakfast conversations—pushing the betrayal completely out of the top-3 memory window."*

> [!NOTE]
> **Chapter Roadmap**
> - **Prerequisites:** Chapters 1–7 (`World`, `Timeline`, `EpisodeInput`, `POVSpec`, `believed_payload`, `caused_by_episode_id`).
> - **Learning Objectives:**
>   1. Explain why pure semantic-similarity RAG fails long-horizon storytelling.
>   2. Trace how **salience-modulated forgetting** and the **4-pillar episodic scorecard** keep plot climaxes and active causes at the top of `StepContext.episodes`.
>   3. Query episodic history directly with `timeline.episodes.query()` and safely migrate embedders via `on_embedder_mismatch` + `world.reindex_embeddings()`.
>   4. Compact older low-salience chapters with `consolidate_auto()` / `consolidate_chapter()` without breaking causal pins or active deceptions.
> - **Theoretical Concepts:** Flashbulb Memories & Salience-Modulated Decay; The 4-Pillar Episodic Scorecard; Signed Feature Hashing vs. Dense Embeddings; Sleep Consolidation & Chronological Anchoring.
> - **New `canonarc` API Unlocked:** `EpisodicPolicy`, `EpisodicScoringPolicy`, `ConsolidationConfig`, `RetrievalQuery(top_k_episodes=...)`, `timeline.episodes` (`query`, `count_consolidatable`, `consolidate`, `consolidate_auto`, `consolidate_chapter`), `HeuristicEpisodeConsolidator` / `CallableEpisodeConsolidator`, `OfflineNgramEmbedder` / `CallableEmbedder` / `EmbedderMismatchError`, `WorldPolicy(on_embedder_mismatch=...)`, `world.reindex_embeddings()`.

---

## 8.1 The Problem: When Breakfast Drowns Out Betrayal

In Part II we solved *who is allowed to know* an episode. Now imagine Camelot has run for 300 scenes, and Arthur is legally allowed to recall 200 different episodes—yet your prompt budget only has room for the **top 3** (`top_k_episodes=3`).

Which 3 should make the cut? Watch how a naive word-overlap / cosine similarity retriever fails the moment a dramatic scene shares ordinary vocabulary with routine past scenes:

```python
# Naive semantic-overlap retriever: scores ONLY by shared query words
episodes = [
    {"id": "ep_arg_82", "step": 82, "salience": 9.5, "text": "Arthur confronted Merlin over the concealed dragon prophecy."},
    {"id": "ep_bfast_295", "step": 295, "salience": 1.0, "text": "Arthur and Merlin drank tea at the morning table."},
    {"id": "ep_bfast_298", "step": 298, "salience": 1.0, "text": "Arthur sat across from Merlin at the morning table discussing bread."},
    {"id": "ep_bfast_299", "step": 299, "salience": 1.0, "text": "Arthur greeted Merlin at the morning table before patrol."},
]

query_words = set("Arthur sat across from Merlin at the morning table".lower().split())

def naive_top_2(eps: list[dict]) -> list[str]:
    ranked = sorted(
        eps,
        key=lambda e: len(query_words & set(e["text"].lower().split())),
        reverse=True,
    )
    return [e["id"] for e in ranked[:2]]

# Failure: Two trivial breakfast chats crowd out the kingdom-shaking prophecy betrayal!
assert "ep_arg_82" not in naive_top_2(episodes)
```

Pure text similarity has no sense of **plot importance**, **active emotional causes**, or **memory decay**. It treats a forgotten cup of tea and a treasonous betrayal as equals.

---

## 8.2 Conceptual Foundations: Flashbulb Memories, 4 Pillars, and Sleep Consolidation

### 1. Flashbulb Memories vs. Tuesday's Lunch (Salience-Modulated Decay)

Ask yourself two questions:
- What did you eat for lunch three Tuesdays ago? *(Probably gone!)*
- Where were you during the biggest betrayal or triumph of your life five years ago? *(Still vivid!)*

Human memory does not erase every event at the same speed. High emotional importance (**`salience`** from `0.0` to `10.0`) acts as **armor against time decay**:
- A trivial routine beat (`salience = 1.0`) loses half its freshness boost in roughly **19 steps**.
- A climactic betrayal (`salience = 10.0`) loses half its freshness boost only after roughly **173 steps**—nearly **10× slower**!

### 2. The 4-Pillar Episodic Scorecard (`EpisodicScoringPolicy`)

Instead of relying on text similarity alone, `canonarc`'s `DefaultEpisodeRanker` scores every POV-eligible episode across **four intuitive pillars** (default weights in `EpisodicScoringPolicy`):

```mermaid
flowchart LR
    C["POV-Eligible Episode\n(believed summary &\nbelieved_embedding)"] --> P1["Pillar 1: Causal Pin\n+1.00 if actively causing\na scene mood or stance"]
    C --> P2["Pillar 2: Who & Where\n+0.60 (2+ scene actors)\n+0.30 (1 actor) +0.25 (same room)"]
    C --> P3["Pillar 3: Meaning Overlap\nUp to +0.40 vector similarity\n(zero-leak POV-safe!)"]
    C --> P4["Pillar 4: Importance & Freshness\nUp to +0.25 salience\n+0.20 salience-resistant recency"]
    P1 & P2 & P3 & P4 --> Sum["Total Score -> Top-K\nStepContext.episodes"]
```

Notice why this scorecard beats pure RAG every time:
1. **Causal Pin (`+1.00`) dominates:** If Arthur's stance toward Merlin is still pointing at `ep_arg_82`, that `+1.00` bonus guarantees `ep_arg_82` outranks every routine breakfast conversation.
2. **Co-present people & room (`+0.30 / +0.60` + `+0.25`)** anchor recall to who is standing in the room right now.
3. **POV-Safe Semantic Similarity (`+0.40`)** matches topical cues—strictly over `believed_embedding` when an observer was deceived (Chapter 7).
4. **Salience-Resistant Freshness (`+0.25` + `+0.20`)** lets high-salience oaths from 90 steps ago outlive yesterday's small talk.

> [!NOTE]
> **Foundations — Cognitive Psychology & IR (Ebbinghaus 1885 & Weinberger 2009)**
> In 1885, Hermann Ebbinghaus measured the **exponential forgetting curve**: memories fade rapidly at first, then level off—and later neuroscience showed emotional arousal (*salience*) flattens that decay curve dramatically.
>
> Meanwhile, how does `canonarc` compute Pillar 3's semantic similarity with **zero ML model downloads**? Out of the box, `OfflineNgramEmbedder(dim=128)` uses **signed CRC32 feature hashing** (Weinberger et al., 2009): it breaks Latin, Cyrillic, and CJK text into words, character 3-grams, and CJK bigrams, hashes each into a 128-slot vector with a `±1` sign bit (canceling collision bias), and stays 100% deterministic across machines! Whenever you want neural dense embeddings (`OpenAICompatibleEmbedder`, `OllamaEmbedder`, or `CallableEmbedder`), `WorldPolicy.on_embedder_mismatch` (`"warn" | "raise" | "reindex"`) detects the swap and `world.reindex_embeddings()` cleanly re-embeds both ground-truth and deceived vectors.

### 3. Sleep Consolidation: Compressing Routine Diary Pages

Over a 500-chapter novel or 1,500-turn RPG, keeping hundreds of trivial `salience = 2.0` patrol episodes bloats storage and slows retrieval. Just as the human brain compresses routine daily errands into high-level memories during sleep, `timeline.episodes.consolidate_auto()` and `consolidate_chapter()` compact older low-salience episodes into a single `consolidated_summary` record (`consolidated_from=[...]`)—protected by **four built-in safety guards**:

1. **Spares Active Causal Pins (`preserve_provenance=True`):** Even if an episode has low salience (`2.0`), if an entity's current mood or edge still points to it via `caused_by_episode_id`, consolidation leaves it untouched!
2. **Spares Active Deceptions (`preserve_deceived=True`):** Episodes carrying `"deceived"` false beliefs are never squashed into an ordinary summary.
3. **Chronological Anchoring (`anchor_step="last_target"`):** Compacting Chapter 1 (`steps 1..15`) when the story is at Step 200 stamps the summary at **Step 15**, *not* Step 200—so an Act I recap does not falsely look fresher than Act V events!
4. **Branch-Conflict Guard:** Refuses to delete raw episodes if a child timeline forked after them (`TimelineBranchConflictError`).

> [!IMPORTANT]
> **Conceptual Law 8.1 — Causal Dominance & Salience-Resistant Decay**
> Causal provenance pins (`+1.00`) dominate episodic retrieval so active causes are never crowded out by routine chatter, while high-salience plot events decay up to 10× slower than low-salience beats.

> [!IMPORTANT]
> **Conceptual Law 8.2 — Safe Memory Consolidation**
> Automated consolidation compacts only older low-salience episodes (`<= max_salience`), automatically preserving active causal pins, active deceived beliefs, and child-branch history while anchoring the summary at the last compacted step.

---

## 8.3 Worked Pencil-and-Paper Trace

Score three Camelot episodes at **`step = 95`** when Arthur and Merlin sit in `loc_council_chamber` (assuming topical text similarity is `0.50` for the argument and `0.20` for the other two):

| Episode | Step ($\Delta$) | Salience | P1: Causal Pin | P2: Actors + Room | P3: Meaning | P4: Importance + Freshness | **Total** |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`ep_arg_82`** *(pinned prophecy clash, 2 actors, same room)* | 82 ($\Delta 13$) | `9.0` | `+1.00` | `+0.60 + 0.25` | `+0.20` | `+0.225 + 0.181` | **2.46** *(Rank #1)* |
| **`ep_oath_5`** *(unpinned coronation oath, 2 actors, other room)* | 5 ($\Delta 90$) | `9.5` | `+0.00` | `+0.60 + 0.00` | `+0.08` | `+0.238 + 0.119` | **1.04** *(Rank #2)* |
| **`ep_tea_94`** *(routine tea remark, 1 actor, same room)* | 94 ($\Delta 1$) | `1.5` | `+0.00` | `+0.30 + 0.25` | `+0.08` | `+0.038 + 0.193` | **0.86** *(Rank #3)* |

Look at that result: even though `ep_tea_94` happened **one step ago** in the exact same room, both the pinned Step 82 argument and the ancient Step 5 coronation oath beat it cleanly!

> **Pause & Predict:** Suppose you compact 12 minor Chapter 1 patrol episodes (`steps 1..15`) when your campaign reaches `step = 200`. Why does `consolidate_auto()` stamp the compacted summary at `step = 15` (`anchor_step="last_target"`) instead of `step = 200`?
>
> <details>
> <summary>Check Answer</summary>
>
> If the Chapter 1 recap were stamped at `step = 200`, its age ($\Delta\text{step}$) at Step 201 would be `1`—making an ancient Act I summary score as if it just happened one turn ago and crowd out real Act V events! Anchoring at `step = 15` preserves its true chronological age.
>
> </details>

---

## 8.4 Engineering It in `canonarc`: Ranking, Structured Queries, Consolidation & Embedders

### Example 1 — 4-Pillar Ranking vs. Routine Chatter & Structured Analytics

```python
from canonarc import EpisodeInput, RetrievalQuery, StepDelta, World
from canonarc.models import EntityDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur", state={"location_id": "loc_council_chamber"}),
            EntityInput(entity_id="char_merlin", canonical_name="Merlin", state={"location_id": "loc_council_chamber"}),
        ],
        step=0,
    )

    # Step 5: Ancient high-salience coronation oath
    tl.commit_step(
        5,
        delta=StepDelta(
            episodes=[
                EpisodeInput(
                    episode_id="ep_oath_5",
                    predicate="oath",
                    summary="Arthur and Merlin swore to defend Camelot together.",
                    participants={"char_arthur": "actor", "char_merlin": "witness"},
                    witnesses=["char_arthur", "char_merlin"],
                    salience=9.5,
                )
            ]
        ),
    )

    # Step 82: Causally pinned dragon-prophecy confrontation
    tl.commit_step(
        82,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="char_arthur", state={"mood": "tense"}, caused_by_episode_id="ep_arg_82")],
            episodes=[
                EpisodeInput(
                    episode_id="ep_arg_82",
                    predicate="argument",
                    summary="Arthur confronted Merlin over the concealed dragon prophecy.",
                    participants={"char_arthur": "actor", "char_merlin": "target"},
                    witnesses=["char_arthur", "char_merlin"],
                    location_id="loc_council_chamber",
                    salience=9.0,
                )
            ],
        ),
    )

    # Steps 93-94: Recent low-salience breakfast small talk
    for s in (93, 94):
        tl.commit_step(
            s,
            delta=StepDelta(
                episodes=[
                    EpisodeInput(
                        episode_id=f"ep_tea_{s}",
                        predicate="chatter",
                        summary="Arthur drank warm tea at the morning table.",
                        participants={"char_arthur": "actor"},
                        witnesses=["char_arthur"],
                        salience=1.0,
                    )
                ]
            ),
        )

    # Even when querying about "morning table", top_k_episodes=2 ranks ep_arg_82 #1 and ep_oath_5 #2!
    ctx = tl.retrieve_context(
        95,
        RetrievalQuery(text="Arthur faced Merlin at the morning table.", top_k_episodes=2),
    )
    assert [ep.episode_id for ep in ctx.episodes] == ["ep_arg_82", "ep_oath_5"]

    # Structured analytics query (bypassing vector ranking completely)
    from canonarc.store import EpisodeQuery

    major = tl.episodes.query(
        query=EpisodeQuery(
            participants=("char_arthur", "char_merlin"),
            match_all_participants=True,
            min_salience=8.5,
        )
    )
    assert {ep.episode_id for ep in major} == {"ep_oath_5", "ep_arg_82"}
```

### Example 2 — Safe Chapter Consolidation & Embedder Migration

```python
import tempfile
from pathlib import Path

from canonarc import EpisodeInput, StepDelta, World, WorldPlugins, WorldPolicy
from canonarc.embedders import CallableEmbedder, EmbedderMismatchError
from canonarc.episodic import HeuristicEpisodeConsolidator
from canonarc.models import EntityDelta, EntityInput
from canonarc.policy import ConsolidationConfig

with tempfile.TemporaryDirectory() as tmp:
    db_path = Path(tmp) / "camelot_mem.sqlite"

    with World(db_path) as world:
        tl = world.timeline("main")
        tl.entities.register(EntityInput(entity_id="char_arthur", canonical_name="Arthur"), step=0)

        # 4 low-salience Act I patrol beats
        for s in range(1, 5):
            tl.commit_step(
                s,
                delta=StepDelta(
                    chapter_id="ch_01",
                    episodes=[
                        EpisodeInput(
                            episode_id=f"ep_patrol_{s}",
                            predicate="patrol",
                            summary=f"Arthur inspected northern watchtower {s}.",
                            participants={"char_arthur": "actor"},
                            witnesses=["char_arthur"],
                            salience=2.0,
                        )
                    ],
                ),
            )

        # 1 low-salience episode that is CAUSALLY PINNED by Arthur's current mood
        tl.commit_step(
            5,
            delta=StepDelta(
                chapter_id="ch_01",
                entities=[EntityDelta(entity_id="char_arthur", state={"mood": "wary"}, caused_by_episode_id="ep_pinned_5")],
                episodes=[
                    EpisodeInput(
                        episode_id="ep_pinned_5",
                        predicate="warning",
                        summary="A scout whispered a warning at the gate.",
                        participants={"char_arthur": "recipient"},
                        witnesses=["char_arthur"],
                        salience=2.0,
                    )
                ],
            ),
        )

        assert tl.episodes.count_consolidatable(20, before_step=20, chapter_id="ch_01") == 4
        compacted = tl.episodes.consolidate_chapter(
            20,
            "ch_01",
            consolidator=HeuristicEpisodeConsolidator(),
            config=ConsolidationConfig(max_salience=4.0, min_episodes=3),
        )
        assert len(compacted) == 1
        assert compacted[0].step == 4                     # Chronologically anchored at last compacted patrol!
        assert len(compacted[0].consolidated_from) == 4   # Provenance of compacted IDs recorded

        # ep_pinned_5 survived untouched thanks to preserve_provenance=True!
        remaining_ids = {ep.episode_id for ep in tl.episodes.query()}
        assert "ep_pinned_5" in remaining_ids and compacted[0].episode_id in remaining_ids

    # Swapping to a new embedder: "raise" catches accidental mismatches; "reindex" migrates cleanly
    dense_stub = CallableEmbedder(lambda text: [0.25] * 16, embedder_id="dense-stub-16", dim=16)
    mismatch_caught = False
    try:
        World(db_path, policy=WorldPolicy(on_embedder_mismatch="raise"), plugins=WorldPlugins(embedder=dense_stub))
    except EmbedderMismatchError:
        mismatch_caught = True
    assert mismatch_caught

    with World(db_path, policy=WorldPolicy(on_embedder_mismatch="reindex"), plugins=WorldPlugins(embedder=dense_stub)) as migrated:
        assert len(migrated.timeline("main").episodes.query()) == 2
```

---

## 8.5 Design Trade-Offs: Offline N-grams vs. Neural Embeddings & Epistemic Merging

- **Offline `OfflineNgramEmbedder` vs. Neural Embedders:** Because Pillars 1, 2, and 4 (causal pins, entity/room overlap, and salience-modulated decay) already carry the bulk of narrative relevance, `OfflineNgramEmbedder` is surprisingly strong out of the box with zero GPU or network latency. Upgrade to `OpenAICompatibleEmbedder`, `OllamaEmbedder`, or `CallableEmbedder` when your story relies heavily on synonym paraphrase matching (*"blade"* $\leftrightarrow$ *"sword"*).
- **Consolidation `epistemic_merge` (`"union"` vs. `"intersection"`):** When compacting several episodes into one chapter recap, `"union"` *(default)* makes the recap visible to anyone who witnessed *at least one* compacted episode, while `"intersection"` grants visibility **only** to characters who witnessed *every* compacted episode (strict anti-leakage for mystery campaigns!).

---

## 8.6 Running Case Study: *The Chronicles of Camelot* (Part 8)

Let us run Camelot through 8 Act I border-patrol turns plus our Step 82 dragon-prophecy clash, compact Act I with a custom `CallableEpisodeConsolidator`, and verify Act II retrieval recalls both the Act I summary and the prophecy clash:

```python
from canonarc import EpisodeInput, RetrievalQuery, StepDelta, World
from canonarc.episodic import CallableEpisodeConsolidator
from canonarc.models import EntityDelta, EntityInput
from canonarc.policy import ConsolidationConfig

with World(":memory:") as world:
    camelot = world.timeline("main")
    camelot.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur"),
            EntityInput(entity_id="char_merlin", canonical_name="Merlin"),
        ],
        step=0,
    )

    for s in range(1, 9):
        camelot.commit_step(
            s,
            delta=StepDelta(
                chapter_id="act_1",
                episodes=[
                    EpisodeInput(
                        episode_id=f"ep_act1_{s}",
                        predicate="patrol",
                        summary=f"Arthur and Merlin surveyed border outpost {s}.",
                        participants={"char_arthur": "actor", "char_merlin": "ally"},
                        witnesses=["char_arthur", "char_merlin"],
                        salience=2.5,
                    )
                ],
            ),
        )

    camelot.commit_step(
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

    custom_summarizer = CallableEpisodeConsolidator(
        lambda eps: f"Act I Recap ({len(eps)} patrols): Arthur and Merlin secured the northern border outposts."
    )
    compacted = camelot.episodes.consolidate_chapter(
        90,
        "act_1",
        consolidator=custom_summarizer,
        config=ConsolidationConfig(max_salience=4.0, min_episodes=3),
    )
    assert len(compacted) == 1 and "8 patrols" in compacted[0].summary

    ctx = camelot.retrieve_context(95, RetrievalQuery(text="Arthur met Merlin.", top_k_episodes=2))
    assert [ep.episode_id for ep in ctx.episodes] == ["ep_arg_82", compacted[0].episode_id]
    print("Act II top memories:", [ep.summary for ep in ctx.episodes])
```

---

## 8.7 Chapter Summary & Core Laws

- **Conceptual Law 8.1 (Causal Dominance & Salience-Resistant Decay):** Causal provenance pins (`+1.00`) dominate the 4-pillar episodic scorecard, while high-salience plot events decay up to 10× slower than low-salience beats.
- **Conceptual Law 8.2 (Safe Memory Consolidation):** `consolidate_auto()` / `consolidate_chapter()` compress older low-salience episodes while sparing active causal pins, active deceived beliefs, and child-branch history, anchoring the summary at the last compacted step.
- **Zero-Infra Vectors & Safe Upgrades:** `OfflineNgramEmbedder` works offline across scripts; `on_embedder_mismatch="reindex"` migrates stored vectors safely when upgrading to dense embeddings.

---

## 8.8 Exercises

*(Check your answers in [Appendix D](appendices.md#chapter-8-solutions).)*

### Tier A — Conceptual & Pencil-and-Paper

1. **Exercise 8.1 (Policy Tuning):** Compare two apps: (a) a fast-paced high-school gossip simulator where events older than 15 turns rarely matter, and (b) a 1,000-turn epic saga where early oaths must echo for centuries. How would you tune `EpisodicScoringPolicy.base_decay_rate` and `salience_decay_resistance` for each?
2. **Exercise 8.2 (Consolidation Survival Audit):** At `step=100`, you run `consolidate_auto(100, before_step=50, config=ConsolidationConfig(max_salience=4.0, min_episodes=2))`. Which of these 5 episodes get compacted and which survive untouched?
   - `ep_1` (step 5, `salience=2.0`)
   - `ep_2` (step 10, `salience=3.0`)
   - `ep_3` (step 15, `salience=8.5`)
   - `ep_4` (step 20, `salience=2.5`, referenced by `char_arthur.caused_by_episode_id`)
   - `ep_5` (step 25, `salience=2.0`, carries an active `"deceived"` belief for Mordred)
3. **Exercise 8.3 (`union` vs. `intersection` Merge):** In a murder mystery, Arthur witnessed `ep_1` alone, while Arthur and Mordred both witnessed `ep_2` and `ep_3`. If you compact `ep_1..ep_3` into one chapter summary, what happens to Mordred's visibility under `epistemic_merge="union"` versus `epistemic_merge="intersection"`?

### Tier B — Guided Coding Labs

4. **Exercise 8.4 (Custom Scoring Policy & Structured Query):** Configure `World(":memory:", policy=WorldPolicy(episodic=EpisodicPolicy(scoring=EpisodicScoringPolicy(base_decay_rate=0.10, salience_decay_resistance=0.95))))`. Commit `ep_old_climax` (`step=1`, `salience=10.0`, `predicate="betrayal"`) and `ep_mid_chatter` (`step=40`, `salience=1.0`, `predicate="chatter"`) for `char_arthur`. Assert that at `step=60` with `top_k_episodes=1`, `ep_old_climax` wins—and verify `tl.episodes.query(query=EpisodeQuery(predicate="betrayal", min_salience=9.0))` returns `["ep_old_climax"]`.
5. **Exercise 8.5 (Embedder Mismatch & Reindex Round-Trip):** Create a file-backed SQLite world in `tempfile.TemporaryDirectory()`, commit one episode using the default `OfflineNgramEmbedder`, close the world, reopen it with a `CallableEmbedder` of dimension `8` and `on_embedder_mismatch="raise"` (asserting `EmbedderMismatchError`), and then reopen with `on_embedder_mismatch="reindex"` and assert the episode is still retrievable cleanly.

### Tier C — Open-Ended Design Challenge

6. **Exercise 8.6 (Multi-Tier Book Compaction):** Design a two-stage compaction schedule for a 600-chapter novel where every chapter compacts routine beats (`salience <= 4.0`) at chapter end, and every 50 chapters compacts moderate chapter recaps (`salience <= 6.5`) into an Act recap—while guaranteeing that climactic twists (`salience >= 8.0`) remain verbatim forever.

---

[← Previous: Chapter 7](ch07-epistemic-logic-2-deception-disguises-and-nested-minds.md) | [Book Home](index.md) | [Next: Chapter 9 →](ch09-character-voice-and-anti-drift-gates.md)
