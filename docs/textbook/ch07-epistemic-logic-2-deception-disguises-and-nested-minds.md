[← Previous: Chapter 6](ch06-epistemic-logic-1-knowledge-and-stale-worlds.md) | [Book Home](index.md) | [Next: Chapter 8 →](ch08-remembering-what-matters-salience-and-consolidation.md)

---

# Chapter 7: Epistemic Logic II — Deception, Disguises, and Higher-Order Minds

> *"Ignorance is only half of human drama. Tonight, Merlin enters Camelot disguised as 'The Grey Pilgrim'—Arthur recognizes him immediately, while Mordred sees a harmless traveler. Mordred bows with a devoted facade that hides his secret hostility from Arthur. Then Arthur feeds Mordred a convincing cover story about a missing grain ledger—and must plan his next move around what Mordred now thinks Arthur knows."*

> [!NOTE]
> **Chapter Roadmap**
> - **Prerequisites:** Chapters 1–6 (`World`, `Timeline`, `AliasRecord`, `EdgeDelta`, `EpisodeInput`, `POVSpec.single`, `record_belief`).
> - **Learning Objectives:**
>   1. Project scoped **disguises** (`masked:<id>`) and outward **facades** through different characters' eyes.
>   2. Model **deceptive cover stories** (`believed_payload`, `is_deceptive=True`) and explain why **zero-leak vector isolation** (`believed_embedding`) prevents adversarial queries from exposing hidden truth.
>   3. Represent **shared common knowledge** in $O(N)$ space (`record_common_knowledge`) and query **higher-order nested minds** (`POVSpec.nested`) and **common ground** (`POVSpec.multi(mode="all")`).
>   4. Compare minds safely with `epistemics.diff(perspective="subjective" | "omniscient")`, retract beliefs (`status="forgotten"`), and link **secondhand recaps** using `ConversationalAnalysisService`.
> - **Theoretical Concepts:** Scoped Disguises & Facade Shielding; Deceptive Testimony & Zero-Leak Vector Isolation; Common Knowledge vs. Nested Beliefs; Common Ground Intersection; Subjective vs. Omniscient Belief Diffs; Belief Retraction; Secondhand Testimony & Absence Analysis.
> - **New `canonarc` API Unlocked:** `AliasRecord(kind="disguise", persona_name=...)`, `timeline.epistemics.record_common_knowledge()`, `timeline.epistemics.record_belief(..., believed_payload=..., is_deceptive=..., status=...)`, `timeline.epistemics.propagate_episode_awareness()`, `POVSpec.nested()`, `POVSpec.multi(mode="any" | "all")`, `timeline.epistemics.diff()`, `ConversationalAnalysisService`.

---

## 7.1 The Problem: Three Subtle Leaks That Defeat Simple POV Filters

Chapter 6 stopped basic metagaming (hiding unwitnessed events, redacting `private_state`, and holding stale watermarks). Yet social intrigue introduces **three subtler leaks** that break naive POV filters:

```python
# Naive POV filter: only checks if a character ID is in a witness list
secret_episode = {
    "id": "ep_arg_82",
    "true_summary": "Arthur confronted Merlin over the concealed dragon prophecy.",
    "mordred_cover_story": "Arthur reprimanded Merlin over a missing grain ledger.",
}
disguise_map = {"the grey pilgrim": {"id": "char_merlin", "title": "Court Wizard"}}

# Leak 1 (Disguise Bleed): Resolving "the grey pilgrim" hands Mordred Merlin's real ID and title!
mordred_sees = disguise_map["the grey pilgrim"]
assert mordred_sees["title"] == "Court Wizard"  # Disguise blown!

# Leak 2 (Adversarial Search Leak): Searching true_summary BEFORE swapping the cover story
# lets a query for "dragon prophecy" surface the secret episode to Mordred!
query = "dragon prophecy"
assert query in secret_episode["true_summary"]  # Ground-truth words leaked into ranking!
```

There is also a **third leak** in dialogue planning: if an NPC's planner compares `[Arthur]` against `[Mordred]` using *ground truth*, Arthur would magically know every lie someone else told Mordred behind Arthur's back!

---

## 7.2 Conceptual Foundations: Masks, Locked Safes, Campfires, and Nested Minds

### 1. Disguises & Facades Pay Off (Connecting Chapters 2 & 3 to POV)

Back in Chapter 2 we teased `AliasRecord(kind="disguise", persona_name=...)`, and in Chapter 3 we separated back-stage `stance` from front-stage `facade`. Under a `POVSpec`, both click into place automatically:

```mermaid
flowchart LR
    GT["Ground Truth\n• Merlin disguised as 'The Grey Pilgrim'\n  (pierced group: [Arthur, Merlin])\n• Mordred -> Arthur: stance(hostile) + facade(devoted)"]

    GT -->|"POVSpec.single('char_arthur')\n(Pierced Insider)"| A["Arthur's View\n• Sees char_merlin (disguise pierced!)\n• Sees Mordred -> Arthur [facade: devoted] ONLY\n  (Mordred's hostile stance is shielded!)"]

    GT -->|"POVSpec.single('char_mordred')\n(Fooled Outsider)"| M["Mordred's View\n• Sees masked:char_merlin ('The Grey Pilgrim')\n  Merlin's real title, attributes & stances STRIPPED!\n• Sees his own hostile stance + devoted facade"]
```

> [!IMPORTANT]
> **Conceptual Law 7.1 — Disguise & Facade Shielding**
> An observer who has not pierced a `"disguise"` alias sees only `masked:<id>` (`persona_name`) with the real entity's canonical identity, `base_attributes`, and `stance` edges stripped. Likewise, an observer viewing another character who maintains an outward `facade` sees **only** the `facade`, never the hidden `stance`.

### 2. Cover Stories & The Metal-Detector Problem (Deceived-POV Vector Isolation)

Suppose Arthur feeds Mordred a deceptive cover story for `ep_arg_82`: *"Arthur reprimanded Merlin over a missing grain ledger."*

Think of a **locked safe with a fake label**: sticking a `"Grain Ledger"` label on the outside does no good if an X-ray scanner can still detect the `"Dragon Prophecy"` inside! If a retrieval engine scored Mordred's query against the **ground-truth vector embedding**, an adversarial query containing `"dragon prophecy"` would surface `ep_arg_82` to Mordred.

`canonarc` prevents that completely: when you commit a `believed_payload={"summary": "..."}` override, `canonarc` embeds the **believed summary** into a separate `believed_embedding` at write time and swaps both the text and embedding **before** the ranker runs. Ground truth never touches Mordred's scoring pass.

*(Need a character to forget a fact later—say after a memory spell or amnesia? Record a new belief row with `status="forgotten"` or `status="suppressed"` to retract that observer's belief without altering anyone else's memory!)*

> [!IMPORTANT]
> **Conceptual Law 7.2 — Deceived-POV Vector Isolation**
> Whenever an observer holds an overridden `believed_payload` for an episode, `canonarc` substitutes both the believed summary and `believed_embedding` **before** ranking—guaranteeing zero ground-truth text or vector leakage.

### 3. Eye Contact Around a Campfire: Common Knowledge vs. Nested Minds

Imagine Arthur, Merlin, and Guinevere standing face-to-face around a campfire watching an event together.
- Arthur knows it.
- Arthur knows Merlin knows it.
- Arthur knows Merlin knows Guinevere knows it... infinitely deep!

Storing every possible nested chain separately would explode combinatorially. Instead, `record_common_knowledge(group_members=["char_arthur", "char_merlin", "char_guinevere"], ...)` stores **one compact group record** that automatically resolves **any** nested chain (`POVSpec.nested("char_arthur", "char_merlin")`, etc.) whose members belong to that group!

> [!NOTE]
> **Foundations — Epistemic Logic (Common Knowledge & Higher-Order Theory of Mind)**
> In *Reasoning About Knowledge* (Fagin, Halpern, Moses, and Vardi, 1995), logicians distinguish **mutual knowledge** ("Arthur knows it and Merlin knows it separately") from **common knowledge** ("everyone in the group knows it, everyone knows everyone knows it, ad infinitum"). Common knowledge is what allows two allies to coordinate—and why whispering a secret to one person does *not* create common knowledge with a third person who wasn't there.

### 4. Common Ground, Subjective Diffs & Secondhand Recaps

Three final tools complete our Theory-of-Mind toolkit:
- **Multi-POV Union vs. Common Ground (`POVSpec.multi`):**
  - `mode="any"` *(union)*: Visible if **at least one** listed character knows it (handy for a co-op party journal).
  - `mode="all"` *(intersection — common ground)*: Visible **only if every** listed character knows it **and agrees on the believed value**!
- **Omniscient vs. Subjective Diffs (`timeline.epistemics.diff`):**
  - `perspective="omniscient"`: Compares `[Arthur]` vs. `[Mordred]` against ground truth—perfect for Game Masters, debugging, and benchmarks (`gap_kind="deceived"`, `"stale"`, `"missing"`).
  - `perspective="subjective"`: Compares `[Arthur]` vs. `[Arthur, Mordred]` (what Arthur knows vs. what Arthur *believes* Mordred knows)—zero metagaming!
- **Absence Detection & Secondhand Recaps (`ConversationalAnalysisService`):**
  - When Guinevere leaves the room and returns later, `ConversationalAnalysisService(tl).find_unobserved_episodes("char_guinevere", before_step=...)` finds exactly what she missed, and `tl.epistemics.propagate_episode_awareness(..., source="testimony")` updates her mind when someone briefs her!

---

## 7.3 Worked Pencil-and-Paper Trace

Trace what Camelot returns at Step 95 for Merlin's disguise (`"the grey pilgrim"`, pierced by `[Arthur, Merlin]`) and `ep_arg_82` (prophecy for `[Arthur, Merlin]`; grain-ledger cover story for `Mordred`):

| Query | Sees `"the grey pilgrim"` As... | Sees `ep_arg_82` As... |
| :--- | :--- | :--- |
| `POVSpec.single("char_arthur")` | `char_merlin` *(pierced)* | `"concealed dragon prophecy"` |
| `POVSpec.single("char_mordred")` | `masked:char_merlin` (`The Grey Pilgrim`) | `"missing grain ledger"` *(deceived)* |
| `POVSpec.nested("char_arthur", "char_merlin")` | `char_merlin` *(via group common knowledge!)* | `"concealed dragon prophecy"` |
| `POVSpec.multi(["char_arthur", "char_mordred"], mode="any")` | `char_merlin` *(Arthur pierces it)* | Visible *(union)* |
| `POVSpec.multi(["char_arthur", "char_mordred"], mode="all")` | `masked:char_merlin` *(not shared)* | **Excluded!** *(conflicting beliefs!)* |

> **Pause & Predict:** Both Arthur and Mordred have an active belief about `ep_arg_82`. Why does `POVSpec.multi(["char_arthur", "char_mordred"], mode="all")` **exclude** `ep_arg_82` from their shared common ground?
>
> <details>
> <summary>Check Answer</summary>
>
> Because Arthur believes `ep_arg_82` was about the *dragon prophecy*, whereas Mordred believes it was about a *missing grain ledger*! `mode="all"` enforces true shared common ground: an episode only appears when every observer in the group agrees on the same believed value.
>
> </details>

---

## 7.4 Engineering It in `canonarc`: Disguises, Deception, Nested Minds & Recaps

### Example 1 — Disguises, Facade Shielding, Deceptive Cover Stories & Diffs

```python
from canonarc import AliasRecord, EpisodeInput, POVSpec, RetrievalQuery, StepDelta, World
from canonarc.models import EdgeDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")

    tl.entities.register(EntityInput(entity_id="char_arthur", canonical_name="Arthur"), step=0)
    tl.entities.register(
        EntityInput(entity_id="char_merlin", canonical_name="Merlin", base_attributes={"title": "Court Wizard"}),
        aliases=[
            AliasRecord(alias="the grey pilgrim", entity_id="char_merlin", kind="disguise", persona_name="The Grey Pilgrim"),
        ],
        step=0,
    )
    tl.entities.register(EntityInput(entity_id="char_mordred", canonical_name="Mordred"), step=0)

    # Arthur & Merlin share common knowledge of Merlin's disguise (Mordred does NOT!)
    tl.epistemics.record_common_knowledge(
        step=0,
        group_members=["char_arthur", "char_merlin"],
        target_type="alias",
        target_key="char_merlin:the grey pilgrim",
    )

    # Mordred holds a hidden hostile stance AND an outward devoted facade toward Arthur
    tl.commit_step(
        10,
        delta=StepDelta(
            edges=[
                EdgeDelta(source_id="char_mordred", target_id="char_arthur", relation_type="stance", state={"tone": "hostile"}),
                EdgeDelta(source_id="char_mordred", target_id="char_arthur", relation_type="facade", state={"tone": "devoted"}),
            ],
            episodes=[
                EpisodeInput(
                    episode_id="ep_arg_10",
                    predicate="argument",
                    summary="Arthur confronted Merlin over the concealed dragon prophecy.",
                    participants={"char_arthur": "actor", "char_merlin": "target"},
                    witnesses=["char_arthur", "char_merlin"],
                    salience=9.0,
                )
            ],
        ),
    )

    # Feed Mordred a deceptive cover story at Step 12
    tl.epistemics.record_belief(
        step=12,
        observer_chain=["char_mordred"],
        target_type="episode",
        target_key="ep_arg_10",
        source="testimony",
        believed_payload={"summary": "Arthur reprimanded Merlin over a missing grain ledger."},
        is_deceptive=True,
    )

    scene = "Arthur spoke with the grey pilgrim while Mordred watched."
    ctx_arthur = tl.retrieve_context(15, RetrievalQuery(text=scene, pov=POVSpec.single("char_arthur")))
    ctx_mordred = tl.retrieve_context(15, RetrievalQuery(text=scene, pov=POVSpec.single("char_mordred")))

    # 1. Disguise piercing vs. masking
    assert "char_merlin" in {e.entity_id for e in ctx_arthur.entities}
    masked = next(e for e in ctx_mordred.entities if e.entity_id == "masked:char_merlin")
    assert masked.canonical_name == "The Grey Pilgrim"
    assert masked.base_attributes == {}  # Merlin's 'Court Wizard' title stripped!

    # 2. Facade shielding: Arthur sees ONLY Mordred's devoted facade (not his hostile stance!)
    mordred_edges_to_arthur = [e for e in ctx_arthur.active_edges if e.source_id == "char_mordred"]
    assert [e.relation_type for e in mordred_edges_to_arthur] == ["facade"]

    # 3. Deceived-POV cover story substitution
    assert "dragon prophecy" in ctx_arthur.episodes[0].summary
    assert "missing grain ledger" in ctx_mordred.episodes[0].summary
    assert "dragon prophecy" not in ctx_mordred.episodes[0].summary

    # 4. Higher-order nested chain (via common knowledge) & Multi-POV common ground
    ctx_nested = tl.retrieve_context(15, RetrievalQuery(text="Arthur and Merlin", pov=POVSpec.nested("char_arthur", "char_merlin")))
    assert [ep.episode_id for ep in ctx_nested.episodes] == ["ep_arg_10"]

    ctx_common = tl.retrieve_context(15, RetrievalQuery(text="Arthur and Mordred", pov=POVSpec.multi(["char_arthur", "char_mordred"], mode="all")))
    assert ctx_common.episodes == []  # Conflicting beliefs excluded from common ground!

    # 5. Omniscient vs. Subjective belief diffs
    diff_omni = tl.epistemics.diff("char_arthur", "char_mordred", at_step=15, perspective="omniscient")
    diff_subj = tl.epistemics.diff("char_arthur", "char_mordred", at_step=15, perspective="subjective")
    assert any(g.target_key == "ep_arg_10" and g.gap_kind == "deceived" for g in diff_omni.gaps)
    assert any(g.target_key == "ep_arg_10" and g.gap_kind == "missing" for g in diff_subj.gaps)
```

### Example 2 — Finding Missed Events & Propagating a Secondhand Briefing

```python
from canonarc import EpisodeInput, POVSpec, RetrievalQuery, StepDelta, World
from canonarc.analysis import ConversationalAnalysisService
from canonarc.models import EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur"),
            EntityInput(entity_id="char_merlin", canonical_name="Merlin"),
            EntityInput(entity_id="char_guinevere", canonical_name="Guinevere"),
        ],
        step=0,
    )
    tl.commit_step(
        10,
        delta=StepDelta(
            episodes=[
                EpisodeInput(
                    episode_id="ep_border_alert",
                    predicate="report",
                    summary="Scouts reported raiders crossing the northern ridge.",
                    participants={"char_arthur": "recipient", "char_merlin": "reporter"},
                    witnesses=["char_arthur", "char_merlin"],
                    salience=8.0,
                )
            ]
        ),
    )

    # 1. Detect what Guinevere missed while absent
    analysis = ConversationalAnalysisService(tl)
    missed = analysis.find_unobserved_episodes("char_guinevere", before_step=12)
    assert [ep.episode_id for ep in missed] == ["ep_border_alert"]

    # 2. Arthur briefs Guinevere secondhand at Step 12
    tl.epistemics.propagate_episode_awareness(
        step=12,
        episode_ids=["ep_border_alert"],
        listeners=["char_guinevere"],
        source="testimony",
        co_present=["char_arthur"],
        believed_payload={"summary": "Arthur briefed Guinevere that raiders crossed the northern ridge."},
    )

    # 3. At Step 13, Guinevere recalls the briefed summary
    ctx_g = tl.retrieve_context(13, RetrievalQuery(text="Guinevere studied the map.", pov=POVSpec.single("char_guinevere")))
    assert [ep.episode_id for ep in ctx_g.episodes] == ["ep_border_alert"]
    assert "briefed Guinevere" in ctx_g.episodes[0].summary
```

### Example 3 — Presence Segments, Absence Cohorts & Automated Recap Linking

In multi-party conversations where characters leave and re-enter a room, `canonarc.analysis` (and `ConversationalAnalysisService`) provides deterministic presence/absence cohort helpers plus an optional LLM-backed recap linker:

- **`get_presence_segments(...)` / `get_absence_intervals(...)` / `get_segment_cohort(...)`**: compute contiguous physical presence spans, absence gaps, and segment-level participant cohorts (`always_present`, `partially_present`, `always_absent`) directly from committed `location_id` state and episode witnesses (zero LLM calls).
- **`detect_joining_participants(...)` / `detect_recently_joined_participants(...)`**: detect room re-entry turns so the linker runs *only* when someone actually joins or returns.
- **`build_recap_overhearing_prompt(...)` & `link_recap_or_overhearing(...)`**: prompt a `JsonCompletionClient` or callable with the current turn and the joining participant's missed episodes, validate returned IDs strictly against the candidate pool, and emit (or `apply=True` commit) `EpistemicUpdate` rows for recapped or overheard turns.

```python
from canonarc import EpisodeInput, StepDelta, World
from canonarc.analysis import (
    build_recap_overhearing_prompt,
    detect_joining_participants,
    detect_recently_joined_participants,
    get_absence_intervals,
    get_presence_segments,
    get_segment_cohort,
    link_recap_or_overhearing,
)
from canonarc.models import EntityDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.seed(
        [
            EntityInput(entity_id="char_alice", canonical_name="Alice", state={"location_id": "room"}),
            EntityInput(entity_id="char_bob", canonical_name="Bob", state={"location_id": "room"}),
        ],
        step=0,
    )
    # Step 1: Bob leaves; Alice discloses a secret alone
    tl.commit_step(
        1,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="char_bob", state={"location_id": "away"})],
            episodes=[
                EpisodeInput(
                    episode_id="ep_secret_1",
                    predicate="disclosure",
                    summary="Alice hid the ledger behind the tapestry.",
                    participants={"char_alice": "speaker"},
                    witnesses=["char_alice"],
                )
            ],
        ),
    )
    # Step 2: Bob re-enters the room
    tl.commit_step(2, delta=StepDelta(entities=[EntityDelta(entity_id="char_bob", state={"location_id": "room"})]))

    segments = get_presence_segments(tl, "char_bob", start_step=0, end_step=2)
    absences = get_absence_intervals(tl, "char_bob", start_step=0, end_step=2)
    cohort = get_segment_cohort(tl, absences[0])
    assert len(segments) == 2 and absences[0].steps == (1,)
    assert cohort.always_present == ("char_alice",) and cohort.always_absent == ("char_bob",)
    assert detect_joining_participants(tl, 2) == ["char_bob"]
    assert detect_recently_joined_participants(tl, 2, window_steps=2) == ["char_bob"]

    # Automated recap linking on the re-entry turn (mocked strict-JSON client)
    def mock_linker(prompt: str) -> str:
        return (
            '{"links": [{"episode_id": "ep_secret_1", "listeners": ["char_bob"], '
            '"source": "testimony", "relayed_summary": "Alice told Bob the ledger is behind the tapestry."}]}'
        )

    prompt_preview = build_recap_overhearing_prompt(
        turn_text="Alice: Welcome back, Bob—the ledger is behind the tapestry.",
        joining_participants=["char_bob"],
        present_participants=["char_alice", "char_bob"],
        candidate_episodes_by_participant={"char_bob": []},
    )
    assert "char_bob" in prompt_preview
    updates = link_recap_or_overhearing(
        tl,
        step=2,
        turn_text="Alice: Welcome back, Bob—the ledger is behind the tapestry.",
        client=mock_linker,
        apply=True,
    )
    assert len(updates) == 1 and updates[0].target_key == "ep_secret_1"
```

### Example 4 — Abductive Goal Inversion & Joint-Assignment Inference

Theory of Mind is not only *forward* projection ("what does Mordred know?"): it is also *abductive* inversion ("given what Arthur observed Mordred do—and what Arthur thinks Mordred knew—what is Mordred's hidden goal or role?"). `canonarc.analysis` provides two Layer 3 primitives for this:

1. **`JointAssignmentSpace`, `DualEpistemicSpace`, `RoundEvidenceAccumulator` & `SubsetCountConstraint`** — a vectorized finite NumPy factor engine over hidden-role assignments supporting hard N-ary cardinality elimination (with safe `allow_empty_fallback=True` conflict detection), log-space Bayesian updates with a likelihood floor, per-round capped evidence batching, public-vs-focal counterfactual exposure measurement (`DualEpistemicSpace`), Bayesian edge credence updates (`revise_edge_credence`), and edge-targeted `to_epistemic_updates()` write-back (`target_type="edge"`, `source="inference"`).
2. **`infer_actor_goals(...)`** *(and `ConversationalAnalysisService.infer_actor_goals(...)`)* — collects observed actor actions from `POVSpec.single(observer_id, epistemic_default="closed")` and attributed actor beliefs from `POVSpec.nested(observer_id, actor_id, epistemic_default="closed")`, scores closed-set (1 LLM call) or open-set (2 LLM calls) hypothesis likelihoods, performs an exact NumPy Bayesian update, and emits an edge-targeted `EpistemicUpdate` when `normalized_entropy <= commit_entropy_threshold` or `max(posterior) >= min_posterior`.
3. **Strategic Layer (`CanonicalSpeechActParser`, `ContradictionDetector`, `QuantalBestResponseEngine`) & Prefix Support (`trace_prefixes`)** — `CanonicalSpeechActParser` parses public dialogue into structured `SpeechAct` records, `ContradictionDetector` flags `say_vs_do` and `stance_reversal` breaches, `QuantalBestResponseEngine` computes level-$k$ quantal best-response policies and self-consistent observation log-odds over any `GameMechanicsSpec`, and `timeline.epistemics.trace_prefixes(observer_chain)` verifies whether every prefix of a higher-order chain is independently grounded (plus Order-2 witness/informer awareness via `propagate_episode_awareness(..., co_present=...)` and `record_presumed_observation()`).

```python
from canonarc import EpisodeInput, StepDelta, World
from canonarc.analysis import (
    ConversationalAnalysisService,
    JointAssignmentSpace,
    SubsetCountConstraint,
    infer_actor_goals,
)
from canonarc.models import EntityInput

# 1. Exact joint-assignment inference over hidden roles
space = JointAssignmentSpace.from_label_counts(
    entities=["char_arthur", "char_merlin", "char_mordred", "char_kay"],
    label_counts={"loyal": 3, "traitor": 1},
    pinned_labels={"char_arthur": ["loyal"]},
)
space.add_constraint(
    SubsetCountConstraint(
        entities=frozenset({"char_merlin", "char_mordred"}),
        target_labels=frozenset({"traitor"}),
        min_count=1,
        reason="Only Merlin or Mordred had access to the seal",
    )
)
space.apply_entity_likelihoods("char_mordred", {"traitor": 0.9, "loyal": 0.2})
assert space.prob_entity_label("char_mordred", {"traitor"}) > 0.75
role_updates = space.to_epistemic_updates("char_arthur")
assert all(u.target_type == "edge" and u.source == "inference" for u in role_updates)

# 2. POV-conditioned actor-goal inversion (closed-set, mocked client)
with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur"),
            EntityInput(entity_id="char_mordred", canonical_name="Mordred"),
        ],
        step=0,
    )
    tl.commit_step(
        1,
        delta=StepDelta(
            episodes=[
                EpisodeInput(
                    episode_id="ep_mordred_gate",
                    predicate="action",
                    summary="Mordred dismissed the north-gate guards before dusk.",
                    participants={"char_mordred": "actor", "char_arthur": "witness"},
                    witnesses=["char_arthur", "char_mordred"],
                )
            ]
        ),
    )

    def mock_goal_scorer(prompt: str) -> str:
        return (
            '{"likelihoods": ['
            '{"hypothesis": "sabotage the northern gate", "likelihood": 0.92, "rationale": "dismissed guards"},'
            '{"hypothesis": "routine behavior / no hidden agenda", "likelihood": 0.10, "rationale": "unusual"}'
            ']}'
        )

    res = infer_actor_goals(
        tl,
        observer_id="char_arthur",
        actor_id="char_mordred",
        client=mock_goal_scorer,
        candidate_hypotheses=("sabotage the northern gate",),
        apply=True,
    )
    assert res.map_hypothesis == "sabotage the northern gate"
    assert res.committed is True
    # Also reachable via ConversationalAnalysisService(tl).infer_actor_goals(...)
    assert hasattr(ConversationalAnalysisService(tl), "infer_actor_goals")
```

---

## 7.5 Design Trade-Offs: Group Common Knowledge vs. Explicit Chains

- **Use `record_common_knowledge(group_members=[...])`** whenever characters experience an event or share a secret *together*—1 group row handles arbitrary-depth nested queries among all members in $O(N)$ storage.
- **Use `record_belief(observer_chain=[...])`** for asymmetric beliefs, lies, or private secrets (e.g., recording what Arthur *thinks* Mordred believes without claiming Mordred knows Arthur knows!).

---

## 7.6 Running Case Study: *The Chronicles of Camelot* (Part 7 — Part II Finale)

Let us unite **all of Part I + Part II** into one complete Camelot Multiverse & Theory-of-Mind simulation—combining branching timelines, disguises, facades, deception, and epistemic diffs:

```python
from canonarc import AliasRecord, EpisodeInput, POVSpec, RetrievalQuery, StepDelta, World
from canonarc.models import EdgeDelta, EntityDelta, EntityInput

with World(":memory:") as world:
    main = world.timeline("main")

    # Seed Camelot with Merlin's 'Grey Pilgrim' disguise
    main.entities.register(
        EntityInput(entity_id="char_arthur", canonical_name="Arthur", state={"mood": "calm"}, private_state={"suspicion": "merlin_hiding_prophecy"}),
        step=0,
    )
    main.entities.register(
        EntityInput(entity_id="char_merlin", canonical_name="Merlin", base_attributes={"title": "Court Wizard"}, state={"mood": "calm"}),
        aliases=[AliasRecord(alias="the grey pilgrim", entity_id="char_merlin", kind="disguise", persona_name="The Grey Pilgrim")],
        step=0,
    )
    main.entities.register(EntityInput(entity_id="char_mordred", canonical_name="Mordred", state={"mood": "watchful"}), step=0)
    main.epistemics.record_common_knowledge(
        step=0,
        group_members=["char_arthur", "char_merlin"],
        target_type="alias",
        target_key="char_merlin:the grey pilgrim",
    )

    main.commit_step(
        10,
        delta=StepDelta(
            edges=[
                EdgeDelta(source_id="char_mordred", target_id="char_arthur", relation_type="stance", state={"register": "ti", "tone": "hostile"}),
                EdgeDelta(source_id="char_mordred", target_id="char_arthur", relation_type="facade", state={"register": "Vi", "tone": "devoted"}),
            ]
        ),
    )

    # Fork a counterfactual peaceful route BEFORE Step 82
    peaceful = main.branch(at_step=50, name="peaceful_council")

    # Step 82 on 'main': Secret dragon-prophecy confrontation
    main.commit_step(
        82,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="char_arthur", state={"mood": "furious"}, caused_by_episode_id="ep_arg_82", reason="Concealed dragon prophecy")],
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

    # Step 90: Arthur cools down; Step 92: Mordred is fed a deceptive grain-ledger cover story
    main.commit_step(
        90,
        delta=StepDelta(
            entities=[EntityDelta(entity_id="char_arthur", state={"mood": "calm"}, reason="Regained composure before court")]
        ),
    )
    main.epistemics.record_belief(
        step=92,
        observer_chain=["char_mordred"],
        target_type="episode",
        target_key="ep_arg_82",
        source="testimony",
        believed_payload={"summary": "Arthur reprimanded Merlin over a missing grain ledger."},
        is_deceptive=True,
    )

    # Step 95: Inspect Arthur POV vs. Mordred POV vs. Counterfactual Branch Diff
    scene = "Arthur addressed the grey pilgrim while Mordred bowed."
    ctx_arthur = main.retrieve_context(95, RetrievalQuery(text=scene, pov=POVSpec.single("char_arthur")))
    ctx_mordred = main.retrieve_context(95, RetrievalQuery(text=scene, pov=POVSpec.single("char_mordred")))
    branch_diff = world.diff_timelines("main", "peaceful_council", at_step=95)

    assert "dragon prophecy" in ctx_arthur.episodes[0].summary
    assert "missing grain ledger" in ctx_mordred.episodes[0].summary
    assert "masked:char_merlin" in {e.entity_id for e in ctx_mordred.entities}
    assert any(c.subject_key == "char_arthur" for c in branch_diff.changed)
    print("Part II complete! Arthur sees true prophecy, Mordred sees masked pilgrim + cover story, and peaceful_council stays clean.")
```

### Cliffhanger — Looking Ahead to Part III

Our Camelot world now branches in sub-millisecond time and gives every character an isolated, deceptive, higher-order mind. Now imagine running Camelot for **1,500 scenes**:
1. Which memories should fade and which climaxes should stay vivid for hundreds of turns (**Chapter 8**)?
2. How do we keep Arthur, Merlin, and Mordred speaking in unmistakably distinct voices without AI prose drifting into generic sludge (**Chapter 9**)?
3. How do we wire a live LLM cleanly into this symbolic engine without double-retrieving context or blowing token budgets (**Chapter 10**)?

That is **Part III — Cognitive Retrieval, Character Voice, and the Neuro-Symbolic Loop**.

---

## 7.7 Chapter Summary & Core Laws

- **Conceptual Law 7.1 (Disguise & Facade Shielding):** Unpierced `"disguise"` aliases project as `masked:<id>` with real attributes and stances stripped; outward `facade` edges conceal private `stance` edges from non-self observers.
- **Conceptual Law 7.2 (Deceived-POV Vector Isolation):** Overridden `believed_payload` summaries compute dedicated `believed_embedding` vectors substituted *before* ranking—zero ground-truth leakage.
- **Common Knowledge & Higher-Order Minds:** `record_common_knowledge` resolves arbitrary-depth `POVSpec.nested` chains in $O(N)$ rows; `POVSpec.multi(mode="all")` computes strict shared common ground.
- **Diffs & Secondhand Recaps:** Use `epistemics.diff(perspective="subjective")` for anti-metagaming character reasoning, `"omniscient"` for Game Master debugging, and `ConversationalAnalysisService` + `propagate_episode_awareness` for absence recaps.

---

## 7.8 Exercises

*(Check your answers in [Appendix D](appendices.md#chapter-7-solutions).)*

### Tier A — Conceptual & Pencil-and-Paper

1. **Exercise 7.1 (Secret Identity Design):** You are modeling a superhero story where Clark Kent (`char_clark`) operates in disguise as `"Superman"`. Lois Lane pierces his secret identity at Step 20, while Lex Luthor does not. Describe the exact `AliasRecord` and `record_common_knowledge` / `record_belief` calls needed so Lex sees `masked:char_clark` (`"Superman"`) while Lois sees `char_clark` after Step 20.
2. **Exercise 7.2 (Subjective vs. Omniscient Diff):** Arthur knows `ep_arg_82` (prophecy). Behind Arthur's back, a spy tells Mordred a false rumor about `ep_arg_82` (`"missing grain ledger"`). Explain why `epistemics.diff("char_arthur", "char_mordred", perspective="omniscient")` reports `gap_kind="deceived"`, whereas `perspective="subjective"` reports `gap_kind="missing"`.
3. **Exercise 7.3 (Selective Forgetting):** Suppose Merlin casts a spell at Step 30 making *only* Mordred forget `ep_secret_10` (`status="forgotten"`). Does Arthur's belief about `ep_secret_10` change? What happens if you query `POVSpec.single("char_mordred")` at Step 25 (before the spell) versus Step 35 (after the spell)?

### Tier B — Guided Coding Labs

4. **Exercise 7.4 (Mid-Story Disguise Piercing):** Register `char_merlin` with disguise `"the grey pilgrim"` (`persona_name="The Grey Pilgrim"`) at `step=0` (common knowledge only for `["char_merlin"]`). Verify that at `step=5`, `POVSpec.single("char_mordred")` sees `masked:char_merlin`. Then at `step=10`, record `tl.epistemics.record_belief(10, observer_chain=["char_mordred"], target_type="alias", target_key="char_merlin:the grey pilgrim")` (Mordred sees through the disguise!) and assert that at `step=11`, Mordred now sees `char_merlin`!
5. **Exercise 7.5 (Cover Story, Common Ground & Retraction):** Commit `ep_vault` (`"Arthur hid the ruby in the vault"`, witnesses `["char_arthur"]`) at `step=10`. Feed `char_mordred` a deceptive cover story (`"Arthur donated the ruby to the abbey"`) at `step=12`. Assert that at `step=15`: (a) `POVSpec.multi(["char_arthur", "char_mordred"], mode="all")` returns `[]` episodes, (b) `epistemics.diff("char_arthur", "char_mordred", at_step=15, perspective="omniscient")` flags `ep_vault` as `"deceived"`, and (c) after retracting Mordred's belief at `step=18` with `status="forgotten"`, Mordred's `POVSpec.single("char_mordred")` at `step=20` returns `[]` episodes!

### Tier C — Open-Ended Design Challenge

6. **Exercise 7.6 (Social Deduction Engine):** Sketch how you would build a 6-player *Werewolf / Mafia* game loop using `CoLocationObservabilityPolicy` (night-time restricted rooms), `AliasRecord(kind="disguise")` or `facade` edges for the hidden werewolf, deceptive alibi testimony during the daytime vote, and `epistemics.diff(..., perspective="subjective")` so each AI villager reasons without metagaming.

---

[← Previous: Chapter 6](ch06-epistemic-logic-1-knowledge-and-stale-worlds.md) | [Book Home](index.md) | [Next: Chapter 8 →](ch08-remembering-what-matters-salience-and-consolidation.md)
