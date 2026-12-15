[← Previous: Chapter 8](ch08-remembering-what-matters-salience-and-consolidation.md) | [Book Home](index.md) | [Next: Chapter 10 →](ch10-closing-the-neuro-symbolic-loop.md)

---

# Chapter 9: Character Voice and the Self-Conditioning Drift Loop

> *"In Chapter 1, King Arthur speaks with clipped royal cadence, Merlin speaks in measured archaic riddles, and Mordred speaks with oily courtly deference. By Chapter 25—because past AI outputs were naively recycled as style examples—all three characters sound like the same cheerful chatbot: 'Sure thing! Let's check that out.' Worse, in a three-person council room, Arthur accidentally addresses Queen Guinevere using the blunt informal 'ti' pronoun meant only for his heated quarrel with Merlin."*

> [!NOTE]
> **Chapter Roadmap**
> - **Prerequisites:** Chapters 1–8 (`World`, `Timeline`, directed `stance`/`facade` edges, disguises, `RetrievalQuery`).
> - **Learning Objectives:**
>   1. Explain **self-conditioning voice drift** ("photocopying a photocopy") and how **two-stage anti-drift gating** stops it.
>   2. Harvest vetted dialogue automatically via `timeline.voice.harvest()` using `HeuristicVoiceQualityScorer` or a custom `CallableVoiceQualityScorer`.
>   3. Explain **per-dyad Round-Robin voice resolution** in multi-party rooms and how `masked:<id>` speakers stay restricted to `facade` edges.
>   4. Respect Tier 5's **stylistic vs. epistemic boundary** so closed-door secrets never leak through voice anchors.
> - **Theoretical Concepts:** Self-Conditioning Drift (Model Collapse); Gate 1 Length & Lexical Richness (Guiraud's Root-TTR); Gate 2 Quality Scoring; Hard Register Filters vs. Soft Tone Boosts; Multi-Party Per-Dyad Round-Robin Resolution; Stylistic vs. Epistemic Scope.
> - **New `canonarc` API Unlocked:** `VoiceExemplar`, `VoicePolicy`, `IngestionGate`, `VoiceBank`, `HeuristicVoiceQualityScorer`, `CallableVoiceQualityScorer`, `VoiceScoreResult`, `timeline.voice.harvest()`, `timeline.voice.index()`, `timeline.commit_step(..., exemplars=[...])`, `RetrievalQuery(top_k_voice=..., voice_constraints=...)`, `StepContext.voice_exemplars`.

---

## 9.1 The Problem: Photocopying a Photocopy (Voice Drift & Register Bleed)

In Chapters 1–8 we taught the world *what* happened and *who* knows it. Now we tackle *how* each character speaks.

A tempting shortcut is to save every past line of dialogue an LLM writes for Arthur and retrieve the top 2 lines as few-shot style examples for future scenes. Watch how quickly that naive loop degrades:

```python
# Naive voice bank: saves every generated line with zero quality filtering or register separation
naive_voice_log = [
    {"speaker": "Arthur", "text": "Yes, my lord."},                            # 3-word filler!
    {"speaker": "Arthur", "text": "Okay, okay, yes, we will go look now."},    # Bland, repetitive!
    {"speaker": "Arthur", "text": "You left the northern towers unmanned!"},   # Informal 'ti' anger!
]

# Failure 1 (Self-Conditioning Drift): Bland filler enters the bank and gets imitated on future turns!
assert any(len(line["text"].split()) < 5 for line in naive_voice_log)

# Failure 2 (Register Bleed): No hard 'register' separation between Arthur->Merlin (ti) and Arthur->Guinevere (Vi)!
assert "register" not in naive_voice_log[2]
```

Every time you photocopy a photocopy without quality control, crisp ink blurs into grey mush. In generative AI, feeding unfiltered past dialogue back into future prompts triggers **error compounding**: one bland line in Scene 3 gets retrieved in Scene 7, imitated in Scene 12, and by Scene 30 every character in Camelot sounds identical.

---

## 9.2 Conceptual Foundations: The Two Bouncers and Per-Dyad Voice Switching

### 1. The Two-Bouncer Audition Door (`IngestionGate` + `VoiceQualityScorer`)

Before any line of dialogue is allowed into Tier 5 (`voice_exemplars`), it must get past **two bouncers**:

```mermaid
flowchart LR
    Prose["Generated / Translated Prose\n(&quot;...&quot;, „...“, «...», 「...」)\nor Direct Utterance"] --> G1["Bouncer 1 (Gate 1: Fast & Deterministic)\n• Length: 12–60 words (up to 108 CJK)\n• Composite Distinctiveness (D >= 0.40)\n• Optional Similarity Dedup (max_similarity)"]
    G1 -- "Fail" --> Drop1["Dropped (filler, repetitive, or near-duplicate)"]
    G1 -- "Pass" --> G2["Bouncer 2 (Gate 2: Quality Judge)\n• HeuristicVoiceQualityScorer (zero LLM)\n  or CallableVoiceQualityScorer\n• Score >= 8.0 / 10"]
    G2 -- "Fail" --> Drop2["Rejected (on_gate_rejected)"]
    G2 -- "Pass" --> Bank["Indexed in Tier 5 Voice Bank\n(with active dyadic register & tone!)"]
```

- **Bouncer 1 (Gate 1 — Deterministic Length, Composite Distinctiveness & Optional Similarity Deduplication):**
  1. Extracts quoted speech across English (`"..."`), European (`„..."`, `«...»`, em-dash), and CJK (`「...」`) scripts—or evaluates an already-attributed unquoted utterance directly via `IngestionGate.evaluate_utterance()` / `timeline.voice.harvest_utterance()`.
  2. **Goldilocks length (`12..60` words, or up to `108` CJK units):** Rejects 3-word filler (*"Yes, my lord."*) that carries zero stylistic signature, and rejects sprawling monologues that eat the prompt budget.
  3. **Composite distinctiveness (`D >= 0.40`):** Why not just count `unique_words / total_words`? Because in any language, longer sentences naturally reuse small glue words (*"the"*, *"of"*, *"to"*), unfairly punishing a rich 30-word speech! Gate 1 computes a weighted composite score `D` combining Guiraud's **Root-TTR** (`unique_words / sqrt(total_words)`), bigram diversity, and (for non-CJK spans) long-word density ($\ge 6$ chars). Root-TTR is one weighted component of `D`, not the entire check.
  4. **Optional similarity deduplication (`VoicePolicy.max_similarity < 1.0`) & commit-time enforcement (`enforce_gate1_on_commit=True`):** Computes normalized lexical similarity via `IngestionGate.text_similarity(span, prev)` against a speaker's existing exemplars so repeated catchphrases or near-duplicates cannot flood the Voice Bank. Setting `enforce_gate1_on_commit=True` also runs full Gate 1 on direct `commit_step()` / `voice.index()` writes unless `bypass_gate=True`.
- **Bouncer 2 (Gate 2 — Craft & Tone Quality $\ge 8.0$):**
  Scores surviving candidates from `0.0` to `10.0` using the zero-LLM `HeuristicVoiceQualityScorer` by default, or your own custom `CallableVoiceQualityScorer` (or batched LLM judge).

> [!NOTE]
> **Foundations — Quantitative Stylometry & Model Collapse (Guiraud 1954 & Shumailov et al. 2024)**
> French linguist Pierre Guiraud introduced the **Root Type-Token Ratio** (`unique_words / sqrt(total_words)`) in 1954 to measure an author's lexical richness independently of sample length. Seventy years later, research in *Nature* (Shumailov et al., 2024) demonstrated **Model Collapse**: when generative models recursively condition on their own unfiltered outputs, rare stylistic tails vanish and prose converges toward bland averages. Two-stage anti-drift gating keeps the stylistic tail sharp!

### 2. Speaking Differently to Two People in One Room (Per-Dyad Round-Robin)

Now imagine **Arthur**, **Merlin**, and **Guinevere** standing in the Council Chamber together:
- `Arthur -> Merlin` (`stance`): `register="ti"`, `tone="furious"`.
- `Arthur -> Guinevere` (`stance`): `register="Vi"`, `tone="reverent"`.

If the Voice Bank collapsed Arthur's outgoing edges to a single target, he would either shout informal `ti` at the Queen or speak stiffly to Merlin! Instead, `VoiceBank` resolves voice **per `(speaker, addressee)` dyad**:

1. **Hard Attribute Filter (`VoicePolicy.hard_filter_keys`, default `("register",)`):** When retrieving an anchor for `Arthur -> Guinevere (Vi)`, `ti` lines are **strictly excluded**. *(If zero `Vi` lines exist yet and `fallback_on_empty_hard_filter=True`, mismatched lines are reconsidered with a score penalty and tagged `[Note: different register]` so the LLM knows to adapt the grammar!)*
2. **Soft Boosts + Similarity:** Rewards matching `tone`, exact `addressee_id`, higher `quality_score`, and topical cosine similarity.
3. **Round-Robin Allocation:** Deals exemplars turn-by-turn across co-present listeners (tagged with `for_addressee`), so `top_k_voice=2` gives Arthur **one `ti` anchor for Merlin and one `Vi` anchor for Guinevere**!
4. **Disguise Safety:** If a speaker is masked (`masked:char_merlin` in Mordred's POV), `VoiceBank` reads **only** outward `facade` edges—never leaking Merlin's hidden `stance` register!
5. **Retrieval Scoping & Deduplication Controls:** Pass `RetrievalQuery(voice_speakers="pov_only")` (or an explicit tuple of speaker IDs) to fetch voice exemplars only for specific speakers, `skip_semantic_scoring=True` to skip embedder calls during lookahead/analysis queries, and rely on `ConversationalAdapter(deduplicate_voice_against_episodes=True)` *(default)* so rendered voice lines already verbatim inside an episode summary are not duplicated in the prompt.

> [!WARNING]
> **Architectural Boundary — Voice Exemplars Are Stylistic, Not Witness-Gated!**
> Connect this directly to Chapters 6–7: Tier 5 `VoiceExemplar` records are filtered by causal step (`step <= cutoff_step`) and active dyadic edge constraints (`register`, `facade`)—**not** by `POVSpec` witness membership. If you harvest or seed verbatim dialogue from a secret closed-door betrayal (*"You hid the dragon prophecy!"*) into Tier 5, an un-witnessed character's POV prompt could pull that line as a style anchor for Arthur!
> - **Practical rule:** Skip `voice.harvest()` on closed-door plot-twist scenes (or filter out secret plot nouns) so Tier 5 holds pure, spoiler-free stylistic anchors.

> [!IMPORTANT]
> **Conceptual Law 9.1 — Two-Stage Anti-Drift Gating**
> No generated dialogue enters Tier 5 unless it clears both deterministic length/vocabulary-richness bounds (Gate 1) and the quality threshold (Gate 2).

> [!IMPORTANT]
> **Conceptual Law 9.2 — Per-Dyad Hard Register Cascade**
> Voice retrieval enforces `hard_filter_keys` (such as `register`) per co-present `(speaker, addressee)` dyad before similarity ranking, allocates anchors Round-Robin across listeners, and restricts `masked:<id>` speakers strictly to outward `facade` edges.

---

## 9.3 Worked Pencil-and-Paper Trace

Trace four candidate Arthur quotes through Gate 1, Gate 2, and retrieval for **`Arthur -> Guinevere (register="Vi", tone="reverent")`**:

| Candidate Quote | Gate 1 (12–60 words & Richness) | Gate 2 (`>= 8.0`) | Eligible for `Arthur -> Guinevere (Vi)`? |
| :--- | :---: | :---: | :--- |
| *"Yes, my queen."* (3 words) | **Fail** *(too short)* | — | Never indexed |
| *"Well, yes, okay, we can go and we can see what we can do now."* | **Fail** *(repetitive vocabulary)* | — | Never indexed |
| *"You left the northern watchtowers unmanned while raiders burned our border granaries!"* (`ti`, `furious`) | **Pass** | **Pass** (`9.2`) | **Blocked by hard `register` filter** (`ti != Vi`) |
| *"My queen, your steadfast wisdom anchors Camelot whenever dark storms gather beyond our walls."* (`Vi`, `reverent`) | **Pass** | **Pass** (`9.5`) | **Selected #1!** (`Vi == Vi`, `+tone`, `+addressee`) |

> **Pause & Predict:** Why does `register` (`Vi` vs. `ti`) belong in `VoicePolicy.hard_filter_keys`, whereas `tone` (`furious` vs. `calm`) belongs in `soft_boost_weights`?
>
> <details>
> <summary>Check Answer</summary>
>
> Using the wrong grammatical pronoun (`ti` instead of `Vi`) when addressing a Queen or superior is an immediate linguistic error in Serbian, French, or German, so `register` must be a **hard** constraint. By contrast, if Arthur has never been `reverent` before, retrieving a `calm` `Vi` line still preserves the exact royal grammar and cadence while letting the LLM adjust the emotional tone!
>
> </details>

---

## 9.4 Engineering It in `canonarc`: Automated Harvesting & Multi-Party Dyadic Voice

### Example 1 — Automated Two-Stage Harvesting (`timeline.voice.harvest`)

```python
from canonarc import RetrievalQuery, StepDelta, World
from canonarc.models import EdgeDelta, EntityInput

with World(":memory:") as world:
    tl = world.timeline("main")
    tl.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur"),
            EntityInput(entity_id="char_merlin", canonical_name="Merlin"),
        ],
        step=0,
    )
    tl.commit_step(
        1,
        delta=StepDelta(
            edges=[
                EdgeDelta(
                    source_id="char_arthur",
                    target_id="char_merlin",
                    relation_type="stance",
                    state={"register": "Vi", "tone": "respectful"},
                )
            ]
        ),
    )

    prose = (
        'Arthur glanced up. "Yes, sire." '
        'Then Arthur leaned forward and told Merlin, '
        '"I beseech your wise counsel, venerable wizard, for our northern border stands upon a perilous razor edge tonight."'
    )
    ctx = tl.retrieve_context(2, RetrievalQuery(text=prose))

    # Automated harvest: runs Gate 1, attaches active dyadic register/tone metadata, and runs Gate 2!
    harvest = tl.voice.harvest(prose, step=2, context=ctx)
    assert len(harvest.exemplars) == 1
    assert harvest.exemplars[0].speaker_id == "char_arthur"
    assert harvest.exemplars[0].addressee_id == "char_merlin"
    assert harvest.exemplars[0].metadata["register"] == "Vi"

    # Commit the vetted exemplar at Step 2 and retrieve it at Step 3
    tl.commit_step(2, exemplars=harvest.exemplars)
    ctx_next = tl.retrieve_context(3, RetrievalQuery(text="Arthur asked Merlin about the border."))
    assert len(ctx_next.voice_exemplars) == 1
    assert "venerable wizard" in ctx_next.voice_exemplars[0].text
```

### Example 2 — Multi-Party Room Round-Robin (`ti` to Merlin + `Vi` to Guinevere)

```python
from canonarc import RetrievalQuery, StepDelta, VoiceExemplar, World
from canonarc.models import EdgeDelta, EntityInput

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
            edges=[
                EdgeDelta(source_id="char_arthur", target_id="char_merlin", relation_type="stance", state={"register": "ti", "tone": "furious"}),
                EdgeDelta(source_id="char_arthur", target_id="char_guinevere", relation_type="stance", state={"register": "Vi", "tone": "reverent"}),
            ]
        ),
        exemplars=[
            VoiceExemplar(
                step=10,
                speaker_id="char_arthur",
                addressee_id="char_merlin",
                text="You left the northern watchtowers unmanned while raiders burned our border granaries!",
                metadata={"register": "ti", "tone": "furious"},
                quality_score=9.2,
            ),
            VoiceExemplar(
                step=10,
                speaker_id="char_arthur",
                addressee_id="char_guinevere",
                text="My queen, your steadfast wisdom anchors Camelot whenever dark storms gather beyond our walls.",
                metadata={"register": "Vi", "tone": "reverent"},
                quality_score=9.5,
            ),
        ],
    )

    # All three characters share the room: Round-Robin deals ONE 'ti' (Merlin) and ONE 'Vi' (Guinevere)!
    ctx = tl.retrieve_context(
        15,
        RetrievalQuery(text="Arthur addressed Merlin and Guinevere in the hall.", top_k_voice=2),
    )
    registers = {ex.metadata.get("register") for ex in ctx.voice_exemplars}
    assert registers == {"ti", "Vi"}
```

---

## 9.5 Design Trade-Offs: Custom Quality Scorers & Non-Literary Voice Policies

- **Zero-LLM Heuristic vs. Custom Scorers:** `HeuristicVoiceQualityScorer` runs in microseconds offline. When you want genre-specific rules (such as banning modern slang in medieval fantasy, or enforcing terse radio-chatter style in a sci-fi sim), pass `CallableVoiceQualityScorer(fn)` directly into `timeline.voice.harvest(..., scorer=...)`.
- **Beyond Literary `register`:** `VoicePolicy` is completely domain-agnostic. In a workplace simulation, set `VoicePolicy(hard_filter_keys=("channel",), soft_boost_weights={"urgency": 0.25})` so an agent's casual `"slack"` voice never bleeds into a formal `"email"`!

---

## 9.6 Running Case Study: *The Chronicles of Camelot* (Part 9)

Let us equip Camelot with spoiler-free voice anchors and verify that **Mordred's outward `facade` (`Vi`, `devoted`)** drives his public voice toward Arthur (concealing his secret `ti`, `hostile` `stance`) when Arthur is the POV observer:

```python
from canonarc import POVSpec, RetrievalQuery, StepDelta, VoiceExemplar, World
from canonarc.models import EdgeDelta, EntityInput

with World(":memory:") as world:
    camelot = world.timeline("main")
    camelot.entities.seed(
        [
            EntityInput(entity_id="char_arthur", canonical_name="Arthur"),
            EntityInput(entity_id="char_mordred", canonical_name="Mordred"),
        ],
        step=0,
    )

    camelot.commit_step(
        10,
        delta=StepDelta(
            edges=[
                EdgeDelta(source_id="char_mordred", target_id="char_arthur", relation_type="stance", state={"register": "ti", "tone": "hostile"}),
                EdgeDelta(source_id="char_mordred", target_id="char_arthur", relation_type="facade", state={"register": "Vi", "tone": "devoted"}),
            ]
        ),
        exemplars=[
            VoiceExemplar(
                step=10,
                speaker_id="char_mordred",
                addressee_id="char_arthur",
                text="Your Majesty, my sword and humble service remain forever bound to the glory of Camelot.",
                metadata={"register": "Vi", "tone": "devoted"},
                quality_score=9.4,
            ),
            VoiceExemplar(
                step=10,
                speaker_id="char_mordred",
                addressee_id="char_arthur",
                text="You sit blindly upon a borrowed throne while the realm rots beneath your careless boots.",
                metadata={"register": "ti", "tone": "hostile"},
                quality_score=9.1,
            ),
        ],
    )

    # Through Arthur's POV, Mordred's outward 'facade' (Vi) selects ONLY Mordred's devoted public voice!
    ctx = camelot.retrieve_context(
        15,
        RetrievalQuery(text="Mordred bowed before Arthur.", pov=POVSpec.single("char_arthur")),
    )
    assert len(ctx.voice_exemplars) == 1
    assert ctx.voice_exemplars[0].metadata["register"] == "Vi"
    print("Mordred's public voice anchor:", ctx.voice_exemplars[0].text)
```

---

## 9.7 Chapter Summary & Core Laws

- **Conceptual Law 9.1 (Two-Stage Anti-Drift Gating):** Dialogue enters Tier 5 only after passing Gate 1 (length + Guiraud Root-TTR lexical richness) and Gate 2 (`quality_score >= 8.0`), preventing autoregressive voice collapse.
- **Conceptual Law 9.2 (Per-Dyad Hard Register Cascade):** Voice retrieval enforces `hard_filter_keys` (`register`) per co-present `(speaker, addressee)` dyad, allocates anchors Round-Robin across listeners, and restricts `masked:<id>` speakers to outward `facade` edges.
- **Stylistic vs. Epistemic Boundary:** Keep closed-door plot secrets out of Tier 5 exemplars, as voice anchors are lineage- and register-scoped rather than witness-gated.

---

## 9.8 Exercises

*(Check your answers in [Appendix D](appendices.md#chapter-9-solutions).)*

### Tier A — Conceptual & Pencil-and-Paper

1. **Exercise 9.1 (Gate Triage):** Predict whether each line passes or fails Gate 1 (default `min_words=12`, `min_distinctiveness=0.40`):
   - Line A: *"Follow me."*
   - Line B: *"We go now, we go now, we go now, we go now, we go now, we go now."*
   - Line C: *"Hold the northern bridge until the signal beacons ignite along the limestone ridge at dawn."*
2. **Exercise 9.2 (Domain Voice Policy):** You are building a corporate incident-response simulation where agents communicate over `"slack"` (terse, informal) and `"postmortem_email"` (formal, structured). Which key belongs in `VoicePolicy.hard_filter_keys`, and which keys belong in `soft_boost_weights`?
3. **Exercise 9.3 (Preventing Voice-Bank Spoilers):** Suppose Arthur reveals a secret murder weapon during a locked-room scene with Merlin at Step 50. Why should you avoid calling `timeline.voice.harvest()` on that specific closed-door scene, and what is a safer way to collect Arthur's `furious` voice anchors?

### Tier B — Guided Coding Labs

4. **Exercise 9.4 (Medieval Anti-Slang Quality Scorer):** Write a `CallableVoiceQualityScorer` that returns `VoiceScoreResult(score=3.0, reason="modern slang")` if `"okay"` or `"awesome"` appears in `cand.text.lower()`, and `VoiceScoreResult(score=9.2, reason="authentic")` otherwise. Harvest a paragraph containing one slang quote and one authentic royal quote via `tl.voice.harvest(..., scorer=...)`, and assert `gate2_rejected == 1` and `len(exemplars) == 1`.
5. **Exercise 9.5 (Hard-Filter Sparse Fallback):** Seed Arthur with ONLY a `"Vi"` exemplar at `step=10`, then set `Arthur -> Merlin` to `register="ti"` at `step=12`. Compare `WorldPolicy(voice=VoicePolicy(fallback_on_empty_hard_filter=True))` (asserting 1 exemplar returned with `"fallback_note"` in `metadata`) against `fallback_on_empty_hard_filter=False` (asserting `[]` returned).

### Tier C — Open-Ended Design Challenge

6. **Exercise 9.6 (Bilingual Translation Voice Bank):** In literary translation, you have both the English `source_text` and the localized Serbian `text`. Design how `VoiceExemplar(text=serbian_line, source_text=english_line, metadata={"register": "Vi", "tone": "solemn"})` lets your translator preserve a character's target-language syntax across 400 pages.

---

[← Previous: Chapter 8](ch08-remembering-what-matters-salience-and-consolidation.md) | [Book Home](index.md) | [Next: Chapter 10 →](ch10-closing-the-neuro-symbolic-loop.md)
