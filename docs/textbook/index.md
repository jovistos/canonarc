# Stateful Narrative Intelligence

> ***Temporal Graphs, Linguistic Memory, and Computational Theory of Mind with `canonarc`***
>
> *A bottom-up, intuition-first textbook on why stories break conventional AI memory—and how to build worlds that remember, branch, keep secrets, and speak in character.*

---

## Preface

Most software documentation starts from the inside out: it hands you a database schema on page 2, a list of twenty classes on page 4, and expects you to reverse-engineer *why* any of them exist.

This textbook takes the opposite path.

You will start with a blank screen and the simplest possible Python dictionary. Every chapter opens with a short scene from a single running story—***The Chronicles of Camelot***—where everything you built in earlier chapters hits a concrete wall. First, a flat memory store leaks spoilers from the future. Then, string matching fails on nicknames and grammatical endings. Then, an undirected graph mangles asymmetric respect and hidden hostility. Then, a character cools down from anger and the system suffers total amnesia about *why* they were furious.

Only after you feel the problem in plain English—and see the naive baseline break—will we introduce the underlying idea from narratology, sociolinguistics, cognitive psychology, or database design, and unlock **2 to 4 new `canonarc` building blocks** to solve it.

### Who This Book Is For

- **Students, researchers, and self-learners** interested in interactive fiction, AI game masters, literary translation pipelines, or multi-agent simulations.
- **Software engineers** who want deep conceptual intuition before diving into API flags or SQLite internals.
- **Prerequisites:** Comfortable reading basic Python (functions, lists, dictionaries, `with` blocks). **No prior background** in formal logic, computational linguistics, or advanced SQL is assumed—every term is taught from scratch with everyday analogies.

### How This Textbook Fits Into `canonarc`'s Documentation

| Document | Role | Best When You Want To... |
| :--- | :--- | :--- |
| [**Quickstart**](../quickstart.md) | 5-minute test drive | See `canonarc` run right now in 50 lines. |
| [**This Textbook** (*Stateful Narrative Intelligence*)](index.md) | **Bottom-up conceptual course** | Truly understand *why* narrative AI works this way, learning concepts and APIs one layer at a time with worked traces and exercises. |
| [**Handbook**](../handbook.md) | Practitioner's engineering manual | Audit the full 6-tier architecture, SQLite Schema v3, and production playbooks in one sitting. |
| [**API Reference**](../api-reference.md) | Exhaustive lookup dictionary | Check every optional keyword argument, return type, and CLI flag. |

---

## How to Study With This Book

Every chapter follows the same predictable rhythm designed for active learning:

1. **Opening Story Vignette:** A short Camelot scene exposing the exact limitation of what we have built so far.
2. **Chapter Roadmap:** Prerequisites, learning objectives, new concepts, and the exact **2–4 `canonarc` primitives unlocked** in that chapter (nothing is ever used before it is taught).
3. **The Naive Baseline:** A tiny pure-Python implementation that tries to solve the problem the obvious way—and breaks in front of you.
4. **Conceptual Foundations & *Foundations* Sidebars:** Plain-English analogies, visual diagrams, boxed **Conceptual Laws**, and short historical notes connecting the engineering to narratology, linguistics, cognitive psychology, and computer science.
5. **Worked Pencil-and-Paper Trace & *Pause & Predict* Quiz:** A hand-worked table you can trace with your eyes, paired with a collapsible self-check question.
6. **Engineering It in `canonarc`:** Clean, 100% offline-runnable Python examples (`World(":memory:")`—no API keys or servers required).
7. **Design Trade-Offs:** Honest engineering reflections on *"Why build it this way instead of the obvious alternative?"*
8. **Running Case Study (*The Chronicles of Camelot*):** Adds one new layer to the same continuing storyworld.
9. **Three-Tier Exercises:**
   - **Tier A (Conceptual):** Pencil-and-paper questions you can solve without a computer.
   - **Tier B (Guided Coding Labs):** Hands-on Python exercises with clear pass criteria.
   - **Tier C (Design Challenge):** Open-ended architectural thought experiments.
   - *Full collapsible solutions for all Tier A and Tier B problems live in [Appendix D](appendices.md#appendix-d-full-solutions-to-exercises-chapters-112).*

---

## The Running Cast: *The Chronicles of Camelot*

Rather than jumping between unrelated toy examples, we will build one living storyworld from Chapter 1 through Chapter 12:

- **Arthur** (`char_arthur`) — Young King of Camelot. Publicly composed, privately suspicious that his advisor is hiding a dark prophecy.
- **Merlin** (`char_merlin`) — The Court Wizard, also known as *"the old wizard"*—and later, in disguise, *"the grey pilgrim"*.
- **Guinevere** (`char_guinevere`) — Queen of Camelot, politically astute, and Arthur's confidante.
- **Mordred** (`char_mordred`) — A watchful knight who bows with flawless courtly devotion on the outside while harboring secret hostility underneath.
- **Excalibur** (`item_excalibur`) & **The Council Chamber** (`loc_council_chamber`) — Key artifact and recurring stage where secrets are forged and hidden.

---

## Table of Contents

### Part I — Entities, Social Graphs, and Narrative Time *(Available Now)*
*Build a deterministic world that separates reading time from story time, resolves messy prose into stable identities, models asymmetric human relationships, and remembers both state changes and the plot events that caused them.*

1. [**Chapter 1: Why Stories Are Not Chat Logs**](ch01-stories-are-not-chat-logs.md)
   *Why wall-clock chatbot memory leaks spoilers, the two independent clocks of every story (`step` vs. `story_time`), and your first `World` and `Timeline`.*
2. [**Chapter 2: Identity, Archetypes, and Surface Mentions**](ch02-identity-archetypes-and-mentions.md)
   *Separating permanent identity from messy surface prose: immutable archetypes, exonyms, epithets, inflections, and longest-phrase-first lexical resolution.*
3. [**Chapter 3: The Asymmetric Social Multigraph**](ch03-asymmetric-social-multigraph.md)
   *Why relationships need direction, asymmetry, and parallel masks (`stance` vs. `facade`), T–V pronouns of power, and separating on-stage actors from 1-hop off-screen neighbors.*
4. [**Chapter 4: Change, Events, and Causal Provenance**](ch04-change-events-and-causality.md)
   *Solving Markovian state-reset amnesia with windowed trajectories (`prior_state`), N-ary plot events, causal provenance pinning, tombstones, and flashback-safe ingestion.*

---

### Part II — Multiverses and Computational Theory of Mind *(Available Now)*
*Fork alternate realities in under a millisecond, stop NPCs from metagaming off-screen secrets, and model stale beliefs, disguises, deception, and nested minds.*

5. [**Chapter 5: Branching Realities and Counterfactual Time**](ch05-branching-realities-and-counterfactual-time.md)
   *Copy-on-Write timeline trees, instant rollback, branch-conflict safety, counterfactual diffs, and portable save-slot snapshots.*
6. [**Chapter 6: Epistemic Logic I — Knowledge, Ignorance, and Stale Worlds**](ch06-epistemic-logic-1-knowledge-and-stale-worlds.md)
   *Open vs. closed epistemic worlds, first-order point-of-view projection (`POVSpec.single`), stale beliefs via temporal watermarks, and spatial co-location witnesses.*
7. [**Chapter 7: Epistemic Logic II — Deception, Disguises, and Higher-Order Minds**](ch07-epistemic-logic-2-deception-disguises-and-nested-minds.md)
   *Piercing vs. masked disguises, deceptive cover stories with zero-leak vector isolation, shared common knowledge, nested beliefs ("what Mordred thinks Arthur knows"), and secondhand recaps.*

---

### Part III — Cognitive Retrieval, Character Voice, and the Neuro-Symbolic Loop *(Available Now)*
*Rank memories like a human mind, prevent dialogue style from collapsing into generic prose, and connect symbolic world state cleanly to live LLMs.*

8. [**Chapter 8: Remembering What Matters — Salience, Forgetting Curves, and Consolidation**](ch08-remembering-what-matters-salience-and-consolidation.md)
   *How emotional salience slows forgetting, the 4-signal episodic ranker, offline feature hashing vs. dense embeddings, and safe memory compaction.*
9. [**Chapter 9: Character Voice and the Self-Conditioning Drift Loop**](ch09-character-voice-and-anti-drift-gates.md)
   *Why recycling past AI dialogue causes voice collapse, lexical diversity & quality gates, multi-party dyadic voice selection, and stylistic vs. epistemic boundaries.*
10. [**Chapter 10: Closing the Neuro-Symbolic Loop — Prompts, Transactions, Situated Intent, and Schemas**](ch10-closing-the-neuro-symbolic-loop.md)
    *Domain prompt views across all 6 adapters (including `SituatedPromptAdapter`), pre-generation Situated Intent Synthesis (`StepRunner.prepare_turn`), single-pass live transactions vs. ingestion pipelines, `TierProfile` schema pruning, and the causal vocabulary registry (`VocabularyConfig`).*

---

### Part IV — Systems Internals, Production Engineering, and Research Evaluation *(Available Now)*
*Open the storage black box to see how everything resolves in one recursive SQL query, and harden long-running pipelines for production.*

11. [**Chapter 11: Under the Hood — Pluggable Storage, Recursive Lineage SQL, and Resumable Checkpoints**](ch11-under-the-hood-storage-and-recursive-sql.md)
    *`StorageBackend` repositories, SQLite Schema v3, deriving the 3-stage recursive lineage + window-function CTE, FTS5 pre-filtering, `BaseEngineHooks`, and resumable `plan_resume()` checkpoints.*
12. [**Chapter 12: Engineering & Evaluating at Scale — Series Bibles, Deterministic QA, Entity Hygiene, and Benchmarks**](ch12-engineering-and-evaluating-at-scale.md)
    *Series Bible bootstrapping and Excel sync, deterministic 14-rule draft repair loops (5 default + 9 opt-in, including epistemic plausibility, counterfactual leak, and board/ledger fact rules), `TextPolicy` masking, morphological inflections, fuzzy entity guards, atomic merges, CLI debugging, and long-horizon evaluation.*

---

### Appendices *(Complete Reference & Solutions — Chapters 1–12)*
- [**Appendix A: Summary of Conceptual Laws & Visual Legend**](appendices.md#appendix-a-summary-of-conceptual-laws--visual-legend)
- [**Appendix B: Progressive API Unlock Map**](appendices.md#appendix-b-progressive-api-unlock-map)
- [**Appendix C: Interdisciplinary Glossary & Further Reading**](appendices.md#appendix-c-interdisciplinary-glossary--further-reading)
- [**Appendix D: Full Solutions to Exercises — Chapters 1–12 (60 Solved Tier A & Tier B Problems)**](appendices.md#appendix-d-full-solutions-to-exercises-chapters-112)

---

**Ready to begin?** Turn to [**Chapter 1: Why Stories Are Not Chat Logs →**](ch01-stories-are-not-chat-logs.md)
