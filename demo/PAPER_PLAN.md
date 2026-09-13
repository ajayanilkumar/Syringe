# The two-page paper — section-by-section plan

Target: **2 pages of content + 1 page of references only**, AAAI two-column.
That is **~1,400–1,500 words** once the figure takes roughly a third of a page.

Judged on: *"clarity, the significance of the proposed demonstration, and its
relevance to the AI community, as well as the ability to engage audiences."*

Every number below comes from `scripts/demo_stats.py` against
`demo/observability.db`. Nothing else may be quoted.

---

## Blinding: single-blind

Permitted verbatim: *"Submissions may be either single-blind (i.e., reviewers are
blind, authors have names on submission) or double-blind."*

**Go single-blind** — but note the reasoning runs opposite to the intuition.
Double-blind *hides* affiliations; single-blind *reveals* them. Revealing helps
here:

- The call explicitly encourages *"researchers and practitioners from academia
  and industry."*
- The paper's motivation is enterprise agent workloads. Two industry authors make
  that motivation self-evidencing rather than asserted.
- Demo reviewing rewards "is this real and worth crowding around". A named
  industry team raises that prior.

**Blocking prerequisite:** publication approval from both employers. This is a
people-process item for **Day 1**, not the deadline. If either approval is slow,
fall back to double-blind — it costs little.

---

## The acceptance model — what actually decides this

| Criterion | Standing | What moves it |
|---|---|---|
| Clarity | **Was the fatal flaw** (soundness 1) | The kill-list. Fully in your control. |
| Significance | Strong | Don't oversell; the problem speaks. |
| Relevance | Strong | Free. |
| Engage audiences | **Best card** | The video and the sandwich. |

**Highest risk: novelty against AgentGraph / AgentSeer / VISTA** — three
"visualize agent internals" demos accepted at AAAI-26. A reviewer *will* ask.
Pre-empt it in the related-work paragraph, in one explicit sentence, rather than
hoping it goes unnoticed.

---

## Layout

```
┌───────────── PAGE 1 ─────────────┐   ┌───────────── PAGE 2 ─────────────┐
│ Title / authors (single-blind)   │   │  §2 cont. What you can do (350w) │
│ Abstract              (~130 w)   │   │    - watch topics form           │
│ Demo + Video links               │   │    - open the sandwich           │
│ §1 Introduction & Related Work   │   │    - follow one retrieval        │
│                       (~420 w)   │   │    - read the cost               │
│ §2 System                        │   │  §3 Demonstration script (~200w) │
│    What it stores     (~250 w)   │   │  §4 Conclusion         (~90 w)   │
│ ┌────── FIGURE 1 (2-col) ──────┐ │   │  ┌─── Table 1: what ships ───┐   │
│ │ 5 panels, A–E                │ │   │  └───────────────────────────┘   │
│ └──────────────────────────────┘ │   └──────────────────────────────────┘
└──────────────────────────────────┘        PAGE 3: references only
```

---

## Title

> **Syringe: Watching an Agent's Memory Form, Turn by Turn**

System-name-first with a colon (3 of 4 accepted samples), a gerund of seeing,
zero terms requiring a lookup.

---

## Abstract (~130 words) — draft

> An agent framework decides what its model sees at every turn, and that decision
> is invisible. When a user returns to an earlier thread — "rerun it with the
> January filter" — the framework must find a tool result from thirty turns ago
> and reproduce it exactly, or the agent fails in a way no trace explains. We
> demonstrate Syringe, a within-session memory layer whose write and read paths
> are fully instrumented. A live console shows topic clusters forming as coloured
> bubbles while a session runs; clicking one opens a three-tier view of that
> topic — the topic, its turns, and the tool outputs stored verbatim beneath them
> — and any node can be opened to read the stored bytes. Selecting a retrieval
> highlights exactly which turns it pulled and shows the assembled context it
> handed the agent. Visitors drive a bundled 37-turn session offline; no API key
> is required.

Register check: short declaratives, no em-dash triads, no "Crucially", no
undefined term.

---

## §1 Introduction & Related Work (~420 words)

Merged, as in all four accepted samples.

**Beats:**
1. Users interleave topics and refer back elliptically. One in nine dialogue
   utterances is a fragment that cannot be read alone (Fernández & Ginzburg);
   ~70% of task-oriented turns involve coreference or omission (Su et al.).
   *Cite — do not assert.*
2. Agents degrade: recall decays with position and length (Liu et al. 2024), and
   multi-turn delivery costs ~39% (Laban et al.). *Cite.*
3. Tool-driven sessions make this concrete: SQL, JSON and IDs must come back
   **byte-exact**, so a summarizer that recorded "queried the enrollment table"
   cannot reproduce the clause that has to execute.
4. What is missing is not another memory system but **visibility** into the one
   you have.

**The novelty paragraph — write it explicitly:**

> Agent observability platforms (LangSmith, LangFuse, LangGraph Studio, MLflow
> tracing) and recent demonstrations (AgentGraph, AgentSeer, VISTA) decompose
> agent executions into inspectable structures. They record the prompt that was
> sent. Syringe records the ranked set the prompt was chosen *from* — every
> candidate turn, its score, and the stage that eliminated it — and shows that
> index accumulating across a session rather than as a finished trace.

**Never write** "no tool shows the assembled prompt." It is false — LangSmith,
LangFuse and Weave all log rendered prompts — and a reviewer who catches one
false claim re-reads everything else with the R1 prior.

Memory systems cited compactly: mem0, Zep, LangMem, LlamaIndex, A-Mem, ReSum,
MemGPT.

---

## §2 System (~600 words total)

### What it stores (~250 w)

Three tiers, each in plain language, each visible in Figure 1:

- **Topic clusters** — turns grouped by subject, so retrieval starts from a
  thread rather than a similarity search over everything.
- **Turns** — the exact exchange, plus a rewritten version that spells out what
  pronouns and ellipsis referred to, so "rerun it" is indexed by what it meant.
- **Artifacts** — tool outputs stored as returned. The console renders the
  stored bytes.

Then the two operations, one sentence each: writing a finished turn, and
assembling context for a new query within a token budget.

**Vocabulary discipline** (R1 flagged every one of these):

| Never | Write |
|---|---|
| temporal spines | turns are linked in order |
| wired and verified at write time | the link is checked when the turn is stored |
| geometric failure | over a long session every topic drifts toward one average vector |
| never re-litigated downstream | later stages do not revisit this decision |
| the cascade recovers only what recency cannot | the last four turns are always included, so retrieval only has to find older material |
| memory dose / drawing precise doses | the assembled context |
| orders of magnitude less context | the measured token count |
| no summarization stage may rewrite them | tool outputs are stored as returned |

### What you can do with it (~350 w)

Four named bold subsections, matching the sample papers' style:

1. **Watch topics form.** Press play; bubbles nucleate and grow as turns arrive.
   In the bundled session the count goes 1 → 3 → 5 → 7 → 8 over the first twenty
   turns. Scrub to any turn.
2. **Open a topic.** Clicking a bubble zooms into three stacked bands — topic,
   its turns in time order, the artifacts beneath them — with the real edges
   drawn. Clicking any node reads its stored content without collapsing the view.
3. **Follow one retrieval.** Pick any of the 143 retrievals. The console shows
   the query as typed, what the router resolved it to, which topics it routed to,
   which turns it pulled, and the exact assembled context. The sandwich
   highlights what was touched.
4. **Read the cost.** 1,214 captured LLM calls with their prompts: **3.22 calls
   per write, 4.15 per read**, median latency 1,425 ms.

**The worked example — state it exactly, it is the whole paper:**

> At turn 36 of a 37-turn interleaved session, a user types *"what are those?"*
> The router resolves it to *"What are those car makers' IDs in the car_makers
> table?"*, routes to one of eight topics, and returns turns 34 and 4 — a
> **32-turn reach** — assembling **158 tokens**, including the earlier query's
> result stored verbatim.

---

## §3 Demonstration script (~200 words)

What a visitor does, in order, at the booth. Mirrors the video beats. State
plainly that the bundled 12 MB capture runs **offline with no API key**, and that
cached retrievals are replayed; a query outside the cached set is refused rather
than answered with a near match.

---

## §4 Conclusion (~90 words)

One paragraph. No future work beyond a single clause. No claim about accuracy.

---

## Figure 1 — the one big figure, five panels

Two-column width, panels lettered **A–E** (exactly the AgentGraph / AgentSeer
form). All five are already screenshot-able today.

- **A** Topic bubbles mid-formation, scrubber visible
- **B** The three-tier sandwich for one topic
- **C** An artifact node selected: verbatim SQL + real rows
- **D** The retrieval readout: `"what are those?"` → resolved → routed → turns 34, 4
- **E** The prompts tab: real prompt, model, latency

**Caption (write it out):**

> Figure 1: (A) Topic clusters form as the session runs; the scrubber replays any
> point. (B) Clicking a topic opens its three tiers — the topic, its turns in
> time order, and the tool outputs beneath them — with the stored edges drawn.
> (C) Any node opens to its stored content; artifacts are rendered from the bytes
> as returned. (D) One retrieval: a three-word query at turn 36, what the router
> resolved it to, the turns it pulled, and the 158-token context assembled from
> them. (E) Every LLM call is captured with its prompt, model and latency.

---

## Table 1 — what ships (small, 6 rows)

Descriptive only. **No baselines, no comparison, no other system named.**

| Bundled capture | |
|---|---|
| sessions / turns / retrievals | 4 / 147 / 143 |
| artifacts stored verbatim | 147 |
| LLM calls captured with prompts | 1,214 |
| assembled context (mean / median) | 264 / 245 tokens |
| LLM calls per write / per read | 3.22 / 4.15 |
| database size | 12 MB, runs offline |

Caption must make the scope explicit:

> Table 1: The capture bundled with the demonstration. These are descriptive
> measurements of one system's behaviour on four sessions, not a comparison.

---

## The hard rule on results

**No comparative claim appears anywhere in this paper.** Not in the abstract, not
in a table, not in a sentence.

Reason, recorded so it is not re-litigated at 2am on the 17th: three of the four
"first place" claims in the REALM submission do not survive this project's own
re-verification. The τ²-bench lead comes from a reward field that credits
escalation as success *in the Syringe condition only* (strict recompute: 0.193 /
0.175 — Syringe loses). The CORAL lead is a corrupt aggregate that recomputes to
**7th of 9**. Reprinting them is a research-integrity exposure, not a weak-results
exposure.

None of the four accepted AAAI-26 demo papers contains a baseline comparison
table. This costs nothing.

**If a reviewer asks about benchmark performance**, the answer is one honest
sentence: the demonstration makes no comparative claim; evaluation is ongoing and
the corrected numbers are mixed.

---

## Pre-submission checklist

- [ ] Employer publication approval — **both** authors (start Day 1)
- [ ] `python scripts/demo_stats.py --tex paper/demo_numbers.tex` re-run last
- [ ] Every number in the PDF traceable to that file
- [ ] No phrase from the kill-list survives a grep of the .tex
- [ ] No comparative claim, no baseline named as a competitor
- [ ] Video ≤ 5:00, uploaded as OpenReview supplementary
- [ ] 2 pages content + ≤1 page references, AAAI style, US Letter
- [ ] One author registered to attend
- [ ] Submit **17 Sept**, not the 18th — AOE deadlines punish optimism
