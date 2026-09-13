# AAAI-27 Demo Track — positioning, plan, and the 5 days

**Deadline: 18 September 2026, 11:59 PM AOE.** Today is 13 September. That is
**5 days**, not 6.

Submission is two artifacts, via OpenReview:
- a **2-page paper + 1 page of references only**, AAAI two-column style
- a **video, up to 5 minutes** (videos get preferential consideration over slides)

Stated review criteria, verbatim: *"clarity, the significance of the proposed
demonstration, and its relevance to the AI community, as well as the ability to
engage audiences."* Best Demo is decided by **audience and reviewer** vote.
Single-blind or double-blind both allowed. Previously unpublished paper required,
but a system shown elsewhere is fine — so the EMNLP rejection is not an obstacle.

---

## 1. The thing that decides everything else

**Do not reprint the results table from the REALM submission.** Three of its four
"first place" claims do not survive your own re-verification, which is already
recorded in this project's memory:

| Claim in the rejected paper | What your own audit found |
|---|---|
| τ²-bench pass@1 **0.2368** (a lead) | The top-level reward field credits `transfer_to_human_agents` as success **in the Syringe condition only**. Strict recompute: **0.193 / 0.175** — Syringe *loses*. |
| CORAL R@5 **0.6406** (a lead) | Corrupt aggregate. Recomputed from its own per-sample details, Syringe is **7th of 9** on interleaved CORAL. |
| LoCoMo F1 0.4708 | Survives arithmetically, but n=1 session. |
| CoSQL-Long 0.5522 | **The one real result** (0.506 post-correction) — and it is on the benchmark you built. |

Reviewer 2 said the gains were within noise. The truth is worse than R2 knew.
Any submission that reprints those numbers is a research-integrity exposure, not
merely a weak-results exposure.

**The demo track is the one venue where dropping them costs nothing.** None of
the four accepted AAAI-26 demo papers I read contains a baseline-comparison
table. They report what their system makes *visible*, and reviewers verify the
claim by watching. That is a criterion you can satisfy honestly today.

So: **the demo claims nothing about beating baselines.** Every number in the
paper is a descriptive measurement of Syringe's own behaviour, regenerated from
the shipped database by `scripts/demo_stats.py`.

---

## 2. Positioning

### Title
> **Syringe: Watching an Agent's Memory Form, Turn by Turn**

System-name-first with a colon (3 of 4 accepted samples), a gerund of seeing
(*Visualizing…*, *Demystifying…*, *Detecting and Mitigating…*), and zero terms a
reviewer must look up.

### The thesis
> Every agent framework silently decides what its model sees at each turn.
> Syringe makes that decision watchable: topics form as coloured bubbles while a
> session runs, and any token of assembled context can be traced back to the turn
> that produced it and the tool output stored verbatim beneath it.

### The honest differentiator from AgentGraph / AgentSeer / VISTA

This matters, because those are *also* "visualize agent internals" demos from the
same conference last year. A reviewer will ask. The tempting rebuttal — "tracing
tools don't show the assembled prompt" — **is false**: LangSmith, LangFuse and
Weave all log rendered prompts. Claiming otherwise reproduces exactly the
unsubstantiated-claim failure that got the paper rejected.

The true, checkable distinction:

> A tracing tool records the prompt that was sent. Syringe records the ranked set
> the prompt was chosen **from** — every candidate turn, its score, and the stage
> that eliminated it — so a developer sees not only what memory returned but what
> it passed over.

Plus one structural point: a trace is a *post-mortem of a completed execution*
and does not move. The bubble canvas shows **structure accumulating over a
session** — an object a trace viewer has no analogue for.

Be clear-eyed: this is a real distinction but a narrow one. If the counterfactual
toggle (§5, Day 4) does not get built, expect "incremental over AgentSeer" as a
review comment you cannot fully rebut.

### The jargon kill-list

Every one of these got specifically flagged by Reviewer 1. None may appear:

| Never write | Write instead |
|---|---|
| temporal spines | turns are linked in order |
| wired and verified at write time | the link is checked when the turn is stored |
| geometric failure | over a long session every topic drifts toward one average vector |
| never re-litigated downstream | later stages do not revisit this decision |
| the cascade recovers only what recency cannot | the last four turns are always included, so retrieval only has to find older material |
| the structural leap | (delete — describe what happens) |
| memory dose / drawing precise doses | the assembled context |
| orders of magnitude less context | the measured token count |
| no summarization stage may rewrite them | tool outputs are stored as returned; the console renders the stored bytes |

Also: no em-dash triads, no "Crucially,", no "fundamentally". R1's charge that
the prose "appears AI generated" was largely a charge about *register*. Short
declaratives, one idea per sentence.

---

## 3. What is already built (today)

Committed and verified working:

- **`demo/observability.db`** — 12 MB, 4 curated sessions, ships with the repo.
  Runs offline at a booth. Built by `scripts/build_demo_db.py`.
- **`scripts/demo_stats.py`** — regenerates every paper number from that file and
  emits `paper/demo_numbers.tex`. **No number enters the paper except through
  this script.** This converts your biggest exposure into a reproducibility asset.
- **The topics tab** — `ClusterCanvas.jsx`, `ClusterDrill.jsx`, `TopicsView.jsx`.
  Bubbles sized by turn count, stable positions while scrubbing, play/scrub over
  the turn axis, drill from bubble → turns → verbatim artifacts, and a retrieval
  picker that haloes the topics a draw routed to.

### Why v3 is the shipping capture

There are two capture DBs and they disagree. `.syringe/observability.db` has
5,591 sessions and **zero** `llm_calls`; the v3 run DB has 401 sessions and
**23,877**. Quoting one while shipping the other would put a checkable numeric
contradiction in front of a reviewer — strictly worse than the original
rejection. v3 ships: it has the prompt chains, and it has the hero session.

### The hero moment — real captured data, not staged

Session `ses_796e88b451…`, turn 36:

```
query as typed:  "what are those?"
resolved to:     "What are those car makers' IDs in the car_makers table?"
routed to:       cluster_4  (1 of 8 topics)
pulled turns:    34 and 4          <- a 32-turn reach
assembled:       158 tokens
artifact:        SELECT Id FROM car_makers  [22 rows], stored verbatim
```

A three-word query, 32 turns of unrelated interleaved SQL topics in between,
resolved to an exact prior query. This is the whole paper in one screen.

### Measured cost — the answer to Reviewer 2

Counted by joining `llm_calls` to turns/draws on `op_id`, not estimated:
**3.22 LLM calls per write, 4.15 per read, median call latency 1,425 ms.**
R2's sharpest complaint was "cost never gets reported". Now it is.

---

## 4. Numbers cleared for the paper

All from `demo/observability.db`, via `scripts/demo_stats.py`:

| Quantity | Value |
|---|---|
| bundled sessions / turns / draws | 4 / 147 / 143 |
| artifacts stored verbatim | 147 |
| LLM calls captured with prompts | 1,214 |
| assembled context, mean / median | 264 / 245 tokens |
| turns per retrieval (mean, non-empty) | 2.37 |
| topics routed to per retrieval | 1.16 |
| LLM calls per write / per read | 3.22 / 4.15 |
| database shipped | 12 MB |

**Never** write "2.7 turns" (that was a different DB), "orders of magnitude", or
any cross-system comparison.

---

## 5. The 5 days

Critical path: **the UI must be screenshot-ready before the paper can be
written**, because the abstract, the figure and the walkthrough all describe it.

### Day 1 (Sun 14) — video capture. *The video is the load-bearing artifact.*
One accepted AAAI-26 demo's live HF Space is currently asleep; the video is what
reviewers actually watch. Record before polishing anything else.
- Script the 5 beats (below), record screen + voiceover, 2–3 takes.
- Budget a full day. A 5-minute scripted capture is not a one-hour job.

### Day 2 (Mon 15) — the figure + abstract
- Compose the 5-panel composite screenshot (A: bubbles forming, B: drill to
  artifact, C: the 3-word query, D: routed topics + pulled turns, E: the 158-token
  context). AgentGraph and AgentSeer both use exactly this lettered-panel form.
- Write the abstract and the system description against the figure.

### Day 3 (Tue 16) — paper prose
- ~1,450 words, written fresh. **Do not paste from the REALM draft** — its
  register is what drew the "AI generated" charge.
- Related work: position against observability tools (LangFuse, LangSmith,
  LangGraph Studio, AgentGraph, AgentSeer, VISTA, MLflow tracing) *as much as*
  memory systems (mem0, Zep, LangMem, LlamaIndex, A-Mem, ReSum, MemGPT).

### Day 4 (Wed 17) — the counterfactual toggle, if time allows
Render the hero dose **without** the reference-expansion section and recompute
the token count, side by side. The artifact visibly disappears.
- This turns R2's "NO COMPONENT ABLATION" into something the reviewer performs
  themselves, and it is the one thing a trace viewer structurally cannot do.
- Cheap version only: filter stored `dose_sections`, no re-execution, no API
  calls. **Label it precisely** — "the context rendered without the
  reference-expansion stage", never "Syringe with expansion disabled".
- **First thing to cut if Day 4 collapses.** Protect the video above it.

### Day 5 (Thu 18) — submit
- Regenerate `paper/demo_numbers.tex`; verify every figure in the PDF matches.
- Upload paper + video to OpenReview. **Submit a day early** — AOE deadlines
  punish the optimistic.

### The booth (for February, not now)
Cached answers only, replayed from the bundled DB — your OpenAI budget is ~$4 and
conference wifi is hostile. If a visitor types something outside the cached set,
**refuse and say so**; never show a stored answer for a different question
labelled "nearest match".

---

## 6. The 5-minute video

| Time | Screen | Point |
|---|---|---|
| 0:00–0:30 | A 37-turn interleaved session scrolling past | Users interleave topics and say "rerun it". Agents lose the thread. |
| 0:30–1:30 | **Press play. Bubbles nucleate and grow.** | Topic structure is being built as the session runs. This is the money shot — let it breathe. |
| 1:30–2:30 | Click the biggest bubble → turns → a turn → the verbatim SQL artifact | Every token traces back to a stored turn and an unmodified tool output. |
| 2:30–3:45 | The hero retrieval: `"what are those?"` → resolved → topic haloes → turns 34 and 4 light up → 158 tokens | **The aha.** Three words, 32 turns back, exact SQL returned. |
| 3:45–4:30 | The prompts tab: real prompts, 3.22 calls/write, 4.15/read | It is inspectable *and* its cost is measured, not asserted. |
| 4:30–5:00 | Abstention: a query the session cannot answer, declared | The system says when it does not know. Credibility, not a happy path. |

Make the aha land by ~90 seconds regardless; reviewers do not always watch to the
end.

---

## 7. Risks

| Risk | Mitigation |
|---|---|
| "This is AgentSeer for memory" | The rejected-candidate-set framing (§2) + the counterfactual toggle. If the toggle is cut, accept the comment. |
| A number in the paper contradicts the shipped DB | `demo_stats.py` is the only source. Ship the script in the repo. |
| Cluster labels read as question fragments | Partly handled in the canvas (openers stripped). Regenerating better labels is optional polish, not critical path. |
| Video slips | It is Day 1 for this reason. |
| Reviewer asks about benchmark performance | Answer honestly in one sentence: the demo makes no comparative claim; the evaluation is ongoing and the corrected numbers are mixed. Do not bluff. |

---

## 8. Running it

```bash
# rebuild the demo DB from the v3 capture (only if sessions change)
python scripts/build_demo_db.py

# regenerate every number the paper quotes
python scripts/demo_stats.py --tex paper/demo_numbers.tex

# serve UI + API from one process, offline
cd syringe/observability/ui && npm run build && cd -
python -m syringe.observability.server --db demo/observability.db
# -> http://127.0.0.1:8848/#topics
```
