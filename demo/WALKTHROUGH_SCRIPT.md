# The 2:30 live walkthrough

Your teammate covers the first two minutes. This is everything after that:
one session, three turns, each chosen because it shows something the last one
could not.

Everything below is verified against the shipped capture
(`demo/observability.db`, session `ses_29809c76…`). Quoted text is real.

---

## The three turns, and why these three

| | Turn | Shows |
|---|---|---|
| **A** | **t3** — "How big is Auditorium B, and is it free on Friday?" | Two tools in one turn; **the narrator refusing to answer** |
| **B** | **t9** — "Is Physics unusually high compared to peer institutions?" | **Three** tools in one turn; Tier 3 holding three different output shapes |
| **C** | **t23** — "Great, book it for the seminar series then." | The callback: six words, **reaches 21 turns back**, 366 tokens |

Run them in this order. A sets up what a turn *is* and lands the abstention
early, where it is surprising. B widens it to multi-tool. C is the payoff.

---

## 0:00–0:20 — The array (slide 4)

> "This is the whole session on one slide. Twenty-four turns, four tools, and
> the colours are the topics Syringe assigned **while it was running** — nobody
> labelled these afterwards.
>
> Look at the colour order. Teal, teal, purple, purple, orange, orange, blue…
> the user changes subject every two turns and never once says so. And these
> arrows" — *point to the ↩ marks* — "are the turns where a retrieval had to
> reach ten or more turns back. There are eight of them in twenty-four turns."

**Then switch to the live console, graph tab.**

---

## 0:20–1:00 — Turn A: t3, and the narrator saying no

**Screen:** graph tab → click **Seminar Room Compliance** (9 turns) → click
turn node **3**.

> "Let me open one turn. This is turn three: *'How big is Auditorium B, and is
> it free on Friday?'*
>
> One question, but the agent needed two different tools — a database for the
> capacity, a calendar for the availability. You can see both hanging off it in
> Tier 3." — *point at the two diamonds, labelled `sql` and `calendar`* —
> "Different tools, different shapes of output, both kept.
>
> Now click through to what memory did for this turn."

**Screen:** click **open inject & draw →**.

> "Here is the retrieval that ran *before* the agent answered. And this is the
> part I want you to see."

**Read the dose aloud:**

> **`NOT ANSWERABLE FROM MEMORY:`** *the retrieved turns do not answer this
> query. The retrieved turns only show Auditorium B bookings for 'Tue' with
> '14:00–16:00' and do not provide Auditorium B's size or any booking
> information for Friday.*

> "The narrator looked at what retrieval found and said: **this is not enough**.
> It is not guessing, and it is not padding the prompt with the nearest thing it
> had. A memory layer that quietly returns approximately-relevant turns is how
> agents end up confidently answering the wrong question. This one declines, and
> the agent goes and calls the tools instead — which is exactly what it should
> do at turn three, when the session genuinely does not know yet."

**Why this beat is first:** it is counter-intuitive. Everyone expects a memory
demo to show memory *working*. Showing it correctly refuse buys credibility for
everything after it.

---

## 1:00–1:35 — Turn B: t9, three tools on one question

**Screen:** back to the graph → **Instructor Teaching Loads** → turn node **9**.

> "Turn nine: *'Is Physics unusually high compared to peer institutions?'*
>
> That one question needed three tools." — *point at the three diamonds* — "A
> SQL query for our own number. A web fetch for the national benchmark. And a
> document search for the policy that defines how teaching load is even counted.
>
> Three tools, three completely different output shapes — rows, prose, a policy
> excerpt — and Tier 3 holds all three **exactly as they came back**. Click one."

**Screen:** click the `web` diamond.

> "That is the stored text, byte for byte. Not a summary saying 'checked a
> benchmark'. If the agent needs that number again in fifteen turns, the number
> is still there. This is the tier that other memory systems do not have — they
> summarize tool outputs along with everything else, and a summary cannot give
> you back an identifier or a clause you have to reuse exactly."

---

## 1:35–2:15 — Turn C: t23, the callback

**Screen:** graph tab → retrievals strip → click chip **`23↩`**.

> "Last one, and this is the whole argument in one turn. Turn twenty-three, the
> user types six words:"

> **"Great, book it for the seminar series then."**

> "*Book what?* There is no room in that sentence. No date. No 'it'.
>
> Watch what Syringe resolves it to."

**Point at the resolved query:**

> *"Book the available Auditorium B time slot for the seminar series next week,
> using the previously checked availability and campus booking policy."*

> "It routed to one topic out of six, and pulled two turns: turn twenty-two, and
> **turn two** — twenty-one turns back, in a thread the user left long ago. The
> dashed rings on the graph are exactly the nodes it touched.
>
> The whole assembled context is **366 tokens**."

**Screen:** click **open inject & draw →**, then the **prompts** tab.

> "And every step of that is inspectable. This is the actual router prompt —
> real prompt, real response, real latency, not a reconstruction. You can read
> why it chose the topic it chose. The **spans** tab gives you the timing tree
> for the same operation.
>
> That is the difference from a tracing platform. A tracer records the context
> that was sent. This records the candidates it ranked and **rejected** — so
> when retrieval gets it wrong, you can see whether the right turn scored low or
> was never considered at all."

---

## 2:15–2:30 — Close

**Screen:** back to the graph tab, whole canvas visible.

> "So: topics that form as the session runs, tool outputs kept exactly as
> returned, and every retrieval decision on the record — including the ones it
> passed over, and including the times it says it does not know.
>
> All of this runs offline from a thirteen-megabyte capture that ships with the
> code. No API key. Come and try to break it."

---

## Directing notes

- **Pre-click every screen once before recording.** The first click on a tab
  fetches; the second is instant. Nothing kills a demo like a spinner.
- **Do not narrate over the resolved query at t23.** Point, pause two seconds,
  let them read it, *then* say the number. The silence does the work.
- **Hide the session rail** (`hide`, or Cmd-B) before you start. Four similar
  session rows is visual noise on a projector.
- **Light mode.** Projects better and survives compression better than dark.
- **If you run long, cut Turn B**, not C. B is the widest but C is the argument.
- **If asked "is this just LangSmith?"** — one sentence: *"LangSmith traces
  whatever you send it. We are the thing being traced, and we keep the
  reasoning behind the context those spans carry. You can run us inside it."*

## Facts you may be asked, all verified

- 24 turns, 6 topics, 29 artifacts, 4 tools, 23 retrievals, 155 model calls
- 8 of 23 retrievals reach back ≥10 turns
- t23 reaches 21 turns back in 366 tokens
- 4 turns call more than one tool; t9 calls three
- Only two pipeline stages need a reasoning model; Tier 3 needs none
