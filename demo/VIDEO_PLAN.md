# The 5-minute demo video: plan, script, and slides

## The blocker you need to clear first

**The OpenAI key in `.env` returns 401 Unauthorized.** I probed it with a
zero-cost `/v1/models` call before spending anything. So the multi-tool session
you approved cannot be generated until the key is replaced.

Everything else in this plan is buildable without it, and the existing SQL-only
session can carry the whole story if the key stays dead. Say the word once it
works and the synthetic session takes about an hour.

---

## 1. What the video has to do

A demo reviewer watches to answer one question: **is this real, and is it
different from what I already know?** The second half is the risk, because
LangSmith, Langfuse and three AAAI-26 demos already visualise agent internals.

The line that settles it, and which the video should say out loud:

> Syringe is not an observability platform. It is a memory framework, and it
> happens to be transparent by construction. You can run it *inside* LangSmith or
> Langfuse and keep using them for spans and cost. What they cannot show you,
> because nobody writes it down, is which turns a retrieval considered and threw
> away. That is a property of the memory layer, not of the tracer.

Say it once, plainly, around 0:45. Do not repeat it.

---

## 2. Script (5:00)

Timings are deliberate. The "aha" lands at 1:40, well before a reviewer stops
watching.

### 0:00-0:35 — The problem, on a real session
**Screen:** slide 1, then the graph tab with the session loaded, scrolling the
turn list.

> "This is one agent session: twenty-four turns, four different tools. Watch what
> the user actually does. They ask about instructor workloads. Then they detour to
> room bookings. Then enrollment. Then, twenty turns later" — *pause, highlight the
> last turn* — "they say 'is that room free the week after?'. *That* room. The one
> from turn six, in a thread they left long ago.
>
> Every agent framework has to decide what to put in the prompt at that moment.
> Get it wrong and the agent answers the wrong question — and afterwards, nobody
> can tell you why."

### 0:35-1:00 — What Syringe is, and what it is not
**Screen:** slide 2 (the positioning slide).

> "Syringe is a memory framework. It decides what enters the prompt. It is not a
> tracing tool — you can run it inside LangSmith and keep your spans and your
> cost dashboards. The difference is what gets written down. A tracer records the
> context that was sent. Syringe also records what it *didn't* send: the turns it
> scored, ranked, and rejected. That is why a bad retrieval here is diagnosable
> instead of just visible."

### 1:00-1:40 — Memory forming
**Screen:** graph tab. Press play. Let it run.

> "This is the session being written, one turn at a time. Each bubble is a topic;
> they appear and grow as turns are filed into them. Nothing here is laid out by
> hand — this is the structure Syringe built while the agent was working.
>
> By turn twenty-four there are eight topics. The user never announced a single
> one of them."

**Direction:** do not talk over the whole animation. Say the first sentence, then
*stop talking for four seconds* and let it build. Silence sells it.

### 1:40-2:30 — One topic, all three tiers  ← THE AHA
**Screen:** click the topic containing the callback. It zooms open.

> "Click a topic and you get the whole thing at once. Tier one, the topic. Tier
> two, every turn filed under it, in order. Tier three, the tool output each turn
> produced — and *that* is the part other memory systems throw away.
>
> Click the artifact." — *click* — "That is the exact SQL and the exact rows the
> database returned, stored byte for byte. Not a summary that says 'queried the
> bookings table'. The bytes. Because twenty turns later the agent may need to
> reuse that value exactly, and a summary cannot give it back."

### 2:30-3:20 — The retrieval, and what it rejected
**Screen:** select the callback retrieval. The dashed rings light up.

> "Now the moment that matters. Turn twenty-four: 'is that room free the week
> after?' Six words. Meaningless on their own.
>
> Syringe resolves it to" — *point* — "'is Auditorium B free the week after March
> tenth'. It routes to one topic out of eight. It pulls two turns — one recent,
> one from turn six. The dashed rings mark exactly what it touched.
>
> And here" — *scroll to candidates* — "is what a tracer cannot show you: the
> turns it considered and rejected, with their scores. If the right turn had been
> ranked fourth, you would see that. That is the difference between knowing a
> retrieval failed and knowing *why*."

### 3:20-4:20 — Following it down to the prompts
**Screen:** click `inject →` on the turn, then the prompts tab.

> "Every node links to the operation that made it. This is the inject that filed
> turn six — the model call that decided which topic it joined, and the rewrite
> that spelled out what 'that room' referred to.
>
> And this is the router prompt for turn twenty-four. Real prompt, real response,
> real latency. Not a reconstruction. You can read exactly why it picked the
> topic it picked.
>
> Two of the eight stages need a reasoning model. The rest run on a small one, and
> storing a tool output costs nothing at all."

### 4:20-5:00 — Close
**Screen:** slide 3 (the flow diagram), then back to the graph.

> "So: one session, three tiers, two operations, and every decision in between
> kept rather than discarded. Topics that form as the user talks. Tool outputs
> stored exactly as returned. Retrievals you can audit, including what they passed
> over.
>
> Everything you have seen runs offline from a twelve-megabyte capture that ships
> with the code. No API key. Come find us at the session and try to break it."

---

## 3. Slides (3 only — this is a demo, not a talk)

Keep them to 3. Every second on a slide is a second not on the product.

### Slide 1 — The problem (0:00, ~10s)
One line of text over a schematic of an interleaved session.

> **Users interleave. Agents don't.**
> Turn 24 refers to turn 6. What goes in the prompt?

### Slide 2 — Positioning (0:35, ~20s)  ← the most important slide
A two-column comparison. This is the slide that defuses "this is AgentSeer".

| | Tracing platforms | Syringe |
|---|---|---|
| **What it is** | observability over any agent | a memory framework |
| **Records** | the context that was *sent* | also what was *rejected* |
| **Relationship** | ← runs inside them → | plugs into LangSmith / Langfuse |

Bottom line, large: **Not a competitor to your tracer. The thing your tracer is
tracing.**

### Slide 3 — The flow (4:20, ~15s)
The full path, as one diagram. Use `Figures/heroo_v2.png` as the base and add the
read path:

```
        user turn
            │
       ┌────▼─────┐
       │  INJECT  │  assign topic → rewrite → store artifact
       └────┬─────┘
            ▼
    ┌───────────────┐
    │  Tier 1 topics│
    │  Tier 2 turns │  ← the graph you just watched build
    │  Tier 3 artif.│
    └───────┬───────┘
            ▲
       ┌────┴─────┐
       │   DRAW   │  route → rank → follow links → narrate
       └────┬─────┘
            ▼
          DOSE  →  agent prompt
```

Annotate every arrow with **"recorded"** — that is the whole thesis in one glance.

---

## 4. Remaining UI work, in priority order

Done already: tabs renamed (graph / inject & draw / prompts / spans), dashed-ring
legend, and `inject →` / `draw →` buttons linking a graph node to its operation.

**Still to do, highest value first:**

1. **Tool-type icons on artifacts.** Tier 3 diamonds currently all look alike.
   With a multi-tool session they should carry a glyph per tool type — database,
   file, globe, calendar. This is what makes "four different tools" legible in
   one frame. Blocked on the new session.
2. **De-duplicate the tabs.** The retrieval readout appears in both the graph tab
   and inject & draw. Pick one: the graph tab should show only the *routing*
   result (topics + turns touched), and the full dose text should live only in
   inject & draw.
3. **Trim the session rail.** Four near-identical "cosql long · openai · car_1"
   rows are noise on video. Label the demo session distinctly.
4. **Keyboard nav between tabs** (`1`–`4`), so recording has no mouse hunting.

---

## 5. Recording notes

- **1600×1000 window, light mode.** Light reads better on a projector and in a
  compressed upload. Dark looks better on your monitor and worse everywhere else.
- **Record at 2× the final resolution**, downscale in post. Text stays crisp.
- **One take per beat, not one take overall.** Six clips are far easier to
  re-record than five continuous minutes.
- **Pre-click everything once** before recording so no lazy-loading spinner
  appears mid-take.
- **Silence during the play animation.** The single most common mistake is
  narrating over the one thing the viewer needs to watch.
- **Do not show:** the four identical session rows, any empty state, the delete
  button, or anything requiring you to say "ignore that".
