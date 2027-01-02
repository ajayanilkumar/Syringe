---
description: How Syringe works - topics, turns and tool outputs stored as a graph, and the steps that pick the context for each turn.
---

# How it works

Syringe sits between your agent and its model. It has one call to save a turn and one to get context back.

```mermaid
flowchart LR
    U[User message] --> D[draw]
    D --> A[Your agent and its tools]
    A --> R[Reply]
    R --> I[inject_messages]
    I --> G[(Session graph)]
    G --> D
```

## Three levels

| Level | Holds | Why |
|---|---|---|
| **1. Topics** | Groups of related turns, each with a short summary | Search starts by picking a topic instead of reading everything |
| **2. Turns** | The exact messages, plus a rewrite that stands on its own | "Is it free the week after?" can be found by the room it refers to |
| **3. Tool outputs** | What each tool returned, unchanged | A later turn may need the exact query, ID or number |

The third level is only used when a turn calls a tool.

![Turns from one conversation stored as topics, turns and tool outputs](assets/architecture.png){ width="560" loading=lazy }

Turns in different topics can be linked when one refers to the other. This is the dashed "reference edge" in the diagram.

## Saving a turn

`inject_messages` runs after the agent has replied:

1. **Choose a topic.** The stronger model reads the topic summaries and recent turns, then joins a topic or starts a new one. The same call rewrites the turn so that it stands on its own.
2. **Extract facts.** The light model lists short facts, and the turn is embedded for search.
3. **Store tool outputs** as they are.
4. **Update the topic summary.**
5. **Link to an earlier turn** in another topic, if the new turn refers to one. There's at most one such link per turn.

## Drawing context

`draw` runs before the next model call. Each step narrows what the next one looks at:

1. **Route.** The stronger model rewrites the question so that it stands on its own, then picks topics.
2. **Select.** Turns in those topics are shortlisted by meaning and by shared words. The light model keeps the ones that help.
3. **Follow links** to turns in other topics, and keep those that add something.
4. **Write the dose.** The light model writes a short overview and lists the chosen turns. Tool outputs are added without changes, and the whole dose is kept within the token budget.

The last 4 turns are always considered. Without an LLM, they're all you get.

## A real draw

This was recorded in a 37-turn session about a car database. At turn 36 the user asks:

> what are those?

| Step | Result |
|---|---|
| Rewritten question | What are those car makers' IDs in the car_makers table? |
| Turns selected | 34 and 4 |
| Tool output included | The result of the query in turn 34 |
| Size | 158 tokens |

The dose:

```text
## Session Context
The car makers IDs in the car_makers table are the 22 IDs returned by `SELECT Id FROM car_makers` (shown in the earlier “CAR MAKERS result” list as `1…`).

## Relevant Past Interactions
Turn 34: This turn directly repeats the exact query `SELECT Id FROM car_makers` to retrieve the car makers IDs, matching the follow-up request for “those car makers' IDs.”

Turn 4: This earlier instance also ran `SELECT Id FROM car_makers` and returned the full ID list (described as `1…`) that the later “show me that result once more” refers back to.

## Referenced Data & Artifacts
[Artifact art_34_sql_4ca031 from Turn 34]
SQL: SELECT Id FROM car_makers [22 rows x 1 cols]
```

The full session ships with the repository. To explore it, [open the bundled demo](reference/observability.md#open-the-bundled-demo).

## What it costs

- **Saving a turn** usually takes 3 LLM calls. They can run after the reply is sent.
- **Drawing context** takes several more, and the user waits for these. See [Results](results.md) for measured times.

It pays off most in long sessions that move between topics. In short sessions, sending the recent messages is cheaper and often just as good.

## More detail

[ENGINEERING.md](https://github.com/ajayanilkumar/Syringe/blob/main/ENGINEERING.md) covers the internals, settings and design decisions.
