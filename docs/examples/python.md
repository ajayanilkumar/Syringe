---
description: Python examples for Syringe with expected output - ingest turns and tool calls, draw context, and read it back in other forms.
---

# Python examples

These run offline, in order, in one file or session. To use a real LLM, change the setup as shown in [Getting started](../getting-started.md#your-first-draw).

## Setup

```python
from syringe import ResearchProtocol, Syringe, SyringeConfig
from syringe.embeddings import HashingEmbeddingModel

sg = Syringe(
    session_id="demo",
    protocol=ResearchProtocol(),
    embedding_model=HashingEmbeddingModel(),
    config=SyringeConfig(generate_summaries=False),
)
```

## Save a turn that used a tool

One call to `inject_messages` saves one turn: the user's message and everything the agent did in response. It takes the same message format as the OpenAI API.

```python
turn = sg.inject_messages([
    {"role": "user", "content": "Revenue by month?"},
    {"role": "assistant", "content": None, "tool_calls": [{
        "id": "call_1",
        "function": {"name": "run_sql",
                     "arguments": '{"query": "SELECT month, SUM(amount) FROM sales GROUP BY month"}'},
    }]},
    {"role": "tool", "tool_call_id": "call_1", "name": "run_sql",
     "content": '[{"month": "Jan", "revenue": 10}, {"month": "Feb", "revenue": 12}]'},
    {"role": "assistant", "content": "January was 10 and February was 12."},
])
print(turn.turn_id)
```

```text
0
```

The tool's output is kept exactly as it was returned:

```python
for artifact in sg.artifacts.values():
    print(artifact.raw_content)
```

```text
[{"month": "Jan", "revenue": 10}, {"month": "Feb", "revenue": 12}]
```

## Draw context for the next turn

```python
sg.inject_messages([
    {"role": "user", "content": "And churn?"},
    {"role": "assistant", "content": "3% in January, 2% in February."},
])

dose = sg.draw("Compare revenue with churn")
print(dose.to_string())
```

```text
## Recent Context
Turn 0: Revenue by month? | tools: run_sql(run_sql: 'SELECT month, SUM(amount) FROM sales GROUP BY month') | response: January was 10 and February was 12.

Turn 1: And churn? | response: 3% in January, 2% in February.
```

`draw` never changes the session. The result also says what it used:

```python
print(dose.total_tokens, dose.referenced_turn_ids)
```

```text
54 [0, 1]
```

`dose.to_string(view="compact")` leaves out the session overview, which suits agents that generate code or SQL.

## Get the same context in another form

| Call | Returns | Needs an LLM |
|---|---|---|
| `draw(query)` | Text for your prompt | For relevant older turns |
| `draw_roles(query)` | Role-tagged messages, unchanged | For relevant older turns |
| `draw_user_history(query)` | What the user asked, plus a short summary | For the summary |
| `draw_summary(query)` | One paragraph covering everything | Yes |

```python
for message in sg.draw_roles("Compare revenue with churn").messages:
    print(f"{message.role}: {message.content}")
```

```text
user: Revenue by month?
tool: [{"month": "Jan", "revenue": 10}, {"month": "Feb", "revenue": 12}]
assistant: January was 10 and February was 12.
user: And churn?
assistant: 3% in January, 2% in February.
```

```python
for item in sg.draw_user_history("Compare revenue with churn").queries:
    print(item.turn_id, item.text)
```

```text
0 Revenue by month?
1 And churn?
```

## Add messages one at a time

If your agent streams messages, use `observe`. It saves a turn when the next user message arrives, and `flush` saves the last one.

```python
sg.observe({"role": "user", "content": "Which month was best?"})
sg.observe({"role": "assistant", "content": "February."})
sg.flush()
print(len(sg.turns))
```

```text
3
```

## Look inside a session

| Call | Returns |
|---|---|
| `get_session_overview()` | A short text list of topics |
| `get_turn(id)`, `get_artifact(id)` | One turn or tool output |
| `get_lineage(id)` | Where a tool output came from |
| `export_graph()` | All nodes and links, in a networkx-friendly form |
| `serialize()` | The whole session as a dict. `Syringe.deserialize(...)` turns it back |

Next: [keep the session after your program ends](save-and-reload.md).
