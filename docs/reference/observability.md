---
description: See why Syringe chose each piece of context, with a local console and trace files.
---

# Observability

Syringe can record every save and draw, so you can see which topics and turns it considered and why. It's off by default, and everything stays on your computer.

## Open the bundled demo

The repository includes recorded sessions. You need Node.js to build the console once:

```bash
pip install -e ".[observability]"
(cd syringe/observability/ui && npm ci && npm run build)
python -m syringe.observability.server --db demo/observability.db
```

Then open <http://127.0.0.1:8848>.

## Record your own sessions

```bash
export SYRINGE_OBSERVE=1
```

Or for one session in Python: `Syringe(..., observe=True, observe_label="my run")`.

Run your agent, then start the console without `--db`:

```bash
python -m syringe.observability.server
```

| Variable | Does |
|---|---|
| `SYRINGE_OBSERVE=1` | Turns recording on |
| `SYRINGE_OBSERVABILITY_DB` | Changes the file. The default is `.syringe/observability.db` in the current folder |
| `SYRINGE_CAPTURE_PROMPTS=0` | Leaves out LLM prompts |

!!! warning "Keep this private"
    The file holds conversations, tool outputs and prompts, unencrypted. The console has no login, so don't expose it to a network.

## Write a trace file

To log each step without the console:

```python
from syringe.observability import JSONLSink, Tracer, use_tracer

tracer = Tracer(session_id=sg.session_id, sink=JSONLSink("trace.jsonl"))
with use_tracer(tracer):
    dose = sg.draw("Compare revenue with churn")
```

`trace.jsonl` gets one JSON line per step, with its timing and status:

| Status | Means |
|---|---|
| `ok` | It worked |
| `degraded` | A call failed and Syringe used a fallback |
| `error` | The call failed |

`draw` always returns a result, even an empty one. If it seems to be missing context, look for `degraded` steps first: a rejected API key shows up there.
