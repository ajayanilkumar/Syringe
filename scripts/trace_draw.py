"""Dump one draw's ENTIRE funnel with prompts and LLM responses verbatim.

The observability DB records each stage's DECISION (routed clusters, selected
turn ids, the final dose) but not the prompt that produced it or the raw model
output. This wraps the LLM so every structured call is captured, ingests a real
slice of a benchmark, then draws one query and prints:

    query -> enrich/resolve -> route -> shortlist -> select -> floor
          -> narrate -> recent-k -> dose

with the filled-in prompt and the model's answer at each step.

    .venv/bin/python scripts/trace_draw.py --turns 20 \
        --query "What is Caroline's identity?"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

try:                                    # .env holds the API keys
    from dotenv import load_dotenv
    load_dotenv(os.path.join(REPO, ".env"))
except Exception:
    pass

RULE = "=" * 100
SUB = "-" * 100


def _wrap(s, indent="    ", width=96):
    out = []
    for line in str(s).splitlines():
        out.extend(textwrap.wrap(line, width=width) or [""])
    return "\n".join(indent + l for l in out)


class CapturingLLM:
    """Transparent proxy that records (schema, prompt, result) for every call."""

    def __init__(self, inner):
        self._inner = inner
        self.calls = []

    def generate(self, prompt, max_tokens=256):
        out = self._inner.generate(prompt, max_tokens=max_tokens)
        self.calls.append(("generate", prompt, out))
        return out

    def generate_structured(self, prompt, schema, max_tokens=1024):
        out = self._inner.generate_structured(prompt, schema, max_tokens=max_tokens)
        self.calls.append((schema.__name__, prompt, out))
        return out

    def __getattr__(self, name):
        return getattr(self._inner, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=20, help="LoCoMo turns to ingest")
    ap.add_argument("--query", default="What is Caroline's identity?")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--draw-provider", default=None,
                    help="run the DRAW on this provider (e.g. openai) while the "
                         "ingest stays local. The router/selector/narrator calls "
                         "are a few hundred tokens total.")
    ap.add_argument("--draw-model", default="gpt-5.4-nano")
    args = ap.parse_args()

    os.environ.setdefault("SYRINGE_LLM_PROVIDER", "gguf")
    E2B = "gemma-4-e2b-it-qat-q4_0.gguf"
    for k in ("SYRINGE_SUMMARY_MODEL", "SYRINGE_REASONING_MODEL", "SYRINGE_AGENT_MODEL"):
        os.environ.setdefault(k, E2B)
    if not args.draw_provider:
        # Local-only run: unset the key so a stray API call fails loudly rather
        # than quietly spending budget.
        os.environ.pop("OPENAI_API_KEY", None)

    from syringe.core.config import SyringeConfig
    from syringe.core.graph import Syringe
    from syringe.core.messages import Message
    from syringe.embeddings import SentenceTransformerEmbeddingModel
    from syringe.llm import make_reasoning_llm, make_summary_llm
    from syringe.protocols.research import ResearchProtocol

    print("loading local stack (e2b + bge-base)...", flush=True)
    embed = SentenceTransformerEmbeddingModel("models/bge-base-en-v1.5")
    summary = CapturingLLM(make_summary_llm())
    reasoning = CapturingLLM(make_reasoning_llm())

    sg = Syringe(protocol=ResearchProtocol(), embedding_model=embed,
                 config=SyringeConfig(context_budget=4000),
                 llm=reasoning, summary_llm=summary, reasoning_llm=reasoning)

    # --- ingest a real LoCoMo slice -----------------------------------------
    data = json.load(open(os.path.join(REPO, "data/convmem/locomo10.json")))
    conv = data[args.sample]["conversation"]
    lines = []
    for key in sorted(k for k in conv if k.startswith("session_") and isinstance(conv[k], list)):
        date = conv.get(f"{key}_date_time")
        for t in conv[key]:
            txt = (t.get("text") or "").strip()
            if txt:
                lines.append((t.get("speaker", "user"), txt, date))
    lines = lines[: args.turns]
    print(f"ingesting {len(lines)} turns...", flush=True)
    for i, (spk, txt, date) in enumerate(lines):
        meta = {"event_date": date} if date else {}
        sg.inject_messages([Message(role="user", content=f"{spk}: {txt}", metadata=meta)])
        if (i + 1) % 5 == 0:
            print(f"  {i + 1}/{len(lines)}", flush=True)

    print(f"\n{RULE}\nGRAPH STATE AFTER INGEST\n{RULE}")
    print(f"turns={len(sg.turns)}  clusters={len(sg.clusters)}")
    for c in sg.clusters.values():
        print(f"\n  [{c.cluster_id}] turns={sorted(c.turn_ids)}")
        print(f"    summary : {c.summary}")
        print(f"    keywords: {getattr(c, 'keywords', [])}")

    # --- the draw ------------------------------------------------------------
    if args.draw_provider:
        os.environ["SYRINGE_LLM_PROVIDER"] = args.draw_provider
        from syringe.llm.registry import create_llm
        summary = CapturingLLM(create_llm("summary", provider=args.draw_provider,
                                          model=args.draw_model))
        reasoning = CapturingLLM(create_llm("reasoning", provider=args.draw_provider,
                                            model=args.draw_model))
        sg.summary_llm, sg.reasoning_llm = summary, reasoning
        sg.retrieval_llm = reasoning
        print(f"\n>>> DRAW runs on {args.draw_provider}:{args.draw_model} "
              f"(ingest stayed local)\n")
    summary.calls.clear()
    reasoning.calls.clear()
    print(f"\n{RULE}\nDRAW: {args.query!r}\n{RULE}")
    dose = sg.draw(args.query)

    step = 0
    for schema, prompt, out in summary.calls + reasoning.calls:
        step += 1
        print(f"\n{RULE}\nSTEP {step} — LLM call, schema = {schema}\n{RULE}")
        print("PROMPT (verbatim, as sent):")
        print(_wrap(prompt))
        print(f"\n{SUB}\nRESPONSE (parsed):")
        if hasattr(out, "model_dump"):
            print(_wrap(json.dumps(out.model_dump(), indent=2, default=str)))
        else:
            print(_wrap(repr(out)))

    print(f"\n{RULE}\nCASCADE TRACE — the funnel, stage by stage\n{RULE}")
    mem_tr = dose.metadata.get("cascade_trace") if hasattr(dose, "metadata") else None
    tr = mem_tr or {}
    if not tr:
        # draw() renders to a Dose; pull the trace off a fresh retrieval instead
        mem = sg._draw_memory(args.query)
        tr = mem.cascade_trace
    order = ["cluster_router", "cluster_turn_ids", "shortlist_turn_ids",
             "selector_raw_turn_ids", "selection_floor_added", "turn_selector",
             "floor_dropped_turn_ids", "selected_turn_ids",
             "narrator", "narrator_pinned_turn_ids", "narrator_kept_turn_ids",
             "narrator_dropped_turn_ids", "narrator_omitted"]
    for k in order:
        if k in tr:
            print(f"  {k:28s} {tr[k]}")
    for k, v in tr.items():
        if k not in order:
            print(f"  {k:28s} {v}")

    print(f"\n{RULE}\nFINAL DOSE\n{RULE}")
    print(f"turns={dose.referenced_turn_ids}  artifacts={dose.referenced_artifact_ids}  "
          f"tokens={dose.total_tokens}")
    print(SUB)
    print(dose.to_string())


if __name__ == "__main__":
    main()
