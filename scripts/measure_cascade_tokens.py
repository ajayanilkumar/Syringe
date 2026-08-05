"""Measure Syringe's REAL per-call prompt/response token counts. Costs $0.

Why
---
The rerun's spend caps were allocated, not estimated. To cost the campaign you
need, per benchmark: how many LLM calls happen per ingested turn and per draw,
and how many tokens each of those calls actually carries. None of that is
recorded — the observability store logs cascade structure but never the prompt
sizes, and ``llm_calls`` is empty.

How
---
Run the real cascade against real benchmark data with a metering LLM in place
of the API: it counts tokens of every prompt it is handed, tags the call by
which prompt template it matched, returns a schema-valid stub answer, and
never makes a network call. What comes out is a measured per-call-site token
profile plus measured call counts per turn/draw — the two inputs a cost model
needs.

Caveats, stated up front so the output is not over-trusted:
  * Stub answers are recall-maximal (select-all), so candidate blocks in later
    cascade stages are as LARGE as the cascade can make them. Read the numbers
    as an upper bound on prompt size, not a mean.
  * Output tokens cannot be measured this way (the stub does not generate).
    They are estimated separately from the schema shape and flagged as such.
  * Embedding calls are counted but priced separately (different rate).

    python scripts/measure_cascade_tokens.py --dataset locomo --turns 40 --draws 10
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

from syringe.llm.stub import StubRetrievalLLM          # noqa: E402
from syringe.utils.tokens import count_tokens          # noqa: E402

# Which prompt template a call came from, identified by a distinctive phrase in
# the rendered prompt. Order matters: first match wins.
_SITES = [
    ("stage_a_assign",   "You are maintaining a set of topic clusters"),
    ("cluster_router",   "A new user query arrived"),
    ("turn_selector_1",  "Within the relevant topic(s), pick the specific past turns"),
    ("turn_selector_2",  "You already selected some past turns for this query"),
    ("narrator",         "You are assembling the context an agent will use"),
    ("recency_gate",     "You manage the working memory of a tool-using agent"),
    ("completeness",     "An agent is about to handle the CURRENT query"),
    ("reference_verify", "A new conversation turn was just recorded"),
    ("fact_extract",     "Extract atomic, self-contained factual claims"),
    ("turn_summary",     "In ONE short sentence, say what this interaction"),
    ("cluster_resummarize_full", "Describe what this topic thread is about"),
    ("cluster_resummarize_incr", "Update this topic-thread summary"),
]


def classify(prompt: str) -> str:
    for name, needle in _SITES:
        if needle in prompt:
            return name
    head = re.sub(r"\s+", " ", prompt[:60])
    return f"other:{head}"


class MeteringLLM(StubRetrievalLLM):
    """Real cascade, fake network. Records tokens per call site."""

    def __init__(self):
        super().__init__()
        self.calls = defaultdict(list)     # site -> [prompt_tokens]
        self.phase = "ingest"              # flipped by the driver

    def _log(self, prompt):
        self.calls[(self.phase, classify(prompt))].append(count_tokens(prompt))

    def generate(self, prompt, max_tokens=256):
        self._log(prompt)
        return super().generate(prompt, max_tokens)

    def generate_structured(self, prompt, schema, max_tokens=1024):
        self._log(prompt)
        return super().generate_structured(prompt, schema, max_tokens)


def load_turns(dataset, n):
    if dataset == "locomo":
        data = json.load(open("data/convmem/locomo10.json"))
        conv = data[0]["conversation"]
        out = []
        for k in sorted(x for x in conv if x.startswith("session_")
                        and isinstance(conv[x], list)):
            date = conv.get(f"{k}_date_time")
            for t in conv[k]:
                if (t.get("text") or "").strip():
                    out.append((f"{t.get('speaker','user')}: {t['text'].strip()}", date))
        qs = [q["question"] for q in data[0].get("qa", [])]
        return out[:n], qs
    if dataset == "coral":
        from syringe.eval.coral.loader import load_coral
        sess = load_coral("data/coral")[:4]
        out, qs = [], []
        for s in sess:
            for t in s.turns:
                out.append((t.question, None))
                qs.append(t.question)
        return out[:n], qs
    if dataset == "cosql":
        from syringe.eval.cosql.loader import load_dialogues
        ds = load_dialogues("dev", cosql=os.getenv("COSQL_DIR", "data/cosql_dataset"))
        out, qs = [], []
        for d in ds[:6]:
            for t in d.turns:
                q = getattr(t, "utterance", None) or getattr(t, "query", "")
                if q:
                    out.append((q, None)); qs.append(q)
        return out[:n], qs
    raise SystemExit(f"unknown dataset {dataset}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="locomo", choices=["locomo", "coral", "cosql"])
    ap.add_argument("--turns", type=int, default=40)
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--budget", type=int, default=3000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    os.environ["SYRINGE_OBSERVE"] = "0"
    from syringe.core.config import SyringeConfig
    from syringe.core.graph import Syringe
    from syringe.core.messages import Message
    from syringe.embeddings import SentenceTransformerEmbeddingModel
    from syringe.protocols.research import ResearchProtocol

    turns, queries = load_turns(args.dataset, args.turns)
    embed = SentenceTransformerEmbeddingModel("models/bge-base-en-v1.5")
    llm = MeteringLLM()
    cfg = SyringeConfig(context_budget=args.budget, generate_summaries=True)
    if args.dataset == "coral":
        cfg.use_narrator = False           # CORAL never renders the dose
    sg = Syringe(protocol=ResearchProtocol(), embedding_model=embed, config=cfg,
                 llm=llm, summary_llm=llm, reasoning_llm=llm, observe=False)

    print(f"[{args.dataset}] ingesting {len(turns)} turns ...", flush=True)
    llm.phase = "ingest"
    for i, (text, date) in enumerate(turns, 1):
        meta = {"event_date": date} if date else {}
        sg.inject_messages([Message(role="user", content=text, metadata=meta)])
        if i % 10 == 0:
            print(f"  {i}/{len(turns)}", flush=True)

    n_draw = min(args.draws, len(queries)) if queries else 0
    print(f"[{args.dataset}] drawing {n_draw} queries ...", flush=True)
    llm.phase = "draw"
    for q in queries[:n_draw]:
        sg.draw(q)

    # ---------------------------------------------------------------- report
    n_turns, n_draws = len(turns), max(1, n_draw)
    rows = []
    for (phase, site), toks in sorted(llm.calls.items()):
        per_unit = len(toks) / (n_turns if phase == "ingest" else n_draws)
        rows.append({"phase": phase, "site": site, "n_calls": len(toks),
                     "calls_per_unit": round(per_unit, 3),
                     "mean_prompt_tokens": round(sum(toks) / len(toks), 1),
                     "max_prompt_tokens": max(toks),
                     "total_prompt_tokens": sum(toks)})

    print(f"\n{'phase':7s} {'call site':18s} {'calls':>6s} {'/unit':>7s} "
          f"{'mean tok':>9s} {'max tok':>8s}")
    print("-" * 62)
    for r in rows:
        print(f"{r['phase']:7s} {r['site']:18s} {r['n_calls']:>6} "
              f"{r['calls_per_unit']:>7.2f} {r['mean_prompt_tokens']:>9.0f} "
              f"{r['max_prompt_tokens']:>8}")

    ing = [r for r in rows if r["phase"] == "ingest"]
    drw = [r for r in rows if r["phase"] == "draw"]
    summary = {
        "dataset": args.dataset, "n_turns": n_turns, "n_draws": n_draw,
        "budget": args.budget,
        "ingest": {"calls_per_turn": round(sum(r["calls_per_unit"] for r in ing), 3),
                   "prompt_tokens_per_turn":
                       round(sum(r["total_prompt_tokens"] for r in ing) / n_turns, 1)},
        "draw": {"calls_per_draw": round(sum(r["calls_per_unit"] for r in drw), 3),
                 "prompt_tokens_per_draw":
                     round(sum(r["total_prompt_tokens"] for r in drw) / n_draws, 1)},
        "rows": rows,
    }
    print(f"\nINGEST: {summary['ingest']['calls_per_turn']:.2f} calls/turn, "
          f"{summary['ingest']['prompt_tokens_per_turn']:.0f} prompt tokens/turn")
    print(f"DRAW  : {summary['draw']['calls_per_draw']:.2f} calls/draw, "
          f"{summary['draw']['prompt_tokens_per_draw']:.0f} prompt tokens/draw")

    out = args.out or f"results/cost/cascade_tokens_{args.dataset}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(summary, open(out, "w"), indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
