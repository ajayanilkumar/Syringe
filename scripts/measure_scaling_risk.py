"""Does the draw path collapse as memory grows? Measures it. Costs $0.

The concern this answers
-----------------------
``turn_shortlist_cap = 0`` by design: the within-cluster shortlist is an
absolute THRESHOLD (``hybrid_keep_threshold``), not a top-k, so the number of
candidate turns handed to the LLM selector is free to grow with the size of
memory. If it does grow roughly linearly, every draw gets more expensive and
slower the longer a session runs -- the draw prompt is dominated by the
candidate block.

``cluster_shortlist_cap = 8`` bounds the ROUTER's input, but not this: eight
clusters holding 40 turns each still yields 320 candidates.

What is measured
----------------
At increasing memory sizes, for each draw: how many turns are in the routed
clusters, how many survive the hybrid threshold into the selector prompt, and
how many prompt tokens that block costs. Run under two routing policies:

  all  : router selects every cluster shown (what the OLD store shows the real
         router doing 94.4% of the time, and what the default stub does)
  topk : router selects only the k best-matching clusters -- the selective
         behaviour we WANT, to see whether it removes the growth

Comparing the two says whether selective routing alone fixes the scaling, or
whether the uncapped turn shortlist is the real driver.

    python scripts/measure_scaling_risk.py --sizes 20 40 80 160 --topk 2
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

from syringe.llm.stub import StubRetrievalLLM        # noqa: E402
from syringe.utils.tokens import count_tokens        # noqa: E402

_CLUSTER_ID = re.compile(r"\[([\w-]+)\]")


class RouterPolicyLLM(StubRetrievalLLM):
    """Stub whose ROUTER can be made selective instead of recall-maximal."""

    def __init__(self, topk=None):
        super().__init__()
        self.topk = topk                 # None => select all (default stub)
        self.prompt_tokens = []          # (site, tokens)

    def generate(self, prompt, max_tokens=256):
        self.prompt_tokens.append((_site(prompt), count_tokens(prompt)))
        return super().generate(prompt, max_tokens)

    def generate_structured(self, prompt, schema, max_tokens=1024):
        self.prompt_tokens.append((_site(prompt), count_tokens(prompt)))
        out = super().generate_structured(prompt, schema, max_tokens)
        if self.topk and schema.__name__ == "_RouteDecision":
            # Keep only the first k clusters the prompt listed. The prompt renders
            # clusters in the order the shortlist ranked them, so "first k" is
            # "best k" -- a faithful stand-in for a router that commits.
            ids = _CLUSTER_ID.findall(prompt)[: self.topk]
            out.cluster_ids = ids
        return out


def _site(p):
    for name, needle in (("router", "A new user query arrived"),
                         ("selector1", "Within the relevant topic(s), pick"),
                         ("selector2", "You already selected some past turns"),
                         ("narrator", "You are assembling the context")):
        if needle in p:
            return name
    return "ingest"


def run(size, topk, queries, turns_all, budget, turn_cap=0):
    from syringe.core.config import SyringeConfig
    from syringe.core.graph import Syringe
    from syringe.core.messages import Message
    from syringe.embeddings import SentenceTransformerEmbeddingModel
    from syringe.protocols.research import ResearchProtocol

    embed = SentenceTransformerEmbeddingModel("models/bge-base-en-v1.5")
    llm = RouterPolicyLLM(topk=topk)
    cfg = SyringeConfig(context_budget=budget, generate_summaries=True,
                        turn_shortlist_cap=turn_cap)
    sg = Syringe(protocol=ResearchProtocol(), embedding_model=embed, config=cfg,
                 llm=llm, summary_llm=llm, reasoning_llm=llm, observe=False)
    for text, date in turns_all[:size]:
        sg.inject_messages([Message(role="user", content=text,
                                    metadata={"event_date": date} if date else {})])

    llm.prompt_tokens.clear()
    n_cluster_turns, n_shortlist, n_routed, draw_tok = [], [], [], []
    for q in queries:
        dose = sg.draw(q)
        tr = (dose.metadata or {}).get("cascade_trace") or {}
        rt = (dose.metadata or {}).get("route_trace")
        n_cluster_turns.append(len(tr.get("cluster_turn_ids") or []))
        n_shortlist.append(len(tr.get("shortlist_turn_ids") or []))
        n_routed.append(len(getattr(rt, "routed_clusters", []) or []))
        draw_tok.append(sum(t for s, t in llm.prompt_tokens if s != "ingest"))
        llm.prompt_tokens.clear()
    m = lambda x: sum(x) / max(1, len(x))            # noqa: E731
    return {"size": size, "topk": topk,
            "n_clusters": len(sg.clusters),
            "routed_clusters": round(m(n_routed), 2),
            "cluster_turns": round(m(n_cluster_turns), 1),
            "shortlist_turns": round(m(n_shortlist), 1),
            "draw_prompt_tokens": round(m(draw_tok))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[20, 40, 80, 160])
    ap.add_argument("--topk", type=int, default=2)
    ap.add_argument("--draws", type=int, default=6)
    ap.add_argument("--budget", type=int, default=3000)
    ap.add_argument("--turn-cap", type=int, default=0,
                    help="turn_shortlist_cap; 0 = threshold-only (current default)")
    args = ap.parse_args()

    data = json.load(open("data/convmem/locomo10.json"))
    conv = data[0]["conversation"]
    turns_all = []
    for k in sorted(x for x in conv if x.startswith("session_") and isinstance(conv[x], list)):
        date = conv.get(f"{k}_date_time")
        for t in conv[k]:
            if (t.get("text") or "").strip():
                turns_all.append((f"{t.get('speaker','user')}: {t['text'].strip()}", date))
    queries = [q["question"] for q in data[0].get("qa", [])][: args.draws]

    rows = []
    for policy in (None, args.topk):
        label = "all" if policy is None else f"top{policy}"
        print(f"\n=== routing policy: {label} ===", flush=True)
        print(f"{'mem':>5} {'clusters':>9} {'routed':>7} {'cand turns':>11} "
              f"{'shortlist':>10} {'draw tok':>9}")
        for s in args.sizes:
            r = run(s, policy, queries, turns_all, args.budget, args.turn_cap)
            r["policy"] = label
            rows.append(r)
            print(f"{r['size']:>5} {r['n_clusters']:>9} {r['routed_clusters']:>7.1f} "
                  f"{r['cluster_turns']:>11.1f} {r['shortlist_turns']:>10.1f} "
                  f"{r['draw_prompt_tokens']:>9}", flush=True)

    print("\n--- growth from smallest to largest memory ---")
    for label in ("all", f"top{args.topk}"):
        sel = [r for r in rows if r["policy"] == label]
        a, b = sel[0], sel[-1]
        mem_x = b["size"] / a["size"]
        print(f"{label:>6}: memory x{mem_x:.0f}  ->  shortlist "
              f"x{b['shortlist_turns']/max(1,a['shortlist_turns']):.1f}  "
              f"draw tokens x{b['draw_prompt_tokens']/max(1,a['draw_prompt_tokens']):.1f} "
              f"({a['draw_prompt_tokens']} -> {b['draw_prompt_tokens']})")

    os.makedirs("results/cost", exist_ok=True)
    json.dump(rows, open("results/cost/scaling_risk.json", "w"), indent=2)
    print("\nwrote results/cost/scaling_risk.json")


if __name__ == "__main__":
    main()
