"""Resumable Syringe-only probe for CORAL and LoCoMo.

Designed to be paused and resumed at ANY point without losing work:

  <run_dir>/manifest.json     run config + provider + git commit
  <run_dir>/graph_<sid>.json  serialized graph, rewritten every --graph-every
                              turns AND at the end of each session's ingest
  <run_dir>/ingest.jsonl      one line per ingested turn (id, cluster, date)
  <run_dir>/probes.jsonl      one line per scored probe, appended immediately
  <run_dir>/spend.json        cumulative API token/cost accounting

Resume rule: a session whose graph snapshot exists is NOT re-ingested, and a
probe whose ``probe_key`` is already in probes.jsonl is NOT re-run. So an
interrupt costs at most --graph-every turns of ingest and one probe.

    python scripts/run_syringe_probe.py --dataset coral  --run-dir results/probe/coral_v1
    python scripts/run_syringe_probe.py --dataset locomo --run-dir results/probe/locomo_v1
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(REPO, ".env"))
except Exception:
    pass

# USD per 1M tokens: (input, output). Cached input is billed lower still
# (nano $0.02, mini $0.08) and OpenAI caches prompt prefixes over ~1024 tokens
# automatically -- our cascade prompts repeat the cluster block verbatim across
# calls, so real spend tends to land BELOW these numbers. Pricing them at the
# uncached rate keeps the cap conservative.
PRICES = {
    "gpt-5.4-nano": (0.20, 1.25),
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-4o-mini":  (0.15, 0.60),
}


class BudgetExceeded(RuntimeError):
    pass


class Spend:
    """Token accounting read from the API's own ``usage``, persisted every flush
    so an abort still reports what was actually spent."""

    def __init__(self, path, model, cap):
        self.path, self.model, self.cap = path, model, cap
        self.tin = self.tout = self.calls = 0
        if os.path.exists(path):
            try:
                d = json.load(open(path))
                self.tin, self.tout, self.calls = d["in"], d["out"], d["calls"]
            except Exception:
                pass
        self.pin, self.pout = PRICES.get(model, (0.05, 0.40))

    @property
    def usd(self):
        return self.tin / 1e6 * self.pin + self.tout / 1e6 * self.pout

    def record(self, usage):
        if usage is None:
            return
        self.calls += 1
        self.tin += getattr(usage, "prompt_tokens", 0) or 0
        self.tout += getattr(usage, "completion_tokens", 0) or 0
        if self.cap and self.usd >= self.cap:
            self.flush()
            raise BudgetExceeded(f"${self.usd:.4f} >= cap ${self.cap:.2f}")

    def flush(self):
        json.dump({"calls": self.calls, "in": self.tin, "out": self.tout,
                   "usd": round(self.usd, 6), "model": self.model},
                  open(self.path, "w"), indent=2)

    def line(self):
        return f"[spend] {self.calls} calls  ${self.usd:.4f}"


SPEND: "Spend | None" = None


def _meter(llm):
    inner = llm.client

    class _W:
        def __init__(self, o):
            self._o = o

        def __getattr__(self, n):
            a = getattr(self._o, n)
            if callable(a) and n in ("create", "parse"):
                def f(*args, **kw):
                    r = a(*args, **kw)
                    if SPEND is not None:
                        SPEND.record(getattr(r, "usage", None))
                    return r
                return f
            if n in ("chat", "completions", "beta") or hasattr(a, "__dict__"):
                return _W(a)
            return a

    llm.client = _W(inner)
    return llm


def _jsonl_append(path, obj):
    with open(path, "a") as fh:
        fh.write(json.dumps(obj, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())          # survive a hard kill, not just a clean exit


def _jsonl_keys(path, key):
    if not os.path.exists(path):
        return set()
    out = set()
    for line in open(path):
        line = line.strip()
        if line:
            try:
                out.add(json.loads(line)[key])
            except Exception:
                pass
    return out


def _build_llms(args):
    if args.provider == "gguf":
        from syringe.llm import make_reasoning_llm, make_summary_llm
        os.environ["SYRINGE_LLM_PROVIDER"] = "gguf"
        return make_summary_llm(), make_reasoning_llm()
    from syringe.llm.openai import OpenAILLM
    os.environ["SYRINGE_LLM_PROVIDER"] = "openai"
    return _meter(OpenAILLM(model=args.model)), _meter(OpenAILLM(model=args.model))


def _embedder(args):
    if args.provider == "gguf":
        from syringe.embeddings import SentenceTransformerEmbeddingModel
        return SentenceTransformerEmbeddingModel("models/bge-base-en-v1.5")
    from syringe.embeddings import OpenAIEmbeddingModel
    return OpenAIEmbeddingModel()


def _config(args):
    from syringe.core.config import SyringeConfig, apply_env_ablation
    kw = dict(context_budget=args.budget)
    if args.dataset == "coral":
        # CORAL reads ONLY route_trace (resolved_query + query_entities +
        # cluster_entities) to form its BM25 query -- it never renders the dose.
        # Narrating it is a paid call whose output is discarded.
        kw["use_narrator"] = False
    return apply_env_ablation(SyringeConfig(**kw))


# --------------------------------------------------------------------------- #

def _new_graph(args, cfg, embed, summary_llm, reasoning_llm, label):
    from syringe.core.graph import Syringe
    from syringe.protocols.research import ResearchProtocol
    return Syringe(protocol=ResearchProtocol(), embedding_model=embed, config=cfg,
                   llm=reasoning_llm, summary_llm=summary_llm,
                   reasoning_llm=reasoning_llm, observe_label=label,
                   observe=args.observe)


def _save_graph(sg, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(sg.serialize(), fh, default=str)
    os.replace(tmp, path)              # atomic: never a half-written snapshot


def _load_graph(args, cfg, embed, summary_llm, reasoning_llm, path, label):
    from syringe.core.graph import Syringe
    from syringe.protocols.research import ResearchProtocol
    blob = json.load(open(path))
    sg = Syringe.deserialize(blob, protocol=ResearchProtocol(),
                             embedding_model=embed, config=cfg, llm=reasoning_llm)
    # deserialize() only accepts the base llm; restore the two tiers explicitly
    # or a resumed run silently retrieves on a different model than it ingested.
    sg.summary_llm, sg.reasoning_llm = summary_llm, reasoning_llm
    sg.retrieval_llm = reasoning_llm
    return sg


# ------------------------------- LoCoMo ------------------------------------ #

def run_locomo(args, cfg, embed, s_llm, r_llm):
    from syringe.core.messages import Message

    data = json.load(open(os.path.join(REPO, "data/convmem/locomo10.json")))
    done = _jsonl_keys(os.path.join(args.run_dir, "probes.jsonl"), "probe_key")

    for si in range(args.samples):
        sample = data[si]
        conv = sample["conversation"]
        lines, dia_to_turn = [], {}
        for k in sorted(x for x in conv if x.startswith("session_")
                        and isinstance(conv[x], list)):
            date = conv.get(f"{k}_date_time")
            for t in conv[k]:
                if (t.get("text") or "").strip():
                    lines.append((t.get("speaker", "user"), t["text"].strip(),
                                  date, t.get("dia_id")))
        lines = lines[: args.turns]

        gpath = os.path.join(args.run_dir, f"graph_s{si}.json")
        mpath = os.path.join(args.run_dir, f"diamap_s{si}.json")
        if os.path.exists(gpath) and os.path.exists(mpath):
            print(f"[s{si}] resuming from snapshot ({gpath})", flush=True)
            sg = _load_graph(args, cfg, embed, s_llm, r_llm, gpath, f"probe locomo s{si}")
            dia_to_turn = {k: int(v) for k, v in json.load(open(mpath)).items()}
        else:
            sg = _new_graph(args, cfg, embed, s_llm, r_llm, f"probe locomo s{si}")
            print(f"[s{si}] ingesting {len(lines)} turns", flush=True)
            for i, (spk, txt, date, dia) in enumerate(lines):
                meta = {"event_date": date} if date else {}
                t = sg.inject_messages([Message("user", f"{spk}: {txt}", metadata=meta)])
                if dia and t is not None:
                    dia_to_turn[dia] = t.turn_id
                _jsonl_append(os.path.join(args.run_dir, "ingest.jsonl"),
                              dict(sample=si, i=i, turn_id=getattr(t, "turn_id", None),
                                   dia_id=dia, cluster=getattr(t, "cluster_id", None),
                                   date=date))
                if (i + 1) % args.graph_every == 0:
                    _save_graph(sg, gpath)
                    json.dump(dia_to_turn, open(mpath, "w"))
                    SPEND and SPEND.flush()
                    print(f"  {i+1}/{len(lines)}  {SPEND.line() if SPEND else ''}",
                          flush=True)
            _save_graph(sg, gpath)
            json.dump(dia_to_turn, open(mpath, "w"))

        qas = [q for q in sample.get("qa", [])
               if any(e in dia_to_turn for e in (q.get("evidence") or []))]
        if args.categories:
            want = set(args.categories.split(","))
            qas = [q for q in qas if _cat(q) in want]
        qas = qas[: args.qa]
        print(f"[s{si}] {len(qas)} probes", flush=True)

        for qi, q in enumerate(qas):
            key = f"s{si}_q{qi}"
            if key in done:
                continue
            gold = [dia_to_turn[e] for e in (q.get("evidence") or []) if e in dia_to_turn]
            dose = sg.draw(q["question"])
            got = list(dose.referenced_turn_ids)
            rec = len(set(got) & set(gold)) / max(1, len(gold))
            rec_prec = len(set(got) & set(gold)) / max(1, len(got))
            _jsonl_append(os.path.join(args.run_dir, "probes.jsonl"), dict(
                probe_key=key, dataset="locomo", sample=si, category=_cat(q),
                question=q["question"], gold_answer=q.get("answer"),
                gold_evidence=q.get("evidence"), gold_turns=gold,
                dose_turns=got, recall=rec, precision=rec_prec,
                tokens=dose.total_tokens,
                narrator_summary=dose.sections.get("session_overview", ""),
                dose_text=dose.to_string(),
                cascade_trace=(dose.metadata or {}).get("cascade_trace"),
                routed_clusters=[c for c in getattr(
                    (dose.metadata or {}).get("route_trace"), "routed_clusters", [])],
            ))
            print(f"  [{_cat(q):10s}] r={rec:.2f} p={rec_prec:.2f} tok={dose.total_tokens:4d} "
                  f"| {q['question'][:55]}", flush=True)
            SPEND and SPEND.flush()


def _cat(q):
    return {1: "multi_hop", 2: "temporal", 3: "open_domain",
            4: "single_hop", 5: "adversarial"}.get(q.get("category"), str(q.get("category")))


# -------------------------------- CORAL ------------------------------------ #

def run_coral(args, cfg, embed, s_llm, r_llm):
    from syringe.eval.coral.loader import (interleave_sessions, load_coral,
                                            load_corpus)
    from syringe.eval.coral.runner import BM25Index

    data_dir = os.path.join(REPO, "data/coral")
    print("building/loading BM25 index...", flush=True)
    index = BM25Index(load_corpus(data_dir),
                      cache_path=os.path.join(data_dir, "bm25_index.pkl"))
    base = load_coral(data_dir)
    sessions = (interleave_sessions(base, group_size=args.group_size, seed=args.seed)
                if args.group_size > 1 else base)
    sessions = sessions[: args.samples]
    print(f"{len(sessions)} sessions | "
          f"{sum(len(s.turns) for s in sessions)} turns | "
          f"{sum(1 for s in sessions for t in s.turns if t.gold_pids)} gold-scored",
          flush=True)
    done = _jsonl_keys(os.path.join(args.run_dir, "probes.jsonl"), "probe_key")

    for si, sess in enumerate(sessions):
        gpath = os.path.join(args.run_dir, f"graph_s{si}.json")
        gold_turns = [t for t in sess.turns if t.gold_pids]
        # CORAL interleaves ingest and probing: a turn is scored, THEN recorded.
        # So the graph snapshot must be keyed to how far through the session we
        # got, which probes.jsonl already tells us.
        start = len([k for k in done if k.startswith(f"s{si}_")])
        if start and os.path.exists(gpath):
            print(f"[s{si}] resuming at probe {start} from {gpath}", flush=True)
            sg = _load_graph(args, cfg, embed, s_llm, r_llm, gpath, f"probe coral s{si}")
        else:
            sg = _new_graph(args, cfg, embed, s_llm, r_llm, f"probe coral s{si}")
            start = 0

        scored = 0
        for turn in sess.turns:
            if turn.gold_pids:
                key = f"s{si}_t{turn.turn_id}"
                if key not in done:
                    dose = sg.draw(turn.question)
                    rt = (dose.metadata or {}).get("route_trace")
                    resolved = (getattr(rt, "resolved_query", None) or turn.question).strip()
                    parts = [resolved,
                             *(getattr(rt, "query_entities", []) or []),
                             *(getattr(rt, "cluster_entities", []) or [])]
                    q = " ".join(p for p in parts if p).strip()
                    top = index.search(q, k=20)
                    gold = set(turn.gold_pids)
                    rank = next((i + 1 for i, p in enumerate(top) if p in gold), None)
                    _jsonl_append(os.path.join(args.run_dir, "probes.jsonl"), dict(
                        probe_key=key, dataset="coral", sample=si,
                        sample_id=turn.sample_id, session=sess.session_id,
                        question=turn.question, resolved_query=resolved,
                        query_entities=list(getattr(rt, "query_entities", []) or []),
                        cluster_entities=list(getattr(rt, "cluster_entities", []) or []),
                        bm25_query=q, gold_pids=sorted(gold), top20=top,
                        rank=rank,
                        recall_at={k: len(gold & set(top[:k])) / len(gold)
                                   for k in (5, 10, 20)},
                        gold_rewrite=turn.gold_rewrite,
                        routed_clusters=list(getattr(rt, "routed_clusters", []) or []),
                        cascade_trace=(dose.metadata or {}).get("cascade_trace"),
                        tokens=dose.total_tokens,
                    ))
                    scored += 1
                    if scored % 5 == 0:
                        _save_graph(sg, gpath)
                        SPEND and SPEND.flush()
                        print(f"  [s{si}] scored {scored}  "
                              f"{SPEND.line() if SPEND else ''}", flush=True)
            sg.inject(turn.question, agent_response=turn.response)
        _save_graph(sg, gpath)
        print(f"[s{si}] done, {scored} newly scored", flush=True)


# --------------------------------------------------------------------------- #

def main():
    global SPEND
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["coral", "locomo"])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--provider", default="openai", choices=["openai", "gguf"])
    ap.add_argument("--model", default="gpt-5.4-nano")
    ap.add_argument("--budget", type=int, default=3000, help="context budget, tokens")
    ap.add_argument("--cap-usd", type=float, default=1.50, help="hard spend cap")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--turns", type=int, default=60, help="locomo: turns per sample")
    ap.add_argument("--qa", type=int, default=15, help="locomo: probes per sample")
    ap.add_argument("--categories", default="", help="locomo: e.g. multi_hop,temporal")
    ap.add_argument("--group-size", type=int, default=4, help="coral: interleave width")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--graph-every", type=int, default=10)
    ap.add_argument("--observe", action="store_true", default=True)
    args = ap.parse_args()

    os.makedirs(args.run_dir, exist_ok=True)
    if args.provider == "openai":
        SPEND = Spend(os.path.join(args.run_dir, "spend.json"), args.model, args.cap_usd)

    cfg = _config(args)
    import dataclasses
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                         cwd=REPO, text=True).strip()
    except Exception:
        commit = "?"
    json.dump({"args": vars(args), "git_commit": commit,
               "config": {f.name: getattr(cfg, f.name)
                          for f in dataclasses.fields(cfg)}},
              open(os.path.join(args.run_dir, "manifest.json"), "w"),
              indent=2, default=str)

    embed = _embedder(args)
    s_llm, r_llm = _build_llms(args)
    t0 = time.time()
    try:
        (run_coral if args.dataset == "coral" else run_locomo)(
            args, cfg, embed, s_llm, r_llm)
        status = "ok"
    except BudgetExceeded as e:
        status = f"PAUSED (budget): {e}"
    except KeyboardInterrupt:
        status = "PAUSED (interrupt)"
    finally:
        if SPEND:
            SPEND.flush()
        print(f"\n=== {args.dataset}: {status} in {time.time()-t0:.0f}s ===")
        if SPEND:
            print(SPEND.line())
        print(f"resume with the SAME command; finished work is skipped.")


if __name__ == "__main__":
    main()
