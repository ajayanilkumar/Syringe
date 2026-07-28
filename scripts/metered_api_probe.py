"""Metered API probe: run Syringe on the WORST cases of each benchmark, under a
hard dollar cap.

Every OpenAI response's ``usage`` is read and priced. When cumulative spend
crosses --budget the next call raises BudgetExceeded, which aborts the run --
the cap is ENFORCED, not estimated. Spend is checkpointed to disk after each
stage so an abort still tells you what was used.

    .venv/bin/python scripts/metered_api_probe.py --stage locomo --budget 1.00
"""
from __future__ import annotations

import argparse
import json
import os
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
SPEND_FILE = os.path.join(REPO, "results", "api_probe", "spend.json")


class BudgetExceeded(RuntimeError):
    pass


class Meter:
    def __init__(self, budget_usd: float, model: str):
        self.budget = budget_usd
        self.model = model
        self.pin, self.pout = PRICES.get(model, (0.05, 0.40))
        self.tin = self.tout = self.calls = 0
        self.by_stage = {}
        self.stage = "?"

    @property
    def usd(self):
        return self.tin / 1e6 * self.pin + self.tout / 1e6 * self.pout

    def record(self, usage):
        if usage is None:
            return
        self.calls += 1
        self.tin += getattr(usage, "prompt_tokens", 0) or 0
        self.tout += getattr(usage, "completion_tokens", 0) or 0
        st = self.by_stage.setdefault(self.stage, {"calls": 0, "in": 0, "out": 0})
        st["calls"] += 1
        st["in"] += getattr(usage, "prompt_tokens", 0) or 0
        st["out"] += getattr(usage, "completion_tokens", 0) or 0
        if self.usd >= self.budget:
            raise BudgetExceeded(
                f"spent ${self.usd:.4f} >= cap ${self.budget:.2f} "
                f"after {self.calls} calls")

    def report(self):
        print(f"\n  [meter] {self.calls} calls | in {self.tin:,} out {self.tout:,} "
              f"| ${self.usd:.4f} of ${self.budget:.2f}", flush=True)

    def save(self):
        os.makedirs(os.path.dirname(SPEND_FILE), exist_ok=True)
        prev = {}
        if os.path.exists(SPEND_FILE):
            try:
                prev = json.load(open(SPEND_FILE))
            except Exception:
                prev = {}
        prev.setdefault("stages", {}).update(
            {k: {**v, "usd": v["in"] / 1e6 * self.pin + v["out"] / 1e6 * self.pout}
             for k, v in self.by_stage.items()})
        prev["cumulative_usd"] = sum(s["usd"] for s in prev["stages"].values())
        prev["model"] = self.model
        json.dump(prev, open(SPEND_FILE, "w"), indent=2)
        return prev


METER: "Meter | None" = None


def meter_client(llm):
    """Wrap the raw OpenAI client so every response's usage is recorded."""
    client = llm.client

    class _Wrap:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            attr = getattr(self._inner, name)
            if callable(attr) and name in ("create", "parse"):
                def wrapped(*a, **kw):
                    resp = attr(*a, **kw)
                    if METER is not None:
                        METER.record(getattr(resp, "usage", None))
                    return resp
                return wrapped
            if hasattr(attr, "__dict__") or name in ("chat", "completions", "beta"):
                return _Wrap(attr)
            return attr

    llm.client = _Wrap(client)
    return llm


def build(model):
    from syringe.llm.openai import OpenAILLM
    return meter_client(OpenAILLM(model=model))


# --------------------------------------------------------------------------- #

def stage_locomo(args):
    """Worst LoCoMo categories: multi_hop (recall 0.167, reward 0.000) and
    temporal (recall 0.667, reward 0.000). Probe ONLY those."""
    from syringe.core.config import SyringeConfig
    from syringe.core.graph import Syringe
    from syringe.core.messages import Message
    from syringe.embeddings import SentenceTransformerEmbeddingModel
    from syringe.protocols.research import ResearchProtocol

    llm = build(args.model)
    embed = SentenceTransformerEmbeddingModel("models/bge-base-en-v1.5")
    data = json.load(open(os.path.join(REPO, "data/convmem/locomo10.json")))
    sample = data[0]
    conv = sample["conversation"]

    lines = []
    for key in sorted(k for k in conv if k.startswith("session_") and isinstance(conv[k], list)):
        date = conv.get(f"{key}_date_time")
        for t in conv[key]:
            if (t.get("text") or "").strip():
                lines.append((t.get("speaker", "user"), t["text"].strip(), date,
                              t.get("dia_id")))
    lines = lines[: args.turns]

    sg = Syringe(ResearchProtocol(), embed, SyringeConfig(context_budget=3000),
                 llm=llm, summary_llm=llm, reasoning_llm=llm,
                 observe_label="apiprobe locomo", observe=True)
    dia_to_turn = {}
    print(f"[locomo] ingesting {len(lines)} turns on {args.model}...", flush=True)
    for i, (spk, txt, date, dia) in enumerate(lines):
        meta = {"event_date": date} if date else {}
        t = sg.inject_messages([Message("user", f"{spk}: {txt}", metadata=meta)])
        if dia and t is not None:
            dia_to_turn[dia] = t.turn_id
        if (i + 1) % 10 == 0:
            METER.report()

    WORST = {"multi_hop", "temporal"}
    qas = [q for q in sample.get("qa", [])
           if _cat(q) in WORST and any(e in dia_to_turn for e in (q.get("evidence") or []))]
    qas = qas[: args.qa]
    print(f"\n[locomo] {len(qas)} probes in {sorted(WORST)}\n", flush=True)

    out = []
    for q in qas:
        gold = [dia_to_turn[e] for e in (q.get("evidence") or []) if e in dia_to_turn]
        dose = sg.draw(q["question"])
        got = set(dose.referenced_turn_ids)
        rec = len(got & set(gold)) / max(1, len(gold))
        out.append(dict(category=_cat(q), question=q["question"],
                        gold_answer=str(q.get("answer")), gold_turns=gold,
                        dose_turns=sorted(got), recall=rec,
                        tokens=dose.total_tokens,
                        summary=dose.sections.get("session_overview", "")))
        print(f"  [{_cat(q):10s}] recall={rec:.2f} tok={dose.total_tokens:4d} "
              f"| {q['question'][:60]}")
        print(f"      gold={q.get('answer')}")
        print(f"      narrator: {out[-1]['summary'][:220]}\n", flush=True)
    return out


def _cat(q):
    c = q.get("category")
    names = {1: "multi_hop", 2: "temporal", 3: "open_domain",
             4: "single_hop", 5: "adversarial"}
    return names.get(c, str(c))


def _patch_all_openai():
    """Meter EVERY OpenAILLM the process creates, so a stage can drive the real
    benchmark runner (which builds its own clients) and still be capped."""
    from syringe.llm import openai as oa
    orig = oa.OpenAILLM.__init__

    def patched(self, *a, **kw):
        orig(self, *a, **kw)
        meter_client(self)

    oa.OpenAILLM.__init__ = patched


def _run_script(path, argv):
    import runpy
    _patch_all_openai()
    old = sys.argv
    sys.argv = [path] + [str(x) for x in argv]
    try:
        runpy.run_path(os.path.join(REPO, path), run_name="__main__")
    finally:
        sys.argv = old
    return []


def stage_coral(args):
    """CORAL G4 -- the interference condition. Recomputed correctly from the
    published details Syringe scores 0.401 there against gold_rewrite's 0.543,
    its worst standing on any benchmark."""
    return _run_script("scripts/run_coral.py", [
        "--provider", "openai", "--observe",
        "--conditions", "syringe,gold_rewrite,raw",
        "--sessions", args.sessions, "--group-size", "4",
        "--out", "results/api_probe/coral_g4.json"])


def stage_cosql(args):
    """CoSQL-long. Local holdout: callback recall 0.125 vs full_history 1.0, and
    accuracy WORST of three conditions. One long session."""
    return _run_script("scripts/run_cosql.py", [
        "--provider", "openai", "--observe", "--mode", "long",
        "--tasks", "1", "--model", args.model,
        "--conditions", "syringe,full_history"])


def stage_tau2(args):
    """One tau2 task."""
    # run_tau2 has no --provider: it reads SYRINGE_LLM_PROVIDER (set in main)
    # and takes explicit agent/user models.
    return _run_script("scripts/run_tau2.py", [
        "--tasks", "1", "--conditions", "syringe", "--observe",
        "--agent-model", args.model, "--user-model", args.model])


STAGES = {"locomo": stage_locomo, "coral": stage_coral,
          "cosql": stage_cosql, "tau2": stage_tau2}


def main():
    global METER
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=sorted(STAGES))
    ap.add_argument("--budget", type=float, default=0.75, help="hard cap, USD")
    ap.add_argument("--model", default="gpt-5.4-nano")
    ap.add_argument("--turns", type=int, default=60)
    ap.add_argument("--qa", type=int, default=8)
    ap.add_argument("--sessions", type=int, default=2)
    args = ap.parse_args()

    rows, status = [], "ok"
    METER = Meter(args.budget, args.model)
    METER.stage = args.stage
    os.environ["SYRINGE_LLM_PROVIDER"] = "openai"
    t0 = time.time()
    try:
        rows = STAGES[args.stage](args)
        status = "ok"
    except BudgetExceeded as e:
        status = f"ABORTED (budget): {e}"
        print(f"\n!! {e}", flush=True)
    except SystemExit as e:
        status = f"runner exited with code {e.code}"
    except Exception as e:
        status = f"FAILED: {type(e).__name__}: {e}"
        import traceback; traceback.print_exc()
    finally:
        METER.report()
        spend = METER.save()
        d = os.path.join(REPO, "results", "api_probe")
        os.makedirs(d, exist_ok=True)
        json.dump({"status": status, "rows": rows},
                  open(os.path.join(d, f"{args.stage}.json"), "w"), indent=2)
        print(f"\n=== {args.stage}: {status} in {time.time()-t0:.0f}s ===")
        print(f"cumulative across all stages: ${spend['cumulative_usd']:.4f}")


if __name__ == "__main__":
    main()
