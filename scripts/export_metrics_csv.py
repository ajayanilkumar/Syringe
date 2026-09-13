"""Dump every condition x benchmark metric to CSV.

    python scripts/export_metrics_csv.py        -> paper/metrics_csv/

Three levels, one CSV each, plus a wide join:

  accuracy_level.csv   what the system got right
  token_level.csv      what it spent to get there
  memory_level.csv     what was in the context, and whether it was the right thing
  all_metrics_wide.csv one row per (condition, benchmark), every column

Everything is recomputed from per-unit records -- per_qa, details, simulations,
observability spans -- never from a stored aggregate, so a runner-side
aggregation bug cannot propagate here.

Blank cells are deliberate: they mark a metric that does not EXIST for that
benchmark (no gold evidence labels outside LoCoMo, no SQL outside CoSQL), not a
value that failed to compute. Coverage is documented in coverage_notes.csv.

DB safety: both observability DBs are opened `mode=ro`. Opening them through
the normal store triggers an additive migration that WRITES to the file.
"""
from __future__ import annotations

import csv
import json
import os
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from statistics import mean

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "paper", "figures"))

from _memory_extract import DB_OLD, DB_NEW, load_exchanges, count_tokens  # noqa: E402

PFR = os.path.join(ROOT, "paper_final_results")
OUT = os.path.join(ROOT, "paper", "metrics_csv")

CONDITIONS = ["syringe", "mem0", "zep", "amem", "langmem", "llamaindex",
              "resum", "sliding_window_k3", "recent_history", "full_history"]
_COND_RE = [(c, re.compile(r"\b" + re.escape(c) + r"\b"))
            for c in sorted(CONDITIONS, key=len, reverse=True)]

# The observability capture tags benchmarks by its own names.
DB_BENCH = {"cosql": "CoSQL-Long", "convmem": "LoCoMo"}


def load_multi(path):
    dec, s, i, out = json.JSONDecoder(), open(path).read(), 0, []
    while i < len(s):
        while i < len(s) and s[i] in " \n\t\r":
            i += 1
        if i >= len(s):
            break
        o, i = dec.raw_decode(s, i)
        out.append(o)
    return out


def cond_of_file(fn):
    stem = os.path.basename(fn).rsplit(".", 1)[0]
    return "syringe" if "syringe" in stem else stem.replace("baseline_", "")


def cond_of_label(label):
    """Baselines are tagged in the session label; Syringe's runs are not."""
    low = (label or "").lower()
    for cond, rx in _COND_RE:
        if rx.search(low):
            return cond
    if low.startswith(("cosql ", "tau2 ", "coral ", "convmem ")):
        return "syringe"
    return None


def strict_reward(ri):
    """Product of reward_breakdown. tau2's own top-level `reward` credits
    escalation to a human agent as success, so it is not used."""
    rb = (ri.get("reward_breakdown") if isinstance(ri, dict) else None) or {}
    if not rb:
        return 0.0
    v = 1.0
    for x in rb.values():
        if isinstance(x, (int, float)):
            v *= x
    return v


# ==========================================================================
# ACCURACY LEVEL
# ==========================================================================
def accuracy_level():
    rows = []

    # ---- CoSQL-Long -------------------------------------------------------
    for f in sorted(os.listdir(os.path.join(PFR, "cosql_long"))):
        if not f.endswith(".jsonl"):
            continue
        recs = [r for r in load_multi(os.path.join(PFR, "cosql_long", f))
                if not r.get("error")]
        acc = [r["metrics"].get("accuracy") or 0.0 for r in recs]
        rows.append({
            "condition": cond_of_file(f), "benchmark": "CoSQL-Long",
            "primary_metric": "execution accuracy", "primary_value": mean(acc),
            "n_units": len(acc), "unit": "dialogue",
            # Not turns-per-dialogue: that is a property of the dataset and
            # identical across conditions. Callback recall@k is per-condition.
            "secondary_metric": "callback recall@k",
            "secondary_value": mean(r["metrics"].get("callback_recall_at_k") or 0.0
                                    for r in recs),
        })

    # ---- LoCoMo N=1 -------------------------------------------------------
    for f in sorted(os.listdir(os.path.join(PFR, "locomo_n1"))):
        if not f.endswith(".json"):
            continue
        pq = load_multi(os.path.join(PFR, "locomo_n1", f))[0]["metrics"]["per_qa"]
        rows.append({
            "condition": cond_of_file(f), "benchmark": "LoCoMo",
            "primary_metric": "token F1", "primary_value": mean(q.get("f1") or 0.0 for q in pq),
            "n_units": len(pq), "unit": "QA pair",
            "secondary_metric": "LLM judge accuracy",
            "secondary_value": mean(q.get("judge") or 0.0 for q in pq),
        })

    # ---- tau2 telecom -----------------------------------------------------
    for f in sorted(os.listdir(os.path.join(PFR, "tau2"))):
        if not f.endswith(".json"):
            continue
        sims = json.load(open(os.path.join(PFR, "tau2", f)))["simulations"]
        # A sim with no reward_breakdown could not be scored -> counts as a
        # FAILURE, not as absent; dropping it would shrink that denominator
        # and silently flatter that condition.
        r = [strict_reward(s.get("reward_info") or {}) for s in sims]
        env = [a.get("reward") or 0
               for s in sims
               for a in ((s.get("reward_info") or {}).get("env_assertions") or [])]
        rows.append({
            "condition": cond_of_file(f), "benchmark": "tau2",
            "primary_metric": "strict pass@1",
            "primary_value": sum(1 for x in r if x >= 1.0) / len(r),
            "n_units": len(r), "unit": "task",
            "secondary_metric": "env assertions satisfied (graded)",
            "secondary_value": mean(env) if env else 0.0,
        })

    # ---- CORAL G1 ---------------------------------------------------------
    for c in json.load(open(os.path.join(PFR, "coral_g1",
                                         "coral_g1_v1_all_conditions.json"))):
        det = [d for d in c["details"] if d.get("gold")]
        if not det or c["condition"] not in CONDITIONS:
            continue

        def rat(k):
            return mean(len(set(map(str, d["gold"])) &
                            set(str(t) for t in (d.get("top10") or [])[:k]))
                        / len(d["gold"]) for d in det)

        rows.append({
            "condition": c["condition"], "benchmark": "CORAL",
            "primary_metric": "MRR",
            "primary_value": mean((1.0 / d["rank"]) if d.get("rank") else 0.0
                                  for d in det),
            "n_units": len(det), "unit": "retrieval draw",
            "secondary_metric": "recall@5", "secondary_value": rat(5),
        })
    return rows


# ==========================================================================
# TOKEN LEVEL
# ==========================================================================
def token_level():
    """Two different things are measured, and the column names say which.

    context_tokens_per_turn = the injected MEMORY BLOCK alone, isolated from
    the rendered prompt. Available on CoSQL and LoCoMo.

    prompt_tokens_per_call  = the WHOLE prompt as billed. Available on tau2
    from message.usage. It is not comparable to the memory-block figure --
    tau2's ~15k-char policy preamble is included and dominates it.
    """
    rows = defaultdict(dict)

    # ---- CoSQL + LoCoMo: isolated memory block ----------------------------
    tok, n = Counter(), Counter()
    for db in (DB_OLD, DB_NEW):
        is_new = db == DB_NEW
        for r in load_exchanges(db):
            # Syringe from the reported run's capture, baselines from the other.
            if (r["condition"] == "syringe") != is_new:
                continue
            b = DB_BENCH.get(r["benchmark"])
            if not b:
                continue
            tok[(b, r["condition"])] += count_tokens(r["memory_text"])
            n[(b, r["condition"])] += 1
    for (b, c), total in tok.items():
        rows[(c, b)].update({
            "context_tokens_per_turn": total / n[(b, c)],
            "n_observations": n[(b, c)],
        })

    # ---- CoSQL: the runner's own prompt-token record ----------------------
    for f in sorted(os.listdir(os.path.join(PFR, "cosql_long"))):
        if not f.endswith(".jsonl"):
            continue
        recs = [r for r in load_multi(os.path.join(PFR, "cosql_long", f))
                if not r.get("error")]
        rows[(cond_of_file(f), "CoSQL-Long")]["prompt_tokens_per_call"] = \
            mean(r["metrics"].get("avg_prompt_tokens") or 0 for r in recs)

    # ---- LoCoMo: same, from per_qa ---------------------------------------
    for f in sorted(os.listdir(os.path.join(PFR, "locomo_n1"))):
        if not f.endswith(".json"):
            continue
        pq = load_multi(os.path.join(PFR, "locomo_n1", f))[0]["metrics"]["per_qa"]
        rows[(cond_of_file(f), "LoCoMo")]["prompt_tokens_per_call"] = \
            mean(q.get("prompt_tokens") or 0 for q in pq)

    # ---- tau2: real usage on each message --------------------------------
    for f in sorted(os.listdir(os.path.join(PFR, "tau2"))):
        if not f.endswith(".json"):
            continue
        sims = json.load(open(os.path.join(PFR, "tau2", f)))["simulations"]
        pt = [m["usage"]["prompt_tokens"]
              for s in sims for m in (s.get("messages") or [])
              if (m.get("usage") or {}).get("prompt_tokens")]
        ct = [m["usage"].get("completion_tokens", 0)
              for s in sims for m in (s.get("messages") or [])
              if (m.get("usage") or {}).get("prompt_tokens")]
        cost = sum((s.get("agent_cost") or 0) + (s.get("user_cost") or 0)
                   for s in sims)
        rows[(cond_of_file(f), "tau2")].update({
            "prompt_tokens_per_call": mean(pt) if pt else "",
            "completion_tokens_per_call": mean(ct) if ct else "",
            "n_observations": len(pt),
            "measured_usd_total": cost,
        })

    out = []
    for (c, b), v in sorted(rows.items()):
        out.append({"condition": c, "benchmark": b, **v})
    return out


# ==========================================================================
# MEMORY LEVEL
# ==========================================================================
def memory_level():
    """What was actually in the context, and whether it was the right thing."""
    rows = defaultdict(dict)

    # ---- LoCoMo: gold evidence, measured against ground-truth labels ------
    for f in sorted(os.listdir(os.path.join(PFR, "locomo_n1"))):
        if not f.endswith(".json"):
            continue
        c = cond_of_file(f)
        pq = load_multi(os.path.join(PFR, "locomo_n1", f))[0]["metrics"]["per_qa"]
        retrieved = mean(len(q.get("retrieved_evidence_ids") or []) for q in pq)
        hits = mean(len(set(q.get("gold_evidence_ids") or []) &
                        set(q.get("retrieved_evidence_ids") or [])) for q in pq)
        prec = [len(set(q.get("gold_evidence_ids") or []) &
                    set(q.get("retrieved_evidence_ids") or [])) / len(q["retrieved_evidence_ids"])
                for q in pq if q.get("retrieved_evidence_ids")]
        rows[(c, "LoCoMo")].update({
            "retrieved_ids_per_query": retrieved,
            "gold_evidence_delivered": hits,
            "gold_evidence_recall": mean(q["recall_at_k"] for q in pq
                                         if q.get("recall_at_k") is not None),
            "evidence_precision": mean(prec) if prec else 0.0,
            # Turn-indexed = the store exposes turn ids at all. mem0/zep/resum
            # do not, so their evidence numbers are 0 by construction rather
            # than by failing to retrieve.
            "turn_indexed": retrieved > 0,
        })

    # ---- CORAL: same idea, from the retrieval ranking ---------------------
    for c in json.load(open(os.path.join(PFR, "coral_g1",
                                         "coral_g1_v1_all_conditions.json"))):
        det = [d for d in c["details"] if d.get("gold")]
        if not det or c["condition"] not in CONDITIONS:
            continue
        rows[(c["condition"], "CORAL")].update({
            "retrieved_ids_per_query": mean(len(d.get("top10") or []) for d in det),
            "gold_evidence_delivered": mean(
                len(set(map(str, d["gold"])) & set(str(t) for t in (d.get("top10") or [])))
                for d in det),
            "gold_evidence_recall": mean(
                len(set(map(str, d["gold"])) & set(str(t) for t in (d.get("top10") or [])))
                / len(d["gold"]) for d in det),
            "turn_indexed": True,
        })

    # ---- CoSQL: do the values the model wrote appear in its own context? --
    # A quoted SQL literal the model emits but was never shown is a value the
    # memory failed to preserve -- a silently wrong query, not a crash.
    RX = re.compile(r"'([^']{1,60})'")
    tot, unsup = Counter(), Counter()
    for db in (DB_OLD, DB_NEW):
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        labels = {s: (l or "") for s, l in
                  con.execute("select session_id, label from sessions")}
        is_new = db == DB_NEW
        for sid, raw in con.execute(
                "select session_id, fields from spans "
                "where name='agent_exchange' and fields is not null"):
            try:
                d = json.loads(raw)
            except Exception:
                continue
            if (d.get("benchmark") or "") != "cosql":
                continue
            c = cond_of_label(labels.get(sid, ""))
            if c is None or (c == "syringe") != is_new:
                continue
            ctx = d.get("payload_input") or ""
            for m in RX.finditer(d.get("payload_output") or ""):
                v = m.group(1)
                # Bare numbers match by coincidence in almost any context.
                if not v.strip() or v.strip().isdigit():
                    continue
                tot[c] += 1
                if v not in ctx:
                    unsup[c] += 1
        con.close()
    for c in tot:
        rows[(c, "CoSQL-Long")].update({
            "sql_literals_emitted": tot[c],
            "sql_literals_unsupported": unsup[c],
            "sql_literals_unsupported_pct": 100.0 * unsup[c] / tot[c],
        })

    out = []
    for (c, b), v in sorted(rows.items()):
        out.append({"condition": c, "benchmark": b, **v})
    return out


# ==========================================================================
# LoCoMo per-category
# ==========================================================================
def locomo_by_category():
    """LoCoMo F1 / judge broken out by question type.

    The five types stress different things -- adversarial rewards ABSTAINING,
    multi_hop needs evidence from several turns -- so a single mean hides where
    a memory system actually differs.
    """
    rows = []
    for f in sorted(os.listdir(os.path.join(PFR, "locomo_n1"))):
        if not f.endswith(".json"):
            continue
        cond = cond_of_file(f)
        pq = load_multi(os.path.join(PFR, "locomo_n1", f))[0]["metrics"]["per_qa"]
        by = defaultdict(list)
        for q in pq:
            by[q.get("category") or "unknown"].append(q)
        for cat, qs in sorted(by.items()):
            rec = [q["recall_at_k"] for q in qs if q.get("recall_at_k") is not None]
            rows.append({
                "condition": cond, "benchmark": "LoCoMo", "category": cat,
                "n_qa": len(qs),
                "f1": mean(q.get("f1") or 0.0 for q in qs),
                "judge": mean(q.get("judge") or 0.0 for q in qs),
                "recall_at_k": mean(rec) if rec else "",
                "prompt_tokens": mean(q.get("prompt_tokens") or 0 for q in qs),
            })
    return rows


def write_csv(path, rows, order=None):
    if not rows:
        return
    cols = list(order or [])
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda x: (x["benchmark"], x["condition"] != "syringe",
                                             x["condition"])):
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v)
                        for k, v in r.items()})
    print(f"  {os.path.basename(path):<26} {len(rows):>3} rows")


def main():
    os.makedirs(OUT, exist_ok=True)
    print(f"writing {OUT}\n")

    acc, tok, mem = accuracy_level(), token_level(), memory_level()
    cat = locomo_by_category()

    write_csv(os.path.join(OUT, "accuracy_level.csv"), acc,
              ["condition", "benchmark", "primary_metric", "primary_value",
               "secondary_metric", "secondary_value", "n_units", "unit"])
    write_csv(os.path.join(OUT, "token_level.csv"), tok,
              ["condition", "benchmark", "context_tokens_per_turn",
               "prompt_tokens_per_call", "completion_tokens_per_call",
               "n_observations", "measured_usd_total"])
    write_csv(os.path.join(OUT, "memory_level.csv"), mem,
              ["condition", "benchmark", "retrieved_ids_per_query",
               "gold_evidence_delivered", "gold_evidence_recall",
               "evidence_precision", "turn_indexed",
               "sql_literals_emitted", "sql_literals_unsupported",
               "sql_literals_unsupported_pct"])

    write_csv(os.path.join(OUT, "locomo_by_category.csv"), cat,
              ["condition", "benchmark", "category", "n_qa", "f1", "judge",
               "recall_at_k", "prompt_tokens"])

    # ---- wide join --------------------------------------------------------
    wide = {}
    for r in acc:
        wide[(r["condition"], r["benchmark"])] = {
            "condition": r["condition"], "benchmark": r["benchmark"],
            "n_units": r["n_units"], "unit": r["unit"],
            "primary_metric": r["primary_metric"], "primary_value": r["primary_value"],
            "secondary_metric": r["secondary_metric"],
            "secondary_value": r["secondary_value"]}
    for r in tok + mem:
        wide.setdefault((r["condition"], r["benchmark"]),
                        {"condition": r["condition"], "benchmark": r["benchmark"]})
        wide[(r["condition"], r["benchmark"])].update(
            {k: v for k, v in r.items() if k not in ("condition", "benchmark")})

    # Derived: the efficiency ratio the figures use.
    for v in wide.values():
        ct = v.get("context_tokens_per_turn")
        pv = v.get("primary_value")
        if ct and pv is not None:
            v["score_per_1k_context_tokens"] = pv / (ct / 1000.0)
        gd = v.get("gold_evidence_delivered")
        if ct and gd is not None:
            v["gold_evidence_per_1k_context_tokens"] = gd / (ct / 1000.0)

    write_csv(os.path.join(OUT, "all_metrics_wide.csv"), list(wide.values()),
              ["condition", "benchmark", "primary_metric", "primary_value",
               "secondary_metric", "secondary_value",
               "context_tokens_per_turn", "prompt_tokens_per_call",
               "score_per_1k_context_tokens", "gold_evidence_per_1k_context_tokens",
               "retrieved_ids_per_query", "gold_evidence_delivered",
               "gold_evidence_recall", "evidence_precision", "turn_indexed",
               "sql_literals_emitted", "sql_literals_unsupported",
               "sql_literals_unsupported_pct", "n_units", "unit",
               "n_observations", "measured_usd_total"])

    # ---- coverage: why cells are blank ------------------------------------
    notes = [
        {"metric": "context_tokens_per_turn", "available_on": "CoSQL-Long, LoCoMo",
         "why_not_elsewhere": "tau2 renders memory into message history and its captured "
                              "prompts are truncated at 20001 chars with no delimiter; "
                              "CORAL agent_exchange payloads are 75-char retrieval stubs. "
                              "Neither exposes a separable memory block."},
        {"metric": "prompt_tokens_per_call", "available_on": "CoSQL-Long, LoCoMo, tau2",
         "why_not_elsewhere": "CORAL is retrieval-only; there is no generation call. NOTE "
                              "this is the WHOLE prompt, so tau2's value includes its "
                              "~15k-char policy preamble and is not comparable to "
                              "context_tokens_per_turn."},
        {"metric": "gold_evidence_* / evidence_precision", "available_on": "LoCoMo, CORAL",
         "why_not_elsewhere": "Only these two ship gold evidence labels. CoSQL and tau2 "
                              "are graded on the produced answer, not on which turns were "
                              "retrieved."},
        {"metric": "sql_literals_*", "available_on": "CoSQL-Long",
         "why_not_elsewhere": "Only CoSQL emits SQL. tau2 tool-call arguments could be "
                              "parsed but its truncated context makes 'was this value in "
                              "the context?' unanswerable."},
        {"metric": "turn_indexed=False", "available_on": "LoCoMo",
         "why_not_elsewhere": "mem0, zep and resum store extracted facts or a running "
                              "summary and expose no turn ids, so their gold-evidence "
                              "figures are 0 by construction, not by failing to retrieve."},
        {"metric": "measured_usd_total", "available_on": "tau2",
         "why_not_elsewhere": "Only the tau2 harness records per-simulation litellm cost. "
                              "It covers the agent and user simulator, NOT the memory "
                              "system's own write/read LLM calls."},
    ]
    with open(os.path.join(OUT, "coverage_notes.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["metric", "available_on", "why_not_elsewhere"])
        w.writeheader()
        w.writerows(notes)
    print(f"  {'coverage_notes.csv':<26} {len(notes):>3} rows")


if __name__ == "__main__":
    main()
