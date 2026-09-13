"""Extract per-condition memory payloads from the observability DBs.

Both figures need the same thing: for each (benchmark, condition), the memory
text that was actually injected into the agent's prompt, plus its token count.

Baselines never write `draws` rows -- a draw is a Syringe dose. What every
condition DOES write is an `agent_exchange` span whose `payload_input` holds
the rendered prompt, with the injected memory under a `# Memory Passages`
header. That is the one place all ten conditions are comparable, so it is the
source of truth here.

DB safety: both DBs are opened `mode=ro`. Opening them through the normal
store triggers an additive migration that WRITES to the file (see
FINDINGS_syringe_vs_baselines.md on the `graphs` branch).
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# OLD = the 2026-07 capture holding every baseline. NEW = the v3 Syringe rerun.
DB_OLD = os.path.join(REPO, ".syringe", "observability.db")
DB_NEW = os.path.join(REPO, "runs", "v3", "syringe_home", "observability.db")

CONDITIONS = ["syringe", "mem0", "zep", "amem", "langmem", "llamaindex",
              "resum", "sliding_window_k3", "recent_history", "full_history"]

# Longest-first so "sliding_window_k3" is not shadowed by a shorter pattern.
_COND_RE = [(c, re.compile(r"\b" + re.escape(c) + r"\b")) for c in
            sorted(CONDITIONS, key=len, reverse=True)]

PRETTY = {"syringe": "Syringe", "mem0": "Mem0", "zep": "Zep", "amem": "A-Mem",
          "langmem": "LangMem", "llamaindex": "LlamaIndex", "resum": "ReSum",
          "sliding_window_k3": "Sliding window (k=3)",
          "recent_history": "Recent history", "full_history": "Full history"}

BENCH_PRETTY = {"convmem": "LoCoMo", "cosql": "CoSQL", "coral": "CORAL",
                "tau2": r"$\tau^2$-bench"}


def _connect(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def _condition_of(label):
    """Resolve a session label to a condition name.

    Baselines are tagged explicitly (`cosql mem0 · world_1`, `tau2 · zep`).
    Syringe's own runs are NOT -- they were labelled by benchmark alone
    (`cosql long · openai · world_1`, `tau2 · telecom`, `coral · syringe`).
    Treating an untagged label as unknown would silently drop Syringe from
    every figure, so an untagged label resolves to syringe.
    """
    low = (label or "").lower()
    for cond, rx in _COND_RE:
        if rx.search(low):
            return cond
    if low.startswith(("cosql ", "tau2 ", "coral ", "convmem ")):
        return "syringe"
    return None


def _benchmark_of(fields_benchmark, label):
    """Normalise the benchmark tag.

    tau2 rows carry a per-condition benchmark string (`tau2_mem0`, ...), so
    everything starting with tau2 collapses to `tau2`.
    """
    b = (fields_benchmark or "").lower()
    if b.startswith("tau2"):
        return "tau2"
    if b in ("convmem", "cosql", "coral"):
        return b
    low = (label or "").lower()
    for k in ("convmem", "cosql", "coral", "tau2"):
        if low.startswith(k):
            return "tau2" if k == "tau2" else k
    return b or "?"


_MEM_HEADER = re.compile(r"#\s*Memory Passages\s*\n", re.I)
# The memory block ends where the next top-level prompt section begins.
_NEXT_SECTION = re.compile(r"\n#\s+(?:Question|Current|Database|Schema|Task|"
                           r"Instructions?|Conversation|Recent)\b", re.I)


def memory_block(payload_input, benchmark=None):
    """The injected memory text alone, or "" if the prompt carries none.

    Each harness renders memory into a DIFFERENT prompt slot, so there is no
    single delimiter. Isolating the slot matters: the fixed preamble (a tau2
    policy is ~15k chars, a CoSQL schema ~2k) dwarfs the memory itself, and
    counting it would flatten every condition onto the same number.

    Returns "" when a benchmark's slot cannot be isolated, so the caller can
    exclude it rather than silently charting a preamble.
    """
    if not payload_input:
        return ""
    b = (benchmark or "").lower().split("_")[0]

    # LoCoMo / convmem: an explicit "# Memory Passages" section.
    m = _MEM_HEADER.search(payload_input)
    if m:
        rest = payload_input[m.end():]
        nxt = _NEXT_SECTION.search(rest)
        return (rest[:nxt.start()] if nxt else rest).strip()

    # CoSQL: {history_block} sits between the few-shot examples' closing "---"
    # and "Current question:". Both markers are literals in the template.
    if b == "cosql":
        i = payload_input.rfind("\n---\n")
        j = payload_input.rfind("Current question:")
        if i >= 0 and j > i:
            return payload_input[i + 5:j].strip()
        return ""

    # tau2 renders memory into the message history rather than a named slot,
    # and CORAL's agent_exchange payloads are retrieval stubs (~75 chars) with
    # no memory block at all. Neither is separable, so neither is charted.
    return ""


def load_exchanges(db_path, only_condition=None, limit_per_group=None):
    """Yield one dict per agent_exchange span that carries a memory block."""
    con = _connect(db_path)
    labels = {sid: (lab or "") for sid, lab in
              con.execute("select session_id, label from sessions")}
    seen = defaultdict(int)
    q = ("select session_id, fields from spans "
         "where name='agent_exchange' and fields is not null")
    for sid, raw in con.execute(q):
        label = labels.get(sid, "")
        cond = _condition_of(label)
        if cond is None or (only_condition and cond != only_condition):
            continue
        try:
            d = json.loads(raw)
        except Exception:
            continue
        bench = _benchmark_of(d.get("benchmark"), label)
        if limit_per_group is not None:
            if seen[(bench, cond)] >= limit_per_group:
                continue
            seen[(bench, cond)] += 1
        mem = memory_block(d.get("payload_input"), bench)
        if not mem:
            continue
        yield {"session_id": sid, "benchmark": bench, "condition": cond,
               "memory_text": mem,
               "prompt_tokens": int(d.get("prompt_tokens") or 0),
               "turn_index": d.get("turn_index")}
    con.close()


# --------------------------------------------------------------------------
# Token counting. tiktoken when available (exact for the OpenAI models used),
# else a whitespace*1.3 estimate. Which one ran is reported on the figure so a
# reader is never guessing.
# --------------------------------------------------------------------------
try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")

    def count_tokens(s):
        return len(_ENC.encode(s or ""))

    TOKENIZER = "tiktoken/cl100k_base"
except Exception:                                    # pragma: no cover
    def count_tokens(s):
        return int(len((s or "").split()) * 1.3)

    TOKENIZER = "whitespace x1.3 (tiktoken unavailable)"
