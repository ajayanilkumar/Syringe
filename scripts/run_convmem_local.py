"""Fully-local convmem accumulation run: syringe + full_context (+ mem0 later).

Mirrors notebooks/evals/convmem_accumulation.ipynb but headless + resumable, so
it runs unattended on the local stack (Gemma 4 gguf via llama.cpp/Metal +
bge-base embedder). No API keys, no quota.

Usage:
    python scripts/run_convmem_local.py                 # defaults below
    python scripts/run_convmem_local.py --max-qa 5 --n-grid 1   # quick smoke
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv(usecwd=True))
except Exception:
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="locomo")
    ap.add_argument("--mode", default="interleave", choices=["interleave", "stack"],
                    help="interleave: N samples' sessions woven round-robin "
                         "(the interference regime — topics scatter, testing "
                         "whether a condition can still find an old thread "
                         "amid unrelated ones). stack: sample 1 in full, then "
                         "sample 2, ... in arrival order (the native/control "
                         "regime — no cross-topic interference, isolates "
                         "whether raw session LENGTH alone causes collapse).")
    ap.add_argument("--n-grid", type=int, nargs="+", default=[1, 3, 6])
    ap.add_argument("--max-qa", type=int, default=40)
    ap.add_argument("--max-turns", type=int, default=60)
    ap.add_argument("--ingest-every", type=int, default=25,
                    help="snapshot the memory every N ingested turns so a pause "
                         "mid-ingest resumes there instead of re-paying for the "
                         "whole block (syringe only; baselines can't serialize)")
    ap.add_argument("--budget", type=int, default=4000)
    ap.add_argument("--sliding-window-k", type=int, default=3,
                    help="sliding_window_k3's fixed EXCHANGE-COUNT window size "
                         "(distinct from --budget's TOKEN budget, used by "
                         "recent_history)")
    ap.add_argument("--conditions", default="syringe,full_history",
                    help="comma list: syringe,full_history,recent_history,resum,"
                         "langmem,llamaindex,mem0,zep,amem")
    ap.add_argument("--n-probe-samples", type=int, default=None,
                    help="how many of the loaded samples' QA form the FIXED "
                         "probe set (run_block's n_probe_samples; see its "
                         "docstring). Default: 1 for locomo (each sample "
                         "carries ~200 QA, so --max-qa already controls probe "
                         "size) but ALL loaded samples for longmemeval (each "
                         "sample carries exactly 1 QA, so n_probe_samples=1 "
                         "would silently cap every run at n=1 regardless of "
                         "--max-qa/--n-grid — pass explicitly to override "
                         "either default).")
    ap.add_argument("--provider", default="gguf",
                    help="LLM provider: gguf (local) | openai | gemini | anthropic")
    ap.add_argument("--observe", action="store_true",
                    help="capture the run into the observability store (.syringe/)")
    ap.add_argument("--fresh", action="store_true",
                    help="start a new run_id instead of resuming the latest")
    ap.add_argument("--tag-max-turns", action="store_true",
                    help="include max_turns in the checkpoint filename tag "
                         "(opt-in: needed when sweeping --max-turns at a "
                         "fixed --n-grid, e.g. B5's turn-length sweep, so "
                         "different max_turns values don't collide into the "
                         "same task_id/file. Existing checkpoints written "
                         "before this flag existed have no turns-tag in "
                         "their filename -- default False preserves exact "
                         "compatibility with those, e.g. B2's checkpoints.")
    ap.add_argument("--stratify-samples", action="store_true",
                    help="(longmemeval only) draw the loaded samples round-robin "
                         "across question_type instead of a file-order prefix. "
                         "The raw file is SORTED by type, so a small --n-grid "
                         "prefix loads a SINGLE type (all single-session-user) -- "
                         "this spreads the draw across all 6 types so a small-N "
                         "run still has the multi-session/temporal-reasoning "
                         "questions a long-context memory is meant to win on. "
                         "No-op for locomo.")
    ap.add_argument("--baseline-model", default=None,
                    help="override the framework baselines' internal LLM (the "
                         "'lite extractor' used by langmem/llamaindex/mem0/amem/"
                         "zep for fact-extraction/summarization). Default None -> "
                         "gpt-5.4-nano on the openai path. Text-only benchmarks "
                         "(B2/B5) can pass a cheaper model, e.g. gpt-4o-mini. "
                         "openai provider only; does NOT change the answer/judge "
                         "agent (that's the registry's agent model).")
    args = ap.parse_args()

    # provider must be set BEFORE the LLM factory resolves models
    os.environ["SYRINGE_LLM_PROVIDER"] = args.provider
    if args.observe:
        os.environ["SYRINGE_OBSERVE"] = "1"

    from syringe import SyringeConfig
    from syringe.embeddings import SentenceTransformerEmbeddingModel
    from syringe.llm import make_summary_llm, make_reasoning_llm, make_agent_llm
    from syringe.eval import JSONLCheckpoint
    from syringe.eval.run_id import new_run_id, resume_run_id, latest_run_id, ckpt_path
    from syringe.eval.convmem import (load_locomo, load_longmemeval, default_path,
                                     FullHistoryConvContext, RecentHistoryConvContext,
                                     SlidingWindowConvContext,
                                     LangMemConvContext, ReSumConvContext,
                                     LlamaIndexConvContext, Mem0ConvContext,
                                     ZepConvContext, AMemConvContext,
                                     SyringeConvContext,
                                     run_accumulation_checkpointed)

    print(f"[setup] provider={args.provider} observe={args.observe} ...", flush=True)
    t0 = time.time()
    # Embedder: local bge-base for gguf; OpenAI embeddings otherwise (avoids the
    # Gemini free-tier wall and matches the OpenAI run).
    if args.provider == "gguf":
        embed = SentenceTransformerEmbeddingModel("models/bge-base-en-v1.5")
    elif args.provider == "openai":
        from syringe.embeddings import OpenAIEmbeddingModel
        embed = OpenAIEmbeddingModel()
    else:
        from syringe.embeddings import GeminiEmbeddingModel
        embed = GeminiEmbeddingModel()
    agent_llm = make_agent_llm()
    judge_llm = make_agent_llm()
    summary_llm = make_summary_llm()
    reasoning_llm = make_reasoning_llm()
    # warm local gguf instances once (no-op for API providers)
    if args.provider == "gguf":
        summary_llm._get_llm(); reasoning_llm._get_llm()
    print(f"[setup] ready in {time.time()-t0:.1f}s | "
          f"summary={summary_llm.model} reasoning={reasoning_llm.model}", flush=True)

    PATH = default_path(args.dataset)
    assert PATH, f"{args.dataset} JSON not found under data/convmem/"
    N_LOAD = max(args.n_grid)
    if args.dataset == "locomo":
        samples = load_locomo(PATH, limit=N_LOAD, skip_adversarial=False)
    else:
        samples = load_longmemeval(PATH, limit=N_LOAD,
                                   stratify=args.stratify_samples)
    print(f"[data] {args.dataset}: {len(samples)} samples", flush=True)

    from syringe.core.config import apply_env_ablation

    def _syringe():
        return SyringeConvContext(
            embed,
            apply_env_ablation(
                SyringeConfig(context_budget=args.budget,
                              generate_summaries=True,
                              always_include_recent_k=4, use_reference_links=True,
                              reference_expand=True, query_enrich_recent_k=2,
                              extract_metadata=True)),
            summary_llm=summary_llm, reasoning_llm=reasoning_llm,
            observe_label=f"convmem syringe · {args.provider}")

    # Framework baselines run their own internal LLM — match it to the run's
    # provider (same pattern as run_cosql.py; gpt-* names dispatch to OpenAI
    # inside memory_baselines, gemini names keep the legacy path). Each
    # baseline probe-constructs at startup and skips loudly if its package
    # is missing — no silent absence.
    #
    # gguf is the ONE case that needs special handling: it used to fall into
    # the "else" (Gemini) branch below, silently making every framework
    # baseline call Gemini's real API (needs GEMINI_API_KEY, NOT free/local)
    # under a provider whose whole point is $0/offline. mem0 already has a
    # first-class local backend (backend="local" -> llama.cpp server +
    # local embedder, see memory_baselines.Mem0Memory) — just never wired
    # through here. langmem/llamaindex have no local-backend PARAMETER, but
    # their OpenAI clients (ChatOpenAI / LIOpenAI) both honor OPENAI_BASE_URL
    # for real, so pointing that at the SAME local llama.cpp server + a
    # gpt-*-prefixed model name (so they dispatch to their OpenAI branch,
    # not Gemini) routes them local too, with zero new per-framework code.
    if args.provider == "gguf":
        baseline_model = "gpt-5.4-nano"   # dispatch to the OpenAI branch in each wrapper
        mem0_backend = "local"
        from syringe.utils.model_cache import resolve_gguf_path
        from syringe.utils.llama_server import get_llama_server
        # First get_llama_server call sets the run's context ceiling — pass
        # n_ctx explicitly (same env knob memory_baselines.py reads) so mem0's
        # extraction prompts don't 400 against the 8192 default.
        _srv = get_llama_server(
            resolve_gguf_path(
                os.getenv("SYRINGE_AGENT_MODEL", "gemma-4-e4b-it-qat-q4_0.gguf")),
            n_ctx=int(os.getenv("SYRINGE_GGUF_N_CTX", "8192")))
        os.environ["OPENAI_BASE_URL"] = _srv.base_url
        os.environ.setdefault("OPENAI_API_KEY", "sk-local")   # SDKs require a non-empty key
        print(f"[gguf] framework baselines routed to local llama-server "
              f"at {_srv.base_url} (mem0 via backend='local', langmem/llamaindex "
              f"via OPENAI_BASE_URL) — NOT Gemini, NOT the real OpenAI API.",
              flush=True)
    else:
        baseline_model = "gpt-5.4-nano" if args.provider == "openai" else "gemini-3.1-flash-lite"
        mem0_backend = "openai" if args.provider == "openai" else "gemini"
        # Override the framework baselines' internal ("lite extractor") model. The
        # frameworks do fact-extraction / summarization on short turn chunks —
        # cheap text work that doesn't need a frontier reasoner — so B2/B5 route
        # them to a cheaper model (e.g. gpt-4o-mini) via --baseline-model. Only
        # applies to the openai provider path (gemini keeps its default).
        if args.baseline_model and args.provider == "openai":
            baseline_model = args.baseline_model
            print(f"[setup] framework baseline (lite extractor) model -> "
                  f"{baseline_model}", flush=True)
    all_conditions = {
        "syringe": _syringe,
        "full_history": lambda: FullHistoryConvContext(),
        "recent_history": lambda: RecentHistoryConvContext(budget_tokens=args.budget),
        "sliding_window_k3": lambda: SlidingWindowConvContext(k=args.sliding_window_k),
        "resum": lambda: ReSumConvContext(agent_llm),
        "langmem": lambda: LangMemConvContext(model_name=baseline_model),
        "llamaindex": lambda: LlamaIndexConvContext(llm_model=baseline_model),
        # local_gguf/local_embed come from the SAME env vars the llama-server
        # resolves, so the local model is configured in exactly one place.
        # Without them mem0 falls back to its own e4b + bge-large defaults and
        # dies with FileNotFoundError on a run that downloaded e2b + bge-base.
        "mem0": lambda: Mem0ConvContext(
            llm_model=baseline_model, backend=mem0_backend,
            local_gguf=os.getenv("SYRINGE_AGENT_MODEL"),
            local_embed=os.getenv("SYRINGE_LOCAL_EMBED", "models/bge-base-en-v1.5")),
        "zep": lambda: ZepConvContext(llm_model=baseline_model,
                                      provider=args.provider),
        "amem": lambda: AMemConvContext(llm_backend="openai", llm_model=baseline_model),
    }
    want = [c.strip() for c in args.conditions.split(",")]
    conditions = {k: all_conditions[k] for k in want if k in all_conditions}
    n_probe_samples = args.n_probe_samples
    if n_probe_samples is None:
        # LME: 1 QA/sample -> probe min(n_grid) samples (the largest count
        # that's still present at EVERY N point) or small-N scores would be
        # starved to n=1 while large-N gets more QA, breaking "same probe set
        # at every N". LoCoMo: ~200 QA/sample -> 1 sample + --max-qa already
        # sizes the probe set (original default).
        n_probe_samples = min(args.n_grid) if args.dataset != "locomo" else 1
    print(f"[run] conditions={list(conditions)} n_grid={args.n_grid} "
          f"max_qa={args.max_qa} max_turns={args.max_turns} "
          f"n_probe_samples={n_probe_samples}", flush=True)

    MODE = args.mode
    # Checkpoint tag reflects the REAL loaded model (was hardcoded "gemma-4-local"
    # regardless of which gguf was actually running -- misleading once other
    # local models like gpt-oss-20B came into use). agent_llm.model is a bare
    # filename for gguf (e.g. "gpt-oss-20b-UD-Q8_K_XL.gguf"); strip the
    # extension and sanitize the same way the non-gguf branch already does.
    AGENT_MODEL = os.path.splitext(agent_llm.model)[0].replace("/", "-")
    # Encode max_qa in the checkpoint tag: the probe set size is part of the
    # experiment identity (checkpoint.is_done() keys on (condition,
    # f"{mode}_N{n}") -- N alone -- so mixing max_qa in one file would
    # silently skip/mismatch N points). --tag-max-turns additionally encodes
    # max_turns, opt-in (default off): without it, two runs sharing the same
    # N but DIFFERENT max_turns (e.g. B5's MAX_TURNS sweep at a fixed N)
    # would silently collide into the SAME task_id/file -- the second run's
    # is_done() check would see the first run's record for that (condition,
    # N) and wrongly skip it, even though it ingested a different amount of
    # context. Kept opt-in rather than always-on so existing checkpoints
    # written before this flag existed (e.g. B2's, which only ever used one
    # max_turns value) stay discoverable under their original filename.
    QATAG = f"qa{args.max_qa}"
    tags = (args.dataset, MODE, AGENT_MODEL, QATAG)
    if args.tag_max_turns:
        tags = tags + (f"turns{args.max_turns}",)
    _prev = None if args.fresh else latest_run_id("convmem", *tags)
    run_id = resume_run_id(_prev) if _prev else new_run_id()
    ckpt = JSONLCheckpoint(ckpt_path("convmem", run_id, *tags))
    print(f"[run] run_id={run_id} ckpt={ckpt.path}", flush=True)

    run_accumulation_checkpointed(
        ckpt, conditions, samples, agent_llm, judge_llm,
        n_grid=args.n_grid, mode=MODE, n_probe_samples=n_probe_samples,
        max_qa=args.max_qa, max_turns=args.max_turns, progress=True,
        ingest_every=args.ingest_every)
    print("\n[done] resumable at the same run_id.", flush=True)


if __name__ == "__main__":
    main()
