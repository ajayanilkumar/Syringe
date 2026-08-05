"""CORAL (NAACL 2025) conversational-retrieval spike — recall@k vs conditions.

At each gold-annotated turn, each condition forms a retrieval query from the
conversation so far; a FIXED BM25 retriever searches the 200K-passage corpus;
recall@k / MRR are scored against the benchmark's gold passage ids.

Interleaved mode (--group-size N > 1) weaves N source conversations into one
session round-robin — the interference regime where recent-window context is
actively wrong and memory has to recover the turn's own thread.

Smoke test:
    python scripts/run_coral.py --sessions 3 --group-size 4 \
        --conditions raw,recent_window,full_history,gold_rewrite
    # syringe condition needs OPENAI_API_KEY (embeddings + cascade tiers):
    python scripts/run_coral.py --sessions 2 --group-size 4 \
        --conditions recent_window,syringe --observe
"""
import argparse
import json
import os
import time

try:
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv(usecwd=True))
except ModuleNotFoundError:
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/coral")
    ap.add_argument("--session-ids-file", default=None,
                    help="JSON list of session ids to run INSTEAD of the first "
                         "--sessions. Lets a diagnostic target a specific slice "
                         "(e.g. the sessions where syringe missed gold that the "
                         "baselines found) rather than whatever comes first.")
    ap.add_argument("--sessions", type=int, default=3,
                    help="number of (interleaved) sessions to run")
    ap.add_argument("--group-size", type=int, default=4,
                    help="source conversations woven per session (1 = native)")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--budget", type=int, default=2000)
    ap.add_argument("--conditions",
                    default="raw,recent_window,full_history,gold_rewrite,syringe")
    ap.add_argument("--provider", default="openai",
                    help="LLM provider: openai | gemini | anthropic | gguf")
    ap.add_argument("--observe", action="store_true",
                    help="capture Syringe internals into the observability store")
    ap.add_argument("--out", default="results/coral_spike.json")
    ap.add_argument("--resume", action="store_true",
                    help="skip conditions already present in --out (loaded as-is, "
                         "e.g. after a crash partway through --conditions)")
    args = ap.parse_args()

    # provider must be set BEFORE any LLM/embedding factory resolves
    os.environ["SYRINGE_LLM_PROVIDER"] = args.provider
    if args.observe:
        os.environ["SYRINGE_OBSERVE"] = "1"

    from syringe.eval.coral import load_coral, interleave_sessions
    from syringe.eval.coral.loader import load_corpus
    from syringe.eval.coral.runner import (
        BM25Index, FrameworkQuery, FullHistory, GoldRewrite, RawQuestion,
        RecentWindow, SyringeQuery, _LangMemAdapter, _ReSumAdapter,
        run_condition)

    # Provider wiring is resolved ONCE, and only when a model-based condition is
    # actually requested — a deterministic-only sweep (raw/recent_window/
    # full_history/gold_rewrite) is pure BM25, must stay $0, and must never boot
    # a llama-server or touch an API. It is warmed BEFORE the ~200K-passage index
    # build below so a bad provider/model fails in seconds, not a minute in.
    _provider_state = {}
    _FRAMEWORK = {"mem0", "langmem", "llamaindex", "zep", "amem", "resum"}
    _MODEL_BASED = _FRAMEWORK | {"syringe", "syringe_no_entities"}

    def provider_bits():
        """-> (baseline_model, mem0_backend) for the framework baselines."""
        if _provider_state:
            return _provider_state["bm"], _provider_state["mem0_backend"]
        if args.provider == "gguf":
            # FULLY LOCAL — nothing here calls a paid API. Reading the lines
            # below, "gpt-5.4-nano" looks like an OpenAI call; it is not:
            #
            #   1. get_llama_server() spawns a llama.cpp subprocess serving the
            #      local GGUF model at http://127.0.0.1:<port>/v1 — llama.cpp
            #      implements the OpenAI-compatible wire protocol.
            #   2. mem0/langmem/llamaindex pick their internal client by
            #      INSPECTING THE MODEL NAME: "gpt-*" -> their OpenAI-protocol
            #      client, "gemini-*" -> their Google client. They have no
            #      "gguf"/"local" concept, so "gpt-5.4-nano" is a ROUTING TOKEN
            #      chosen to select the OpenAI-*protocol* client — not a request
            #      to OpenAI, and the name is never sent anywhere but localhost.
            #   3. OPENAI_BASE_URL then points that protocol at the local server,
            #      so every framework call lands on our Gemma. OPENAI_API_KEY is
            #      a dummy: the SDKs refuse to construct with an empty key, and
            #      the local server never validates it.
            #
            # mem0 is the exception — it has a first-class local backend, so it
            # gets backend="local" rather than the base-URL redirect.
            # Same pattern as run_convmem_local.py's gguf branch (8989f57),
            # which fixed these baselines silently calling Gemini's real API.
            bm, mem0_backend = "gpt-5.4-nano", "local"
            from syringe.utils.model_cache import resolve_gguf_path
            from syringe.utils.llama_server import get_llama_server
            # This is the FIRST get_llama_server call, so it sets the context
            # ceiling for the whole run — pass n_ctx explicitly (same env knob
            # memory_baselines.py reads) so mem0's ~10k-token extraction prompts
            # fit instead of 400'ing against the 8192 default.
            _srv = get_llama_server(
                resolve_gguf_path(
                    os.getenv("SYRINGE_AGENT_MODEL", "gemma-4-e4b-it-qat-q4_0.gguf")),
                n_ctx=int(os.getenv("SYRINGE_GGUF_N_CTX", "8192")))
            os.environ["OPENAI_BASE_URL"] = _srv.base_url
            os.environ.setdefault("OPENAI_API_KEY", "sk-local")
            print(f"[gguf] framework baselines routed to local llama-server at "
                  f"{_srv.base_url} (mem0 via backend='local') — NOT Gemini, "
                  f"NOT the real OpenAI API.", flush=True)
        elif args.provider == "openai":
            bm, mem0_backend = "gpt-5.4-nano", "openai"
        else:
            bm, mem0_backend = "gemini-3.1-flash-lite", "gemini"
        _provider_state.update(bm=bm, mem0_backend=mem0_backend)
        return bm, mem0_backend

    def provider_embedder():
        """Provider-matched embedder for the syringe conditions. Every other
        condition retrieves via BM25, so nothing else needs one."""
        if args.provider == "openai":
            from syringe.embeddings import OpenAIEmbeddingModel
            return OpenAIEmbeddingModel()
        if args.provider == "gguf":
            from syringe.embeddings import SentenceTransformerEmbeddingModel
            return SentenceTransformerEmbeddingModel("models/bge-base-en-v1.5")
        from syringe.embeddings import GeminiEmbeddingModel
        return GeminiEmbeddingModel()

    _want = [c.strip() for c in args.conditions.split(",")]
    if any(n in _MODEL_BASED for n in _want):
        provider_bits()   # fail fast, before the expensive index build

    print("loading conversations...")
    base = load_coral(args.data_dir)
    if args.group_size > 1:
        sessions = interleave_sessions(base, group_size=args.group_size,
                                       seed=args.seed)
    else:
        sessions = base
    if args.session_ids_file:
        import json as _json
        _want = _json.load(open(args.session_ids_file))
        _by = {getattr(x, "session_id", None): x for x in sessions}
        sessions = [_by[i] for i in _want if i in _by]
        _missing = [i for i in _want if i not in _by]
        print(f"[session-ids-file] {len(sessions)}/{len(_want)} requested sessions"
              + (f"; NOT FOUND: {_missing[:5]}" if _missing else ""), flush=True)
    else:
        sessions = sessions[: args.sessions]
    n_turns = sum(len(s.turns) for s in sessions)
    n_gold = sum(1 for s in sessions for t in s.turns if t.gold_pids)
    print(f"CORAL: {len(sessions)} sessions x group {args.group_size} | "
          f"{n_turns} turns, {n_gold} gold-scored\n")

    print("loading corpus + building BM25 index (~200K passages)...")
    t0 = time.time()
    cache = os.path.join(args.data_dir, "bm25_index.pkl")
    index = BM25Index(load_corpus(args.data_dir), cache_path=cache)
    print(f"  index ready in {time.time() - t0:.0f}s\n")

    conditions = {}
    for name in [c.strip() for c in args.conditions.split(",")]:
        if name == "raw":
            conditions[name] = RawQuestion()
        elif name == "recent_window":
            conditions[name] = RecentWindow(k=3)
        elif name == "full_history":
            conditions[name] = FullHistory()
        elif name == "gold_rewrite":
            conditions[name] = GoldRewrite()
        elif name in ("mem0", "langmem", "llamaindex", "zep", "amem", "resum"):
            # Framework baselines as query-formers (FrameworkQuery): same
            # explicit memory-informed resolution step Syringe gets natively;
            # the variable is what each memory system retrieved. Provider-
            # matched models (same pattern as run_cosql/run_convmem).
            from syringe.llm import make_summary_llm
            _resolver = make_summary_llm()   # light tier; provider via env
            _bm, _mem0_backend = provider_bits()
            if name == "mem0":
                from syringe.eval.memory_baselines import Mem0Memory
                # Mem0Memory's backend="local" defaults point at e4b + bge-LARGE.
                # Pin them to the model/embedder this run actually downloaded
                # (SYRINGE_AGENT_MODEL, e.g. e2b) — otherwise mem0 hunts for a
                # model that isn't on disk, and if it were, it would boot a
                # SECOND llama-server and double VRAM instead of reusing ours.
                _lg = os.getenv("SYRINGE_AGENT_MODEL", "gemma-4-e4b-it-qat-q4_0.gguf")
                _le = os.getenv("SYRINGE_LOCAL_EMBED", "models/bge-base-en-v1.5")
                _factory = (lambda m=_bm, b=_mem0_backend, lg=_lg, le=_le:
                            Mem0Memory(llm_model=m, query_mode=True, backend=b,
                                       local_gguf=lg, local_embed=le))
            elif name == "langmem":
                _factory = (lambda m=_bm: _LangMemAdapter(model_name=m))
            elif name == "llamaindex":
                from syringe.eval.memory_baselines import LlamaIndexMemory
                _factory = (lambda m=_bm: LlamaIndexMemory(llm_model=m))
            elif name == "zep":
                # zep/Graphiti DOES have a local-server route now:
                # ZepGraphitiMemory accepts base_url and threads it through
                # graphiti_core's LLMConfig/OpenAIEmbedderConfig (both
                # support it upstream). Reads OPENAI_BASE_URL from the
                # environment -- set by the gguf branch above when
                # PROVIDER == "gguf" -- same convention as
                # langmem/llamaindex/mem0's local routing.
                from syringe.eval.memory_baselines import ZepGraphitiMemory
                _base_url = os.environ.get("OPENAI_BASE_URL")
                _factory = (lambda m=_bm, b=_base_url: ZepGraphitiMemory(
                    llm_model=m, provider="openai", base_url=b))
            elif name == "amem":
                from syringe.eval.memory_baselines import AMemMemory
                _factory = (lambda m=_bm: AMemMemory(llm_backend="openai",
                                                     llm_model=m))
            else:  # resum
                _factory = (lambda r=_resolver: _ReSumAdapter(r))
            conditions[name] = FrameworkQuery(_factory, _resolver, name=name)
        elif name in ("syringe", "syringe_no_entities"):
            from syringe import SyringeConfig
            from syringe.llm import make_tier_llms
            from syringe.core.config import apply_env_ablation
            cfg = apply_env_ablation(
                SyringeConfig(context_budget=args.budget,
                              generate_summaries=True, cluster_threshold=0.55))
            summary_llm, reasoning_llm = make_tier_llms(cfg)
            conditions[name] = SyringeQuery(
                provider_embedder(), cfg, summary_llm=summary_llm,
                reasoning_llm=reasoning_llm,
                observe_label=f"coral · {name}",
                use_entities=(name == "syringe"))
        else:
            raise SystemExit(f"unknown condition: {name}")

    # Framework baselines get an explicitly-labeled observability session so
    # they land in the runs UI exactly like the convmem/cosql baselines do.
    # SyringeQuery already self-observes via its observe_label; the
    # deterministic query-formers run no LLM at all, so wrapping those would
    # only log empty 0-span sessions — deliberately left unwrapped.
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    def _dump(results):
        with open(args.out, "w") as f:
            json.dump([{
                "condition": r.condition, "n_scored": r.n_scored,
                "recall": r.recall, "mrr": r.mrr, "details": r.details,
            } for r in results], f, indent=1)

    # --resume: reload already-completed conditions from a PRIOR run of this
    # same --out path and skip re-doing them (raw dicts, not CoralResult
    # objects -- fine, since _dump/print only need attribute-shaped access
    # and these are only ever re-serialized, never recomputed).
    from types import SimpleNamespace
    results = []
    done_conditions = set()
    if args.resume and os.path.exists(args.out):
        with open(args.out) as f:
            prior = json.load(f)
        results = [SimpleNamespace(**r) for r in prior]
        done_conditions = {r.condition for r in results}
        print(f"--resume: {len(done_conditions)} condition(s) already done "
              f"in {args.out}, skipping: {sorted(done_conditions)}\n")

    for name, ctx in conditions.items():
        if name in done_conditions:
            print(f"=== condition: {name} (SKIPPED -- already in {args.out}) ===\n")
            continue
        print(f"=== condition: {name} ===")
        from syringe.eval.coral.runner import _progress_path
        _ckpt = _progress_path(args.out, name)
        if args.observe and name in _FRAMEWORK:
            from syringe.observability.recorder import observed_baseline_session
            with observed_baseline_session(f"coral · {name}", benchmark="coral"):
                res = run_condition(name, ctx, sessions, index,
                                    checkpoint_path=_ckpt)
        else:
            res = run_condition(name, ctx, sessions, index,
                                checkpoint_path=_ckpt)
        results.append(res)
        # condition fully done -> its result is now in the durable --out below;
        # prune the per-session sidecar so a re-run doesn't resume a finished one.
        if _ckpt and os.path.exists(_ckpt):
            try:
                os.remove(_ckpt)
            except OSError:
                pass
        print(f"  {res}\n")
        # Write after EVERY condition, not just once at the end -- a run at
        # full scale (10 conditions, tens of thousands of LLM calls) can take
        # hours, and the old all-or-nothing write meant a runtime recycle
        # mid-sweep lost every already-completed condition's results too.
        _dump(results)

    print("=" * 72)
    for r in results:
        print(r)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
