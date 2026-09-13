"""Evaluate Syringe on CoSQL (conversational text-to-SQL).

Native CoSQL (short) and/or CoSQL-Long (augmented, long sessions), scored by
execution accuracy against CoSQL's SQLite DBs.

    python scripts/run_cosql.py --provider openai --observe --tasks 5
    python scripts/run_cosql.py --provider gguf --mode long --tasks 10

--provider picks the LLM (openai default) + matched embedder; --observe captures
the run into the observability store so you can inspect Syringe's SQL-session
internals (incl. the artifact tier) in the UI.
"""
import argparse
import os

try:
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv(usecwd=True))
except ModuleNotFoundError:
    pass
if os.getenv("GOOGLE_API_KEY") and not os.getenv("GEMINI_API_KEY"):
    os.environ["GEMINI_API_KEY"] = os.environ["GOOGLE_API_KEY"]

from syringe import SyringeConfig
from syringe.embeddings import GeminiEmbeddingModel
from syringe.eval import JSONLCheckpoint
from syringe.eval.cosql import load_dialogues, build_cosql_long
from syringe.eval.cosql.agent import (FullHistoryCoSQLContext,
                                      SlidingWindowCoSQLContext, SyringeCoSQLContext)
from syringe.eval.cosql.runner import run_cosql_checkpointed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["native", "long"], default="native")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--tasks", type=int, default=10)
    ap.add_argument("--budget", type=int, default=3000)
    ap.add_argument("--completeness-ratio", type=float, default=0.15,
                    help="completeness back-fill trigger: fires when the "
                         "assembled dose is under this fraction of --budget. "
                         "CoSQL turns are short (SQL + short rows), so the "
                         "default 0.5 almost always evaluates true and the "
                         "back-fill pass re-adds turns the narrator "
                         "just trimmed, defeating it on every draw. 0.15 "
                         "only fires when the dose is genuinely thin.")
    ap.add_argument("--model", default=None,
                    help="agent model override; default = provider's agent model")
    ap.add_argument("--provider", default="openai",
                    help="LLM provider: openai | gemini | anthropic | gguf")
    ap.add_argument("--observe", action="store_true",
                    help="capture the run into the observability store (.syringe/)")
    ap.add_argument("--conditions", default="syringe",
                    help="comma list: syringe,full_history,sliding_window_k3")
    ap.add_argument("--cosql-dir", default=os.getenv("COSQL_DIR", "data/cosql_dataset"))
    ap.add_argument("--task-ids-file", default=None,
                    help="JSON list of dialogue ids (e.g. [\"dev_37\", ...]) to run "
                         "INSTEAD of the first --tasks. Lets a diagnostic target a "
                         "specific slice (e.g. the dialogues syringe previously "
                         "failed) rather than whatever happens to come first.")
    ap.add_argument("--out", default=None,
                    help="checkpoint JSONL path (default "
                         "results/cosql_<mode>_<model>.jsonl). Point at a fresh "
                         "file to start a clean run; the same file resumes.")
    args = ap.parse_args()

    if not args.cosql_dir or not os.path.isdir(args.cosql_dir):
        raise SystemExit(f"CoSQL dataset not found at {args.cosql_dir!r}; "
                         "set --cosql-dir or COSQL_DIR.")

    os.environ["SYRINGE_LLM_PROVIDER"] = args.provider
    if args.observe:
        os.environ["SYRINGE_OBSERVE"] = "1"

    from syringe.llm import make_agent_llm, make_summary_llm, make_reasoning_llm
    llm = make_agent_llm(model=args.model)
    # provider-matched embedder (avoid the Gemini free-tier wall on OpenAI runs)
    if args.provider == "openai":
        from syringe.embeddings import OpenAIEmbeddingModel
        embed = OpenAIEmbeddingModel()
    elif args.provider == "gguf":
        from syringe.embeddings import SentenceTransformerEmbeddingModel
        embed = SentenceTransformerEmbeddingModel("models/bge-base-en-v1.5")
    else:
        embed = GeminiEmbeddingModel()
    from syringe.core.config import apply_env_ablation
    cfg = apply_env_ablation(
        SyringeConfig(context_budget=args.budget, generate_summaries=True,
                      cluster_threshold=0.5,
                      completeness_trigger_ratio=args.completeness_ratio))
    label = f"cosql {args.mode} · {args.provider}" if args.observe else None
    from syringe.eval.cosql.agent import (AMemCoSQLContext,
                                          LangMemCoSQLContext,
                                          LlamaIndexCoSQLContext,
                                          Mem0CoSQLContext,
                                          RecentHistoryCoSQLContext,
                                          ReSumCoSQLContext,
                                          ZepCoSQLContext)
    # Framework baselines run their own internal LLM — match it to the run's
    # provider (gpt-* names dispatch to OpenAI inside memory_baselines, incl.
    # OPENAI_BASE_URL endpoints; gemini names keep the legacy path).
    baseline_model = ("gpt-5.4-nano" if args.provider == "openai"
                      else "gemini-3.1-flash-lite")
    all_conditions = {
        "full_history": lambda: FullHistoryCoSQLContext(),
        "sliding_window_k3": lambda: SlidingWindowCoSQLContext(k=3),
        "recent_history": lambda: RecentHistoryCoSQLContext(budget_tokens=args.budget),
        "resum": lambda: ReSumCoSQLContext(llm),
        "langmem": lambda: LangMemCoSQLContext(model_name=baseline_model),
        "llamaindex": lambda: LlamaIndexCoSQLContext(llm_model=baseline_model),
        "mem0": lambda: Mem0CoSQLContext(llm_model=baseline_model),
        "amem": lambda: AMemCoSQLContext(llm_backend="openai", llm_model=baseline_model),
        "zep": lambda: ZepCoSQLContext(llm_model=baseline_model),
        "syringe": lambda: SyringeCoSQLContext(
            embed, cfg, llm, summary_llm=make_summary_llm(),
            reasoning_llm=make_reasoning_llm(), observe_label=label),
    }
    want = [c.strip() for c in args.conditions.split(",")]
    unknown = [c for c in want if c not in all_conditions]
    if unknown:
        raise SystemExit(f"unknown conditions {unknown}; "
                         f"available: {sorted(all_conditions)}")
    conditions = {}
    for k in want:
        if k in ("langmem", "llamaindex", "mem0", "amem", "zep"):
            # framework baselines may be uninstalled/misconfigured — probe one
            # construction and skip loudly rather than dying mid-suite. (Not
            # probed for syringe/simple conditions: constructing a Syringe with
            # observe on would record a spurious empty session.)
            try:
                all_conditions[k]()
            except Exception as e:
                print(f"!! condition {k} unavailable ({type(e).__name__}: {e}) — skipped")
                continue
        conditions[k] = all_conditions[k]

    if args.mode == "native":
        if args.task_ids_file:
            import json as _json
            _want = _json.load(open(args.task_ids_file))
            _all = load_dialogues(args.split, cosql=args.cosql_dir)
            _by = {d.dialogue_id: d for d in _all}
            dialogues = [_by[i] for i in _want if i in _by]
            _missing = [i for i in _want if i not in _by]
            print(f"[task-ids-file] {len(dialogues)}/{len(_want)} requested dialogues"
                  + (f"; NOT FOUND: {_missing}" if _missing else ""), flush=True)
        else:
            dialogues = load_dialogues(args.split, cosql=args.cosql_dir, limit=args.tasks)
    else:
        # When selecting explicit ids, build the FULL set first: --tasks caps
        # how many sessions are constructed, and the requested ids are spread
        # across all of them, so capping first would hide most of them.
        _max = None if args.task_ids_file else args.tasks
        dialogues = build_cosql_long(load_dialogues(args.split, cosql=args.cosql_dir),
                                     dialogues_per_session=8, callbacks_per_session=4,
                                     max_sessions=_max, seed=0)
        if args.task_ids_file:
            # Long-mode sessions are SYNTHESISED, so they can only be filtered
            # after construction -- and the build must stay untouched (same
            # seed, same pool, same max_sessions) or the surviving sessions
            # would be composed differently from the ones being reproduced.
            import json as _json
            _want = _json.load(open(args.task_ids_file))
            _by = {d.dialogue_id: d for d in dialogues}
            dialogues = [_by[i] for i in _want if i in _by]
            _missing = [i for i in _want if i not in _by]
            print(f"[task-ids-file] {len(dialogues)}/{len(_want)} requested sessions"
                  + (f"; NOT FOUND: {_missing}" if _missing else ""), flush=True)
            if _missing:
                raise SystemExit(
                    f"task-ids-file: {len(_missing)} session id(s) not in the built "
                    f"set -- refusing to run a different set than requested.")
    avg_turns = sum(len(d.turns) for d in dialogues) / max(1, len(dialogues))
    print(f"CoSQL {args.mode}: {len(dialogues)} sessions, avg {avg_turns:.1f} turns | "
          f"model {args.model}\n")

    ckpt_file = args.out or f"results/cosql_{args.mode}_{args.model}.jsonl"
    os.makedirs(os.path.dirname(ckpt_file) or ".", exist_ok=True)
    print(f"[ckpt] {ckpt_file}", flush=True)
    ckpt = JSONLCheckpoint(ckpt_file)
    run_cosql_checkpointed(ckpt, conditions, dialogues, llm, cosql_dir=args.cosql_dir)

    print("\n=== summary ===")
    for cond, m in ckpt.summary().items():
        print(f"{cond:>20}: exec_acc={m['avg_reward']:.3f}  "
              f"tokens/turn={m['avg_prompt_tokens']:.0f}  n={m['n']}")


if __name__ == "__main__":
    main()
