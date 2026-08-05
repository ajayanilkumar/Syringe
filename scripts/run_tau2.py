"""Evaluate Syringe on tau2-bench (dual-control successor to tau-bench).

Conditions:
  llm_agent      tau2's built-in full-history agent (baseline)
  syringe_agent  recent window verbatim + Syringe-compressed older context

Run in the tau2 venv (the data dir defaults to the repo-local clone below, so
TAU2_DATA_DIR need only be set if your clone lives elsewhere):
    .venv-tau2/bin/python scripts/run_tau2.py --domain telecom --tasks 1 \
        --conditions syringe_agent --observe
    # override only if needed: export TAU2_DATA_DIR=$PWD/data/tau2-bench/data

BUDGET NOTE: each task is a full agent+user-sim conversation (~$0.3-0.6 on
gpt-5.4-mini both sides). Keep --tasks small until full-scale budget exists.
"""
import argparse
import os

try:
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv(usecwd=True))
except ModuleNotFoundError:
    pass

# tau2 needs its data dir before import; default to the repo-local clone.
os.environ.setdefault(
    "TAU2_DATA_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "data", "tau2-bench", "data"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="telecom",
                    choices=["airline", "retail", "telecom", "mock"])
    ap.add_argument("--tasks", type=int, default=1)
    ap.add_argument("--task-ids-file", default=None,
                    help="JSON file with a list of task_ids. If given, run EXACTLY "
                         "those tasks (ignores --tasks). Used to re-run a specific "
                         "subset (e.g. the tasks missing after an interrupted run) "
                         "into a fresh save file for later merge -- avoids tau2's "
                         "resume subset-check on a scrambled checkpoint.")
    ap.add_argument("--budget", type=int, default=16000,
                    help="context budget (tokens). Tool-calling agents need a "
                         "production-realistic budget; 4000 starved the dose.")
    ap.add_argument("--recent-budget", type=int, default=1500,
                    help="verbatim recent-window budget (tokens). tau2 "
                         "telecom turns run ~100-150 tokens each; the "
                         "agent's 0.7*context_budget default (~11k) covers "
                         "an entire short conversation and makes the dose "
                         "empty on every draw. A window sized to a few "
                         "turns (not the whole benchmark) is what actually "
                         "exercises retrieval.")
    ap.add_argument("--agent-model", default="gpt-5.4-mini")
    ap.add_argument("--user-model", default="gpt-5.4-mini")
    ap.add_argument("--conditions", default="syringe_agent",
                    help="comma list: llm_agent,syringe_agent,full_history,"
                         "sliding_window_k3,recent_history,resum,langmem,amem,"
                         "llamaindex,mem0,zep")
    ap.add_argument("--langmem-model", default="gpt-5.4-nano",
                    help="model for the langmem baseline's own internal "
                         "summarizer LLM (independent of --agent-model)")
    ap.add_argument("--amem-model", default="gpt-5.4-nano",
                    help="model for the amem baseline's own internal "
                         "note/link LLM (independent of --agent-model)")
    ap.add_argument("--llamaindex-model", default="gpt-5.4-nano",
                    help="model for the llamaindex baseline's own internal "
                         "fact-extraction LLM (independent of --agent-model)")
    ap.add_argument("--mem0-model", default="gpt-5.4-nano",
                    help="model for the mem0 baseline's own internal "
                         "fact-extraction LLM (independent of --agent-model)")
    ap.add_argument("--zep-model", default="gpt-5.4-nano",
                    help="model for the zep baseline's own internal "
                         "entity/fact-extraction LLM (independent of --agent-model)")
    ap.add_argument("--sliding-window-k", type=int, default=3,
                    help="sliding_window baseline's fixed EXCHANGE-COUNT window "
                         "size (distinct from --recent-budget's TOKEN budget)")
    ap.add_argument("--max-steps", type=int, default=200,
                    help="tau2's own default; telecom troubleshooting needs "
                         "the headroom (40 was hitting MAX_STEPS)")
    ap.add_argument("--observe", action="store_true",
                    help="capture Syringe internals into the observability store")
    ap.add_argument("--run-tag", default="",
                    help="suffix isolating this run's results AND tau2's own "
                         "resume checkpoint (e.g. '_v2'). Required for a truly "
                         "fresh run: without it auto_resume reuses the previous "
                         "run's completed tasks. Same tag = resume.")
    ap.add_argument("--out", default=None,
                    help="results JSON path (default "
                         "results/tau2_<cond>_<domain><run-tag>.json)")
    args = ap.parse_args()

    if args.observe:
        os.environ["SYRINGE_OBSERVE"] = "1"

    from tau2.data_model.simulation import TextRunConfig
    from tau2.registry import registry
    from tau2.runner.batch import run_tasks

    from syringe import SyringeConfig
    from syringe.embeddings import OpenAIEmbeddingModel
    from syringe.eval.tau2 import register_syringe_agent
    from syringe.eval.tau2.agent import register_baseline_agents
    from syringe.llm import make_tier_llms, make_summary_llm

    from syringe.core.config import apply_env_ablation
    cfg = apply_env_ablation(
        SyringeConfig(context_budget=args.budget, generate_summaries=True,
                      cluster_threshold=0.55))
    summary_llm, reasoning_llm = make_tier_llms(cfg)
    register_syringe_agent(
        embedding_model=OpenAIEmbeddingModel(), config=cfg,
        summary_llm=summary_llm, reasoning_llm=reasoning_llm,
        recent_token_budget=args.recent_budget,
        observe_label=f"tau2 · {args.domain}")
    # B3 baselines (recent_history/resum/langmem) — registered unconditionally
    # (cheap, no API calls at registration time) so any subset of
    # --conditions can include them without a separate code path.
    register_baseline_agents(
        summary_llm=make_summary_llm(), langmem_model=args.langmem_model,
        recent_token_budget=args.recent_budget, amem_model=args.amem_model,
        llamaindex_model=args.llamaindex_model, mem0_model=args.mem0_model,
        zep_model=args.zep_model, sliding_window_k=args.sliding_window_k)

    _all_tasks = registry.get_tasks_loader(args.domain)()
    if args.task_ids_file:
        import json as _json
        _want = set(_json.load(open(args.task_ids_file)))
        tasks = [t for t in _all_tasks if t.id in _want]
        print(f"[task-ids-file] running {len(tasks)}/{len(_want)} requested tasks "
              f"(rest not found in {args.domain})", flush=True)
    else:
        tasks = _all_tasks[: args.tasks]
    print(f"tau2 {args.domain}: {len(tasks)} tasks | agent {args.agent_model} | "
          f"user {args.user_model} | budget {args.budget}\n")

    for cond in [c.strip() for c in args.conditions.split(",")]:
        print(f"=== condition: {cond} ===")
        config = TextRunConfig(
            domain=args.domain,
            agent=cond,
            llm_agent=args.agent_model,
            llm_args_agent={"temperature": 0.0},
            user="user_simulator",
            llm_user=args.user_model,
            llm_args_user={"temperature": 0.0},
            task_ids=[t.id for t in tasks],
            num_trials=1,
            max_steps=args.max_steps,
            max_concurrency=1,
            # NOTE: this names tau2's OWN internal resume checkpoint. It must
            # change whenever you want a genuinely fresh run -- auto_resume
            # below skips any (trial, task_id, seed) already recorded under
            # this name, so reusing a previous run's tag would silently
            # inherit its completed tasks instead of re-running them.
            save_to=f"syringe_tau2_{cond}_{args.domain}{args.run_tag}",
            # Without this, a save_path that already exists (any rerun, or a
            # growing --tasks N call for per-task early stopping) hits
            # tau2's interactive "resume? (y/n)" prompt and crashes with
            # EOFError under a non-interactive caller (subprocess, a
            # notebook cell) -- auto_resume=True answers "y" and correctly
            # SKIPS already-completed (trial, task_id, seed) tuples rather
            # than re-running them (tau2/runner/checkpoint.py try_resume).
            auto_resume=True,
        )
        from pathlib import Path
        save = Path(args.out) if args.out else Path(
            f"results/tau2_{cond}_{args.domain}{args.run_tag}.json")
        save.parent.mkdir(parents=True, exist_ok=True)
        print(f"[out] {save}  [resume-tag] {args.run_tag or '(none)'}", flush=True)
        results = run_tasks(config, tasks, save_path=save, console_display=True)

        def strict_reward(reward_info):
            # run_tasks() returns pydantic RewardInfo objects; the same field
            # read back from the saved JSON is a plain dict. Handle both, or
            # scoring crashes on the live path (AttributeError: no .get) while
            # working fine when re-reading results from disk.
            rb = (reward_info.get("reward_breakdown") if isinstance(reward_info, dict)
                  else getattr(reward_info, "reward_breakdown", None)) or {}
            if hasattr(rb, "model_dump"):
                rb = rb.model_dump()
            if not rb:
                return 0.0
            p = 1.0
            for v in rb.values():
                if isinstance(v, (int, float)):
                    p *= v
            return p

        strict_rewards = [strict_reward(s.reward_info)
                         for s in results.simulations if s.reward_info is not None]
        n = len(strict_rewards)
        pass1_strict = sum(1 for r in strict_rewards if r >= 1.0) / max(1, n)
        avg_r_strict = sum(strict_rewards) / max(1, n)
        print(f"\n  {cond}: pass@1={pass1_strict:.3f} avg_reward={avg_r_strict:.3f} n={n}\n")

        from syringe.observability.evallog import log_eval_run
        log_eval_run(
            benchmark="tau2", condition=cond, split=args.domain,
            params={"tasks": args.tasks, "budget": args.budget,
                    "max_steps": args.max_steps,
                    "ablation": os.getenv("SYRINGE_ABLATION")},
            models={"agent": args.agent_model, "user": args.user_model},
            metrics={"pass@1": pass1_strict, "avg_reward": avg_r_strict, "n": n},
            paper_table="T1")


if __name__ == "__main__":
    main()
