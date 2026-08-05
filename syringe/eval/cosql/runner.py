"""Checkpointed CoSQL runner: per-dialogue execution accuracy + tokens."""
from __future__ import annotations

from statistics import mean
from typing import Callable, List, Optional

from .agent import CoSQLAgent, CoSQLContext, DialogueTrace
from .loader import CoSQLDialogue


def run_dialogue(dialogue: CoSQLDialogue, llm, context_manager: CoSQLContext,
                 cosql_dir: Optional[str] = None) -> DialogueTrace:
    return CoSQLAgent(llm, context_manager, cosql_dir=cosql_dir).run(dialogue)


def run_cosql_checkpointed(checkpoint, conditions: dict,
                           dialogues: List[CoSQLDialogue], llm,
                           cosql_dir: Optional[str] = None,
                           progress: bool = True):
    """Resumable run over (condition x dialogue). One checkpoint record per
    dialogue with accuracy, callback-accuracy, turns, and avg prompt tokens.

    ``conditions`` maps name -> zero-arg context-manager factory. Returns the
    checkpoint (``.summary()`` aggregates; "reward" == per-dialogue accuracy).
    """
    from ..api_guard import APIUnavailable
    from ..spend import BudgetExceeded
    from ..checkpoint import CheckpointRecord

    total = len(conditions) * len(dialogues)
    done = 0
    for cond_name, factory in conditions.items():
        for d in dialogues:
            tid = d.dialogue_id
            # is_complete: retry dialogues whose previous attempt errored
            # (see JSONLCheckpoint.is_complete).
            if checkpoint.is_complete(cond_name, tid):
                done += 1
                continue
            from contextlib import nullcontext
            from ...observability import span
            from ...observability.recorder import observed_baseline_session
            # Syringe conditions get a session per dialogue via their own
            # Syringe() construction inside run_dialogue (reset() -> a fresh
            # graph -> a fresh Recorder -> a fresh tracer). Baseline
            # conditions have no Syringe graph at all, so without this they'd
            # either get zero capture or (worse) misattribute onto a stale
            # tracer left by a PRIOR syringe dialogue in the same process —
            # give them the same per-dialogue session granularity explicitly,
            # labeled to match syringe's "<condition> · <database_id>" pattern
            # so both show up consistently in the observability UI.
            _scope = (nullcontext() if cond_name.startswith("syringe")
                      else observed_baseline_session(
                          f"cosql {cond_name} · {d.database_id}", benchmark="cosql"))
            with _scope, span("eval.cosql.dialogue", condition=cond_name,
                              dialogue_id=tid) as _sp:
                try:
                    trace = run_dialogue(d, llm, factory(), cosql_dir=cosql_dir)
                    cb = [t for t in trace.turns if t.is_callback]
                    acc = trace.accuracy
                    # An empty dialogue (no scorable turns) has undefined accuracy ->
                    # record as an error rather than a fake 0 (deterministic scoring).
                    err = trace.error
                    if acc != acc:  # nan
                        acc, err = 0.0, (err or "no scorable turns (empty dialogue)")
                    metrics = {
                        "reward": acc,                     # exec accuracy (all turns)
                        "accuracy": acc,
                        "n_turns": len(trace.turns),
                        "avg_prompt_tokens": trace.avg_prompt_tokens,
                        "db": d.database_id,
                    }
                    if cb:
                        metrics["callback_accuracy"] = mean(1.0 if t.correct else 0.0 for t in cb)
                        metrics["n_callbacks"] = len(cb)
                        # per-callback (distance, correct, source_in_context) for
                        # by-distance analysis (F2) and recall@k (Axis-2).
                        metrics["callbacks"] = [
                            {"distance": t.callback_distance, "correct": bool(t.correct),
                             "source_in_context": t.source_in_context,
                             "query": t.question,
                             "source_turn_index": t.source_turn_index,
                             "referenced_turn_indices": t.referenced_turn_indices}
                            for t in cb
                        ]
                        # recall@k: fraction of callbacks whose source turn was
                        # actually in the assembled context. Only over callbacks
                        # where the condition EXPOSES referenced_turn_indices
                        # (source_in_context is not None) -- conditions that
                        # don't track turn identity (e.g. Mem0's fact store)
                        # are excluded from this metric rather than counted
                        # as misses (see CoSQLContext.referenced_turn_indices).
                        scored = [t for t in cb if t.source_in_context is not None]
                        if scored:
                            metrics["callback_recall_at_k"] = mean(
                                1.0 if t.source_in_context else 0.0 for t in scored)
                            metrics["n_callbacks_recall_scored"] = len(scored)
                    rec = CheckpointRecord(cond_name, tid, metrics, error=err)
                    if err:
                        _sp.mark_degraded(RuntimeError(err), dialogue_id=tid)
                except (APIUnavailable, BudgetExceeded):
                    # Fatal by design: the API is down or the cap is spent.
                    # Recording these as a per-unit 0.0 would convert an
                    # infrastructure failure into a scored model failure and
                    # burn the rest of the run doing it. Halt at the last
                    # checkpoint instead; re-running resumes.
                    raise
                except Exception as e:
                    _sp.mark_degraded(e, dialogue_id=tid)
                    rec = CheckpointRecord(cond_name, tid,
                                           {"reward": 0.0, "accuracy": 0.0, "n_turns": 0},
                                           error=f"runner exception: {e}"[:200])
            checkpoint.append(rec)
            done += 1
            if progress:
                m = rec.metrics
                cba = m.get("callback_accuracy")
                print(f"[{done}/{total}] {cond_name} {tid} ({m.get('db')}): "
                      f"acc={m.get('accuracy'):.2f} turns={m.get('n_turns')}"
                      + (f" cb_acc={cba:.2f}" if cba is not None else "")
                      + (f" ERR={rec.error[:40]}" if rec.error else ""))
    return checkpoint
