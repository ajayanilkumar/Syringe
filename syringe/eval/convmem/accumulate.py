"""Multi-session ACCUMULATION axis — the breaking-point study (strategy §9.4c).

The gap left open by "LLMs Get Lost in Multi-Turn Conversation" (Laban et al.,
ICLR 2026): that work is single-session / <=8k tokens and explicitly does NOT
stress long context. Real assistant users instead keep returning to the *same*
session across days, so one working-memory instance accumulates many sessions,
topic drift, and a snowballing history. No benchmark measures how memory
frameworks degrade along that axis. We construct it from convmem data by keeping
ONE memory instance alive across N samples (no reset) and probing after each
cumulative block: a degradation curve (accuracy down, prompt-tokens up vs. N).

INTERLEAVE (primary) vs STACK (control)
---------------------------------------
- STACK: ingest sample 1's sessions, then 2's, ... then N's, then probe. Unfair
  to sliding-window/recent-history, which only keep the last ~k turns: stacking
  just pushes old samples off their tail, so they "lose" for a trivial reason
  (they were never trying to hold old context). A stack curve mostly re-proves
  "sliding window forgets."
- INTERLEAVE (default): weave turns from the N samples together (round-robin
  over sessions) so answering any one sample's question requires recalling a
  topic that other topics interrupted. This stresses *selective topic recall
  under interference* — exactly what Tier-1 clustering is for — and is a fair,
  meaningful test for EVERY baseline (sliding window fails because the topic is
  genuinely out of its window, not because we artificially buried it).

Probing model: probe-after-accumulate. Build the combined memory of the N
samples in the block, then ask ALL N samples' questions against that one memory.
Each question keeps its own gold; the test is "answer your question despite the
other N-1 topics in memory."
"""
from __future__ import annotations

import hashlib as _hashlib
import json
import json as _json
import os as _os
import time as _time
from statistics import mean
from typing import Callable, Dict, List, Optional

from ...utils.tokens import count_tokens
from .agent import ConvContextManager
from .loader import ConvSample
from .runner import answer_question
from .score import score_qa, recall_at_k


def _ingest_fingerprint(turns: List[tuple]) -> str:
    """Identity of the exact turn sequence a snapshot was taken over.

    Guards resume against a changed N / max_turns / mode: those reshuffle
    ``turns``, so restoring at a stale index would ingest the wrong tail and
    attribute provenance to the wrong turns — a silently wrong recall@k rather
    than a loud failure. Hashes length + each turn's dia_id/content prefix.
    """
    h = _hashlib.sha256()
    h.update(str(len(turns)).encode())
    for role, content, dia_id, date in turns:
        h.update(f"|{dia_id}|{(content or '')[:80]}".encode("utf-8", "replace"))
    return h.hexdigest()[:16]


def _interleave_turns(samples: List[ConvSample]) -> List[tuple]:
    """Round-robin interleave (role, content) turns across the samples' sessions.

    We round-robin at the SESSION level across samples: take session 0 of every
    sample in turn, then session 1 of every sample, etc.; within a session, turns
    stay in order (a session is a coherent unit). This maximally interleaves
    *topics* (different samples) while keeping each session internally intact.
    Returns a flat ordered list of (role, content) with empties dropped.
    """
    # per-sample list of sessions, each a list of (role, content)
    per_sample: List[List[List[tuple]]] = []
    for s in samples:
        sess_list: List[List[tuple]] = []
        for sess in s.sessions:
            turns = _session_turns_with_date(sess)
            if turns:
                sess_list.append(turns)
        per_sample.append(sess_list)

    out: List[tuple] = []
    max_sessions = max((len(sl) for sl in per_sample), default=0)
    for si in range(max_sessions):
        for sl in per_sample:
            if si < len(sl):
                out.extend(sl[si])
    return out


def _session_turns_with_date(sess) -> List[tuple]:
    """``(role, content, dia_id, date)`` turns for a session.

    LoCoMo answers are heavily TEMPORAL ("when did X happen?") and the gold dates are
    computed from the per-session timestamp (turn says "yesterday", session is
    "8 May 2023" -> answer "7 May 2023"). Crucially the date must ride on EVERY turn,
    not just the session's first: selective retrieval may surface a later evidence turn
    WITHOUT the session head, so a head-only stamp leaves "yesterday" unanchored. We
    therefore return the raw content plus the date as structured fields; the recorder
    decides how to render it (Syringe stamps each retained turn; verbatim baselines
    stamp inline). ``dia_id`` is the gold evidence ref, carried for provenance recall.
    """
    date = getattr(sess, "timestamp", None)
    out = []
    for t in sess.turns:
        c = (t.get("content") or "").strip()
        if not c:
            continue
        # Date stamped INLINE on every turn's content so it travels with the turn
        # through any store/retrieve/summarize path uniformly across all conditions.
        stamped = f"[{date}] {c}" if date else c
        out.append((t.get("role", "user"), stamped, t.get("dia_id"), date))
    return out


def _truncate_sample(s: ConvSample, max_turns: int) -> ConvSample:
    """Return a copy of ``s`` whose sessions are truncated to <= ``max_turns`` total
    turns (whole sessions kept in order until the budget is hit; a final session is
    partially included if needed). QA is left intact — we still probe this sample."""
    from .loader import ConvSample as _CS, ConvSession as _CSess
    kept_sessions, used = [], 0
    for sess in s.sessions:
        if used >= max_turns:
            break
        room = max_turns - used
        turns = sess.turns[:room]
        if turns:
            kept_sessions.append(_CSess(session_id=sess.session_id, turns=turns,
                                        timestamp=sess.timestamp))
            used += len(turns)
    return _CS(sample_id=s.sample_id, sessions=kept_sessions, qa=s.qa, source=s.source)


def _stack_turns(samples: List[ConvSample]) -> List[tuple]:
    """STACK control: sample 1's sessions in full, then sample 2's, ... in order."""
    out: List[tuple] = []
    for s in samples:
        for sess in s.sessions:
            out.extend(_session_turns_with_date(sess))
    return out


def _stratified_sample(probe_qa: list, max_qa: int) -> list:
    """Cap ``probe_qa`` at ``max_qa`` by round-robining across ``qa.category``
    groups (in first-seen order) instead of taking a plain prefix slice.

    A naive ``probe_qa[:max_qa]`` is NOT a neutral subsample: LoCoMo's QA pairs
    are stored in file order by category, so a small enough N silently drops
    entire categories -- confirmed to completely exclude category 5 (the
    adversarial/unanswerable-question category, LoCoMo's hallucination-
    resistance signal) at N=40. Round-robining preserves each category's
    within-group order (so the sample is still deterministic/resumable) while
    keeping every category represented proportionally to its size."""
    if max_qa >= len(probe_qa):
        return probe_qa
    groups: Dict[str, list] = {}
    for qa in probe_qa:
        groups.setdefault(qa.category or "_none", []).append(qa)
    out: list = []
    idx = 0
    while len(out) < max_qa:
        progressed = False
        for g in groups.values():
            if idx < len(g):
                out.append(g[idx])
                progressed = True
                if len(out) == max_qa:
                    break
        if not progressed:
            break
        idx += 1
    return out


def run_block(samples: List[ConvSample], agent_llm, judge_llm,
              cm: ConvContextManager, mode: str = "interleave",
              n_probe_samples: int = 1, max_qa: Optional[int] = None,
              max_turns: Optional[int] = None, progress: bool = False,
              progress_every: int = 10,
              qa_checkpoint=None, qa_cond_name: Optional[str] = None,
              qa_block_tid: Optional[str] = None,
              ingest_ckpt_path: Optional[str] = None,
              ingest_every: int = 25) -> Dict[str, float]:
    """Ingest the N samples into ONE live ``cm`` (interleaved or stacked), then
    probe a FIXED question set against that combined memory. Returns block metrics.

    Probe set (important for a fair curve): by default we probe ONLY the first
    ``n_probe_samples`` samples' QA — a set that exists identically at every N >=
    n_probe_samples. This is deliberate: if we instead probed *all* N samples, the
    question set would change with N and the accuracy curve would confound "harder
    retrieval under interference" with "different/more questions." Fixing the
    probe set isolates the variable we care about: can the framework still answer
    the SAME early questions as more topics accumulate around them. ``max_qa``
    further caps total probed questions (cost control) deterministically.

    NOTE: caller owns ``cm`` lifecycle. ``cm.reset()`` runs ONCE here to build the
    block fresh; cumulative sample lists (1, 5, 10, ...) give the growing-instance
    curve (identical memory contents at each N regardless of probe order).

    Per-QA checkpointing (optional, for crash resumability WITHIN a block):
    if ``qa_checkpoint`` (a ``JSONLCheckpoint``) is given along with
    ``qa_cond_name``/``qa_block_tid``, each scored QA is persisted immediately
    under task_id ``f"{qa_block_tid}_qa{index}"``, and already-persisted QA
    pairs are loaded and SKIPPED (their stored result reused) rather than
    re-scored. Without this, the block-level checkpoint in
    ``run_accumulation_checkpointed`` only fires once the ENTIRE block (every
    QA answered + judged) finishes — a crash at QA 150/199 previously meant
    restarting that block from QA 1 on resume.
    """
    cm.reset()
    # Cap EACH sample's turns (not the global total) so the accumulation axis is
    # preserved: total ingested still grows with N, but each sample contributes a
    # bounded slice. CRITICAL for tractability — syringe runs a ~6-call LLM cascade
    # per recorded turn, so ingesting LoCoMo's full ~280-turn samples at N=10
    # (~5882 turns) is ~35k sequential calls = HOURS/cell. With max_turns_per_sample
    # the diagnostic finishes in minutes and the interference signal is preserved
    # (topics still interleaved; each just contributes a bounded window).
    cap_samples = samples
    if max_turns is not None:
        cap_samples = [_truncate_sample(s, max_turns) for s in samples]
    turns = (_interleave_turns(cap_samples) if mode == "interleave"
             else _stack_turns(cap_samples))
    _n_turns = len(turns)
    _t_ingest_start = _time.time() if progress else None

    # ---- resume ingest from a mid-block snapshot, if one is on disk --------
    # Ingest is thousands of sequential LLM calls at high N; without this a
    # pause here discards the whole block (the block-level checkpoint only
    # fires after ingest AND every QA complete).
    _start_i = 0
    # getattr, not a direct call: context managers are duck-typed here (test
    # doubles and baselines need not subclass ConvContextManager), so a missing
    # hook must mean "not snapshottable", not AttributeError.
    _snap = getattr(cm, "snapshot_ingest", None)
    _ingestable = (ingest_ckpt_path is not None and callable(_snap)
                   and callable(getattr(cm, "restore_ingest", None))
                   and _snap() is not None)
    if _ingestable and _os.path.exists(ingest_ckpt_path):
        try:
            with open(ingest_ckpt_path) as _f:
                _ck = _json.load(_f)
            # Only trust a snapshot taken over the SAME turn sequence: a changed
            # N / max_turns / mode silently reshuffles `turns`, and resuming at a
            # stale index would ingest the wrong tail and mislabel provenance.
            if _ck.get("fingerprint") == _ingest_fingerprint(turns):
                cm.restore_ingest(_ck["state"])
                _start_i = int(_ck.get("turns_done", 0))
                print(f"    [resume] ingest {_start_i}/{_n_turns} turns already "
                      f"in memory", flush=True)
            else:
                print("    [resume] ingest snapshot is for a different turn "
                      "sequence; re-ingesting from scratch", flush=True)
        except Exception as _e:
            print(f"    [resume] unreadable ingest snapshot ({_e}); "
                  f"re-ingesting from scratch", flush=True)
            _start_i = 0

    def _save_ingest(turns_done: int):
        if not _ingestable:
            return
        _state = cm.snapshot_ingest()
        if _state is None:
            return
        _tmp = ingest_ckpt_path + ".tmp"
        _os.makedirs(_os.path.dirname(ingest_ckpt_path) or ".", exist_ok=True)
        with open(_tmp, "w") as _f:
            _json.dump({"turns_done": turns_done, "n_turns": _n_turns,
                        "fingerprint": _ingest_fingerprint(turns),
                        "state": _state}, _f, default=str)
        _os.replace(_tmp, ingest_ckpt_path)   # atomic: never a half-written graph

    for _i, (role, content, dia_id, date) in enumerate(turns, 1):
        if _i <= _start_i:
            continue                      # already in the restored memory
        cm.record(role, content, dia_id=dia_id, date=date)
        if _ingestable and (_i % ingest_every == 0):
            _save_ingest(_i)
        if progress and (_i % progress_every == 0 or _i == _n_turns):
            _elapsed = _time.time() - _t_ingest_start
            _n_new = max(1, _i - _start_i)
            print(f"    ingest {_i}/{_n_turns} turns ({_elapsed:.0f}s elapsed, "
                  f"{_elapsed / _n_new:.2f}s/turn)", flush=True)
    if _ingestable and _n_turns > _start_i:
        _save_ingest(_n_turns)            # ingest complete: QA phase resumes clean

    # content prefix -> evidence id (dia_id), so recall@k can tell which gold
    # evidence turns/sessions made it into the retrieved context. Built from the
    # SAME (capped) sessions we ingested. Mirrors runner.run_sample.
    # ``ingested_dia`` is the set of evidence ids actually present after truncation;
    # recall@k is scored only against evidence that was ingestible, so the harness's
    # max_turns cap doesn't unfairly penalize the memory for turns it never saw.
    content_to_dia = {}
    ingested_dia = set()
    for s in cap_samples:
        for sess in s.sessions:
            for t in sess.turns:
                c = (t.get("content") or "").strip()
                dia = t.get("dia_id")
                if c and dia:
                    content_to_dia[c[:60]] = dia
                    ingested_dia.add(dia)

    # Fixed probe set: first n_probe_samples' QA (present at every N), optionally
    # capped at max_qa for cost. Deterministic order -> resumable + comparable.
    probe_qa = []
    for s in samples[:max(1, n_probe_samples)]:
        for qa in s.qa:
            probe_qa.append(qa)
    # Ablations need an EXACT, pinned probe set -- the same questions for every
    # arm -- which the stratified cap can't express. SYRINGE_QA_IDS names a JSON
    # file of question strings; when set it replaces the cap entirely.
    _qa_ids_file = _os.getenv("SYRINGE_QA_IDS")
    if _qa_ids_file:
        with open(_qa_ids_file) as _fh:
            _want = json.load(_fh)
        _by_q = {(getattr(qa, "question", "") or "").strip(): qa for qa in probe_qa}
        probe_qa = [_by_q[q] for q in _want if q in _by_q]
        _missing = [q for q in _want if q not in _by_q]
        if _missing:
            raise ValueError(
                f"SYRINGE_QA_IDS: {len(_missing)} question(s) not in the probe "
                f"set -- the arms would not be comparable. First: {_missing[0]!r}")
    elif max_qa is not None:
        probe_qa = _stratified_sample(probe_qa, max_qa)

    accs: List[float] = []
    f1s: List[float] = []
    recs: List[float] = []
    ptoks: List[int] = []
    by_cat: Dict[str, List[float]] = {}
    by_cat_f1: Dict[str, List[float]] = {}
    by_cat_rec: Dict[str, List[float]] = {}
    per_qa_details: List[dict] = []   # full per-QA record for post-hoc diagnosis
    _n_qa = len(probe_qa)
    _t_qa_start = _time.time() if progress else None
    _qa_resumable = qa_checkpoint is not None and qa_cond_name and qa_block_tid
    _n_resumed = 0
    for _qi, qa in enumerate(probe_qa, 1):
        _qa_tid = f"{qa_block_tid}_qa{_qi}" if _qa_resumable else None
        _prior = (qa_checkpoint.is_done(qa_cond_name, _qa_tid)
                  if _qa_resumable else False)
        if _prior:
            # Already scored in an earlier (crashed) attempt at this block --
            # reuse the persisted result instead of re-answering/re-judging.
            _rec = next(r for r in qa_checkpoint.for_condition(qa_cond_name)
                        if r.task_id == _qa_tid)
            d = _rec.metrics
            judge, f1_v, rec = d["judge"], d["f1"], d.get("recall_at_k")
            pt = d["prompt_tokens"]
            per_qa_details.append(d["detail"])
            _n_resumed += 1
        else:
            ctx = cm.context(qa.question)
            pt = count_tokens(ctx) + count_tokens(qa.question)
            pred = answer_question(agent_llm, ctx, qa.question)
            is_abst = bool(getattr(qa, "adversarial", False))
            sc = score_qa(qa.question, qa.answer, pred, judge_llm, adversarial=is_abst,
                          category=qa.category)
            judge = sc["judge"] if sc["judge"] is not None else 0.0
            f1_v = sc["f1"]
            # recall@k (Axis 2, memory quality): which gold-evidence turns/sessions'
            # content made it into the retrieved context? None when no gold evidence
            # (e.g. adversarial) so it doesn't dilute the average.
            # recall@k provenance: prefer the system's OWN report of which evidence turns
            # it injected (Syringe maps injected turn_ids -> dia_id). This is exact and
            # paraphrase-proof. Verbatim baselines return None here, so we fall back to the
            # content-substring probe (correct for them since they store text verbatim).
            prov = cm.injected_provenance()
            if prov is not None:
                retrieved_dia = [d for d in prov if d]
            else:
                retrieved_dia = [dia for pref, dia in content_to_dia.items() if pref in ctx]
            # fair denominator: only evidence that survived truncation (was ingestible)
            gold_ev = getattr(qa, "evidence", None)
            gold_ingestible = [g for g in (gold_ev or []) if g in ingested_dia]
            rec = recall_at_k(retrieved_dia, gold_ingestible)
            detail = {
                "qid": getattr(qa, "qid", None),
                "category": qa.category,
                "question": qa.question,
                "gold_answer": qa.answer,
                "pred_answer": pred,
                "judge": judge,
                "f1": f1_v,
                "recall_at_k": rec,
                "prompt_tokens": pt,
                "retrieved_context": ctx,
                "gold_evidence_ids": gold_ev,
                "gold_ingestible_ids": gold_ingestible,
                "retrieved_evidence_ids": retrieved_dia,
                "missed_evidence_ids": [g for g in gold_ingestible if g not in retrieved_dia],
                # turn_ids of the gold evidence (None for conditions with no such
                # mapping) -- the join key for stage-attributed miss analysis.
                "gold_turn_ids": getattr(cm, "turn_ids_for", lambda _ids: None)(gold_ingestible),
            }
            per_qa_details.append(detail)
            if _qa_resumable:
                from ..checkpoint import CheckpointRecord
                _qa_rec = CheckpointRecord(
                    qa_cond_name, _qa_tid,
                    metrics={"judge": judge, "f1": f1_v, "recall_at_k": rec,
                             "prompt_tokens": pt, "detail": detail})
                qa_checkpoint.append(_qa_rec, validate=False)
        accs.append(judge)
        f1s.append(f1_v)
        ptoks.append(pt)
        by_cat.setdefault(qa.category or "all", []).append(judge)
        by_cat_f1.setdefault(qa.category or "all", []).append(f1_v)
        if rec is not None:
            recs.append(rec)
            by_cat_rec.setdefault(qa.category or "all", []).append(rec)
        if progress and (_qi % progress_every == 0 or _qi == _n_qa):
            _elapsed = _time.time() - _t_qa_start
            _eta = (_elapsed / max(1, _qi - _n_resumed)) * (_n_qa - _qi)
            _resume_note = f", {_n_resumed} resumed" if _n_resumed else ""
            print(f"    QA {_qi}/{_n_qa} ({_elapsed:.0f}s elapsed, "
                  f"~{_eta:.0f}s remaining{_resume_note})", flush=True)

    return {
        "n_accumulated": len(samples),
        "mode": mode,
        "n_turns": len(turns),
        "n_probe_samples": max(1, n_probe_samples),
        "reward": mean(accs) if accs else 0.0,         # Axis 1: LLM-judge (back-compat)
        "f1": mean(f1s) if f1s else 0.0,               # Axis 1: paper metric (LoCoMo)
        "recall_at_k": mean(recs) if recs else None,   # Axis 2: memory retrieval quality
        "n_qa": len(accs),
        "n_qa_recall": len(recs),
        "avg_prompt_tokens": mean(ptoks) if ptoks else 0.0,
        "by_category": {k: mean(v) for k, v in by_cat.items()},
        "by_category_f1": {k: mean(v) for k, v in by_cat_f1.items()},
        "by_category_recall": {k: mean(v) for k, v in by_cat_rec.items()},
        "per_qa": per_qa_details,   # full per-QA detail for post-hoc diagnosis
    }


def run_accumulation_checkpointed(
    checkpoint,
    conditions: Dict[str, Callable[[], ConvContextManager]],
    samples: List[ConvSample],
    agent_llm, judge_llm,
    n_grid: Optional[List[int]] = None,
    mode: str = "interleave",
    n_probe_samples: int = 1,
    max_qa: Optional[int] = None,
    max_turns: Optional[int] = None,
    progress: bool = True,
    ingest_every: int = 25,
):
    """Resumable accumulation sweep over (condition x N).

    For each condition and each N in ``n_grid``, build the block from the FIRST N
    samples (cumulative, so curves are nested and comparable) and record one
    checkpoint per (condition, N). ``conditions`` maps name -> zero-arg cm factory.
    The checkpoint task_id encodes ``mode`` and N so interleave/stack runs and
    different grids coexist in one file.

    ``n_probe_samples`` / ``max_qa`` fix the probe question set (see ``run_block``):
    the SAME early questions are scored at every N, so the accuracy curve isolates
    interference, not question-count growth — and cost stays bounded (without this,
    N=10 on LoCoMo probes ~2000 QA = ~10x the calls of N=1).

    CAUTION: for the probe set to actually be the same at every N (the
    documented invariant), ``n_probe_samples`` must be <= min(n_grid), since
    ``run_block`` reads ``samples[:n_probe_samples]`` but is called with only
    ``samples[:n]`` in scope for point N. This function clamps
    ``n_probe_samples`` to ``min(n_grid)`` and warns rather than passing a
    value that would silently shrink the probe set at small N — e.g. calling
    with n_probe_samples=6 and n_grid=[1,3,6] would probe just 1 sample's QA
    at N=1, 3 samples' at N=3, and only the full 6 at N=6, so the "curve"
    would partly measure a growing QUESTION set, not growing interference.
    """
    from ..checkpoint import CheckpointRecord, JSONLCheckpoint
    from ..api_guard import APIUnavailable
    from ..spend import BudgetExceeded

    # Per-QA checkpoint: a SIBLING file next to the block-level one
    # (<path>.qa.jsonl), so a crash mid-block (e.g. QA 150/199) resumes from
    # QA 151 instead of redoing the whole block. Records for a block are
    # pruned from this file once that block's own CheckpointRecord is
    # written (success OR error) -- it's a scratch pad for in-flight work
    # only, not a permanent second source of truth alongside ``checkpoint``.
    qa_ckpt_path = getattr(checkpoint, "path", None)
    qa_checkpoint = (JSONLCheckpoint(qa_ckpt_path + ".qa.jsonl")
                     if qa_ckpt_path else None)

    # Ingest snapshots: one serialized memory per (condition, block) under a
    # sibling <path>.ingest/ dir, so a pause DURING ingest resumes mid-block
    # instead of re-paying for every turn already ingested. Like the per-QA
    # file this is in-flight scratch only — deleted once the block's own
    # CheckpointRecord lands.
    _ingest_dir = (qa_ckpt_path + ".ingest") if qa_ckpt_path else None

    def _ingest_ckpt_path(cond_name: str, block_tid: str):
        if not _ingest_dir:
            return None
        safe = "".join(c if c.isalnum() or c in "-_." else "_"
                       for c in f"{cond_name}_{block_tid}")
        return _os.path.join(_ingest_dir, f"{safe}.json")

    def _drop_ingest_ckpt(cond_name: str, block_tid: str):
        p = _ingest_ckpt_path(cond_name, block_tid)
        if p and _os.path.exists(p):
            try:
                _os.remove(p)
            except OSError:
                pass

    def _prune_qa_checkpoint(cond_name: str, block_tid: str):
        if qa_checkpoint is None:
            return
        prefix = f"{block_tid}_qa"
        keep = {k: r for k, r in qa_checkpoint._done.items()
               if not (k[0] == cond_name and k[1].startswith(prefix))}
        if len(keep) == len(qa_checkpoint._done):
            return
        qa_checkpoint._done = keep
        with open(qa_checkpoint.path, "w") as f:
            for r in keep.values():
                f.write(json.dumps({"condition": r.condition, "task_id": r.task_id,
                                    "metrics": r.metrics, "error": r.error}) + "\n")

    n_grid = n_grid or [1, 5, 10, 15]
    n_grid = [n for n in n_grid if n <= len(samples)]
    if n_grid and n_probe_samples > min(n_grid):
        import warnings
        warnings.warn(
            f"[convmem accumulate] n_probe_samples={n_probe_samples} > "
            f"min(n_grid)={min(n_grid)}: clamping to {min(n_grid)} so the "
            f"probe set is identical at every N (see run_block's docstring "
            f"on why a per-N-varying probe set invalidates the curve).")
        n_probe_samples = min(n_grid)
    total = len(conditions) * len(n_grid)
    done = 0
    for cond_name, factory in conditions.items():
        for n in n_grid:
            tid = f"{mode}_N{n}"
            # is_complete, not is_done: a block that failed (spend cap, crash,
            # transient API error) is recorded with a placeholder 0.0 so the
            # sweep can continue. Skipping it on resume would make that zero
            # the permanent, reported result for a block that never ran.
            if checkpoint.is_complete(cond_name, tid):
                done += 1
                continue
            if checkpoint.failed(cond_name, tid):
                print(f"  [retry] {cond_name} {tid}: previous attempt errored", flush=True)
            from contextlib import nullcontext
            from ...observability.recorder import observed_baseline_session
            # Syringe conditions get a session per (condition, N) block via
            # their own Syringe() construction inside run_block's cm.reset().
            # Baselines have no Syringe graph, so give them the same
            # granularity explicitly — one real observability session per
            # block, labeled to match, instead of the stale-tracer-avoidance
            # use_tracer(None) this used to be (which correctly prevented
            # misattribution but also meant zero capture for baselines).
            _scope = (nullcontext() if cond_name.startswith("syringe")
                      else observed_baseline_session(
                          f"convmem {mode} · {cond_name} · N{n}", benchmark="convmem"))
            try:
                with _scope:
                    m = run_block(samples[:n], agent_llm, judge_llm, factory(),
                                  mode=mode, n_probe_samples=n_probe_samples,
                                  max_qa=max_qa, max_turns=max_turns,
                                  progress=progress,
                                  qa_checkpoint=qa_checkpoint,
                                  qa_cond_name=cond_name, qa_block_tid=tid,
                                  ingest_ckpt_path=_ingest_ckpt_path(cond_name, tid),
                                  ingest_every=ingest_every)
                checkpoint.append(CheckpointRecord(cond_name, tid, metrics=m))
                _prune_qa_checkpoint(cond_name, tid)
                _drop_ingest_ckpt(cond_name, tid)   # block done: graph no longer needed
            except (APIUnavailable, BudgetExceeded):
                # Fatal by design: the API is down or the cap is spent.
                # Recording these as a per-unit 0.0 would convert an
                # infrastructure failure into a scored model failure and
                # burn the rest of the run doing it. Halt at the last
                # checkpoint instead; re-running resumes.
                raise
            except Exception as e:
                checkpoint.append(CheckpointRecord(
                    cond_name, tid,
                    metrics={"reward": 0.0, "n_accumulated": n, "mode": mode},
                    error=str(e)[:300]))
                # NOTE: per-QA progress made before the exception is deliberately
                # LEFT in qa_checkpoint (not pruned) -- if this block is retried
                # (same cond_name/tid), run_block picks up from the first
                # unscored QA instead of redoing already-scored ones.
            done += 1
            if progress:
                last = checkpoint.records()[-1]
                m = last.metrics
                # null-safe: on the error path the record has no f1/reward/recall keys
                def _f(x): return f"{x:.2f}" if isinstance(x, (int, float)) else "—"
                rec = m.get("recall_at_k")
                rec_s = f" recall@k={_f(rec)}" if rec is not None else ""
                print(f"[{done}/{total}] {cond_name} {tid}: "
                      f"f1={_f(m.get('f1'))} judge={_f(m.get('reward'))}{rec_s} "
                      f"qa={m.get('n_qa')} turns={m.get('n_turns')} "
                      f"toks={m.get('avg_prompt_tokens', 0):.0f}"
                      + (f" ERR={last.error}" if last.error else ""))
    return checkpoint
