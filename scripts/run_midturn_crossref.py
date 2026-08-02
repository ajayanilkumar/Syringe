"""Harness for the mid-turn cross-reference experiment (EXPERIMENT_midturn_crossref.md).

Ingests a generated convo through Syringe, draws the final query, and measures
whether the ANCHOR turns (the gold evidence) surface — the hard-reference recall
that the whole experiment turns on. Emits the §5 report table as JSON + markdown.

Runs (config overrides per the doc's 4-run design):
    baseline        full system, defaults                       [runnable now]
    facts_nolink    extract_facts_llm=True                      [needs fix: flag is unwired]
    facts_link      extract_facts_llm + use_fact_links=True      [needs fix: flag + edge pass]

Only baseline is runnable on the current codebase (facts seam is unwired — see
doc §6 implementation reality check). The harness still *defines* the other runs
so adding the fix needs zero harness changes — unknown config keys are detected
and that run is reported as "pending-fix" instead of silently passing.

Gold = anchor turns must appear in ``dose.referenced_turn_ids``. We also log
bridge↔anchor / query↔anchor overlap so each pass/miss is explainable (doc §6:
shared-object vs no-shared-object sub-regimes).

Backend: OpenAI cascade LLM (codebase default provider) + Gemini embeddings
(held constant so the reference-link cosine threshold stays calibrated — FINDINGS F5).
Requires OPENAI_API_KEY + GOOGLE_API_KEY/GEMINI_API_KEY (.env).
Run:  python scripts/run_midturn_crossref.py --runs baseline --styles elliptical explicit
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv(usecwd=True))
except Exception:
    pass

from syringe import Syringe, SyringeConfig, ResearchProtocol
from syringe.core.config import SyringeConfig as _Cfg

DATA_DIR = Path(__file__).resolve().parent / "data" / "midturn"
RESULTS_DIR = DATA_DIR / "results"

# Config overrides per run. Keys not present on SyringeConfig => run is "pending-fix".
# facts_nolink/facts_link force completeness_check=False (strict) — mandatory per
# FINDINGS F7: the completeness back-fill can carry a "hit" with anchor_rank=None
# regardless of whether the fact edge did anything, which would make a real
# fact-edge win invisible. baseline/baseline_strict stay as the two diagnostic
# conditions (with/without the safety net) for comparison.
RUNS: Dict[str, dict] = {
    "baseline": {},
    # strict = no recall safety-net back-fill, so a hit means the cross-reference
    # ROUTING/LINKING surfaced the anchor, not the completeness_check sweep.
    "baseline_strict": {"completeness_check": False},
    "facts_nolink": {"extract_facts_llm": True, "completeness_check": False},
    "facts_link": {"extract_facts_llm": True, "use_fact_links": True,
                  "completeness_check": False},
}

_STOP = set("the a an and or of to in on at for with is are be this that those these "
            "we i you it they will would should could can may might do does did from "
            "about into our your their its as so if when what which who how why make "
            "sure just also new use using get got need any some not no yes".split())


def _words(text: str) -> set:
    toks = re.findall(r"[a-z0-9][a-z0-9\-]+", text.lower())
    return {t for t in toks if t not in _STOP and len(t) > 2}


def _overlap(a: str, b: str) -> List[str]:
    return sorted(_words(a) & _words(b))


# Model backend. Follows the CODEBASE DEFAULTS (config.py): OpenAI LLM
# (llm_provider="openai", summary=gpt-5.4-nano / reasoning=gpt-5.4-mini) built
# via the provider factory, + GEMINI embeddings (embedding_model="gemini-embedding-001").
# Why this split:
#   * The two-tier cascade LLM used to run on Anthropic (claude-sonnet-4-5); that
#     key is out of credit, and the codebase default provider is now OpenAI, so we
#     let the provider factory build the LLM from config (needs OPENAI_API_KEY).
#   * The EMBEDDING side stays on GEMINI on purpose. Syringe's reference-link
#     Stage-1 gate (reference_similarity_threshold=0.70) is an absolute cosine
#     cutoff calibrated to Gemini's distribution. Swapping the embedding model
#     (e.g. to OpenAI or MiniLM) changes that distribution and can flip baseline
#     recall — a model-swap artifact, NOT a real architecture gap (see FINDINGS
#     F5). Holding the embedding space constant means any miss we see is a
#     genuine chained-reference gap, and the baseline-vs-treatment delta stays
#     comparable.
# Override via SYRINGE_EMBED_MODEL / SYRINGE_LLM_PROVIDER / SYRINGE_{SUMMARY,REASONING}_MODEL.
# SYRINGE_EMBED_PROVIDER: "gemini" (default) | "openai". OpenAI is a fallback for when
# the Gemini free-tier embedding quota is exhausted (F12). IMPORTANT (F5): OpenAI's cosine
# distribution differs from Gemini's, so absolute numbers and the
# reference_similarity_threshold calibration are NOT comparable across providers —
# but the baseline-vs-treatment DELTA stays valid as long as BOTH runs use the
# same provider. Never mix providers in one comparison.
EMBED_PROVIDER = os.getenv("SYRINGE_EMBED_PROVIDER", "gemini").lower()
_DEFAULT_EMBED_MODEL = {"gemini": "gemini-embedding-001", "openai": "text-embedding-3-small"}
EMBED_MODEL = os.getenv("SYRINGE_EMBED_MODEL", _DEFAULT_EMBED_MODEL.get(EMBED_PROVIDER, "gemini-embedding-001"))


def _make_embedding_model():
    if EMBED_PROVIDER == "openai":
        from syringe.embeddings import OpenAIEmbeddingModel
        return OpenAIEmbeddingModel(model=EMBED_MODEL)
    from syringe.embeddings import GeminiEmbeddingModel
    return GeminiEmbeddingModel(model=EMBED_MODEL)


def _build_syringe(overrides: dict):
    """Construct a fresh Syringe (OpenAI cascade LLM + Gemini|OpenAI embeddings) with
    config overrides. Returns (syringe, unsupported_keys). Memory is per-instance,
    so one per convo. Needs OPENAI_API_KEY (+ GOOGLE_API_KEY when embeddings=gemini).

    The LLM is built through the provider factory so it honours the codebase's
    configured provider/models (config.llm_provider + summary_model/reasoning_model),
    rather than hardcoding a provider here.
    """
    from syringe.llm import make_summary_llm, make_reasoning_llm

    valid = {f.name for f in dataclasses.fields(_Cfg)}
    unsupported = sorted(k for k in overrides if k not in valid)
    clean = {k: v for k, v in overrides.items() if k in valid}
    config = SyringeConfig(context_budget=8000, generate_summaries=True, **clean)
    sg = Syringe(
        protocol=ResearchProtocol(),
        embedding_model=_make_embedding_model(),
        summary_llm=make_summary_llm(config),
        reasoning_llm=make_reasoning_llm(config),
        config=config,
    )
    return sg, unsupported


def _anchor_rank(scored_turns, anchor_ids: set) -> Optional[int]:
    for i, st in enumerate(scored_turns):
        if st.turn_id in anchor_ids:
            return i + 1  # 1-based rank, best-first
    return None


def run_one(convo: dict, overrides: dict) -> dict:
    """Ingest convo, draw final query, return metrics for one (convo, run)."""
    sg, unsupported = _build_syringe(overrides)
    if unsupported:
        return {"status": "pending-fix", "unsupported_keys": unsupported}

    exchanges = convo["exchanges"]
    anchor_idx = set(convo["labels"]["anchor_exchange_indices"])
    bridge_idx = convo["labels"]["bridge_exchange_index"]

    # Ingest in order; map exchange-index -> assigned turn_id.
    turn_ids: List[int] = []
    for ex in exchanges:
        node = sg.inject_messages([
            {"role": "user", "content": ex["user"]},
            {"role": "assistant", "content": ex["assistant"]},
        ])
        turn_ids.append(node.turn_id)

    anchor_turn_ids = {turn_ids[i] for i in anchor_idx}
    bridge_turn_id = turn_ids[bridge_idx]

    dose = sg.draw(convo["final_query"])
    ref = set(dose.referenced_turn_ids)
    rt = dose.metadata.get("route_trace")
    scored = list(getattr(rt, "scored_turns", []) or [])

    hit = bool(anchor_turn_ids & ref)
    bridge_hit = bridge_turn_id in ref

    # explainability: overlap between bridge/query and the anchor text
    anchor_text = " ".join(exchanges[i]["user"] + " " + exchanges[i]["assistant"]
                           for i in anchor_idx)
    bridge_text = exchanges[bridge_idx]["user"] + " " + exchanges[bridge_idx]["assistant"]
    return {
        "status": "ok",
        "hard_ref_recall": int(hit),
        "anchor_rank": _anchor_rank(scored, anchor_turn_ids),
        "bridge_hit": int(bridge_hit),
        "tokens": dose.total_tokens,
        "routed_via": getattr(rt, "routed_via", None),
        "n_routed_clusters": len(getattr(rt, "routed_clusters", []) or []),
        "n_scored_turns": len(scored),
        # diagnostics (doc §6): which sub-regime is this seed in?
        "bridge_anchor_overlap": _overlap(bridge_text, anchor_text),
        "query_anchor_overlap": _overlap(convo["final_query"], anchor_text),
        "anchor_turn_ids": sorted(anchor_turn_ids),
        "bridge_turn_id": bridge_turn_id,
    }


def _load(seed: str, style: str) -> Optional[dict]:
    p = DATA_DIR / f"{seed}_{style}.json"
    return json.loads(p.read_text()) if p.exists() else None


def _md_table(rows: List[dict]) -> str:
    cols = ["seed", "mechanism", "style", "run", "recall", "anchor_rank",
            "bridge_hit", "tokens", "routed_via", "bridge∩anchor", "query∩anchor"]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        status = r.get("status")
        if status == "pending-fix":
            cells = [r["seed"], r["mechanism"], r["style"], r["run"],
                     "PENDING", "-", "-", "-", f"needs {r['unsupported_keys']}", "-", "-"]
        elif status != "ok":
            note = (r.get("error") or status or "?")[:40]
            cells = [r["seed"], r["mechanism"], r["style"], r["run"],
                     "ERR", "-", "-", "-", note, "-", "-"]
        else:
            cells = [r["seed"], r["mechanism"], r["style"], r["run"],
                     str(r["hard_ref_recall"]), str(r["anchor_rank"]),
                     str(r["bridge_hit"]), str(r["tokens"]), str(r["routed_via"]),
                     str(len(r["bridge_anchor_overlap"])), str(len(r["query_anchor_overlap"]))]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=["baseline"], choices=list(RUNS))
    ap.add_argument("--styles", nargs="*", default=["elliptical", "explicit"])
    ap.add_argument("--seeds", nargs="*",
                    default=["infra", "datapipe", "mobile", "ml"],
                    help="default excludes held-out 'oncall'.")
    ap.add_argument("--out", default=None, help="results json path (default under data/midturn/results).")
    args = ap.parse_args()

    if EMBED_PROVIDER == "gemini" and not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        raise SystemExit("Set GOOGLE_API_KEY / GEMINI_API_KEY (.env) for Gemini embeddings, "
                         "or set SYRINGE_EMBED_PROVIDER=openai.")
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY (.env). The cascade LLM runs on OpenAI "
                         "(codebase default provider).")
    print(f"[backend] embeddings={EMBED_PROVIDER}:{EMBED_MODEL}  LLM=openai (factory)")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = Path(args.out) if args.out else RESULTS_DIR / "results.json"

    def _flush(rows):
        """Persist after every cycle so a mid-run quota/cap failure still leaves
        the partial table on disk (free-tier runs can die at any point)."""
        out_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
        (RESULTS_DIR / "results.md").write_text(_md_table(rows) + "\n")

    rows: List[dict] = []
    for seed in args.seeds:
        for style in args.styles:
            convo = _load(seed, style)
            if convo is None:
                print(f"  skip {seed}_{style} (not generated)")
                continue
            for run in args.runs:
                tag = f"{seed}/{style}/{run}"
                print(f"  running {tag} ...", flush=True)
                try:
                    res = run_one(convo, RUNS[run])
                except Exception as e:  # e.g. daily-cap 429 that outlives retries
                    res = {"status": "error", "error": str(e)[:200]}
                    print(f"    ERROR: {res['error']}")
                res.update(seed=seed, style=style, run=run,
                           mechanism=convo.get("failure_mechanism", "?"))
                rows.append(res)
                if res.get("status") == "ok":
                    print(f"    recall={res['hard_ref_recall']} rank={res['anchor_rank']} "
                          f"bridge_hit={res['bridge_hit']} via={res['routed_via']} "
                          f"b∩a={len(res['bridge_anchor_overlap'])} "
                          f"q∩a={len(res['query_anchor_overlap'])}")
                elif res.get("status") == "pending-fix":
                    print(f"    {res['status']}: needs {res.get('unsupported_keys')}")
                _flush(rows)  # incremental checkpoint

    print(f"\nwrote {out_json}")
    print(f"wrote {RESULTS_DIR / 'results.md'}\n")
    print(_md_table(rows))


if __name__ == "__main__":
    main()