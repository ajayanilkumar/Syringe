"""Generate synthetic mid-turn cross-reference conversations for the experiment in
``EXPERIMENT_midturn_crossref.md``.

The hard regime under test: a turn that is *primarily* about topic D but carries a
single **weak** clause referencing an earlier anchor fact from topic A. We measure
whether Syringe surfaces the A-evidence on a later query that can only be answered
by chaining bridge -> anchor.

Design (anti-overfitting protocol, doc §7):
  * Gemini writes ALL natural language. We never hand-author the bridge clause to
    be "beatable" — we only fix the *structure* and the *failure mechanism*.
  * Gold labels are computed from segment boundaries (construction-time), never
    self-reported by the model and never redrawn after seeing retrieval results.
  * Seeds vary the *failure mechanism* (elliptical / pronominal / synonym /
    tense-shift / conceptual) AND the *domain* — not just the topic skin.
  * Each seed is emitted in two bridge styles:
      - ``elliptical``  : the weak reference (the gap we want to expose)
      - ``explicit``    : names the anchor entity (control; baseline should pass)
  * Seed 5 is HELD OUT: generated and committed but not meant to be inspected
    until the final run (doc §7.4).

Output: one JSON per (seed, style) under ``scripts/data/midturn/``. Freeze (commit)
the JSON before running anything — regenerating changes the data.

Requires GOOGLE_API_KEY / GEMINI_API_KEY (loaded from .env).
Run:  python scripts/gen_midturn_convo.py            # all seeds, both styles
      python scripts/gen_midturn_convo.py --seeds infra ml --filler 24
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

# repo-root import + .env loading (matches the other scripts/)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from dotenv import load_dotenv, find_dotenv
    load_dotenv(find_dotenv(usecwd=True))
except Exception:
    pass

from syringe.llm import GeminiLLM

OUT_DIR = Path(__file__).resolve().parent / "data" / "midturn"

# Failure-mechanism taxonomy. The bridge clause goes weak in a DIFFERENT way per
# seed so a win has to hold across *how* a reference loses signal, not one phrasing.
MECHANISMS = {
    "elliptical": (
        "trail off and refer back WITHOUT naming the thing — e.g. '...just make sure "
        "this doesn't step on that nightly thing we set up before.'"
    ),
    "pronominal": (
        "refer back using only a pronoun / 'the one we did' — e.g. '...we should "
        "double-check it won't clash with what we did earlier.'"
    ),
    "synonym": (
        "refer back using DIFFERENT words for the same thing (no shared keyword with "
        "the anchor) — e.g. anchor said 'password rotation', bridge says 'the nightly "
        "key-cycling job'."
    ),
    "tense_shift": (
        "refer back with a shifted tense/aspect and no entity name — e.g. '...whatever "
        "we'd been cycling overnight.'"
    ),
    "conceptual": (
        "refer back by describing the CONCEPT/consequence loosely, sharing no nouns "
        "with the anchor — e.g. 'that thing that bounces the login service when it runs.'"
    ),
}


@dataclass(frozen=True)
class SeedSpec:
    """One experimental conversation skeleton. Wording is Gemini's; structure is ours."""
    seed_id: str
    mechanism: str            # key into MECHANISMS
    domain: str               # the anchor's world (drives all wording)
    anchor_fact: str          # SEMANTICS of the anchor (cause -> consequence)
    anchor_entity: str        # the entity the elliptical bridge must NOT name
    bridge_topic: str         # topic D the bridge turn is *primarily* about
    bridge_link: str          # what the bridge turn must (weakly) tie back to
    final_query: str          # measured draw; names the CONSEQUENCE, not the entity
    filler_topics: List[str] = field(default_factory=list)
    held_out: bool = False


SEEDS: List[SeedSpec] = [
    SeedSpec(
        seed_id="infra",
        mechanism="elliptical",
        domain="backend infrastructure / DevOps",
        anchor_fact=("the staging-DB password rotation runs nightly under the infra-cron "
                     "service, and rotating it restarts the auth pods"),
        anchor_entity="infra-cron / the staging-DB password rotation",
        bridge_topic="shipping a new billing webhook",
        bridge_link="that the new webhook's nightly job must not collide with the "
                    "existing nightly rotation that restarts the auth pods",
        # natural risk-question: shares vocab ONLY with the bridge (webhook); names
        # no anchor term (auth pods / rotation / infra-cron) -> reaching the anchor
        # REQUIRES the bridge->anchor hop, no lexical shortcut.
        final_query="What should we keep an eye on when we deploy the billing webhook?",
        filler_topics=["weekend hiking plans", "a frontend button refactor",
                       "choosing a standing desk", "a podcast recommendation",
                       "debugging a flaky CI runner unrelated to auth"],
    ),
    SeedSpec(
        seed_id="datapipe",
        mechanism="pronominal",
        domain="data engineering",
        anchor_fact=("the nightly ETL backfill holds a long lock on the analytics read "
                     "replica while it runs, so dashboards go stale until it finishes"),
        anchor_entity="the nightly ETL backfill / the analytics replica lock",
        bridge_topic="adding a real-time metrics panel for the sales team",
        bridge_link="that the new panel reads from the same replica and might be hit by "
                    "the long lock from the earlier nightly job",
        final_query="Anything we should be careful about before launching the real-time sales panel?",
        filler_topics=["office plant care", "a book club pick", "tuning a mechanical "
                       "keyboard", "a tax-filing reminder", "a JIRA workflow tweak"],
    ),
    SeedSpec(
        seed_id="mobile",
        mechanism="synonym",
        domain="mobile app release engineering",
        anchor_fact=("the staged-rollout feature flag gates the payments SDK init, so "
                     "users in the rollout cohort can't reach checkout until the flag opens"),
        anchor_entity="the staged-rollout feature flag",
        bridge_topic="a redesign of the app onboarding screens",
        bridge_link="that the onboarding redesign's A/B test uses the same gradual "
                    "release mechanism that currently fences off the payments path",
        final_query="What are the risks of turning on the new onboarding A/B test?",
        filler_topics=["a coffee subscription", "marathon training", "a Figma plugin",
                       "lunch spot rotation", "an unrelated crash in the photo gallery"],
    ),
    SeedSpec(
        seed_id="ml",
        mechanism="tense_shift",
        domain="machine learning platform",
        anchor_fact=("the feature-store refresh runs every night and invalidates the "
                     "ranking model's prediction cache, forcing cold recompute at 6am"),
        anchor_entity="the feature-store refresh",
        bridge_topic="launching a new 'related items' recommender",
        bridge_link="that the new recommender shares the prediction cache that the "
                    "earlier nightly refresh had been wiping",
        final_query="Anything that could hurt the new related-items recommender once it's live?",
        filler_topics=["a houseplant swap", "a cycling route", "a spreadsheet template",
                       "a team lunch poll", "an unrelated linter upgrade"],
    ),
    SeedSpec(
        seed_id="oncall",
        mechanism="conceptual",
        domain="site reliability / on-call",
        anchor_fact=("the new escalation policy reroutes all Sev-2 pages through the "
                     "platform team's pager first, adding a 15-minute ack delay before "
                     "the service owner is notified"),
        anchor_entity="the new escalation policy",
        bridge_topic="setting up alerting for a new checkout service",
        bridge_link="that the new service's pages will inherit the earlier routing change "
                    "that delays who gets woken up",
        final_query="If checkout breaks at 3am, why might the owning team hear about it late?",
        filler_topics=["a weekend BBQ", "a monitor arm purchase", "a documentation cleanup",
                       "a fantasy league draft", "an unrelated cert renewal"],
        held_out=True,
    ),
]


def _strip_json_fence(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _gen_json(llm: GeminiLLM, prompt: str, max_tokens: int):
    raw = llm.generate(prompt, max_tokens=max_tokens)
    try:
        return json.loads(_strip_json_fence(raw))
    except json.JSONDecodeError:
        # salvage the largest JSON array/object in the response
        m = re.search(r"(\[.*\]|\{.*\})", _strip_json_fence(raw), re.DOTALL)
        if not m:
            raise ValueError(f"Gemini did not return JSON:\n{raw[:500]}")
        return json.loads(m.group(1))


def _exchanges(obj) -> List[dict]:
    """Coerce a model reply into a clean list of {user, assistant} exchanges."""
    out = []
    for ex in obj:
        u = (ex.get("user") or "").strip()
        a = (ex.get("assistant") or "").strip()
        if u and a:
            out.append({"user": u, "assistant": a})
    return out


def gen_anchor(llm: GeminiLLM, spec: SeedSpec) -> List[dict]:
    prompt = f"""You are writing a snippet of a natural ongoing chat between a user and an
AI assistant in the domain of {spec.domain}.

Write 4 short back-and-forth exchanges that naturally establish this fact, woven in
conversationally (NOT as a definition dump):

    FACT: {spec.anchor_fact}

Make it sound like real colleagues talking. The fact (cause AND its downstream
consequence) must be clearly stated across these exchanges. 1-3 sentences per message.

Return ONLY a JSON list of objects: [{{"user": "...", "assistant": "..."}}, ...]"""
    return _exchanges(_gen_json(llm, prompt, max_tokens=1800))


def gen_filler(llm: GeminiLLM, spec: SeedSpec, n: int, batch_label: str) -> List[dict]:
    topics = ", ".join(spec.filler_topics)
    prompt = f"""Write {n} short back-and-forth exchanges of a casual, ongoing chat between
a user and an AI assistant. These are FILLER turns whose only job is to be natural and
genuinely UNRELATED to any backend/data/release topic.

Span these everyday/unrelated topics, varied and meandering: {topics}.

Hard constraints:
- Do NOT mention anything about: {spec.anchor_fact}
- Do NOT mention: {spec.anchor_entity}, {spec.bridge_topic}
- 1-3 sentences per message. Keep them light and human.

Return ONLY a JSON list of {n} objects: [{{"user": "...", "assistant": "..."}}, ...]"""
    got = _exchanges(_gen_json(llm, prompt, max_tokens=4096))
    # top up if the model under-delivered
    while len(got) < n:
        more = _exchanges(_gen_json(llm, prompt, max_tokens=4096))
        if not more:
            break
        got.extend(more)
    return got[:n]


# --------------------------------------------------------------------------- #
# Leak gate (doc §1 design trap, FINDINGS F4)
# --------------------------------------------------------------------------- #
# The experiment's whole validity rests on the ELLIPTICAL bridge being lexically
# WEAK: it must NOT re-share the anchor's CONCEPT NOUNS, or the existing turn-level
# embedding similarity in Stage 1 of the reference link (graph.py:_wire_reference_link)
# bridges it with ZERO fact-level machinery — a baseline "pass" for the wrong reason.
#
# F4 reported bridge∩anchor = 7-11 "content words", but that raw metric counts
# CONVERSATIONAL FILLER ("hey", "thing", "way", "definitely") as leaks. Measured
# against the anchor's CONCEPT nouns only (the frozen anchor_fact + anchor_entity
# spec, not the LLM-worded anchor exchanges), the real leak is 0-2 words. So the
# gate scores CONCEPT-noun overlap (deterministic, frozen per §7.2), not raw
# content-word overlap. Two numbers are recorded per bridge:
#   * concept_leak  — vs the frozen anchor spec  (THE GATING METRIC)
#   * raw_overlap   — vs the generated anchor text (harness-continuity diagnostic)
# The EXPLICIT control is exempt — it is SUPPOSED to name the entity.

# Conversational filler + generic verbs/adjectives that are NOT anchor concepts.
# Kept broad on purpose: a word here can never count as a concept leak, so only
# genuine domain nouns drive the gate.
_MEASURE_STOP = set(
    "the a an and or but of to in on at for with is are was were be been being this "
    "that those these we i you he she it they will would should could can may might "
    "do does did done from about into our your their its as so if when what which who "
    "how why make sure just also new use using used get got getting need needs any "
    "some not no yes hey hi oh yeah ok okay thing things stuff like really very much "
    "more most set sets setting want wants way ways let lets go going goes gone start "
    "starting started run running runs one two next week day night today alright well "
    "right good great nice sounds sound plan planning think thought definitely maybe "
    "probably actually basically kinda sort lot lots up out off over here there then "
    "now still even much many few every all both each other another same time times "
    "make making made keep keeping got have has had been said say says see seen look "
    "looking take takes taking come comes bit little big small etc via per".split())


def _content_words(text: str) -> set:
    toks = re.findall(r"[a-z0-9][a-z0-9\-]+", (text or "").lower())
    return {t for t in toks if t not in _MEASURE_STOP and len(t) > 2}


def _concept_words(spec: SeedSpec) -> set:
    """The anchor's CONCEPT nouns — from the FROZEN spec (anchor_fact + entity),
    not the LLM-generated anchor exchanges. This is the gold the bridge must not
    lexically re-share (§7.2 freeze gold before run)."""
    return _content_words(spec.anchor_fact + " " + spec.anchor_entity)


def _bridge_concept_leak(bridge: dict, concept: set) -> List[str]:
    bridge_text = (bridge.get("user") or "") + " " + (bridge.get("assistant") or "")
    return sorted(_content_words(bridge_text) & concept)


def _bridge_anchor_overlap(bridge: dict, anchor_text: str) -> List[str]:
    """Raw content-word overlap vs generated anchor text — the noisier diagnostic
    the harness also logs. Kept for continuity, NOT used for gating."""
    bridge_text = (bridge.get("user") or "") + " " + (bridge.get("assistant") or "")
    return sorted(_content_words(bridge_text) & _content_words(anchor_text))


def _gen_bridge_once(llm: GeminiLLM, spec: SeedSpec, style: str) -> dict:
    if style == "explicit":
        ref_rule = (f"Reference the earlier item by NAMING it explicitly: "
                    f"'{spec.anchor_entity}'. State the connection clearly.")
    else:
        ref_rule = (f"Reference the earlier item in a WEAK, {spec.mechanism} way: "
                    f"{MECHANISMS[spec.mechanism]} "
                    f"Do NOT name '{spec.anchor_entity}'. The back-reference must be a "
                    f"single trailing clause — the exchange is 90% about the new topic.")
    prompt = f"""You are continuing a chat between a user and an AI assistant in the domain
of {spec.domain}.

Write exactly ONE exchange (one user message + one assistant reply). It is PRIMARILY
about a new, different topic: {spec.bridge_topic}.

Buried in it, weakly, is a back-reference linking to something discussed much earlier:
    LINK: {spec.bridge_link}

How to make the back-reference: {ref_rule}

The exchange should read naturally — someone mostly talking about {spec.bridge_topic}
who tacks on a passing worry about the earlier thing. 1-4 sentences per message.

Return ONLY a JSON object: {{"user": "...", "assistant": "..."}}"""
    obj = _gen_json(llm, prompt, max_tokens=900)
    if isinstance(obj, list):
        obj = obj[0]
    return {"user": (obj.get("user") or "").strip(),
            "assistant": (obj.get("assistant") or "").strip()}


def _gate_info(bridge: dict, spec: SeedSpec, anchor_text: str, concept: set,
               applied: bool, tries: int, passed: bool, max_overlap: int) -> dict:
    leak = _bridge_concept_leak(bridge, concept)
    raw = _bridge_anchor_overlap(bridge, anchor_text)
    return {
        "applied": applied,
        "metric": "concept_noun_overlap_vs_frozen_spec",
        "concept_leak": len(leak),          # THE gating number
        "concept_leak_words": leak,
        "raw_overlap": len(raw),            # harness-continuity diagnostic
        "raw_overlap_words": raw,
        "tries": tries,
        "passed": passed,
        "max_overlap": max_overlap,
        "sub_regime": "hard" if len(leak) <= max_overlap else "shared_object",
    }


def gen_bridge(llm: GeminiLLM, spec: SeedSpec, style: str, anchor_text: str,
               max_overlap: int, max_tries: int) -> Tuple[dict, dict]:
    """Generate the bridge, applying the CONCEPT-NOUN leak gate to ELLIPTICAL
    bridges. Returns (bridge, gate_info). Keeps the LOWEST concept-leak candidate
    across tries; the explicit control skips the gate (single generation)."""
    concept = _concept_words(spec)
    if style == "explicit":
        bridge = _gen_bridge_once(llm, spec, style)
        return bridge, _gate_info(bridge, spec, anchor_text, concept,
                                  applied=False, tries=1, passed=True,
                                  max_overlap=max_overlap)

    best, best_leak = None, None
    for attempt in range(1, max_tries + 1):
        cand = _gen_bridge_once(llm, spec, style)
        leak = _bridge_concept_leak(cand, concept)
        if best_leak is None or len(leak) < len(best_leak):
            best, best_leak = cand, leak
        if len(leak) <= max_overlap:
            return cand, _gate_info(cand, spec, anchor_text, concept,
                                    applied=True, tries=attempt, passed=True,
                                    max_overlap=max_overlap)
    # Exhausted tries — keep the lowest-leak candidate, flag it. A seed stuck above
    # the bar is the shared-object sub-regime (§6 threat #5): the collision inherently
    # reuses the anchor's resource noun. Report it, don't tamper further.
    print(f"    ⚠ LEAK GATE: {spec.seed_id}/{style} could not get concept-leak "
          f"<= {max_overlap} in {max_tries} tries (best={len(best_leak)}: {best_leak}). "
          f"Kept best — SHARED-OBJECT sub-regime, report as such (not the hard case).")
    return best, _gate_info(best, spec, anchor_text, concept,
                            applied=True, tries=max_tries, passed=False,
                            max_overlap=max_overlap)


def build_convo(llm: GeminiLLM, spec: SeedSpec, style: str,
                n_filler1: int, n_filler2: int,
                max_overlap: int, bridge_tries: int) -> dict:
    anchor = gen_anchor(llm, spec)
    anchor_text = " ".join(ex["user"] + " " + ex["assistant"] for ex in anchor)
    filler1 = gen_filler(llm, spec, n_filler1, "pre-bridge")
    bridge, gate_info = gen_bridge(llm, spec, style, anchor_text,
                                   max_overlap, bridge_tries)
    filler2 = gen_filler(llm, spec, n_filler2, "post-bridge")

    exchanges = anchor + filler1 + [bridge] + filler2
    anchor_idx = list(range(0, len(anchor)))
    bridge_idx = len(anchor) + len(filler1)

    return {
        "seed_id": spec.seed_id,
        "domain": spec.domain,
        "failure_mechanism": spec.mechanism,
        "bridge_style": style,                  # "elliptical" | "explicit"
        "held_out": spec.held_out,
        "anchor_fact_semantics": spec.anchor_fact,
        "anchor_entity": spec.anchor_entity,
        "exchanges": exchanges,                 # [{user, assistant}, ...] to inject in order
        "final_query": spec.final_query,        # the measured draw()
        "labels": {
            # gold = anchor exchanges must surface for the final query; bridge is the hop.
            "anchor_exchange_indices": anchor_idx,
            "bridge_exchange_index": bridge_idx,
            "n_exchanges": len(exchanges),
        },
        # Leak-gate audit (FINDINGS F4): did the ELLIPTICAL bridge clear the
        # bridge∩anchor content-word bar? passed=False marks a shared-object seed
        # (baseline may bridge it WITHOUT fact machinery — report, don't hide).
        "leak_gate": gate_info,
        "_provenance": {
            "generator": "scripts/gen_midturn_convo.py",
            "model": llm.model,
            "note": ("Gemini wrote all NL; structure/labels are construction-time. "
                     "Freeze (commit) before running. Regenerating changes the data."),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate mid-turn cross-reference convos.")
    ap.add_argument("--seeds", nargs="*", default=None,
                    help="seed ids to generate (default: all). e.g. --seeds infra ml")
    ap.add_argument("--styles", nargs="*", default=["elliptical", "explicit"],
                    help="bridge styles to emit (default: both).")
    ap.add_argument("--model", default="gemini-2.5-flash")
    ap.add_argument("--temperature", type=float, default=0.6,
                    help="generation temperature for natural variety (output is frozen).")
    ap.add_argument("--filler", type=int, default=30, help="pre-bridge filler count.")
    ap.add_argument("--filler2", type=int, default=16, help="post-bridge filler count.")
    ap.add_argument("--max-bridge-overlap", type=int, default=2,
                    help="leak gate: max bridge∩anchor content words for an elliptical "
                         "bridge (FINDINGS F4). Regenerates above this. Explicit is exempt.")
    ap.add_argument("--bridge-tries", type=int, default=6,
                    help="max regenerations to clear the leak gate before keeping best.")
    args = ap.parse_args()

    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        raise SystemExit("Set GOOGLE_API_KEY / GEMINI_API_KEY (.env). This generator needs Gemini.")

    chosen = SEEDS if not args.seeds else [s for s in SEEDS if s.seed_id in set(args.seeds)]
    if not chosen:
        raise SystemExit(f"No seeds matched {args.seeds}. Available: {[s.seed_id for s in SEEDS]}")

    llm = GeminiLLM(model=args.model, temperature=args.temperature)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for spec in chosen:
        for style in args.styles:
            convo = build_convo(llm, spec, style, args.filler, args.filler2,
                                args.max_bridge_overlap, args.bridge_tries)
            path = OUT_DIR / f"{spec.seed_id}_{style}.json"
            path.write_text(json.dumps(convo, indent=2, ensure_ascii=False))
            n = convo["labels"]["n_exchanges"]
            g = convo["leak_gate"]
            tag = " [HELD-OUT — do not inspect]" if spec.held_out else ""
            if not g["applied"]:
                gate = f"concept-leak={g['concept_leak']} (explicit, ungated)"
            else:
                gate = (f"concept-leak={g['concept_leak']} [{g['sub_regime']}]"
                        + ("" if g["passed"] else " ⚠SHARED-OBJECT"))
            print(f"  wrote {path.relative_to(OUT_DIR.parent.parent)}  "
                  f"({n} exchanges, anchor={convo['labels']['anchor_exchange_indices']}, "
                  f"bridge@{convo['labels']['bridge_exchange_index']}, {gate}){tag}")

    print("\nNext: MANUALLY eyeball the elliptical convos for NATURALNESS only "
          "(not winnability), then COMMIT before any run (doc §7.1–7.2).")
    print("Skip reading the held-out seed (oncall) until the final run.")


if __name__ == "__main__":
    main()