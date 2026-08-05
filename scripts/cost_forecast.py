"""Cost forecast for rerun_v2, built from a REAL smoke run on the CURRENT code.

Supersedes scripts/cost_model.py, which was built from a metering stub whose
clustering was degenerate (one cluster for everything) and cross-checked
against the pre-change observability store. Both inputs were wrong for
today's architecture. Everything below comes from scripts/smoke_rerun_v2.py
hitting the real API on the current code, plus tau2's own self-reported
agent/user cost (which closes the litellm blind spot).

Measured (2026-08-04, gpt-5.4-nano cascade / gpt-5.4-mini tau2 agent+user):

  CORAL   2 sessions, 6 turns, 2 scored draws   -> $0.0176   22 calls    67s
  CoSQL   1 dialogue, 3 turns                   -> $0.0111   17 calls    34s
  LoCoMo  1 block, 20 turns ingest + 3 QA       -> $0.0583   74 calls   155s
  tau2    1 task, 34 messages                   -> $0.0745   (cascade $0.0219
          + tau2-reported agent $0.0289 + user $0.0237)      99s

Cost is modelled as a linear function of the two units that actually drive it:
turns ingested and draws performed. Fitted from the CoSQL and CORAL points
(smallest memory, so the per-draw term is closest to its floor) and validated
against the LoCoMo point.

Known conservatism / risk is printed with the forecast rather than buried.
"""
from __future__ import annotations

import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

# ---- measured smoke points: (turns_ingested, draws, usd) -------------------
SMOKE = {
    "coral":  (6, 2, 0.0176),
    "cosql":  (3, 3, 0.0111),
    "locomo": (20, 3, 0.0583),
}
# tau2, measured twice — INCLUDING the agent+user litellm cost tau2 self-reports.
# The two observations differ 3.6x purely by how long the task ran, which makes
# task length the single largest uncertainty in this forecast. Both are carried
# so the range is explicit rather than a false point estimate.
TAU2_OBS = [(34, 0.0745), (12, 0.0204)]      # (messages, usd)
TAU2_LO = min(u for _, u in TAU2_OBS)
TAU2_HI = max(u for _, u in TAU2_OBS)
TAU2_PER_TASK = TAU2_HI         # forecast on the pessimistic observation
TAU2_MSGS = max(m for m, _ in TAU2_OBS)

# Solve  a*turns + b*draws = usd  on cosql + coral (both at small memory).
# cosql: 3a + 3b = 0.0111 ; coral: 6a + 2b = 0.0176
_c_t, _c_d, _c_u = SMOKE["cosql"]
_r_t, _r_d, _r_u = SMOKE["coral"]
_det = _c_t * _r_d - _c_d * _r_t
A = (_c_u * _r_d - _c_d * _r_u) / _det        # USD per ingested turn
B = (_c_t * _r_u - _c_u * _r_t) / _det        # USD per draw (small memory)

# The per-draw term GROWS with the size of the routed cluster: the router picks
# ~1 cluster (measured mean 1.23 old / 1.0 new), and the within-cluster
# shortlist is a threshold, not a top-k, so a big cluster means a big candidate
# block. Real clustering runs ~7-8 turns/cluster, so cluster size grows far
# slower than total memory -- but it does grow. GROWTH is the multiplier applied
# to the draw term per 100 turns of memory, taken from the token-scaling
# measurement (198 tok per extra candidate turn on a ~1500-token floor).
GROWTH_PER_100_TURNS = 0.35


def draw_cost(memory_turns):
    return B * (1.0 + GROWTH_PER_100_TURNS * memory_turns / 100.0)


def block(turns, draws, memory_turns=None):
    m = memory_turns if memory_turns is not None else turns
    return A * turns + draw_cost(m) * draws


def main():
    print("=" * 76)
    print("COST FORECAST — rerun_v2, fitted to a REAL smoke on current code")
    print("=" * 76)
    print(f"  per ingested turn : ${A:.5f}")
    print(f"  per draw (floor)  : ${B:.5f}  (+{GROWTH_PER_100_TURNS:.0%} per 100 turns held)")
    pred = block(*SMOKE["locomo"][:2])
    act = SMOKE["locomo"][2]
    print(f"  validation on LoCoMo smoke: predicted ${pred:.4f} vs actual ${act:.4f} "
          f"({100*(pred-act)/act:+.0f}%)\n")

    rep = {}

    # ---------------------------------------------------------------- LoCoMo
    print("-" * 76)
    print("LoCoMo — interleave N=1,3,6 | 60 turns/sample | 40 QA per block")
    print("-" * 76)
    tot = 0.0
    for N in (1, 3, 6):
        t = 60 * N
        c = block(t, 40, t)
        tot += c
        print(f"  N={N}: {t:>3} turns ingest + 40 draws @ mem {t:>3}  ->  ${c:>6.2f}")
    print(f"  subtotal: ${tot:.2f}")
    rep["locomo"] = tot

    # ----------------------------------------------------------------- CoSQL
    print("-" * 76)
    print("CoSQL — 20 sessions x {native ~12 turns, long ~40 turns}")
    print("-" * 76)
    tot = 0.0
    for mode, t in (("native", 12), ("long", 40)):
        c = block(t, t, t) * 20
        tot += c
        print(f"  {mode:>6}: {t} turns x 20 sessions  ->  ${c:>6.2f}")
    print(f"  subtotal: ${tot:.2f}")
    rep["cosql"] = tot

    # ----------------------------------------------------------------- CORAL
    print("-" * 76)
    print("CORAL — 20 sessions x {G1 ~13 turns, G4 ~52 turns} (narrator OFF)")
    print("-" * 76)
    tot = 0.0
    for g, t in (("G1", 13), ("G4", 52)):
        c = block(t, t, t) * 20
        tot += c
        print(f"  {g}: {t} turns x 20 sessions  ->  ${c:>6.2f}")
    print(f"  subtotal: ${tot:.2f}")
    rep["coral"] = tot

    # ------------------------------------------------------------------ tau2
    print("-" * 76)
    print("tau2 — 114 telecom tasks (measured per-task, incl. agent+user)")
    print("-" * 76)
    c = TAU2_PER_TASK * 114
    print(f"  ${TAU2_PER_TASK:.4f}/task x 114  ->  ${c:.2f}   (forecast on the "
          f"pessimistic observation)")
    for m, u in TAU2_OBS:
        print(f"    observed: {m:>2} messages -> ${u:.4f}/task "
              f"(x114 = ${u*114:.2f})")
    print(f"    range across the two: ${TAU2_LO*114:.2f} - ${TAU2_HI*114:.2f}. "
          f"Task length drives it.")
    rep["tau2"] = c

    total = sum(rep.values())
    print("=" * 76)
    for k in ("tau2", "cosql", "locomo", "coral"):
        print(f"  {k:>7}: ${rep[k]:>6.2f}")
    print(f"  {'TOTAL':>7}: ${total:>6.2f}   of $84 budget "
          f"({100*total/84:.0f}%)")
    print("=" * 76)

    print("\nCOVERAGE — what this number does and does not include:")
    print("  Included: the Syringe cascade (metered from the API's own usage),")
    print("  OpenAI embeddings (one per ingested turn and per draw, priced at")
    print("  $0.02/1M for text-embedding-3-small), and for tau2 the agent +")
    print("  user-simulator litellm traffic that tau2 self-reports per sim.")
    print("  An earlier report of $0.11 for the smoke omitted the last two and")
    print("  a set of cap-test runs, against a $0.30 dashboard figure.")

    print("\nWHAT COULD MAKE THIS WRONG (largest first):")
    print(f"  1. tau2 task length. Two tasks were measured and they differ 3.6x")
    print(f"     ({TAU2_OBS[1][0]} msgs / ${TAU2_OBS[1][1]:.4f} vs {TAU2_OBS[0][0]} msgs / ${TAU2_OBS[0][1]:.4f}).")
    print(f"     Both SUCCEEDED; tasks that fail run toward --max-steps (200) and")
    print(f"     cost more still. n=2 is too few to set a mean -- the forecast uses")
    print(f"     the pessimistic one, and a 3x-worse mean would put tau2 near ${TAU2_HI*3*114:.0f}.")
    print( "  2. Cluster growth. The draw term grows with the size of the ROUTED")
    print( "     cluster. Real clustering held ~7-8 turns/cluster, but two sessions")
    print( "     in the old store saturated at 7-8 clusters for 419/699 turns (one")
    print( "     cluster of 220). If LoCoMo N=6 saturates that way, its draws cost")
    print( "     several times the forecast. Watch n_clusters during the run.")
    print( "  3. CoSQL/CORAL turn counts are nominal; long/G4 vary per session.")
    print( "  4. Prompt caching is NOT modelled and only ever helps (cached input")
    print( "     bills ~10x lower), so realized spend should land under this.")

    out = os.path.join(REPO, "results", "cost", "cost_forecast.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"per_benchmark_usd": rep, "total_usd": total,
               "usd_per_ingest_turn": A, "usd_per_draw_floor": B,
               "growth_per_100_turns": GROWTH_PER_100_TURNS,
               "tau2_usd_per_task_measured": TAU2_PER_TASK,
               "smoke_points": SMOKE}, open(out, "w"), indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
