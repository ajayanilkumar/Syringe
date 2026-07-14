# AAAI 2027 — final eval notebooks

One notebook per paper table/figure. Rules of engagement:

1. **Read `AAAI_EXECUTION_SCOPE.md` first** — every notebook has a COST GATE
   header; nothing paid runs without checking it against remaining budget.
2. **`SYRINGE_OBSERVE=1` always** (the boot cell sets it): every final run is
   captured, and every result row is written to the eval_runs ledger via
   `log_eval_run(...)` -> reviewers can drill from a table cell to per-turn
   internals in the observability UI.
3. **Smoke first**: run each notebook's config with the small `tasks` value,
   check measured cost in the provider dashboard, THEN scale to the full split.
4. Seeds: 3 on T2/T3 headline rows, 1 elsewhere (scope doc §seeds).

| notebook | paper asset | needs |
|---|---|---|
| T1_tool_benchmarks | Table 1 (AppWorld TGC+SGC, tau2 pass@1) | API + appworld sandbox + .venv-tau2 |
| T2_cosql_long | Table 2 (exec accuracy + callback recall@k, both axes) + distance figure | API |
| T3_convmem_accumulation | Table 3 + accumulation figure | API or Colab (offload candidate) |
| T4_coral_interference | Table 4 | free conds $0; syringe arms API |
| T5_ablations | Table 5 | API (subset-sized) |
| T6_efficiency | Table 6 + token figures | $0 (derived from ledger) |
| F1_fidelity_probe | Figure: hallucination | API (small) |

**Metrics per table** (Axis-1 = task success, Axis-2 = memory/retrieval
quality — independent, always reported separately, never blended into one
number):
- **T1**: TGC (Axis-1), SGC (Axis-1, scenario-strict — every task variant in
  a scenario must pass), avg steps, avg prompt tokens.
- **T2**: exec accuracy + callback accuracy (Axis-1); callback recall@k —
  did the assembled context contain the callback's source turn, independent
  of whether the SQL was correct (Axis-2, `cosql/analysis.py`
  `recall_at_k_by_condition` / `recall_by_distance_bucket`). A condition
  that doesn't expose which turns it retrieved (e.g. a fact-store baseline)
  is OMITTED from the Axis-2 column, not scored 0.
- **T3**: LLM-judge + F1 (Axis-1), recall@k (Axis-2).
- **T4**: recall@{5,10,20} + MRR (Axis-2 only — CORAL here is retrieval-only,
  no generation/citation task).
- **F1**: exact-value accuracy / fabrication rate / abstention rate.
