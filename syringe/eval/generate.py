"""Synthetic ToolTurnBench generator (data-analytics domain).

This is template-based generation with *programmatic* gold annotations — no LLM
needed, so the benchmark is reproducible and the gold labels are exact. It is
the v0.1 seed described in the paper strategy doc (Section 8.2, Step 1); the
LLM+human pipeline can replace/augment it later.

Each generated session:
- loads a few base datasets (sales / churn / inventory),
- runs same-topic analysis turns (semantic references),
- and injects back-reference turns at controlled distances (explicit + entity),
  each annotated with the exact turns/artifacts that must be in context.
"""
from __future__ import annotations

import random
from typing import List

from .schema import (
    BenchSession,
    BenchToolCall,
    BenchTurn,
    DifficultyLevel,
    GoldAnnotation,
    ReferenceType,
)

_REGIONS = ["West", "East", "North", "South", "Central"]


def _df_payload(columns_to_rows: dict) -> dict:
    return {"kind": "dataframe", "data": columns_to_rows}


def _sales_df(rng: random.Random, n: int = 200) -> dict:
    return _df_payload({
        "region": [rng.choice(_REGIONS) for _ in range(n)],
        "product": [rng.choice(["A", "B", "C"]) for _ in range(n)],
        "revenue": [rng.randint(1000, 50000) for _ in range(n)],
        "quantity": [rng.randint(1, 200) for _ in range(n)],
    })


def _churn_df(rng: random.Random, n: int = 200) -> dict:
    return _df_payload({
        "customer": list(range(n)),
        "region": [rng.choice(_REGIONS) for _ in range(n)],
        "churn": [rng.randint(0, 1) for _ in range(n)],
        "tenure": [rng.randint(1, 60) for _ in range(n)],
    })


def _inventory_df(rng: random.Random, n: int = 150) -> dict:
    return _df_payload({
        "product": [rng.choice(["A", "B", "C"]) for _ in range(n)],
        "region": [rng.choice(_REGIONS) for _ in range(n)],
        "stock": [rng.randint(0, 1000) for _ in range(n)],
    })


def _difficulty(distance: int) -> DifficultyLevel:
    if distance <= 1:
        return DifficultyLevel.EASY
    if distance <= 5:
        return DifficultyLevel.MEDIUM
    return DifficultyLevel.HARD


def generate_session(session_id: str, seed: int = 0, target_turns: int = 24) -> BenchSession:
    rng = random.Random(seed)
    turns: List[BenchTurn] = []
    tid = 0

    def add(query, tool_calls, response, gold=None) -> int:
        nonlocal tid
        turns.append(BenchTurn(tid, query, tool_calls, response, gold))
        this = tid
        tid += 1
        return this

    # --- Block 1: sales (load + analysis) ---
    sales_turn = add(
        "Load the Q3 sales revenue by region from the warehouse",
        [BenchToolCall("sql_executor", {"query": "SELECT * FROM sales WHERE quarter='Q3'"},
                       _sales_df(rng), output_ref="sales_raw")],
        "Loaded sales records.",
    )
    rev_turn = add(
        "Show total sales revenue grouped by region",
        [BenchToolCall("pandas_transform", {"operation": "groupby", "by": "region"},
                       _df_payload({"region": _REGIONS, "revenue": [rng.randint(10**6, 3*10**6) for _ in _REGIONS]}),
                       output_ref="rev_by_region")],
        "West leads on revenue.",
    )

    # --- Block 2: churn (load + analysis) ---
    churn_turn = add(
        "Now load the customer churn dataset",
        [BenchToolCall("sql_executor", {"query": "SELECT * FROM customer_churn"},
                       _churn_df(rng), output_ref="churn_raw")],
        "Loaded churn records.",
    )
    churn_rate_turn = add(
        "What is the churn rate broken down by region",
        [BenchToolCall("pandas_transform", {"operation": "groupby", "by": "region"},
                       _df_payload({"region": _REGIONS, "churn": [round(rng.random(), 2) for _ in _REGIONS]}),
                       output_ref="churn_by_region")],
        "Churn varies by region.",
        gold=GoldAnnotation(
            required_turns=[churn_turn],
            required_artifacts=["churn_raw"],
            reference_type=ReferenceType.SEMANTIC,
            difficulty=_difficulty(tid - churn_turn),
        ),
    )

    # --- Block 3: inventory ---
    inv_turn = add(
        "Load the current inventory stock levels",
        [BenchToolCall("sql_executor", {"query": "SELECT * FROM inventory"},
                       _inventory_df(rng), output_ref="inventory_raw")],
        "Loaded inventory.",
        gold=GoldAnnotation(reference_type=ReferenceType.NONE, difficulty=DifficultyLevel.EASY),
    )

    # --- Block 4: explicit + entity back-references (the hard part) ---
    add(
        "Compare the churn rates with the regional revenue from earlier",
        [BenchToolCall("pandas_transform", {"operation": "merge", "on": "region"},
                       _df_payload({"region": _REGIONS, "churn": [0.1]*5, "revenue": [1]*5}),
                       output_ref="churn_rev_merged")],
        "Merged churn and revenue.",
        gold=GoldAnnotation(
            required_turns=[rev_turn, churn_rate_turn],
            required_artifacts=["rev_by_region", "churn_by_region"],
            reference_type=ReferenceType.EXPLICIT,
            difficulty=_difficulty(tid - rev_turn),
        ),
    )
    add(
        "Re-run the revenue query but filter for Q4 instead",
        [BenchToolCall("sql_executor", {"query": "SELECT * FROM sales WHERE quarter='Q4'"},
                       _sales_df(rng, 60), output_ref="sales_q4")],
        "Re-ran for Q4.",
        gold=GoldAnnotation(
            required_turns=[sales_turn],
            required_artifacts=["sales_raw"],
            reference_type=ReferenceType.EXPLICIT,
            difficulty=_difficulty(tid - sales_turn),
        ),
    )

    # --- Filler same-topic turns to reach target length, with periodic
    #     long-distance entity references back to the original blocks. ---
    fillers = [
        ("What is the average revenue per sales region", "rev_by_region", rev_turn, ReferenceType.ENTITY),
        ("Show the tenure distribution for churned customers", "churn_raw", churn_turn, ReferenceType.ENTITY),
        ("Which products in inventory are below 100 stock", "inventory_raw", inv_turn, ReferenceType.ENTITY),
        ("Remind me which region had the highest revenue", "rev_by_region", rev_turn, ReferenceType.ENTITY),
        ("How did churn correlate with tenure again", "churn_raw", churn_turn, ReferenceType.SEMANTIC),
    ]
    fi = 0
    while tid < target_turns:
        q, ref_art, ref_turn, rtype = fillers[fi % len(fillers)]
        fi += 1
        add(
            q,
            [BenchToolCall("pandas_transform", {"operation": "describe"},
                           _df_payload({"stat": ["mean"], "value": [rng.randint(1, 100)]}),
                           output_ref=f"filler_{tid}")],
            "Done.",
            gold=GoldAnnotation(
                required_turns=[ref_turn],
                required_artifacts=[ref_art],
                reference_type=rtype,
                difficulty=_difficulty(tid - ref_turn),
            ),
        )

    return BenchSession(session_id=session_id, domain="data_analytics",
                        turns=turns, min_annotated_turn=3)


def generate_benchmark(n_sessions: int = 10, target_turns: int = 24,
                       seed: int = 0) -> List[BenchSession]:
    return [
        generate_session(f"da_{i:03d}", seed=seed + i, target_turns=target_turns)
        for i in range(n_sessions)
    ]
