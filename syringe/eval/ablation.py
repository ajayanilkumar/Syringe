"""Ablation variants of Syringe for the ablation study (paper Table 2).

Each variant is a ``SyringeStrategy`` built from a base ``SyringeConfig`` with a
single component disabled. The full system is included for reference. The same
protocol + embedding model are shared across variants so differences are due to
the ablated component, not the backend.
"""
from __future__ import annotations

import dataclasses
from typing import List

from ..core.config import SyringeConfig
from ..embeddings.base import EmbeddingModel
from ..llm.base import LLMInterface
from ..protocols.base import Protocol
from .baselines import SyringeStrategy

# (variant name, {config overrides})
ABLATIONS = [
    ("full", {}),
    ("wo_tier1_clustering", {"use_clustering": False}),
    ("wo_tier3_artifacts", {"use_artifacts": False}),
    ("wo_reference_detection", {"use_reference_detection": False}),
    ("wo_entity_overlap", {"use_entity_overlap": False}),
    ("wo_semantic_refs", {"use_semantic_refs": False}),
    ("wo_budget_allocation", {"use_budget_allocation": False}),
    ("wo_lineage", {"use_lineage": False}),
]


def _with_overrides(base: SyringeConfig, overrides: dict) -> SyringeConfig:
    return dataclasses.replace(base, **overrides)


def build_ablation_strategies(
    protocol_factory,
    embedding_model: EmbeddingModel,
    base_config: SyringeConfig,
    llm: LLMInterface = None,
) -> List[SyringeStrategy]:
    """Build one SyringeStrategy per ablation.

    ``protocol_factory`` is a zero-arg callable returning a fresh Protocol (a new
    instance per variant keeps any protocol-internal state isolated).
    """
    strategies = []
    for name, overrides in ABLATIONS:
        cfg = _with_overrides(base_config, overrides)
        strat = SyringeStrategy(protocol_factory(), embedding_model, cfg, llm)
        strat.name = name
        strategies.append(strat)
    return strategies
