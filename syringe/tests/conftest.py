import pytest

from syringe import Syringe, SyringeConfig, DataAnalyticsProtocol
from syringe.embeddings import HashingEmbeddingModel


@pytest.fixture
def offline_syringe():
    """A fully offline Syringe (hashing embedder + extractive summaries)."""
    return Syringe(
        protocol=DataAnalyticsProtocol(),
        embedding_model=HashingEmbeddingModel(dim=256),
        config=SyringeConfig(context_budget=8000, generate_summaries=False),
    )
