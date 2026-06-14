import pandas as pd

from syringe.core.types import ArtifactType, ToolCallRecord
from syringe.protocols import (
    DataAnalyticsProtocol,
    ResearchProtocol,
    SoftwareEngineeringProtocol,
)


def test_data_analytics_extracts_dataframe_schema():
    p = DataAnalyticsProtocol()
    df = pd.DataFrame({"region": ["W"], "revenue": [1]})
    art = p.extract_artifact("sql_executor", {"query": "SELECT *"}, df, turn_id=0)
    assert art.artifact_type == ArtifactType.DATAFRAME
    assert art.row_count == 1
    assert "region" in art.schema["columns"]


def test_data_analytics_entities():
    p = DataAnalyticsProtocol()
    ents = p.extract_entities("compare revenue by region with churn_rate")
    assert "revenue" in ents
    assert "region" in ents
    assert "churn_rate" in ents


def test_software_eng_test_summary():
    p = SoftwareEngineeringProtocol()
    out = "===== 3 passed, 1 failed in 0.2s ====="
    art = p.extract_artifact("test_runner", {}, out, turn_id=0)
    assert "passed" in art.schema["test_summary"]


def test_software_eng_entities_paths_and_symbols():
    p = SoftwareEngineeringProtocol()
    ents = p.extract_entities("the function parse_config in utils/config.py raised TypeError")
    assert "utils/config.py" in ents
    assert "parse_config" in ents


def test_research_extracts_documents():
    p = ResearchProtocol()
    docs = [{"title": "Attention Is All You Need", "text": "transformer..."}]
    art = p.extract_artifact("search", {"query": "transformers"}, docs, turn_id=0)
    assert art.artifact_type == ArtifactType.DOCUMENT
    assert art.row_count == 1
    assert "Attention Is All You Need" in art.schema["titles"]
