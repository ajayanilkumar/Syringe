"""Protocol.fragment() tests across domains (spec §6.3-NEW Layer 3).

The LLM proposes a fragment_spec; the protocol executes it faithfully. These
tests check the protocol-side extraction is correct for each domain.
"""
from syringe.core.types import ArtifactNode, ArtifactType
from syringe.protocols import (
    DataAnalyticsProtocol,
    ResearchProtocol,
    SoftwareEngineeringProtocol,
)
from syringe.eval.appworld.protocol import AppWorldProtocol
from syringe.eval.taubench.protocol import TauBenchProtocol


def _art(atype, content, **schema):
    return ArtifactNode("a", 0, "tool", {}, atype, content, schema=schema or None)


def test_software_eng_extracts_function():
    p = SoftwareEngineeringProtocol()
    code = ("def helper():\n    return 1\n\n"
            "def revoke(self, sid):\n    self.store.pop(sid)\n    return True\n\n"
            "def other():\n    pass\n")
    art = _art(ArtifactType.CODE_OUTPUT, code, path="s.py")
    out = p.fragment(art, form="slice", fragment_spec="function revoke")
    assert "def revoke" in out and "self.store.pop" in out
    assert "def helper" not in out and "def other" not in out


def test_software_eng_line_range():
    p = SoftwareEngineeringProtocol()
    text = "\n".join(f"line{i}" for i in range(1, 11))
    art = _art(ArtifactType.CODE_OUTPUT, text)
    out = p.fragment(art, form="slice", fragment_spec="lines 2-4")
    assert "line2" in out and "line4" in out and "line9" not in out


def test_research_selects_by_title():
    p = ResearchProtocol()
    docs = [{"title": "HiAgent", "text": "subgoal memory"},
            {"title": "Context Rot", "text": "attention dilution"}]
    art = _art(ArtifactType.DOCUMENT, docs)
    out = p.fragment(art, form="slice", fragment_spec="the HiAgent paper")
    assert "HiAgent" in out and "subgoal" in out
    assert "Context Rot" not in out


def test_appworld_json_field_select():
    p = AppWorldProtocol()
    out_json = '[{"id": 1, "title": "Song A", "likes": 5}, {"id": 2, "title": "Song B", "likes": 9}]'
    art = _art(ArtifactType.JSON_DATA, out_json)
    out = p.fragment(art, form="slice", fragment_spec="fields id,title")
    assert "Song A" in out and "likes" not in out


def test_taubench_json_record_field_select():
    p = TauBenchProtocol()
    art = _art(ArtifactType.JSON_DATA, '{"order_id": "W1", "status": "delivered", "total": 42}')
    out = p.fragment(art, form="slice", fragment_spec="fields order_id,status")
    assert "W1" in out and "delivered" in out and "total" not in out


def test_dataanalytics_fragment_smoke():
    import pandas as pd
    p = DataAnalyticsProtocol()
    df = pd.DataFrame({"region": ["W", "E"], "rev": [1, 2], "churn": [0, 1]})
    art = _art(ArtifactType.DATAFRAME, df, columns=list(df.columns))
    out = p.fragment(art, form="slice", fragment_spec="columns region,churn")
    assert "region" in out and "churn" in out
