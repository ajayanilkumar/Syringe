from syringe.operations.reference import ReferenceDetector
from syringe.core.config import SyringeConfig


def test_explicit_patterns_match():
    det = ReferenceDetector(SyringeConfig())
    refs = det._detect_explicit_patterns("Compare the churn with revenue from earlier")
    types = {r.pattern for r in refs}
    assert any("earlier" in t for t in types)


def test_modification_pattern():
    det = ReferenceDetector(SyringeConfig())
    refs = det._detect_explicit_patterns("re-run the query but for Q4")
    assert any("re-?run" in (r.pattern or "") for r in refs)


def test_no_false_positive_on_plain_query():
    det = ReferenceDetector(SyringeConfig())
    refs = det._detect_explicit_patterns("Load the sales data")
    assert refs == []
