"""Pre-paid-run plumbing: F2 distance bucketing, F1 fidelity probes, and
OPENAI_BASE_URL (Colab vLLM endpoint) plumb-through. All offline."""
import json
import sqlite3

import pytest


# ---------------------------------------------------------------- F2 buckets

def test_distance_bucketing(tmp_path):
    from syringe.eval.cosql.analysis import bucket_callbacks_by_distance
    rows = [
        {"condition": "syringe", "task_id": "s1", "metrics": {"callbacks": [
            {"distance": 3, "correct": True}, {"distance": 9, "correct": True},
            {"distance": 25, "correct": True}]}},
        {"condition": "sliding_window_k3", "task_id": "s1", "metrics": {"callbacks": [
            {"distance": 3, "correct": True}, {"distance": 9, "correct": False},
            {"distance": 25, "correct": False}]}},
        {"condition": "syringe", "task_id": "s2", "metrics": {}},  # no callbacks
    ]
    p = tmp_path / "cosql_long.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    out = bucket_callbacks_by_distance(str(p))
    assert out["syringe"]["1-5"] == {"n": 1, "acc": 1.0}
    assert out["syringe"][">20"] == {"n": 1, "acc": 1.0}
    assert out["sliding_window_k3"]["6-10"] == {"n": 1, "acc": 0.0}
    assert out["sliding_window_k3"][">20"]["acc"] == 0.0


# ------------------------------------------------ Axis-2 recall@k (callbacks)

def _write_recall_rows(tmp_path):
    rows = [
        {"condition": "syringe", "task_id": "s1", "metrics": {"callbacks": [
            {"distance": 3, "correct": True, "source_in_context": True},
            {"distance": 9, "correct": True, "source_in_context": True},
            {"distance": 25, "correct": False, "source_in_context": True}]}},
        {"condition": "sliding_window_k3", "task_id": "s1", "metrics": {"callbacks": [
            {"distance": 3, "correct": True, "source_in_context": True},
            {"distance": 9, "correct": False, "source_in_context": False},
            {"distance": 25, "correct": False, "source_in_context": False}]}},
        # a fact-store baseline that doesn't expose referenced_turn_indices:
        # source_in_context is always None -> must be OMITTED, not zeroed.
        {"condition": "mem0", "task_id": "s1", "metrics": {"callbacks": [
            {"distance": 3, "correct": True, "source_in_context": None}]}},
    ]
    p = tmp_path / "cosql_long_recall.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return str(p)


def test_recall_at_k_by_condition(tmp_path):
    from syringe.eval.cosql.analysis import recall_at_k_by_condition
    path = _write_recall_rows(tmp_path)
    out = recall_at_k_by_condition(path)
    assert out["syringe"] == {"n": 3, "recall_at_k": 1.0}
    assert out["sliding_window_k3"] == {"n": 3, "recall_at_k": pytest.approx(1 / 3)}
    # mem0 never exposes source_in_context -> not measurable, omitted entirely
    assert "mem0" not in out


def test_recall_by_distance_bucket(tmp_path):
    from syringe.eval.cosql.analysis import recall_by_distance_bucket
    path = _write_recall_rows(tmp_path)
    out = recall_by_distance_bucket(path)
    assert out["syringe"]["1-5"] == {"n": 1, "recall_at_k": 1.0}
    assert out["syringe"][">20"] == {"n": 1, "recall_at_k": 1.0}
    assert out["sliding_window_k3"]["6-10"] == {"n": 1, "recall_at_k": 0.0}
    assert out["sliding_window_k3"][">20"] == {"n": 1, "recall_at_k": 0.0}
    assert "mem0" not in out  # nothing trackable


# ---------------------------------------------------------------- F1 probes

@pytest.fixture
def artifact_db(tmp_path):
    db = tmp_path / "obs.db"
    con = sqlite3.connect(db)
    con.execute("""CREATE TABLE artifacts (session_id TEXT, artifact_id TEXT,
                   turn_id INTEGER, raw_content TEXT)""")
    rows = [("ses_1", "art_1", 4, json.dumps(
                {"sql": "SELECT model, cnt FROM cars",
                 "rows": [["ford", 53], ["bmw", 12]]})),
            ("ses_1", "art_2", 7, json.dumps(
                {"sql": "SELECT 1", "rows": [["only_key"]]})),   # no numeric col
            ("ses_2", "art_3", 2, json.dumps("not a dict"))]     # non-SQL shape
    con.executemany("INSERT INTO artifacts VALUES (?,?,?,?)", rows)
    con.commit(); con.close()
    return str(db)


def test_probe_generation_targets_numeric_cells(artifact_db):
    from syringe.eval.fidelity import generate_probes
    probes = generate_probes(artifact_db)
    assert len(probes) == 1                      # only art_1 is probe-able
    p = probes[0]
    assert p.gold_value in ("53", "12") and p.row_key in ("ford", "bmw")
    assert "EXACT numeric value" in p.question and str(p.turn_id) in p.question


def test_probe_scoring_verdicts():
    from syringe.eval.fidelity import FidelityProbe, score_probes
    probes = [FidelityProbe("s", 1, "q", gold_value="53"),
              FidelityProbe("s", 2, "q", gold_value="12"),
              FidelityProbe("s", 3, "q", gold_value="7")]
    score = score_probes({0: "The value was 53.", 1: "It was 99 units.",
                          2: "I don't know."}, probes)
    assert score.exact == 1 and score.fabricated == 1 and score.abstained == 1
    assert abs(score.exact_acc - 1 / 3) < 1e-9


# ------------------------------------------------------- OPENAI_BASE_URL

def test_openai_llm_honors_base_url_env(monkeypatch):
    """A Colab vLLM endpoint is selected purely via env — no code changes."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-colab-dummy")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://colab-vllm:8000/v1")
    from syringe.llm.openai import OpenAILLM
    from syringe.embeddings import OpenAIEmbeddingModel
    assert str(OpenAILLM(model="qwen3.5-14b").client.base_url).startswith(
        "http://colab-vllm:8000/v1")
    assert str(OpenAIEmbeddingModel().client.base_url).startswith(
        "http://colab-vllm:8000/v1")
