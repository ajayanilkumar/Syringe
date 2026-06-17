"""Cross-domain synthetic generators: software engineering + research.

Mirrors ``generate.py`` (data analytics) so the same harness can produce
Table 3 (cross-domain generalization). Gold labels are programmatic and exact.
Pair these with ``SoftwareEngineeringProtocol`` / ``ResearchProtocol``.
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


def _difficulty(distance: int) -> DifficultyLevel:
    if distance <= 1:
        return DifficultyLevel.EASY
    if distance <= 5:
        return DifficultyLevel.MEDIUM
    return DifficultyLevel.HARD


# --------------------------------------------------------------------------- #
# Software engineering
# --------------------------------------------------------------------------- #

def generate_software_session(session_id: str, seed: int = 0,
                              target_turns: int = 24) -> BenchSession:
    rng = random.Random(seed)
    turns: List[BenchTurn] = []
    tid = 0

    def add(query, tool_calls, response, gold=None) -> int:
        nonlocal tid
        turns.append(BenchTurn(tid, query, tool_calls, response, gold))
        this = tid
        tid += 1
        return this

    read_turn = add(
        "Read the auth module at src/auth/session.py",
        [BenchToolCall("file_reader", {"path": "src/auth/session.py"},
                       {"kind": "text", "value":
                        "def create_session(user):\n    ...\nclass SessionManager:\n    def revoke(self, sid):\n        ..."},
                       output_ref="session_py")],
        "Read session.py: SessionManager with create_session and revoke.",
    )
    test_turn = add(
        "Run the auth test suite",
        [BenchToolCall("test_runner", {"path": "tests/test_auth.py"},
                       {"kind": "text", "value": "===== 11 passed, 2 failed in 0.4s ====="},
                       output_ref="auth_tests")],
        "11 passed, 2 failed.",
        gold=GoldAnnotation(reference_type=ReferenceType.NONE, difficulty=DifficultyLevel.EASY),
    )
    fix_turn = add(
        "Why is test_revoke failing in that auth module?",
        [BenchToolCall("file_reader", {"path": "src/auth/session.py"},
                       {"kind": "text", "value": "def revoke(self, sid): pass  # TODO"},
                       output_ref="session_py_2")],
        "revoke() is a no-op stub.",
        gold=GoldAnnotation(
            required_turns=[read_turn, test_turn],
            required_artifacts=["session_py", "auth_tests"],
            reference_type=ReferenceType.ENTITY,
            difficulty=_difficulty(tid - read_turn),
        ),
    )

    # Unrelated block: a database module.
    db_turn = add(
        "Now open the database connection pool in src/db/pool.py",
        [BenchToolCall("file_reader", {"path": "src/db/pool.py"},
                       {"kind": "text", "value": "class ConnectionPool:\n    def acquire(self): ..."},
                       output_ref="pool_py")],
        "Read pool.py: ConnectionPool.acquire.",
        gold=GoldAnnotation(reference_type=ReferenceType.NONE, difficulty=DifficultyLevel.EASY),
    )

    # Back-references.
    add(
        "Re-run the auth test suite after the fix",
        [BenchToolCall("test_runner", {"path": "tests/test_auth.py"},
                       {"kind": "text", "value": "===== 13 passed in 0.4s ====="},
                       output_ref="auth_tests_2")],
        "All 13 passing now.",
        gold=GoldAnnotation(
            required_turns=[test_turn],
            required_artifacts=["auth_tests"],
            reference_type=ReferenceType.EXPLICIT,
            difficulty=_difficulty(tid - test_turn),
        ),
    )

    fillers = [
        ("What functions did SessionManager expose again", "session_py", read_turn, ReferenceType.ENTITY),
        ("Show the acquire method in the connection pool", "pool_py", db_turn, ReferenceType.ENTITY),
        ("Which auth tests were failing originally", "auth_tests", test_turn, ReferenceType.ENTITY),
        ("Remind me where the revoke logic lives", "session_py", read_turn, ReferenceType.SEMANTIC),
    ]
    fi = 0
    while tid < target_turns:
        q, ref_art, ref_turn, rtype = fillers[fi % len(fillers)]
        fi += 1
        add(
            q,
            [BenchToolCall("shell", {"cmd": "grep -rn pattern src/"},
                           {"kind": "text", "value": f"match {rng.randint(1, 99)}"},
                           output_ref=f"sh_{tid}")],
            "Done.",
            gold=GoldAnnotation(
                required_turns=[ref_turn], required_artifacts=[ref_art],
                reference_type=rtype, difficulty=_difficulty(tid - ref_turn),
            ),
        )

    return BenchSession(session_id=session_id, domain="software_eng",
                        turns=turns, min_annotated_turn=3)


# --------------------------------------------------------------------------- #
# Research assistant
# --------------------------------------------------------------------------- #

def generate_research_session(session_id: str, seed: int = 0,
                             target_turns: int = 24) -> BenchSession:
    rng = random.Random(seed)
    turns: List[BenchTurn] = []
    tid = 0

    def add(query, tool_calls, response, gold=None) -> int:
        nonlocal tid
        turns.append(BenchTurn(tid, query, tool_calls, response, gold))
        this = tid
        tid += 1
        return this

    def docs(*titles):
        return {"kind": "documents",
                "value": [{"title": t, "text": f"abstract of {t}"} for t in titles]}

    search1 = add(
        "Search for papers on hierarchical agent memory",
        [BenchToolCall("search", {"query": "hierarchical agent memory"},
                       docs("HiAgent", "MemTool", "Mem-PAL"), output_ref="mem_search")],
        "Found HiAgent, MemTool, Mem-PAL.",
    )
    read1 = add(
        "Summarize the HiAgent paper from those results",
        [BenchToolCall("pdf_reader", {"title": "HiAgent"},
                       {"kind": "text", "value": "HiAgent uses subgoal-based working memory."},
                       output_ref="hiagent_pdf")],
        "HiAgent: subgoal-based hierarchical memory.",
        gold=GoldAnnotation(
            required_turns=[search1], required_artifacts=["mem_search"],
            reference_type=ReferenceType.SEMANTIC, difficulty=_difficulty(tid - search1),
        ),
    )

    search2 = add(
        "Now find work on context compression for long contexts",
        [BenchToolCall("search", {"query": "context compression long context"},
                       docs("Lost in the Middle", "Context Rot"), output_ref="ctx_search")],
        "Found Lost-in-the-Middle and Context Rot.",
        gold=GoldAnnotation(reference_type=ReferenceType.NONE, difficulty=DifficultyLevel.EASY),
    )

    add(
        "Compare HiAgent with the compression papers from earlier",
        [BenchToolCall("citation_extractor", {"op": "compare"},
                       {"kind": "json", "value": {"compared": ["HiAgent", "Context Rot"]}},
                       output_ref="comparison")],
        "Compared subgoal memory vs context compression.",
        gold=GoldAnnotation(
            required_turns=[read1, search2],
            required_artifacts=["hiagent_pdf", "ctx_search"],
            reference_type=ReferenceType.EXPLICIT, difficulty=_difficulty(tid - read1),
        ),
    )

    fillers = [
        ("Which papers did the memory search return", "mem_search", search1, ReferenceType.ENTITY),
        ("Remind me of HiAgent's core idea", "hiagent_pdf", read1, ReferenceType.SEMANTIC),
        ("What were the context-compression results again", "ctx_search", search2, ReferenceType.ENTITY),
    ]
    fi = 0
    while tid < target_turns:
        q, ref_art, ref_turn, rtype = fillers[fi % len(fillers)]
        fi += 1
        add(
            q,
            [BenchToolCall("doc_retriever", {"query": "follow up"},
                           docs(f"Doc{rng.randint(1, 99)}"), output_ref=f"doc_{tid}")],
            "Done.",
            gold=GoldAnnotation(
                required_turns=[ref_turn], required_artifacts=[ref_art],
                reference_type=rtype, difficulty=_difficulty(tid - ref_turn),
            ),
        )

    return BenchSession(session_id=session_id, domain="research",
                        turns=turns, min_annotated_turn=3)


def generate_software_benchmark(n_sessions: int = 8, target_turns: int = 24,
                                seed: int = 0) -> List[BenchSession]:
    return [generate_software_session(f"se_{i:03d}", seed=seed + i, target_turns=target_turns)
            for i in range(n_sessions)]


def generate_research_benchmark(n_sessions: int = 8, target_turns: int = 24,
                                seed: int = 0) -> List[BenchSession]:
    return [generate_research_session(f"re_{i:03d}", seed=seed + i, target_turns=target_turns)
            for i in range(n_sessions)]
