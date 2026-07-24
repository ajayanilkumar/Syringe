"""Loaders for LongMemEval and LoCoMo, normalized to a common schema.

Neither dataset is vendored (sizes + licenses differ). Point the loaders at the
downloaded JSON:
- **LongMemEval** (`xiaowu0162/LongMemEval`, MIT): the cleaned JSON (e.g.
  ``longmemeval_s.json``) is a list of instances, each with a multi-session,
  timestamped ``haystack`` chat history + a question/answer + evidence labels.
- **LoCoMo** (`snap-research/locomo`): ``data/locomo10.json`` — 10 conversations,
  each with multiple timestamped sessions and an annotated ``qa`` list. Public
  release is multimodal; we use the **text QA** portion only.

Both normalize to ``ConvSample`` = ordered ``ConvSession``s (each a list of
``{role, content}`` turns) + a list of ``ConvQA`` (question, gold answer,
category). The harness replays sessions into a context manager, then asks the QA.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def convmem_dir() -> str:
    """Resolve the ``data/convmem`` directory (where download_convmem.py writes),
    searching upward from CWD then relative to the repo, with an env override."""
    env = os.getenv("CONVMEM_DIR")
    if env and os.path.isdir(env):
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    # repo root is three levels up from syringe/eval/convmem/
    candidates = [
        os.path.join(os.getcwd(), "data", "convmem"),
        os.path.abspath(os.path.join(here, "..", "..", "..", "data", "convmem")),
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c
    return candidates[-1]


def default_path(dataset: str) -> Optional[str]:
    """Default JSON path for a dataset ('locomo' | 'longmemeval'[_s/_m/_oracle]).
    Returns the path if it exists under ``data/convmem``, else None."""
    d = convmem_dir()
    name = {"locomo": "locomo10.json",
            "longmemeval": "longmemeval_s.json",
            "longmemeval_s": "longmemeval_s.json",
            "longmemeval_m": "longmemeval_m.json",
            "longmemeval_oracle": "longmemeval_oracle.json"}.get(dataset)
    if not name:
        return None
    p = os.path.join(d, name)
    return p if os.path.exists(p) else None


# LoCoMo category integer -> name (Maharana et al. 2024, Table 5 / §4.1).
_LOCOMO_CATEGORIES = {
    "1": "multi_hop", "2": "temporal", "3": "open_domain",
    "4": "single_hop", "5": "adversarial",
}


def _locomo_category_name(raw) -> str:
    """Map the opaque LoCoMo category int to a readable name; pass through if the
    value is already a name or unknown."""
    s = str(raw).strip().lower()
    if s in _LOCOMO_CATEGORIES:
        return _LOCOMO_CATEGORIES[s]
    return s


@dataclass
class ConvQA:
    question: str
    answer: str
    category: Optional[str] = None       # multi_hop/temporal/open_domain/single_hop/adversarial
    qid: Optional[str] = None
    adversarial: bool = False            # True for adversarial (gold = abstain)
    evidence: Optional[list] = None      # gold evidence turn refs (e.g. ["D1:3"]) for recall@k


@dataclass
class ConvSession:
    session_id: str
    turns: List[Dict[str, Any]]          # [{role, content, (timestamp)}]
    timestamp: Optional[str] = None


@dataclass
class ConvSample:
    sample_id: str
    sessions: List[ConvSession]
    qa: List[ConvQA]
    source: str = ""                      # "longmemeval" | "locomo"

    @property
    def n_turns(self) -> int:
        return sum(len(s.turns) for s in self.sessions)


# --------------------------------------------------------------------------- #
# LongMemEval
# --------------------------------------------------------------------------- #

def load_longmemeval(path: str, limit: Optional[int] = None,
                     stratify: bool = False) -> List[ConvSample]:
    """Load LongMemEval instances. Each instance carries a `haystack_sessions`
    (list of sessions, each a list of {role, content}) and a single QA pair.

    The cleaned schema uses keys: `question_id`, `question`, `answer`,
    `question_type`, `haystack_sessions`, `haystack_dates` (per-session
    timestamps). We tolerate minor key variants across releases.

    ``limit`` caps how many instances are loaded. ``stratify`` changes HOW they
    are chosen: the raw file is SORTED by ``question_type`` (all
    single-session-user first, etc.), so a plain prefix (``stratify=False``)
    with a small ``limit`` silently loads a SINGLE type -- e.g. limit=30 is 30
    single-session-user questions, the type LEAST able to show a long-context /
    multi-session memory's advantage. ``stratify=True`` instead round-robins
    across ``question_type`` groups (in first-seen order, preserving within-group
    order so it stays deterministic/resumable), so a small ``limit`` spans all 6
    types (multi-session, temporal-reasoning, knowledge-update, ...) roughly
    proportionally -- the neutral subsample for a per-type breakdown. No-op when
    ``limit`` is None or >= the dataset size (the whole set is loaded either way).
    """
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):                  # some dumps wrap in {"data": [...]}
        data = data.get("data", list(data.values()))

    # Choose the instance index set BEFORE building heavy ConvSamples (each
    # haystack is ~500 turns; building all 500 to then keep 30 is wasteful).
    if limit is not None and limit < len(data) and stratify:
        groups: Dict[str, list] = {}
        for idx, inst in enumerate(data):
            cat = inst.get("question_type") or inst.get("category") or "_none"
            groups.setdefault(cat, []).append(idx)
        chosen: List[int] = []
        j = 0
        while len(chosen) < limit:
            progressed = False
            for g in groups.values():
                if j < len(g):
                    chosen.append(g[j]); progressed = True
                    if len(chosen) == limit:
                        break
            if not progressed:
                break
            j += 1
        keep = sorted(chosen)                   # stable file order -> resumable
    elif limit is not None:
        keep = list(range(min(limit, len(data))))
    else:
        keep = list(range(len(data)))
    data = [data[i] for i in keep]

    samples: List[ConvSample] = []
    for i, inst in enumerate(data):
        sessions_raw = (inst.get("haystack_sessions")
                        or inst.get("sessions") or [])
        dates = inst.get("haystack_dates") or inst.get("dates") or []
        # session ids (haystack_session_ids) let us match answer_session_ids for
        # recall@k — LongMemEval's headline retrieval metric (§3.3, "answer location
        # labels"). Evidence is SESSION-level here (vs LoCoMo's turn-level dia_id).
        sess_ids = inst.get("haystack_session_ids") or []
        sessions: List[ConvSession] = []
        for j, sess in enumerate(sessions_raw):
            sid = sess_ids[j] if j < len(sess_ids) else f"{i}_s{j}"
            turns = []
            for t in sess:
                # turns are {role, content} dicts; some releases use "speaker"/"text"
                role = t.get("role") or t.get("speaker") or "user"
                content = t.get("content")
                if content is None:
                    content = t.get("text", "")
                content = (content or "").strip()
                if not content:
                    continue  # drop empty turns (embedders reject empty content)
                # tag the session id onto each turn so recall@k can map retrieved
                # content back to its source session (the evidence granularity).
                turns.append({"role": _norm_role(role), "content": content,
                              "dia_id": sid})
            ts = dates[j] if j < len(dates) else None
            sessions.append(ConvSession(session_id=sid, turns=turns, timestamp=ts))
        # Abstention ("false premise"): marked by a "_abs" question_id suffix (paper
        # §3.2: 30 such questions). Correct behavior = abstain ("I don't know").
        qid = str(inst.get("question_id", i))
        is_abs = qid.endswith("_abs")
        cat = inst.get("question_type") or inst.get("category")
        if is_abs:
            cat = "abstention"
            answer = "Not answerable / no information in the conversation"
        else:
            answer = str(inst.get("answer", ""))
        qa = [ConvQA(
            question=inst.get("question", ""),
            answer=answer,
            category=cat,
            qid=qid,
            adversarial=is_abs,
            evidence=inst.get("answer_session_ids"),
        )]
        samples.append(ConvSample(
            sample_id=str(inst.get("question_id", i)),
            sessions=sessions, qa=qa, source="longmemeval"))
    return samples


# --------------------------------------------------------------------------- #
# LoCoMo
# --------------------------------------------------------------------------- #

def load_locomo(path: str, limit: Optional[int] = None,
                skip_adversarial: bool = False) -> List[ConvSample]:
    """Load LoCoMo conversations from ``locomo10.json``. Each entry has a
    ``conversation`` of timestamped sessions (``session_1``, ``session_1_date_time``,
    …) with speaker turns, and a ``qa`` list of {question, answer, category,
    evidence}. Text QA only — multimodal image fields are ignored.
    """
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = list(data.values())
    samples: List[ConvSample] = []
    for i, entry in enumerate(data):
        if limit is not None and i >= limit:
            break
        conv = entry.get("conversation", {})
        sessions: List[ConvSession] = []
        # sessions are keyed session_1, session_2, ... in order
        sess_keys = sorted(
            (k for k in conv if k.startswith("session_") and not k.endswith("date_time")),
            key=lambda k: int(k.split("_")[1]) if k.split("_")[1].isdigit() else 0)
        for sk in sess_keys:
            turns = []
            for t in conv[sk]:
                spk = t.get("speaker", "user")
                text = (t.get("text") or "").strip()
                # keep image captions as text context if present (no image bytes)
                if t.get("blip_caption"):
                    text = f"{text} [shared image: {t['blip_caption']}]".strip()
                if not text:
                    continue  # drop empty turns (embedders reject empty content)
                # LoCoMo roles are SPEAKER NAMES, not user/assistant. Preserve the
                # speaker in the content (so "who said it" survives role-norm) and
                # keep the raw speaker as the role for text-history conditions.
                # dia_id (e.g. "D1:3") is the gold evidence ref used for recall@k.
                turns.append({"role": spk, "content": f"{spk}: {text}",
                              "dia_id": t.get("dia_id")})
            sessions.append(ConvSession(
                session_id=f"{i}_{sk}", turns=turns,
                timestamp=conv.get(f"{sk}_date_time")))
        qa = []
        for q in entry.get("qa", []):
            cat = _locomo_category_name(q.get("category"))
            is_adv = cat == "adversarial"
            if skip_adversarial and is_adv:
                continue
            if is_adv:
                # Per the LoCoMo paper (§4.1): adversarial questions are designed to
                # TRICK the model; the correct response is to identify them as
                # UNANSWERABLE. The raw `adversarial_answer` is the DISTRACTOR (the
                # wrong answer the question tries to elicit), NOT the gold. So the
                # gold is "not answerable" and we judge abstention.
                ans = "Not answerable / no information in the conversation"
            else:
                ans = q.get("answer")
                if ans is None:
                    ans = q.get("adversarial_answer", "")
            qa.append(ConvQA(question=q.get("question", ""), answer=str(ans),
                             category=cat, qid=q.get("question_id"),
                             adversarial=is_adv, evidence=q.get("evidence")))
        samples.append(ConvSample(
            sample_id=str(entry.get("sample_id", i)),
            sessions=sessions, qa=qa, source="locomo"))
    return samples


def _norm_role(role: str) -> str:
    r = (role or "").lower()
    if r in ("assistant", "ai", "bot", "system"):
        return "assistant"
    return "user"
