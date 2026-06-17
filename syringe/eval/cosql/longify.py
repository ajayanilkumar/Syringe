"""CoSQL-Long: controlled augmentation for the scaling experiments.

Native CoSQL dialogues are short (~5 turns), so a fixed context budget is rarely
the bottleneck. To test scaling we construct longer sessions from real CoSQL data
in a controlled, transparent way:

1. **Same-database interleaving.** Pick K dialogues on the *same* database and
   interleave their turns round-robin. The session now switches between topics
   and returns to them — exercising topic clustering and long-distance reference
   resolution over shared schema entities.

2. **Injected callback turns.** After the interleave, insert a few explicit
   *callback* turns that reference an earlier turn's query ("Re-run the query
   from the question about <X>, but ..."). The gold SQL for a callback is the
   referenced earlier turn's gold query (optionally lightly modified). These
   create deliberate long-distance references whose resolution requires the
   earlier context to be in scope.

Every augmented turn keeps ``source_dialogue`` and ``is_callback`` flags so the
construction is auditable. This is reported as augmentation, alongside native
CoSQL — never as native data.
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, List, Optional

from .loader import CoSQLDialogue, CoSQLTurn


def _group_by_db(dialogues: List[CoSQLDialogue]) -> Dict[str, List[CoSQLDialogue]]:
    by_db: Dict[str, List[CoSQLDialogue]] = defaultdict(list)
    for d in dialogues:
        by_db[d.database_id].append(d)
    return by_db


def _interleave(dialogues: List[CoSQLDialogue]) -> List[CoSQLTurn]:
    """Round-robin interleave the turns of several same-DB dialogues."""
    pointers = [0] * len(dialogues)
    out: List[CoSQLTurn] = []
    remaining = True
    while remaining:
        remaining = False
        for di, d in enumerate(dialogues):
            p = pointers[di]
            if p < len(d.turns):
                t = d.turns[p]
                out.append(CoSQLTurn(utterance=t.utterance, query=t.query,
                                     source_dialogue=di))
                pointers[di] += 1
                remaining = True
    return out


def _make_callbacks(turns: List[CoSQLTurn], rng: random.Random,
                    n_callbacks: int) -> List[CoSQLTurn]:
    """Build callback turns referencing earlier turns (by their utterance)."""
    callbacks: List[CoSQLTurn] = []
    # candidates: turns with non-trivial gold SQL, not too recent
    candidates = [i for i, t in enumerate(turns) if t.query and len(turns) - i > 2]
    rng.shuffle(candidates)
    for idx in candidates[:n_callbacks]:
        ref = turns[idx]
        topic = ref.utterance.rstrip("?.").strip()
        callbacks.append(CoSQLTurn(
            utterance=f"Going back to the earlier question \"{topic}\" — "
                      f"run that same query again.",
            query=ref.query,             # gold = the referenced earlier query
            is_callback=True,
            source_dialogue=ref.source_dialogue,
        ))
    return callbacks


def build_cosql_long(dialogues: List[CoSQLDialogue],
                     dialogues_per_session: int = 3,
                     callbacks_per_session: int = 2,
                     max_sessions: Optional[int] = None,
                     seed: int = 0) -> List[CoSQLDialogue]:
    """Construct CoSQL-Long sessions by same-DB interleaving + injected callbacks.

    Returns a list of augmented ``CoSQLDialogue`` (one per long session). Only
    databases with at least ``dialogues_per_session`` dialogues are used.
    """
    rng = random.Random(seed)
    by_db = _group_by_db(dialogues)
    sessions: List[CoSQLDialogue] = []

    for db_id, ds in sorted(by_db.items()):
        if len(ds) < dialogues_per_session:
            continue
        # chunk the db's dialogues into groups of `dialogues_per_session`
        pool = list(ds)
        rng.shuffle(pool)
        for i in range(0, len(pool) - dialogues_per_session + 1, dialogues_per_session):
            group = pool[i:i + dialogues_per_session]
            turns = _interleave(group)
            # insert callbacks at the end (long-distance by construction)
            turns += _make_callbacks(turns, rng, callbacks_per_session)
            sessions.append(CoSQLDialogue(
                database_id=db_id,
                turns=turns,
                dialogue_id=f"long_{db_id}_{i//dialogues_per_session}",
            ))
            if max_sessions and len(sessions) >= max_sessions:
                return sessions
    return sessions
