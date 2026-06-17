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


def _insert_distant_callbacks(turns: List[CoSQLTurn], rng: random.Random,
                              n_callbacks: int, min_distance: int) -> List[CoSQLTurn]:
    """Interleave callback turns that reference a turn at least ``min_distance``
    back. Callbacks are *elliptical* — they refer to the earlier question without
    restating its SQL, so resolving them requires the earlier turn to be in scope
    (a short sliding window that has dropped it will fail). Gold SQL = the
    referenced turn's gold query.

    Callbacks are spread through the back half of the session (not all at the
    end), so callback distances vary and we can report accuracy by distance.
    """
    out = list(turns)
    # Insert from the back so earlier insertion indices stay valid.
    # Choose insertion points in the back 60% of the session.
    n = len(out)
    start_zone = n // 2
    insert_points = sorted(
        rng.sample(range(start_zone, n + 1),
                   k=min(n_callbacks, max(1, n + 1 - start_zone))),
        reverse=True,
    )
    for ins in insert_points:
        # eligible sources: turns with gold SQL at least min_distance before `ins`
        srcs = [i for i in range(0, ins - min_distance) if out[i].query
                and not out[i].is_callback]
        if not srcs:
            continue
        idx = rng.choice(srcs)
        ref = out[idx]
        topic = ref.utterance.rstrip("?.").strip()
        # elliptical phrasing: reference the earlier question, ask to redo it
        utt = rng.choice([
            f"Earlier you answered \"{topic}\". Show me that result again.",
            f"Let's revisit the question about \"{topic}\" from before — same query.",
            f"Back to \"{topic}\" — give me that answer once more.",
        ])
        cb = CoSQLTurn(
            utterance=utt, query=ref.query, is_callback=True,
            source_dialogue=ref.source_dialogue,
            callback_distance=ins - idx,
        )
        out.insert(ins, cb)
    return out


def build_cosql_long(dialogues: List[CoSQLDialogue],
                     dialogues_per_session: int = 4,
                     callbacks_per_session: int = 3,
                     min_callback_distance: int = 6,
                     max_sessions: Optional[int] = None,
                     seed: int = 0) -> List[CoSQLDialogue]:
    """Construct CoSQL-Long sessions by same-DB interleaving + DISTANT callbacks.

    Each callback references a turn at least ``min_callback_distance`` turns back
    (so it falls outside a short sliding window) using elliptical phrasing that
    requires the earlier turn to be in scope. Callbacks are interspersed through
    the back half so distances vary; each carries ``callback_distance`` for
    by-distance reporting.

    Only databases with >= ``dialogues_per_session`` dialogues are used.
    """
    rng = random.Random(seed)
    by_db = _group_by_db(dialogues)
    sessions: List[CoSQLDialogue] = []

    for db_id, ds in sorted(by_db.items()):
        if len(ds) < dialogues_per_session:
            continue
        pool = list(ds)
        rng.shuffle(pool)
        for i in range(0, len(pool) - dialogues_per_session + 1, dialogues_per_session):
            group = pool[i:i + dialogues_per_session]
            turns = _interleave(group)
            if len(turns) <= min_callback_distance:
                continue  # too short to host distant callbacks
            turns = _insert_distant_callbacks(turns, rng, callbacks_per_session,
                                              min_callback_distance)
            sessions.append(CoSQLDialogue(
                database_id=db_id,
                turns=turns,
                dialogue_id=f"long_{db_id}_{i//dialogues_per_session}",
            ))
            if max_sessions and len(sessions) >= max_sessions:
                return sessions
    return sessions
