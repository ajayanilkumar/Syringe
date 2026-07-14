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


import re as _re


def _sql_anchor(sql: str) -> str:
    """A NON-LEAKING topic anchor for a callback, derived from the gold SQL's main
    table (``FROM <table>`` / ``JOIN <table>``) — NOT from the source question.

    The earlier construction embedded the *entire source question text* in the
    callback utterance, which leaked the answer: the agent could regenerate the
    SQL from the restated question with no retrieval at all (sliding-window k=3
    scored 0.92 on distance-9 callbacks — impossible if retrieval were actually
    required). Naming only the subject table makes the reference genuinely
    elliptical: it points at *which* earlier query without restating its filters,
    columns, or aggregation, so the agent MUST recover those from the retrieved
    source turn. Falls back to a generic anchor if no table is parseable."""
    if not sql:
        return "earlier"
    m = _re.search(r"\bfrom\s+([A-Za-z_][\w]*)", sql, _re.IGNORECASE)
    if not m:
        m = _re.search(r"\bjoin\s+([A-Za-z_][\w]*)", sql, _re.IGNORECASE)
    return m.group(1).replace("_", " ") if m else "earlier"


def _insert_distant_callbacks(turns: List[CoSQLTurn], rng: random.Random,
                              n_callbacks: int, min_distance: int) -> List[CoSQLTurn]:
    """Interleave callback turns that reference a turn at least ``min_distance``
    back. Callbacks are *elliptical* — they refer to the earlier query by a
    NON-LEAKING anchor (its subject table, via ``_sql_anchor``), NOT by restating
    the source question. Resolving them therefore requires the earlier turn to be
    in scope (a short sliding window that has dropped it cannot answer). Gold SQL =
    the referenced turn's gold query.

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
    pending: List[tuple] = []  # (callback_turn, source_turn) pairs, index resolved below
    for ins in insert_points:
        # eligible sources: turns with gold SQL at least min_distance before `ins`
        srcs = [i for i in range(0, ins - min_distance) if out[i].query
                and not out[i].is_callback]
        if not srcs:
            continue
        idx = rng.choice(srcs)
        ref = out[idx]
        anchor = _sql_anchor(ref.query)
        # elliptical phrasing: point at the earlier query by SUBJECT (table anchor)
        # only — never restating the source question's filters/columns. The agent
        # must retrieve the source turn to recover the exact query.
        utt = rng.choice([
            f"Run that earlier {anchor} query again — the same one from before.",
            f"Go back to that {anchor} question I asked earlier and give me the same result.",
            f"Show me that {anchor} result once more, like earlier.",
        ])
        cb = CoSQLTurn(
            utterance=utt, query=ref.query, is_callback=True,
            source_dialogue=ref.source_dialogue,
            callback_distance=ins - idx,
        )
        out.insert(ins, cb)
        pending.append((cb, ref))  # resolve ref's FINAL index once all inserts land

    # Insertions can land between a callback's original source index and the
    # source turn's true final position (later, smaller `ins` insertions shift
    # earlier-computed `idx`s forward) — so `idx` alone is not reliable as the
    # source's final list position. Resolve by object identity instead, once
    # the list is done mutating: recall@k scoring needs the ACTUAL final index.
    by_identity = {id(t): i for i, t in enumerate(out)}
    for cb, ref in pending:
        cb.source_turn_index = by_identity.get(id(ref))
    return out


def build_cosql_long(dialogues: List[CoSQLDialogue],
                     dialogues_per_session: int = 8,
                     callbacks_per_session: int = 4,
                     min_callback_distance: int = 8,
                     max_sessions: Optional[int] = None,
                     seed: int = 0) -> List[CoSQLDialogue]:
    """Construct CoSQL-Long sessions by same-DB interleaving + DISTANT callbacks.

    Each callback references a turn at least ``min_callback_distance`` turns back
    (so it falls outside a short sliding window) using a NON-LEAKING table anchor
    (``_sql_anchor``) — never restating the source question — so resolution truly
    requires the earlier turn to be in scope. Callbacks are interspersed through
    the back half so distances vary; each carries ``callback_distance`` for
    by-distance reporting.

    Defaults raised (``dialogues_per_session`` 4->8, ``min_callback_distance``
    6->8) so sessions are genuinely long (~40 turns) and the context budget
    actually bites — at 4 dialogues the full history fit easily, so full-context
    paid no penalty and the scaling regime never appeared. Only databases with
    >= ``dialogues_per_session`` dialogues are used.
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
