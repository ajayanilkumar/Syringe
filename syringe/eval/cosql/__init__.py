"""CoSQL integration: conversational text-to-SQL, the data-analytics benchmark.

CoSQL (Yu et al., 2019) is cross-domain conversational text-to-SQL: each dialogue
is a sequence of context-dependent questions whose gold SQL depends on the
interaction history (follow-ups, elliptical references). This is the natural
data-analytics instantiation of Syringe's thesis — turns produce SQL/result
artifacts that later turns reference.

We provide:
- ``loader``:  parse local CoSQL dialogues + database/schema paths.
- ``longify``: build CoSQL-Long by interleaving same-DB dialogues + callbacks
               (controlled augmentation for the scaling experiments).
- ``reference``: resolve CoSQL-Long elliptical callbacks to the referenced query.
- ``agent``:   generate context-dependent SQL with a pluggable context layer.
               SQL artifacts/entities come from the general ``SQLProtocol``
               (``syringe.protocols.sql``), not a benchmark-specific protocol.
- ``score``:   execution accuracy against the SQLite DBs.
- ``runner``:  checkpointed eval over dialogues.

The dataset is NOT vendored. Point ``COSQL_DIR`` (env) or pass ``cosql_dir=`` at
the downloaded ``cosql_dataset`` directory.
"""
from .loader import CoSQLDialogue, CoSQLTurn, load_dialogues, cosql_dir, db_path
from .longify import build_cosql_long
from .score import execution_match, execute_sql

__all__ = [
    "CoSQLDialogue",
    "CoSQLTurn",
    "load_dialogues",
    "cosql_dir",
    "db_path",
    "build_cosql_long",
    "execution_match",
    "execute_sql",
]
