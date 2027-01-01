"""Try saving and reloading a session by hand. Offline: no API key needed.

Every command is a new process, so RAM is erased in between:

    python scripts/demo_sessions.py save    # start a session, draw, save
    python scripts/demo_sessions.py draw    # reload it and draw again
    python scripts/demo_sessions.py add "Profit by month?" "Jan 4, Feb 5"
    python scripts/demo_sessions.py draw    # the new turn is there too
    python scripts/demo_sessions.py reset   # delete the demo session

Uses ~/.syringe/sessions.db, or the file named by SYRINGE_SESSIONS_DB.
"""
from __future__ import annotations

import argparse
import asyncio

from syringe import ResearchProtocol, Syringe, SyringeConfig
from syringe.embeddings import HashingEmbeddingModel
from syringe.storage import SQLiteGraphStore

SESSION_ID = "demo-session"
QUERY = "Compare revenue with churn"


def setup() -> dict:
    return {"protocol": ResearchProtocol(), "embedding_model": HashingEmbeddingModel(),
            "config": SyringeConfig(generate_summaries=False)}


def add_turn(sg: Syringe, question: str, answer: str) -> None:
    sg.inject_messages([{"role": "user", "content": question},
                        {"role": "assistant", "content": answer}])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("save", "draw", "reset"):
        commands.add_parser(name)
    add = commands.add_parser("add")
    add.add_argument("question")
    add.add_argument("answer")
    args = parser.parse_args()

    store = SQLiteGraphStore()
    if args.command == "reset":
        asyncio.run(store.delete_session(SESSION_ID))
        print(f"Deleted {SESSION_ID} from {store.path}")
        return
    if args.command == "save":
        if store.load_session(SESSION_ID):
            raise SystemExit("The demo session already exists. Run `reset` to start again.")
        sg = Syringe(session_id=SESSION_ID, **setup())
        add_turn(sg, "Revenue by month?", "Jan 10, Feb 12")
        add_turn(sg, "And churn by month?", "Jan 3%, Feb 2%")
    else:
        sg = Syringe.load(store, SESSION_ID, **setup())
        print(f"Loaded {len(sg.turns)} turns from {store.path}")
    if args.command == "add":
        add_turn(sg, args.question, args.answer)
    if args.command != "draw":
        sg.save(store)
        print(f"Saved {len(sg.turns)} turns to {store.path}")
    print(f"\ndraw({QUERY!r}):\n{sg.draw(QUERY).to_string()}")


if __name__ == "__main__":
    try:
        main()
    except LookupError as error:
        raise SystemExit(f"{error}. Run `save` first.")
