#!/usr/bin/env python3
"""Generate the multi-tool session the demo video is built on.

The session that ships today is 100% sql_executor, so every Tier-3 artifact looks
alike and "four different tools" is not visible in a single frame. This scripts a
24-turn campus-operations session across four tools -- SQL, document search, a
calendar API, and a web fetch -- interleaved across subjects the way people
actually talk, and ending on an elliptical callback to a turn near the start.

The turns and tool outputs are authored here; what is NOT authored is anything
Syringe produces. Clustering, the rewrites, reference wiring, routing, selection
and the assembled dose are all real model calls against the real pipeline, which
is the point: the prompts a viewer reads in the console have to be genuine.

    python scripts/make_demo_session.py --dry-run   # no API calls, prints the plan
    python scripts/make_demo_session.py             # ~200 model calls, ~$1

Writes into the capture db, then rebuild the shipped one:
    python scripts/build_demo_db.py --session <new id> --session <existing ids...>
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# The four tools, chosen so each maps to a distinct ArtifactType and therefore a
# distinct glyph in the console: a database, a document, a calendar, a web page.
TOOLS = {
    "sql_executor": "database",
    "doc_search": "document",
    "calendar_api": "calendar",
    "web_fetch": "web",
}

# A campus-operations session. Four threads interleave: instructor workloads,
# room bookings, enrollment, and a policy document. The final turn is the payoff:
# "is that room free the week after?" refers to a room named at turn 5, in a
# thread the user left fifteen turns earlier.
SCRIPT = [
    # --- thread A: instructor workloads -----------------------------------
    ("Which instructors teach more than 3 courses this semester?", "sql_executor",
     {"sql": "SELECT i.name, COUNT(*) AS n FROM instructors i JOIN courses c "
             "ON c.instructor_id = i.id GROUP BY i.name HAVING n > 3"},
     {"columns": ["name", "n"],
      "rows": [["Dr. Alvarez", 5], ["Dr. Chen", 4], ["Dr. Okafor", 4]]}),
    ("What departments are they in?", "sql_executor",
     {"sql": "SELECT name, department FROM instructors "
             "WHERE name IN ('Dr. Alvarez','Dr. Chen','Dr. Okafor')"},
     {"columns": ["name", "department"],
      "rows": [["Dr. Alvarez", "Physics"], ["Dr. Chen", "Mathematics"],
               ["Dr. Okafor", "Physics"]]}),

    # --- thread B: room bookings (the callback target lives here) ----------
    ("Which rooms are booked for seminars next week?", "calendar_api",
     {"endpoint": "/bookings", "range": "2026-03-09..2026-03-13", "kind": "seminar"},
     {"bookings": [{"room": "Auditorium B", "day": "Tue", "slot": "14:00-16:00"},
                   {"room": "Hall 2", "day": "Thu", "slot": "10:00-12:00"}]}),
    # Two tools in one turn: the agent looks the room up AND checks its calendar.
    ("How big is Auditorium B, and is it free on Friday?", [
        ("sql_executor",
         {"sql": "SELECT name, capacity, building FROM rooms WHERE name = 'Auditorium B'"},
         {"columns": ["name", "capacity", "building"],
          "rows": [["Auditorium B", 220, "Science West"]]}),
        ("calendar_api",
         {"endpoint": "/availability", "room": "Auditorium B", "day": "Fri"},
         {"room": "Auditorium B", "day": "Fri",
          "free": [["09:00", "12:00"], ["15:00", "18:00"]]}),
    ]),

    # --- thread C: enrollment ---------------------------------------------
    ("How many students are enrolled in PHYS-201?", "sql_executor",
     {"sql": "SELECT COUNT(*) FROM enrollments WHERE course_code = 'PHYS-201'"},
     {"columns": ["count"], "rows": [[187]]}),
    ("What's the cap on that course?", "sql_executor",
     {"sql": "SELECT course_code, enrollment_cap FROM courses WHERE course_code = 'PHYS-201'"},
     {"columns": ["course_code", "enrollment_cap"], "rows": [["PHYS-201", 200]]}),

    # --- thread D: policy document ----------------------------------------
    ("What does the room booking policy say about recurring events?",
     "doc_search", {"query": "recurring bookings policy", "corpus": "campus-policies"},
     {"document": "Campus Facilities Policy 4.2",
      "excerpt": "Recurring bookings may be held for a maximum of six consecutive "
                 "weeks. Extensions require written approval from the Facilities "
                 "Office at least ten working days before the seventh occurrence."}),
    ("Who approves those extensions?", "doc_search",
     {"query": "facilities office approval authority", "corpus": "campus-policies"},
     {"document": "Campus Facilities Policy 4.2",
      "excerpt": "The Facilities Office Director, or in their absence the Deputy "
                 "Director, holds approval authority for booking extensions."}),

    # --- interleave back into A -------------------------------------------
    ("Back to the teaching loads, what's the average across the department?",
     "sql_executor",
     {"sql": "SELECT department, AVG(course_count) AS avg_load FROM instructor_loads "
             "GROUP BY department"},
     {"columns": ["department", "avg_load"],
      "rows": [["Physics", 3.4], ["Mathematics", 2.9], ["Chemistry", 3.1]]}),
    # Three tools: the local figure, the national benchmark, and the policy that
    # defines how load is counted. One question, three sources.
    ("Is Physics unusually high compared to peer institutions?", [
        ("sql_executor",
         {"sql": "SELECT AVG(course_count) FROM instructor_loads WHERE department = 'Physics'"},
         {"columns": ["avg"], "rows": [[3.4]]}),
        ("web_fetch",
         {"url": "https://example.edu/benchmarks/teaching-loads-2026"},
         {"source": "National Teaching Load Survey 2026",
          "text": "Median physics teaching load at doctoral institutions is 3.1 "
                  "courses per semester; the 75th percentile is 3.6."}),
        ("doc_search",
         {"query": "how teaching load is counted", "corpus": "campus-policies"},
         {"document": "Academic Policy 1.9",
          "excerpt": "Teaching load counts organised course sections; supervision "
                     "and reading courses are excluded from the headline figure."}),
    ]),

    # --- C again -----------------------------------------------------------
    ("How many of those PHYS-201 students are first years?", "sql_executor",
     {"sql": "SELECT COUNT(*) FROM enrollments e JOIN students s ON s.id = e.student_id "
             "WHERE e.course_code = 'PHYS-201' AND s.year = 1"},
     {"columns": ["count"], "rows": [[64]]}),
    ("And what's the waitlist?", "sql_executor",
     {"sql": "SELECT COUNT(*) FROM waitlists WHERE course_code = 'PHYS-201'"},
     {"columns": ["count"], "rows": [[23]]}),

    # --- B again, still not the callback ----------------------------------
    ("Is Hall 2 free on Wednesday afternoons?", "calendar_api",
     {"endpoint": "/availability", "room": "Hall 2", "day": "Wed", "window": "12:00-18:00"},
     {"room": "Hall 2", "day": "Wed", "free": [["12:00", "14:00"], ["16:00", "18:00"]]}),
    ("What's its capacity?", "sql_executor",
     {"sql": "SELECT name, capacity FROM rooms WHERE name = 'Hall 2'"},
     {"columns": ["name", "capacity"], "rows": [["Hall 2", 90]]}),

    # --- D again -----------------------------------------------------------
    ("Does the policy cover exam bookings differently?", "doc_search",
     {"query": "examination room booking exceptions", "corpus": "campus-policies"},
     {"document": "Campus Facilities Policy 4.7",
      "excerpt": "Examination bookings take precedence over all recurring and "
                 "one-off reservations and are scheduled centrally by the Registrar."}),

    # --- A again -----------------------------------------------------------
    ("Which of those three instructors also supervise graduate students?",
     "sql_executor",
     {"sql": "SELECT i.name, COUNT(g.id) AS n FROM instructors i "
             "JOIN grad_supervision g ON g.supervisor_id = i.id "
             "WHERE i.name IN ('Dr. Alvarez','Dr. Chen','Dr. Okafor') GROUP BY i.name"},
     {"columns": ["name", "n"], "rows": [["Dr. Alvarez", 3], ["Dr. Okafor", 1]]}),
    ("How does that compare to the department average?", "sql_executor",
     {"sql": "SELECT AVG(n) FROM (SELECT COUNT(*) AS n FROM grad_supervision "
             "GROUP BY supervisor_id)"},
     {"columns": ["avg"], "rows": [[2.2]]}),

    # --- C again -----------------------------------------------------------
    ("Are there other courses over their cap, and do their rooms fit?", [
        ("sql_executor",
         {"sql": "SELECT c.course_code, COUNT(e.id) AS enrolled, c.enrollment_cap "
                 "FROM courses c JOIN enrollments e ON e.course_code = c.course_code "
                 "GROUP BY c.course_code HAVING enrolled > c.enrollment_cap"},
         {"columns": ["course_code", "enrolled", "enrollment_cap"],
          "rows": [["CHEM-110", 212, 180], ["MATH-140", 165, 150]]}),
        ("sql_executor",
         {"sql": "SELECT course_code, room, capacity FROM course_rooms "
                 "WHERE course_code IN ('CHEM-110','MATH-140')"},
         {"columns": ["course_code", "room", "capacity"],
          "rows": [["CHEM-110", "Hall 2", 90], ["MATH-140", "Auditorium B", 220]]}),
    ]),
    ("Who teaches CHEM-110?", "sql_executor",
     {"sql": "SELECT c.course_code, i.name FROM courses c "
             "JOIN instructors i ON i.id = c.instructor_id WHERE c.course_code = 'CHEM-110'"},
     {"columns": ["course_code", "name"], "rows": [["CHEM-110", "Dr. Reyes"]]}),

    # --- misc noise between the callback and its referent -----------------
    ("What's the campus policy on class size overrides?", "doc_search",
     {"query": "class size override enrollment cap", "corpus": "campus-policies"},
     {"document": "Academic Policy 2.3",
      "excerpt": "Enrollment beyond the published cap requires the instructor's "
                 "consent and confirmation that the assigned room's capacity is "
                 "not exceeded."}),
    ("Has enrollment grown year over year?", "sql_executor",
     {"sql": "SELECT year, COUNT(*) AS n FROM enrollments GROUP BY year ORDER BY year"},
     {"columns": ["year", "n"], "rows": [[2024, 14120], [2025, 14890], [2026, 15630]]}),
    ("What about applications?", "web_fetch",
     {"url": "https://example.edu/admissions/statistics-2026"},
     {"source": "Admissions Statistics 2026",
      "text": "Applications rose 8.4% year over year, with the largest increase in "
              "the physical sciences."}),

    # --- THE CALLBACK: refers to Auditorium B, named at turn 3 -------------
    ("Is that room free the week after?", [
        ("calendar_api",
         {"endpoint": "/availability", "room": "Auditorium B",
          "range": "2026-03-16..2026-03-20"},
         {"room": "Auditorium B", "range": "2026-03-16..2026-03-20",
          "free": [["Mon", "09:00-12:00"], ["Wed", "14:00-18:00"], ["Fri", "all day"]]}),
        ("doc_search",
         {"query": "advance notice for room reservations", "corpus": "campus-policies"},
         {"document": "Campus Facilities Policy 4.1",
          "excerpt": "Reservations may be made up to twelve weeks in advance; "
                     "same-week bookings require Facilities Office confirmation."}),
    ]),
    ("Great, book it for the seminar series then.", "calendar_api",
     {"endpoint": "/book", "room": "Auditorium B", "day": "2026-03-18",
      "slot": "14:00-16:00", "title": "Physics Seminar Series"},
     {"status": "confirmed", "booking_id": "BK-2026-0318-AUDB",
      "room": "Auditorium B", "slot": "Wed 2026-03-18 14:00-16:00"}),
]


def normalise(entry):
    """SCRIPT entries are either (query, tool, params, output) for a single call
    or (query, [(tool, params, output), ...]) for a turn that fires several."""
    if len(entry) == 2:
        return list(entry[1])
    return [(entry[1], entry[2], entry[3])]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="print the plan and exit; makes no API calls")
    ap.add_argument("--label", default="campus ops · multi-tool demo")
    ap.add_argument("--budget", type=int, default=3000)
    ap.add_argument("--limit", type=int, default=None,
                    help="only run the first N turns (smoke test)")
    args = ap.parse_args()

    tools_used, multi = {}, 0
    for entry in SCRIPT:
        calls = normalise(entry)
        if len(calls) > 1:
            multi += 1
        for tool, _, _ in calls:
            tools_used[tool] = tools_used.get(tool, 0) + 1

    print(f"\n{len(SCRIPT)} turns across {len(tools_used)} tools "
          f"({multi} turns fire more than one)")
    for t, n in sorted(tools_used.items(), key=lambda kv: -kv[1]):
        print(f"   {t:16s} {n:2d} calls   -> {TOOLS[t]} glyph")
    print(f"\ncallback: turn {len(SCRIPT)-1} refers to 'Auditorium B', named at turn 3 "
          f"({len(SCRIPT)-1-3} turns earlier)")
    est = len(SCRIPT) * 8.3
    print(f"estimated ~{est:.0f} model calls\n")

    if args.dry_run:
        print("dry run: no API calls made")
        return 0

    # --- real run ----------------------------------------------------------
    for k in ("OPENAI_API_KEY",):
        if not os.environ.get(k):
            env = Path(".env")
            if env.exists():
                for line in env.read_text().splitlines():
                    if line.startswith(k + "="):
                        os.environ[k] = line.split("=", 1)[1].strip().strip('"\'')
    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY not set", file=sys.stderr)
        return 1

    os.environ["SYRINGE_OBSERVE"] = "1"

    from syringe import Syringe, SyringeConfig, DataAnalyticsProtocol, ToolCallRecord
    from syringe.embeddings import OpenAIEmbeddingModel
    from syringe.llm import make_summary_llm, make_reasoning_llm

    sg = Syringe(
        protocol=DataAnalyticsProtocol(),
        embedding_model=OpenAIEmbeddingModel(),
        summary_llm=make_summary_llm(),
        reasoning_llm=make_reasoning_llm(),
        config=SyringeConfig(context_budget=args.budget),
        observe=True,
        observe_label=args.label,
    )

    script = SCRIPT[:args.limit] if args.limit else SCRIPT
    for i, entry in enumerate(script):
        query, calls = entry[0], normalise(entry)
        # Draw BEFORE the turn, as a real agent would, so the capture holds a
        # retrieval for every turn and not only the writes.
        dose = sg.draw(user_query=query)
        tokens = getattr(dose, "total_tokens", 0) or 0
        # ToolCallRecord carries a SUMMARY; the full output goes through
        # tool_outputs, which is what the protocol turns into an artifact.
        recs = [ToolCallRecord(tool_name=t, parameters=pr,
                               result_summary=str(o)[:200], success=True)
                for t, pr, o in calls]
        sg.inject(
            user_query=query,
            tool_calls=recs,
            agent_response=" ".join(f"[{t}] {str(o)[:110]}" for t, _, o in calls),
            tool_outputs=[o for _, _, o in calls],
        )
        names = "+".join(t for t, _, _ in calls)
        print(f"  turn {i:2d}  {names:26s} dose {tokens:4d} tok  {query[:40]}")

    sid = getattr(sg, "session_id", None) or getattr(
        getattr(sg, "_recorder", None), "session_id", "?")
    print(f"\ndone. session_id: {sid}")
    print("next: python scripts/build_demo_db.py --session " + str(sid))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
