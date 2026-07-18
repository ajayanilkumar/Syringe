"""Read-only dataset-fit scan — NO API. Parses raw datasets + runs the adapter's
pure-Python message shaping (split_into_exchanges) to surface structural junk
turns before any paid run. Mirrors the class of bug fixed for the tau adapters
(a leading assistant-only greeting block ingested as a junk turn 0)."""
import json
import sys

sys.path.insert(0, ".")
from syringe.core.messages import Message, split_into_exchanges  # noqa: E402


def flag(cond, msg):
    return f"  [{'FLAG' if cond else ' ok '}] {msg}"


def scan_coral(n=40):
    print("=" * 72)
    print(f"CORAL — first {n} conversations (raw Q/A pairs)")
    print("=" * 72)
    conv = json.load(open("data/coral/new_test_conversation.json"))
    n = min(n, len(conv))
    empty_q = empty_a = dup = assistant_open = 0
    for c in conv[:n]:
        turns = c.get("turns", [])
        if not turns:
            continue
        for t in turns:
            if not (t.get("question") or "").strip():
                empty_q += 1
            if not (t.get("response") or "").strip():
                empty_a += 1
        for a, b in zip(turns, turns[1:]):
            if a.get("question") and a.get("question") == b.get("question"):
                dup += 1
    print(flag(empty_q, f"turns with empty question: {empty_q}"))
    print(flag(empty_a, f"turns with empty response: {empty_a}"))
    print(flag(dup, f"duplicate consecutive questions: {dup}"))
    tot = sum(len(c.get("turns", [])) for c in conv[:n])
    print(f"  scanned {n} convs / {tot} turns")


def scan_longmemeval(n=40):
    print("=" * 72)
    print(f"LongMemEval — first {n} instances (haystack sessions)")
    print("=" * 72)
    d = json.load(open("data/convmem/longmemeval_s.json"))
    n = min(n, len(d))
    assistant_open = dup = empty = odd_role = 0
    sessions_seen = msgs_seen = 0
    for inst in d[:n]:
        for sess in inst.get("haystack_sessions", []):
            sessions_seen += 1
            if not sess:
                continue
            r0 = sess[0].get("role") or sess[0].get("speaker")
            if r0 not in ("user",):
                assistant_open += 1
            for m in sess:
                msgs_seen += 1
                role = m.get("role") or m.get("speaker")
                if role not in ("user", "assistant"):
                    odd_role += 1
                if not (m.get("content") or m.get("text") or "").strip():
                    empty += 1
            for a, b in zip(sess, sess[1:]):
                if a.get("content") and a.get("content") == b.get("content"):
                    dup += 1
    print(flag(assistant_open, f"sessions NOT opening with a user msg: "
                               f"{assistant_open}/{sessions_seen}"))
    print(flag(dup, f"duplicate consecutive messages: {dup}"))
    print(flag(empty, f"empty-content messages: {empty}"))
    print(flag(odd_role, f"non user/assistant roles: {odd_role}"))
    print(f"  scanned {n} instances / {sessions_seen} sessions / {msgs_seen} msgs")


def _has_memory_content(exchange):
    """The tau-adapter guard: an exchange with no user and no tool msg is
    greeting/filler, not memory."""
    return any(m.role in ("user", "tool") for m in exchange)


def scan_appworld_shaping():
    print("=" * 72)
    print("AppWorld — adapter shaping dry-run (split_into_exchanges, NO API)")
    print("=" * 72)
    # AppWorld builds its conversation at RUNTIME: each REPL step is injected as
    # one assistant(code)+tool(output) exchange (agent.py record()). There is no
    # per-step user message. Replicate that exact shape and confirm the shaping.
    step = [
        Message("assistant", "", tool_calls=[{"name": "repl",
                "arguments": {"code": "apis.supervisor.show_profile()"}}]),
        Message("tool", "{'name': 'Alice', 'phone': '555-0100'}", name="repl",
                metadata={"raw_output": {"name": "Alice"}}),
    ]
    ex = split_into_exchanges(step)
    print(f"  one REPL step -> {len(ex)} exchange(s); "
          f"kept by tau-guard: {_has_memory_content(step)}")
    # A pure-assistant greeting (the tau2 pathology) — must be dropped
    greeting = [Message("assistant", "Hi! How can I help you today?")]
    print(f"  greeting-only block -> kept by tau-guard: "
          f"{_has_memory_content(greeting)}  (expect False)")
    # multi-step stream splits into one exchange per step
    stream = step + [
        Message("assistant", "", tool_calls=[{"name": "repl",
                "arguments": {"code": "apis.phone.send_sms()"}}]),
        Message("tool", "sent", name="repl", metadata={"raw_output": "sent"}),
    ]
    print(f"  2-step stream -> {len(split_into_exchanges(stream))} exchanges "
          f"(expect 2)")


if __name__ == "__main__":
    scan_coral()
    print()
    scan_longmemeval()
    print()
    scan_appworld_shaping()
