"""FrameworkQuery (CORAL framework-baseline arm): offline contract tests.

The condition must: ingest exchanges into the framework, resolve the question
standalone from the framework's retrieved context via the resolver LLM, and
degrade to the raw question on empty context / failures — never crash a sweep.
"""
from syringe.eval.coral.loader import CoralTurn
from syringe.eval.coral.runner import FrameworkQuery, _LangMemAdapter, _ReSumAdapter


class _StubMemory:
    def __init__(self):
        self.added = []
        self.ctx = ""

    def add_turns(self, messages):
        self.added.extend(messages)

    def context(self, query=None):
        return self.ctx


class _StubLLM:
    def __init__(self, reply="Who directed the film Inception?"):
        self.reply = reply
        self.prompts = []

    def generate(self, prompt, max_tokens=None):
        self.prompts.append(prompt)
        return self.reply


def _turn(q="Who directed it?", resp="Christopher Nolan."):
    return CoralTurn(conv_id="c1", turn_id=1, question=q, response=resp,
                     gold_pids=["p1"], gold_rewrite=None)


def test_resolves_with_memory_context():
    mem, llm = _StubMemory(), _StubLLM()
    fq = FrameworkQuery(lambda: mem, llm, name="stub")
    fq.reset()
    mem.ctx = "- The user was discussing the film Inception."
    q = fq.query(_turn())
    assert q == "Who directed the film Inception?"
    assert "Inception" in llm.prompts[0] and "Who directed it?" in llm.prompts[0]


def test_empty_context_returns_raw_question_without_llm_call():
    mem, llm = _StubMemory(), _StubLLM()
    fq = FrameworkQuery(lambda: mem, llm, name="stub")
    fq.reset()
    q = fq.query(_turn())
    assert q == "Who directed it?"
    assert llm.prompts == []          # no resolver spend on empty memory


def test_record_maps_exchange_to_role_dicts():
    mem = _StubMemory()
    fq = FrameworkQuery(lambda: mem, _StubLLM(), name="stub")
    fq.reset()
    fq.record(_turn(q="What is X?", resp="X is Y."))
    assert mem.added == [{"role": "user", "content": "What is X?"},
                         {"role": "assistant", "content": "X is Y."}]


def test_llm_failure_degrades_to_raw_question():
    class _Boom(_StubLLM):
        def generate(self, prompt, max_tokens=None):
            raise RuntimeError("provider down")
    mem = _StubMemory()
    mem.ctx = "some memory"
    fq = FrameworkQuery(lambda: mem, _Boom(), name="stub")
    fq.reset()
    assert fq.query(_turn()) == "Who directed it?"


def test_chatty_resolver_output_rejected():
    mem = _StubMemory()
    mem.ctx = "some memory"
    chatty = _StubLLM(reply="Sure! Here is my reasoning...\n\n" + "x" * 600)
    fq = FrameworkQuery(lambda: mem, chatty, name="stub")
    fq.reset()
    assert fq.query(_turn()) == "Who directed it?"   # guard kicked in


def test_context_without_query_kw_supported():
    class _NoQueryKw:
        def add_turns(self, m): ...
        def context(self):      # llamaindex-style recall-first store
            return "block memory contents"
    llm = _StubLLM()
    fq = FrameworkQuery(_NoQueryKw, llm, name="stub")
    fq.reset()
    q = fq.query(_turn())
    assert q == llm.reply and llm.prompts   # context reached the resolver


def test_resum_adapter_passes_query_and_history():
    class _CapLLM(_StubLLM):
        pass
    llm = _CapLLM(reply="summary text")
    ad = _ReSumAdapter(llm)
    ad.add_turns([{"role": "user", "content": "I love the Baroque period."},
                  {"role": "assistant", "content": "Noted!"}])
    out = ad.context(query="who was its most famous composer?")
    assert out == "summary text"
    joined = llm.prompts[0]
    assert "Baroque" in joined and "composer" in joined
