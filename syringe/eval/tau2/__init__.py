"""tau2-bench (Sierra, arXiv:2506.07982) adapter — dual-control successor to
tau-bench with airline/retail/telecom domains.

Runs in its OWN venv (.venv-tau2): tau2's litellm/fastapi pins conflict with
the main venv. Install:
    uv venv .venv-tau2 --python 3.13
    uv pip install --python .venv-tau2/bin/python \
        "git+https://github.com/sierra-research/tau2-bench.git" -e . \
        openai python-dotenv audioop-lts
    git clone --depth 1 https://github.com/sierra-research/tau2-bench data/tau2-bench
    export TAU2_DATA_DIR=$PWD/data/tau2-bench/data
"""
# Protocol is self-contained (pure stdlib) — always importable, incl. the main
# venv used for offline tests.
from .protocol import Tau2Protocol

__all__ = ["Tau2Protocol"]

# The agents pull in the external tau2-bench package, which only lives in
# .venv-tau2. Guard the import so importing/testing the protocol never requires
# that install; the agents become available wherever tau2-bench is present.
try:
    from .agent import SyringeLLMAgent, register_syringe_agent
    __all__ += ["SyringeLLMAgent", "register_syringe_agent"]
except ImportError:
    pass
