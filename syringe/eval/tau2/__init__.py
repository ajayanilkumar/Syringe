"""tau2-bench (Sierra, arXiv:2506.07982) adapter — dual-control successor to
tau-bench with airline/retail/telecom domains.

Runs in its OWN venv (.venv-tau2): tau2's litellm/fastapi pins conflict with
the main venv. Install:
    uv venv .venv-tau2 --python 3.13
    uv pip install --python .venv-tau2/bin/python \
        "git+https://github.com/sierra-research/tau2-bench.git" -e . \
        openai python-dotenv audioop-lts
    git clone --depth 1 https://github.com/sierra-research/tau2-bench data/tau2-bench
    export TAU2_DATA_DIR=$PWD/data/tau2-bench/data/tau2
"""
from .agent import SyringeLLMAgent, register_syringe_agent

__all__ = ["SyringeLLMAgent", "register_syringe_agent"]
