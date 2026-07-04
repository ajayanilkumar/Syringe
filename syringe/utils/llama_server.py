"""Shared llama.cpp OpenAI-compatible server for local baselines (e.g. mem0).

Some third-party memory frameworks (mem0, langmem) only speak to an OpenAI-style
HTTP endpoint, not our in-process GGUFLocalLLM. This starts ONE local
``llama_cpp.server`` subprocess serving a GGUF model over an OpenAI-compatible
API, so those baselines can run fully local (no API key, no quota) against the
same Gemma weights the rest of the system uses.

Singleton per (model_path, port): repeated calls reuse the running server. The
process is a daemon and is torn down at interpreter exit.
"""
from __future__ import annotations

import atexit
import os
import socket
import subprocess
import sys
import time
import urllib.request
from typing import Dict, Optional, Tuple

_SERVERS: Dict[Tuple[str, int], "LlamaServer"] = {}


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class LlamaServer:
    def __init__(self, model_path: str, port: int, n_ctx: int, n_gpu_layers: int):
        self.model_path = model_path
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}/v1"
        self._proc: Optional[subprocess.Popen] = None
        self._n_ctx = n_ctx
        self._n_gpu_layers = n_gpu_layers

    def start(self, timeout: float = 120.0) -> "LlamaServer":
        if self._proc is not None and self._proc.poll() is None:
            return self
        cmd = [
            sys.executable, "-m", "llama_cpp.server",
            "--model", self.model_path,
            "--host", "127.0.0.1", "--port", str(self.port),
            "--n_ctx", str(self._n_ctx),
            "--n_gpu_layers", str(self._n_gpu_layers),
        ]
        # server logs to its own stderr; keep quiet unless debugging
        self._proc = subprocess.Popen(
            cmd, stdout=subprocess.DEVNULL,
            stderr=(None if os.getenv("SYRINGE_LLAMA_SERVER_DEBUG") else subprocess.DEVNULL))
        self._wait_ready(timeout)
        atexit.register(self.stop)
        return self

    def _wait_ready(self, timeout: float) -> None:
        deadline = time.time() + timeout
        health = f"http://127.0.0.1:{self.port}/v1/models"
        while time.time() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"llama.cpp server exited early (code {self._proc.returncode}). "
                    f"Set SYRINGE_LLAMA_SERVER_DEBUG=1 to see its logs.")
            try:
                with urllib.request.urlopen(health, timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(1.0)
        raise TimeoutError(f"llama.cpp server not ready on port {self.port} in {timeout}s")

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except Exception:
                self._proc.kill()
        self._proc = None


def get_llama_server(model_path: str, port: Optional[int] = None,
                     n_ctx: int = 8192, n_gpu_layers: int = -1) -> LlamaServer:
    """Return a running server for ``model_path`` (started once, then reused)."""
    port = port or _free_port()
    key = (model_path, port)
    srv = _SERVERS.get((model_path, "any"))  # reuse any existing server for this model
    for (mp, p), existing in _SERVERS.items():
        if mp == model_path and existing._proc is not None and existing._proc.poll() is None:
            return existing
    srv = LlamaServer(model_path, port, n_ctx, n_gpu_layers).start()
    _SERVERS[key] = srv
    return srv
