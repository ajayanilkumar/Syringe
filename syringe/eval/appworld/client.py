"""REST client for a remote AppWorld environment server.

AppWorld pins pydantic<2, which conflicts with google-genai (pydantic>=2). So we
run AppWorld's sandbox as a separate server (its own venv) and talk to it over
HTTP from the main venv. This shim exposes the small ``world`` surface our agent
needs (``execute``, ``task_completed``, ``evaluate``, ``task.instruction``), so
``agent.py`` / ``runner.py`` work unchanged whether the env is local or remote.

Start the server (in the appworld venv):
    appworld serve environment --port 8123 --no-show-usage
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import requests


@dataclass
class _Supervisor:
    first_name: str = ""
    last_name: str = ""
    email: str = ""
    phone_number: str = ""


@dataclass
class _Task:
    instruction: str = ""
    supervisor: Optional[_Supervisor] = None


class RemoteAppWorld:
    """Context-manager mirror of ``appworld.AppWorld`` over the HTTP server."""

    def __init__(self, task_id: str, base_url: str = "http://localhost:8123",
                 experiment_name: str = "syringe", max_interactions: int = 50,
                 timeout: int = 120):
        self.task_id = task_id
        self.base_url = base_url.rstrip("/")
        self.experiment_name = experiment_name
        self.max_interactions = max_interactions
        self.timeout = timeout
        self.task = _Task()

    # -- lifecycle --
    def __enter__(self) -> "RemoteAppWorld":
        self._post("/initialize", {
            "task_id": self.task_id,
            "experiment_name": self.experiment_name,
            "max_interactions": self.max_interactions,
        })
        self._load_task()
        return self

    def __exit__(self, *exc):
        try:
            self._post("/close", {"task_id": self.task_id})
        except Exception:
            pass

    # -- agent surface --
    def execute(self, code: str) -> str:
        body = {"task_id": self.task_id, "code": code}
        try:
            out = self._post("/execute", body)
        except Exception:
            # A 500 here is often a stale/closed task on the server -> re-init
            # once and retry, so server-state hiccups don't masquerade as agent
            # failures (a measurement-error source).
            try:
                self._post("/initialize", {
                    "task_id": self.task_id, "experiment_name": self.experiment_name,
                    "max_interactions": self.max_interactions})
                out = self._post("/execute", body)
            except Exception:
                return "ExecutionError: server error"
        return out.get("output", "") if isinstance(out, dict) else str(out)

    def task_completed(self) -> bool:
        # A server 500 here (e.g. interaction budget exhausted) must not crash
        # the run -- treat it as "not completed" and let the loop end.
        out = self._post("/task_completed", {"task_id": self.task_id},
                         default={"output": False})
        return bool(out.get("output", False)) if isinstance(out, dict) else bool(out)

    def evaluate(self) -> "EvalResultLike":
        # report=False returns a parseable dict (success/passes/failures);
        # report=True returns a formatted STRING report we can't read for success.
        out = self._post("/evaluate", {"task_id": self.task_id,
                                       "suppress_errors": True, "report": False})
        data = out.get("output", out) if isinstance(out, dict) else out
        # Pydantic-validate the server payload: a string report or a missing
        # 'success' field raises loudly instead of silently scoring 0 (the bug
        # we hit). The runner catches ValueError and records it as an error.
        from ..results import AppWorldEvalReport
        report = AppWorldEvalReport.from_server_output(data)
        return EvalResultLike(success=report.success, raw=report.model_dump())

    # -- internals --
    def _load_task(self):
        try:
            # The task instruction is best fetched by executing supervisor APIs,
            # which returns reliable fields regardless of server task schema.
            instr = self.execute(
                "print(apis.supervisor.show_active_task()['instruction'])"
            ).strip()
            if instr and "Error" not in instr:
                self.task.instruction = instr
            sup_json = self.execute(
                "import json; "
                "p=apis.supervisor.show_profile(); "
                "print(json.dumps({k:p.get(k,'') for k in "
                "['first_name','last_name','email','phone_number']}))"
            ).strip()
            import json as _json
            try:
                d = _json.loads(sup_json.splitlines()[-1])
                self.task.supervisor = _Supervisor(**d)
            except Exception:
                self.task.supervisor = _Supervisor()
        except Exception:
            self.task.supervisor = _Supervisor()

    def _post(self, path: str, body: Dict[str, Any], default: Any = None) -> Any:
        try:
            r = requests.post(self.base_url + path, json=body, timeout=self.timeout)
            r.raise_for_status()
            return r.json()
        except Exception:
            if default is not None:
                return default
            raise


@dataclass
class EvalResultLike:
    success: bool
    raw: Any = None


def _find_appworld_data_dir(explicit: "str | None" = None) -> str:
    """Locate the AppWorld ``data`` directory robustly, regardless of cwd.

    Order: explicit arg > APPWORLD_DATA_DIR env > search upward from cwd for a
    ``data/datasets`` dir > search upward for any ``data`` dir.
    """
    import os

    cands = []
    if explicit:
        cands.append(explicit)
    if os.getenv("APPWORLD_DATA_DIR"):
        cands.append(os.environ["APPWORLD_DATA_DIR"])
    # walk up from cwd (handles running from examples/ vs the repo root)
    d = os.getcwd()
    for _ in range(6):
        cands.append(os.path.join(d, "data"))
        d = os.path.dirname(d)
    for c in cands:
        if c and (os.path.isdir(os.path.join(c, "datasets"))
                  or os.path.isdir(os.path.join(c, "tasks"))):
            return c
    raise FileNotFoundError(
        "Could not locate the AppWorld data directory (with datasets/ or tasks/). "
        "Pass data_dir= or set APPWORLD_DATA_DIR. Searched: " + str(cands))


def remote_task_ids(base_url: str = "http://localhost:8123", split: str = "train",
                    data_dir: "str | None" = None):
    """Task ids are read from the local data dir; the server uses the same data.

    The data dir is resolved robustly (explicit > APPWORLD_DATA_DIR > upward
    search from cwd), so this works whether called from the repo root or a
    notebook in examples/.
    """
    import os

    base = _find_appworld_data_dir(data_dir)
    candidates = [
        os.path.join(base, "datasets", f"{split}.txt"),
        os.path.join(base, f"{split}_task_ids.txt"),
    ]
    for c in candidates:
        if os.path.exists(c):
            with open(c) as f:
                return [ln.strip() for ln in f if ln.strip()]
    tdir = os.path.join(base, "tasks")
    if os.path.isdir(tdir):
        return sorted(os.listdir(tdir))
    raise FileNotFoundError(
        f"Could not find task ids for split '{split}' in {base}. "
        f"Looked in {candidates} and {tdir}.")
