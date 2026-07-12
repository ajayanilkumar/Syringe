"""OpenAI Batch API helper — 50% off for INDEPENDENT request sets.

What is batchable in this project (see AAAI_EXECUTION_SCOPE.md §batch):
  - LLM-judge passes (convmem scoring, tau2 nl-assertions re-checks): every
    judgment is independent given the transcript.
  - F1 fidelity probes: independent QA over fixed contexts.
  - CORAL gold-rewrite-style query generation (if ever needed).
What is NOT: any agentic rollout (turn t+1 depends on turn t's executed
result) and Syringe's ingest/draw cascade (state-dependent by design).

Usage:
    from syringe.llm.openai_batch import OpenAIBatchRunner
    runner = OpenAIBatchRunner(model="gpt-5.4-nano")
    results = runner.run({"qa_0": "Judge prompt ...", "qa_1": "..."},
                         max_tokens=64, poll_s=30)
    # -> {"qa_0": "yes", "qa_1": "no"}   (custom_id -> completion text)

Batches complete within 24h (usually much faster). ``run`` blocks and polls;
``submit``/``collect`` are exposed for fire-and-forget notebook flows.
"""
from __future__ import annotations

import io
import json
import time
from typing import Dict, Optional


class OpenAIBatchRunner:
    def __init__(self, model: str = "gpt-5.4-nano", client=None):
        from openai import OpenAI
        self.model = model
        self.client = client or OpenAI()

    # -- building ---------------------------------------------------------- #

    def build_jsonl(self, prompts: Dict[str, str], max_tokens: int = 256,
                    temperature: float = 0.0) -> bytes:
        """One /v1/chat/completions request line per (custom_id, prompt)."""
        lines = []
        for cid, prompt in prompts.items():
            lines.append(json.dumps({
                "custom_id": cid,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_completion_tokens": max_tokens,
                    "temperature": temperature,
                },
            }))
        return ("\n".join(lines) + "\n").encode()

    # -- lifecycle --------------------------------------------------------- #

    def submit(self, prompts: Dict[str, str], max_tokens: int = 256,
               temperature: float = 0.0, metadata: Optional[dict] = None) -> str:
        data = self.build_jsonl(prompts, max_tokens, temperature)
        f = self.client.files.create(file=io.BytesIO(data), purpose="batch")
        batch = self.client.batches.create(
            input_file_id=f.id, endpoint="/v1/chat/completions",
            completion_window="24h", metadata=metadata or {})
        return batch.id

    def collect(self, batch_id: str) -> Optional[Dict[str, str]]:
        """None while in progress; raises on terminal failure; else results."""
        batch = self.client.batches.retrieve(batch_id)
        if batch.status in ("validating", "in_progress", "finalizing"):
            return None
        if batch.status != "completed":
            raise RuntimeError(f"batch {batch_id} ended {batch.status}: "
                               f"{getattr(batch, 'errors', None)}")
        out: Dict[str, str] = {}
        content = self.client.files.content(batch.output_file_id).text
        for line in content.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            body = (row.get("response") or {}).get("body") or {}
            choices = body.get("choices") or []
            text = choices[0]["message"]["content"] if choices else ""
            out[row["custom_id"]] = text or ""
        return out

    def run(self, prompts: Dict[str, str], max_tokens: int = 256,
            temperature: float = 0.0, poll_s: int = 30,
            timeout_s: int = 24 * 3600) -> Dict[str, str]:
        """Submit + block until done. For notebooks that can wait."""
        bid = self.submit(prompts, max_tokens, temperature)
        print(f"batch {bid}: {len(prompts)} requests submitted (-50% pricing)")
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            res = self.collect(bid)
            if res is not None:
                print(f"batch {bid}: completed in {time.time() - t0:.0f}s")
                return res
            time.sleep(poll_s)
        raise TimeoutError(f"batch {bid} not finished after {timeout_s}s")
