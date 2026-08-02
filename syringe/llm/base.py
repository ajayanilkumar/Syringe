"""Abstract LLM interface: text generation + structured (schema) decisions."""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from contextvars import ContextVar
from typing import Optional, Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

# Set by ``parse_json_into`` so observability can tell three cases apart that
# otherwise produce identical records:
#   None  — never called: the provider's NATIVE structured output succeeded.
#   True  — the prompt-embedded-JSON fallback ran and parsed cleanly.
#   False — the fallback ran and FAILED, so an all-defaults instance was
#           returned. A router that degrades this way emits cluster_ids=[],
#           which reads exactly like "correctly routed nowhere".
_last_parse_ok: ContextVar[Optional[bool]] = ContextVar(
    "syringe_last_parse_ok", default=None)


def reset_parse_state() -> None:
    """Clear the parse flag before a structured call (see ``_last_parse_ok``)."""
    _last_parse_ok.set(None)


def last_parse_ok() -> Optional[bool]:
    """Read the parse flag left by the most recent structured call."""
    return _last_parse_ok.get()


class LLMInterface(ABC):
    """Text-in/text-out, plus structured output for the retrieval cascade."""

    @abstractmethod
    def generate(self, prompt: str, max_tokens: int = 256) -> str:
        """Return generated text for a prompt."""

    def generate_structured(self, prompt: str, schema: Type[T],
                            max_tokens: int = 1024) -> T:
        """Return a parsed instance of ``schema``.

        Default implementation appends the JSON schema to the prompt, calls
        ``generate``, and parses the first JSON object out of the response.
        Providers with native structured output (e.g. Gemini ``response_schema``)
        override this for reliability.
        """
        instruct = (
            f"{prompt}\n\nRespond with ONLY a JSON object matching this schema:\n"
            f"{json.dumps(schema.model_json_schema())}\nJSON:"
        )
        text = self.generate(instruct, max_tokens=max_tokens)
        return parse_json_into(text, schema)


def parse_json_into(text: str, schema: Type[T]) -> T:
    """Best-effort: extract the first JSON object from ``text`` and validate it.

    On failure, returns a schema instance built from defaults (so the cascade
    degrades gracefully to 'no decision' rather than crashing)."""
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if m:
        try:
            out = schema.model_validate_json(m.group(0))
            _last_parse_ok.set(True)
            return out
        except Exception:
            try:
                out = schema.model_validate(json.loads(m.group(0)))
                _last_parse_ok.set(True)
                return out
            except Exception:
                pass
    _last_parse_ok.set(False)
    return _empty_instance(schema)


def _empty_instance(schema: Type[T]) -> T:
    """Construct a schema instance filling required fields with safe defaults."""
    data = {}
    for name, field in schema.model_fields.items():
        if field.is_required():
            ann = field.annotation
            if ann is bool:
                data[name] = False
            elif ann is str:
                data[name] = ""
            elif ann in (int, float):
                data[name] = 0
            else:
                data[name] = None
    try:
        return schema.model_validate(data)
    except Exception:
        return schema.model_construct()
