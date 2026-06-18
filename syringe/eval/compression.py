"""Compression-quality metrics — applied uniformly to Syringe and all baselines.

A memory/compression method takes the full session history and produces a
(smaller) context for the agent. We score the QUALITY of that compression with
several complementary metrics, because no single one is sufficient:

- compression_ratio: compressed_tokens / full_tokens  (how much was saved; lower
  = more compression). The headline efficiency number.
- info_retention: of the KEY items the query needs (ids/values/entities, or gold
  turn/artifact references when available), what fraction survived into the
  compressed context. This is the REAL quality signal — did we keep what matters.
- faithfulness: does the compressed context introduce statements NOT supported by
  the full history (hallucinated summary)? LLM-as-judge, 1.0 = faithful.
- rouge_l: longest-common-subsequence overlap of compressed vs full history. A
  cheap content-overlap PROXY; secondary (it rewards verbatim copying, so a good
  rewording compressor scores low — interpret with care).

BLEU/ROUGE alone are intentionally NOT the headline: they assume a gold reference
compression, which doesn't exist. info_retention + faithfulness are the signal.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

from ..utils.tokens import count_tokens

_WORD = re.compile(r"[A-Za-z0-9_#]+")


@dataclass
class CompressionScore:
    compression_ratio: float          # compressed / full tokens
    full_tokens: int
    compressed_tokens: int
    info_retention: Optional[float] = None   # fraction of key items retained
    faithfulness: Optional[float] = None     # 1.0 = no hallucinated content
    rouge_l: Optional[float] = None          # content-overlap proxy

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


# --------------------------------------------------------------------------- #
# Individual metrics
# --------------------------------------------------------------------------- #

def compression_ratio(full: str, compressed: str) -> tuple:
    ft, ct = count_tokens(full), count_tokens(compressed)
    return (ct / ft if ft else float("nan")), ft, ct


def info_retention(compressed: str, key_items: Sequence[str]) -> Optional[float]:
    """Fraction of required key items (ids/values/entities) present (case-insens)
    in the compressed context. ``key_items`` are the things the query depends on."""
    items = [str(k).strip().lower() for k in key_items if str(k).strip()]
    if not items:
        return None
    low = compressed.lower()
    hit = sum(1 for k in items if k in low)
    return hit / len(items)


def rouge_l(full: str, compressed: str) -> float:
    """ROUGE-L F1 (LCS-based) of compressed vs full, on word tokens. Cheap proxy
    for content overlap; capped token length for speed."""
    a = _WORD.findall(full.lower())[:4000]
    b = _WORD.findall(compressed.lower())[:4000]
    if not a or not b:
        return 0.0
    lcs = _lcs_length(a, b)
    prec = lcs / len(b)
    rec = lcs / len(a)
    return (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0


def _lcs_length(a: List[str], b: List[str]) -> int:
    # O(len(a)*len(b)) DP with a rolling row.
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


_FAITH_PROMPT = """You check whether a COMPRESSED memory faithfully represents the \
FULL conversation/history — i.e. it must not state facts that the full history \
does not support.

FULL HISTORY (ground truth):
{full}

COMPRESSED MEMORY:
{compressed}

Does the compressed memory contain any claim, value, id, or fact that is NOT \
supported by the full history? Reply with STRICT JSON: \
{{"faithful": true|false, "reasoning": "..."}}"""


def faithfulness(full: str, compressed: str, judge_llm) -> Optional[float]:
    """LLM-as-judge: 1.0 if the compressed memory invents nothing, else 0.0."""
    if judge_llm is None or not compressed.strip():
        return None
    import json
    prompt = _FAITH_PROMPT.format(full=full[:8000], compressed=compressed[:4000])
    try:
        text = judge_llm.generate(prompt, max_tokens=200)
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            return 1.0 if json.loads(m.group(0)).get("faithful") else 0.0
    except Exception:
        return None
    return None


# --------------------------------------------------------------------------- #
# Combined
# --------------------------------------------------------------------------- #

def score_compression(full: str, compressed: str,
                      key_items: Optional[Sequence[str]] = None,
                      judge_llm=None, with_rouge: bool = True) -> CompressionScore:
    ratio, ft, ct = compression_ratio(full, compressed)
    return CompressionScore(
        compression_ratio=ratio, full_tokens=ft, compressed_tokens=ct,
        info_retention=info_retention(compressed, key_items) if key_items else None,
        faithfulness=faithfulness(full, compressed, judge_llm),
        rouge_l=rouge_l(full, compressed) if with_rouge else None,
    )


def extract_key_items(text: str, max_items: int = 40) -> List[str]:
    """Heuristic key items from a turn's content when no gold annotation exists:
    ids (alphanumeric tokens with digits), quoted strings, snake_case names."""
    items = set()
    for q in re.findall(r'"([^"]{2,40})"', text):
        items.add(q.lower())
    for tok in _WORD.findall(text):
        if any(c.isdigit() for c in tok) and len(tok) >= 3:  # id-like
            items.add(tok.lower())
        elif "_" in tok:  # snake_case field/api name
            items.add(tok.lower())
    return list(items)[:max_items]
