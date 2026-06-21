"""Per-turn retrieval metadata extraction (Win 3).

Cheap, deterministic features that give retrieval extra pathways beyond the raw-query
embedding (Dense-X / LongMemEval §5.3 key-expansion: +9.4% recall@k). Default path uses
NO LLM — capitalized-span entities + frequency keyphrases — so ingest stays cheap. An
optional LLM-facts path (config ``extract_facts_llm``) can be enabled where the extra
recall is worth the per-turn call.

The multi-vector KEY = embed(turn_text + entities + keyphrases): the index key carries
the highlighted terms, not just the raw utterance, so entity/keyphrase matches surface.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import List, Optional, Tuple

# Tokens we never treat as entities/keyphrases (stopwords + speaker-frame noise).
_STOP = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "for", "with",
    "is", "are", "was", "were", "be", "been", "i", "you", "he", "she", "it", "we",
    "they", "this", "that", "what", "when", "where", "who", "how", "why", "did", "do",
    "does", "my", "your", "his", "her", "their", "so", "if", "as", "by", "from", "me",
    "im", "ive", "yeah", "hey", "hi", "oh", "wow", "thanks", "turn", "session", "date",
}


def _tokens(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9']+", text or "")


def extract_entities(text: str, max_n: int = 8) -> List[str]:
    """Capitalized spans (proper nouns / multi-word names) — cheap NER proxy. Catches
    'Caroline', 'LGBTQ', 'Yamaha FG800' etc. without an LLM."""
    # multi-word capitalized spans (e.g. "Natural History Museum")
    spans = re.findall(r"\b([A-Z][A-Za-z0-9]+(?:\s+[A-Z][A-Za-z0-9]+)*)\b", text or "")
    out, seen = [], set()
    for s in spans:
        s = s.strip()
        low = s.lower()
        # drop sentence-initial common words that are merely capitalized
        if low in _STOP or len(s) < 2:
            continue
        if low not in seen:
            seen.add(low)
            out.append(s)
        if len(out) >= max_n:
            break
    return out


def extract_keyphrases(text: str, max_n: int = 6) -> List[str]:
    """Most frequent non-stopword content tokens — a cheap keyphrase proxy for BM25-ish
    key expansion."""
    toks = [t.lower() for t in _tokens(text) if t.lower() not in _STOP and len(t) > 2]
    if not toks:
        return []
    return [w for w, _ in Counter(toks).most_common(max_n)]


def extract_turn_metadata(text: str) -> Tuple[List[str], List[str]]:
    """(entities, keyphrases) for a turn — the cheap, no-LLM default."""
    return extract_entities(text), extract_keyphrases(text)


def build_enriched_key(text: str, entities: List[str], keyphrases: List[str],
                       facts: Optional[List[str]] = None) -> str:
    """The multi-vector index key text = turn + highlighted terms. Embedding THIS
    (instead of the raw query) gives entity/keyphrase/fact matches a retrieval pathway."""
    parts = [text]
    if entities:
        parts.append("entities: " + ", ".join(entities))
    if keyphrases:
        parts.append("keyphrases: " + ", ".join(keyphrases))
    if facts:
        parts.append("facts: " + " ".join(facts))
    return " | ".join(parts)
