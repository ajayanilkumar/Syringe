"""Per-turn retrieval metadata extraction (Win 3) — production-grade pluggable design.

Three backends, same interface (MetadataExtractor):
  RegexExtractor  — capitalized-span entities + frequency keyphrases. No deps.
                    Used as fallback when GLiNER is not installed.
  GLiNERExtractor — zero-shot transformer NER (schema-driven, CPU-fast, no API).
                    Default when `gliner` is installed.

Sub-turn facts (separate concern from entities/keyphrases, opt-in only):
  LLMFactExtractor — one structured LLM call per turn extracting atomic,
                    self-contained claims (extract_facts_llm=True). Mid-turn
                    cross-reference fix: a claim buried in an otherwise-
                    unrelated turn gets its own indexed/linkable unit instead
                    of being diluted into the turn's dominant-topic embedding.

The active extractor is chosen at import time via get_extractor():
  1. If GLINER_AVAILABLE, use GLiNERExtractor.
  2. Else fall back to RegexExtractor (with a logged warning).
Override via MetadataExtractor.override(extractor_instance) for tests/ablations.

Entity schemas are protocol-specific (pass `entity_types` to GLiNERExtractor):
  conversation:     ["person", "organization", "location", "event", "date", "product"]
  data-analytics:   ["table", "column", "metric", "variable", "tool", "file"]
  appworld:         ["app", "task", "user", "object", "action", "setting"]

The multi-vector KEY = embed(turn_text + entities + keyphrases) so entity/keyphrase
matches surface at retrieval (Dense-X / LongMemEval §5.3 key-expansion: +9.4% recall@k).
"""
from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from collections import Counter
from typing import List, Optional, Tuple

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Default entity type schemas per domain
# --------------------------------------------------------------------------- #

ENTITY_TYPES_CONVERSATION = [
    "person", "organization", "location", "event", "date", "product",
]
ENTITY_TYPES_DATA_ANALYTICS = [
    "table", "column", "metric", "variable", "tool", "file",
]
ENTITY_TYPES_APPWORLD = [
    "app", "task", "user", "object", "action", "setting",
]

# --------------------------------------------------------------------------- #
# Abstract interface
# --------------------------------------------------------------------------- #

class MetadataExtractor(ABC):
    """Extract (entities, keyphrases) from a turn text string."""

    @abstractmethod
    def extract(self, text: str) -> Tuple[List[str], List[str]]:
        """Return (entities, keyphrases) lists."""

    # Module-level override for tests / ablations.
    _override: Optional["MetadataExtractor"] = None

    @classmethod
    def override(cls, extractor: Optional["MetadataExtractor"]) -> None:
        cls._override = extractor


# --------------------------------------------------------------------------- #
# Regex extractor (no-deps fallback)
# --------------------------------------------------------------------------- #

# Stopwords. These are filtered from BOTH entities and keyphrases, which means
# they are also absent from cluster keywords and from the enriched key embedding
# -- every downstream consumer reads the same filtered terms.
#
# Three groups, because dialogue benchmarks produce all three and none of them
# discriminate between threads:
#   function words   - the usual closed class
#   reporting verbs  - "asked", "shared", "expressed": how something was said,
#                      not what it was about. Summary-derived keyphrases are
#                      dense with these ("Caroline greeted Mel and asked how
#                      she had been" yields greeted/asked/had).
#   generic evaluation - "great", "nice", "awesome": present in every friendly
#                      exchange. Emotion words that carry content ("thankful",
#                      "accepted", "proud") are deliberately NOT here.
_STOP = {
    # function words
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "at", "for", "with",
    "is", "are", "was", "were", "be", "been", "being", "am", "i", "you", "he", "she",
    "it", "we", "they", "this", "that", "these", "those", "what", "when", "where",
    "who", "whom", "which", "how", "why", "did", "do", "does", "done", "my", "your",
    "his", "her", "hers", "its", "our", "ours", "their", "theirs", "so", "if", "as",
    "by", "from", "me", "him", "them", "us", "not", "no", "nor", "too", "very", "just",
    "also", "about", "all", "any", "both", "each", "few", "more", "most", "other",
    "some", "such", "only", "own", "same", "than", "then", "there", "here", "now",
    "out", "up", "down", "over", "under", "again", "once", "into", "onto", "off",
    "because", "while", "during", "before", "after", "between", "through", "against",
    "above", "below", "further", "until", "upon", "within", "without",
    # auxiliaries / modals / light verbs
    "have", "has", "had", "having", "will", "would", "can", "could", "shall",
    "should", "may", "might", "must", "get", "gets", "got", "getting", "make",
    "makes", "made", "take", "takes", "took", "taking", "give", "gives", "gave",
    "go", "goes", "went", "going", "gone", "come", "comes", "came", "coming",
    "let", "put", "keep", "kept", "seem", "seems", "seemed",
    # reporting / dialogue verbs
    "said", "says", "say", "asked", "asks", "ask", "asking", "shared", "shares",
    "share", "sharing", "expressed", "expresses", "express", "mentioned",
    "mentions", "mention", "greeted", "greets", "greet", "replied", "replies",
    "added", "adds", "told", "tells", "tell", "stated", "states", "noted",
    "notes", "explained", "explains", "discussed", "discusses", "discussing",
    "talked", "talks", "talking", "responded", "responds", "answered", "answers",
    "described", "describes", "wrote", "writes", "happened", "happens", "happen",
    "doing", "did", "thinks", "think", "thought", "know", "knows", "knew",
    "want", "wants", "wanted", "need", "needs", "needed", "like", "likes", "liked",
    # generic evaluation / filler
    "great", "good", "nice", "cool", "awesome", "amazing", "wonderful", "lovely",
    "really", "much", "many", "lot", "lots", "well", "sure", "okay", "yes",
    "thing", "things", "stuff", "way", "ways", "bit", "kind", "sort",
    "look", "looks", "looking", "sounds", "sound", "glad", "hey", "hi", "oh",
    "wow", "thanks", "thank", "yeah", "yep", "hello", "please", "sorry",
    "im", "ive", "id", "ill", "youre", "youve", "thats", "its", "dont", "cant",
    # harness scaffolding
    "turn", "session", "date", "user", "assistant", "message", "response",
}

# Contraction/possessive suffixes stripped before the stopword test, so
# "you've" and "that's" are caught by "you" and "that" rather than surviving
# as their own "keyphrases" (both were in the LoCoMo cluster lists).
_SUFFIXES = ("'s", "'ve", "'re", "'ll", "'d", "'m", "n't")


def _normalize(tok: str) -> str:
    low = (tok or "").strip().lower()
    for suf in _SUFFIXES:
        if low.endswith(suf):
            low = low[: -len(suf)]
            break
    return low.strip("'")


def trim_stopwords(term: str) -> str:
    """Strip leading/trailing stopwords from a multi-word term.

    Entity spans routinely start with a greeting ("Hey Caroline") or a filler
    ("Good to see you"). The whole-span stopword test keeps them because the
    span as a whole is not a stopword, so they reach cluster keywords and burn
    slots. Interior words are left alone -- "Bank of England" must survive.
    """
    words = re.findall(r"[A-Za-z0-9']+", term or "")
    if len(words) < 2:
        return term.strip()
    lo, hi = 0, len(words)
    while lo < hi and is_stopword(words[lo]):
        lo += 1
    while hi > lo and is_stopword(words[hi - 1]):
        hi -= 1
    return " ".join(words[lo:hi])


def is_stopword(tok: str) -> bool:
    """Shared predicate. Used by the extractors AND by cluster-keyword pooling,
    so a term filtered at ingest cannot reappear at the cluster level."""
    n = _normalize(tok)
    return (not n) or len(n) < 3 or n in _STOP


def _tokens(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9']+", text or "")


class RegexExtractor(MetadataExtractor):
    """Capitalized-span entities + frequency keyphrases. Zero deps."""

    def __init__(self, max_entities: int = 8, max_keyphrases: int = 6):
        self.max_entities = max_entities
        self.max_keyphrases = max_keyphrases

    def extract(self, text: str) -> Tuple[List[str], List[str]]:
        return self._entities(text), self._keyphrases(text)

    def _entities(self, text: str) -> List[str]:
        spans = re.findall(r"\b([A-Z][A-Za-z0-9]+(?:\s+[A-Z][A-Za-z0-9]+)*)\b", text or "")
        out, seen = [], set()
        for s in spans:
            s = s.strip()
            low = s.lower()
            # A capitalized span is dropped when EVERY word in it is a stopword
            # ("Good", "Hey There") -- sentence-initial capitals otherwise slip
            # through the entity path, which only checked the whole span.
            s = trim_stopwords(s)
            low = s.lower()
            words = re.findall(r"[A-Za-z0-9']+", s)
            if len(s) < 2 or not words or all(is_stopword(w) for w in words):
                continue
            if low not in seen:
                seen.add(low)
                out.append(s)
            if len(out) >= self.max_entities:
                break
        return out

    def _keyphrases(self, text: str) -> List[str]:
        toks = [_normalize(t) for t in _tokens(text) if not is_stopword(t)]
        if not toks:
            return []
        return [w for w, _ in Counter(toks).most_common(self.max_keyphrases)]


# --------------------------------------------------------------------------- #
# GLiNER extractor (production default when installed)
# --------------------------------------------------------------------------- #

def _gliner_available() -> bool:
    try:
        import gliner  # noqa: F401
        return True
    except ImportError:
        return False


GLINER_AVAILABLE = _gliner_available()

_GLINER_MODEL_CACHE: Optional[object] = None
_GLINER_MODEL_NAME = "urchade/gliner_medium-v2.1"


def _load_gliner_model():
    global _GLINER_MODEL_CACHE
    if _GLINER_MODEL_CACHE is None:
        from gliner import GLiNER
        _GLINER_MODEL_CACHE = GLiNER.from_pretrained(_GLINER_MODEL_NAME)
    return _GLINER_MODEL_CACHE


class GLiNERExtractor(MetadataExtractor):
    """Zero-shot NER via GLiNER (schema-driven, CPU-fast, no LLM API call).

    entity_types controls what's extracted — pass domain-appropriate types.
    Falls back to RegexExtractor if GLiNER is not installed.
    """

    def __init__(
        self,
        entity_types: Optional[List[str]] = None,
        max_entities: int = 12,
        max_keyphrases: int = 6,
        threshold: float = 0.4,
    ):
        self.entity_types = entity_types or ENTITY_TYPES_CONVERSATION
        self.max_entities = max_entities
        self.max_keyphrases = max_keyphrases
        self.threshold = threshold
        self._fallback = RegexExtractor(max_entities, max_keyphrases)

        if not GLINER_AVAILABLE:
            log.warning(
                "GLiNER not installed (`pip install gliner`). "
                "Falling back to RegexExtractor for metadata."
            )

    def extract(self, text: str) -> Tuple[List[str], List[str]]:
        if not GLINER_AVAILABLE or not text:
            return self._fallback.extract(text)
        try:
            model = _load_gliner_model()
            # GLiNER returns list of {text, label, score}.
            results = model.predict_entities(
                text, self.entity_types, threshold=self.threshold
            )
            entities = []
            seen = set()
            for r in results:
                e = r["text"].strip()
                key = e.lower()
                if key not in seen and len(e) > 1:
                    seen.add(key)
                    entities.append(e)
                if len(entities) >= self.max_entities:
                    break
            # Keyphrases: still use frequency for now (GLiNER2 keyphrase extraction optional later).
            keyphrases = self._fallback._keyphrases(text)
            return entities, keyphrases
        except Exception as exc:
            log.warning("GLiNER extraction failed (%s); falling back to regex.", exc)
            return self._fallback.extract(text)


# --------------------------------------------------------------------------- #
# Sub-turn fact extraction (opt-in, extract_facts_llm) — separate from the
# entity/keyphrase extractors above: one structured LLM call per turn.
# --------------------------------------------------------------------------- #

_FACT_PROMPT = (
    "Extract atomic, self-contained factual claims stated in this conversation "
    "turn. Each fact must stand on its own (resolve any pronouns/ellipsis so it "
    "reads correctly out of context) and capture a durable claim worth "
    "remembering later - not small talk, opinions, or questions. Return an "
    "empty list if the turn states no such fact.\n\nTURN:\n{text}"
)


class LLMFactExtractor:
    """Extract 0-N atomic facts from a turn via one structured LLM call.

    Frozen, generic prompt (doc §7.2 — not tuned per-domain or per-experiment).
    Degrades to ``[]`` on any LLM failure rather than raising, matching the
    rest of the ingest path's graceful-degradation convention.
    """

    def __init__(self, llm, max_facts: int = 4):
        self.llm = llm
        self.max_facts = max_facts

    def extract(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []
        from ..observability import safe_call
        from ..schemas import FactExtraction
        prompt = _FACT_PROMPT.format(text=text)
        result = safe_call(self.llm.generate_structured, prompt, FactExtraction,
                           max_tokens=400, fallback=None, name="fact_extraction")
        if result is None:
            return []
        facts = [f.strip() for f in (getattr(result, "facts", None) or []) if f and f.strip()]
        return facts[: self.max_facts]


# --------------------------------------------------------------------------- #
# Module-level active extractor selection
# --------------------------------------------------------------------------- #

def get_extractor() -> MetadataExtractor:
    """Return the active extractor (respects override for tests/ablations)."""
    if MetadataExtractor._override is not None:
        return MetadataExtractor._override
    if GLINER_AVAILABLE:
        return GLiNERExtractor()
    return RegexExtractor()


# --------------------------------------------------------------------------- #
# Public API (backwards-compatible with graph.py callers)
# --------------------------------------------------------------------------- #

def dedupe_case_insensitive(terms: List[str]) -> List[str]:
    """Case-insensitively dedupe a term list, keeping first-seen surface form
    and original order. "Network for Animals" and "network for animals" are the
    same entity everywhere downstream (routing, selection, cluster keywords) --
    without this, Stage A's LLM-cased entities and the regex/GLiNER extractor's
    differently-cased terms pile up as separate strings that never match each
    other in a set/overlap check even though they name the same thing."""
    seen: dict = {}
    for t in terms:
        w = (t or "").strip()
        if not w:
            continue
        k = w.lower()
        if k not in seen:
            seen[k] = w
    return list(seen.values())


def extract_turn_metadata(text: str) -> Tuple[List[str], List[str]]:
    """(entities, keyphrases) using the active extractor."""
    return get_extractor().extract(text)


def build_enriched_key(text: str, entities: List[str], keyphrases: List[str],
                       facts: Optional[List[str]] = None) -> str:
    """Multi-vector index key = turn + highlighted terms.

    Embedding this (instead of the raw query) gives entity/keyphrase/fact
    matches a retrieval pathway (Dense-X / LongMemEval §5.3 key-expansion).
    """
    parts = [text]
    if entities:
        parts.append("entities: " + ", ".join(entities))
    if keyphrases:
        parts.append("keyphrases: " + ", ".join(keyphrases))
    if facts:
        parts.append("facts: " + " ".join(facts))
    return " | ".join(parts)


# Keep these for any direct callers / tests.
def extract_entities(text: str, max_n: int = 8) -> List[str]:
    return RegexExtractor(max_entities=max_n).extract(text)[0]


def extract_keyphrases(text: str, max_n: int = 6) -> List[str]:
    return RegexExtractor(max_keyphrases=max_n).extract(text)[1]
