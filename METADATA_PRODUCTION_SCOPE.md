# Metadata Extraction — Production-Grade Scope (replaces regex)

Date: 2026-06-21. Status: **SCOPE ONLY — do NOT apply (notebook running).** Apply on
the user's signal.

## The problem with what's there now
`operations/metadata.py` uses **regex capitalized-span entities + frequency keyphrases**.
That was a "cheap-first, measure later" stopgap. It is NOT production-grade:
- no coreference ("she" → Caroline), no lowercase/embedded entities ("my yamaha guitar"),
- no entity TYPING (person vs org vs object vs date), no relations,
- brittle on casing (LoCoMo capitalizes speakers, so it *looks* OK — but it won't
  generalize to tool logs, lowercased data, or production chat).
For a production memory framework across domains, this is a liability. Replace it.

The metadata feeds TWO things that matter: (1) the multi-vector key embedding, (2) the
**entity-overlap reference links** that bridge scattered clusters (the N3 fix). So
entity QUALITY directly affects retrieval recall — it's not cosmetic.

---

## Options (production-grade), with the tradeoffs that matter

| Option | What | Latency / cost | Quality | Deps | Domain-general |
|---|---|---|---|---|---|
| **A. GLiNER** (recommend) | zero-shot transformer NER; you pass the entity TYPES you want | ~CPU-fast, **parallel**, no API; ~ms/turn | matches/ beats ChatGPT on NER zero-shot; outperforms fine-tuned LLMs in-domain | `gliner` pip (one model dl) | ✅ pass tool-domain types ("table","variable","tool") OR convo types ("person","org","event","date") |
| **B. spaCy `en_core_web_trf`** | transformer pipeline NER + noun-chunks + (optional) coref | fast, CPU/GPU; mature | strong on standard types (PERSON/ORG/GPE/DATE) | `spacy` + model | ⚠️ fixed label set; weaker on novel/tool types |
| **C. LLM structured extraction** | one LLM call/turn → JSON {entities, types, facts} | **+1 LLM call/turn** at INGEST (the cost we said to avoid) | best on rare/novel/out-of-domain; gives facts+relations too | API/Gemini | ✅ but $$ + latency at scale (rules out >~100K turns/day) |
| **D. GLiNER2** | one model does NER + classification + relations + JSON in one pass | CPU-fast, one pass | newer; strong; gives relations (useful for typed links) | `gliner` v2 | ✅ schema-driven, multi-task |

### Why GLiNER (A or D) is the production answer here
- **No per-turn LLM call** → keeps ingest cheap (our hard constraint), unlike (C).
- **Zero-shot + schema-driven** → we pass DIFFERENT entity types per protocol:
  conversation = {person, organization, location, event, date, product};
  data-analytics = {table, column, metric, variable, tool, file};
  → **domain-general by configuration**, which is the whole bar the user set.
- **Runs locally on CPU** → no API dependency, deterministic-ish, fast, parallel.
- **Beats ChatGPT on NER zero-shot** (paper) while being a fraction of the cost.
- GLiNER2 additionally gives **relations** → could populate TYPED reference links
  (not just "shares entity" but "this turn UPDATES that turn's fact") — a future
  upgrade for knowledge-update queries.

### Where LLM still earns its place (hybrid)
- **Facts/propositions** (Win 3's optional `extract_facts_llm`): atomic claim extraction
  is genuinely better with an LLM, and it's the LongMemEval key-expansion signal. Keep
  it as an OPT-IN, batched, or only-on-important-turns path. Not the default.
- **Coreference** ("she"→Caroline): GLiNER doesn't resolve coref. Options: fastcoref
  (fast, local) as a pre-step, OR accept that the query-enrichment layer (Win 2) already
  injects recent context so anaphora is partly handled at read-time.

---

## Proposed production design

1. **Pluggable extractor interface** (`MetadataExtractor`) so the backend is swappable
   and ablatable: `RegexExtractor` (current, keep as cheap fallback / no-deps mode),
   `GLiNERExtractor` (default when installed), `LLMExtractor` (opt-in, rare/important
   turns). Same pattern as our embedding-model / baseline plumbing.
2. **Protocol-supplied entity schema**: each Protocol declares its entity types (convo
   vs data-analytics vs appworld), so extraction is domain-aware. This is the
   schema-driven move that makes it general.
3. **Keyphrases** → keep cheap (frequency) OR use GLiNER2 spans; low stakes.
4. **Facts** → opt-in LLM, batched where possible.
5. **Availability-gated** (like zep/mem0/amem): if `gliner` not installed, fall back to
   regex with a logged warning — never crash.

## Cost delta vs current
- GLiNER: ~ms/turn CPU, no API → negligible $ , small latency. (vs regex ~0, vs LLM +1 call/turn.)
- One-time model download (~small). Keep behind availability probe.

## Open questions (decide when we apply)
1. GLiNER v1 (NER only) or GLiNER2 (NER + relations for TYPED links)? (Lean v1 first,
   v2 if typed links prove worth it.)
2. Coref now (fastcoref) or rely on Win 2 query-enrichment for anaphora? (Lean: rely on
   Win 2 first; add coref only if recall analysis shows pronoun-driven misses.)
3. Protocol entity schemas — define the per-domain type lists.
4. Keep facts as opt-in LLM, or use GLiNER2 structured output for facts too (no LLM)?

## Sources
- spaCy vs Transformers vs LLM NER (production latency) — https://markaicode.com/vs/spacy-vs-transformers-vs-llm-ner-production/
- GLiNER (zero-shot, beats ChatGPT NER) — https://arxiv.org/pdf/2311.08526
- GLiNER2 (NER+classification+relations+JSON one pass) — https://arxiv.org/pdf/2507.18546
- Million-Label GLiNER bi-encoder (5.3× throughput) — https://arxiv.org/pdf/2602.18487
- langextract vs spaCy — https://codecut.ai/langextract-vs-spacy-entity-extraction-comparison/
