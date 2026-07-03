# Local model cache

Downloaded model weights live here and are **gitignored** (fetched once, not
versioned). Populate with:

    python scripts/download_local_models.py --model all   # all 3 LLMs + embedder
    python scripts/download_local_models.py --model e4b   # just one LLM

Contents:
- `gemma-4-12b-it-qat-q4_0.gguf` — Gemma 4 12B, QAT 4-bit (~7GB). Highest
  quality, slowest. Use for the answer/agent role when quality matters.
- `gemma-4-e4b-it-qat-q4_0.gguf` — Gemma 4 E4B edge, QAT 4-bit (~5GB). Mid
  tier; default for reasoning/agent in the `gguf` provider.
- `gemma-4-e2b-it-qat-q4_0.gguf` — Gemma 4 E2B edge, QAT 4-bit (~3GB). Fastest;
  default for the light summary/routing tier.
- `bge-large-en-v1.5/` — BAAI embedding model (sentence-transformers, 1024-dim).

All served via llama-cpp-python (Metal on Apple Silicon). Switch a run to fully
local with `SYRINGE_LLM_PROVIDER=gguf`; override a role's model via
`SYRINGE_SUMMARY_MODEL` / `SYRINGE_REASONING_MODEL` / `SYRINGE_AGENT_MODEL`.
