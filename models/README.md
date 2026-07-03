# Local model cache

Downloaded model weights live here and are **gitignored** (fetched once, not
versioned). Populate with:

    python scripts/download_local_models.py

Contents:
- `gemma-4-12b-it-qat-q4_0.gguf` — Gemma 4 12B instruct, QAT 4-bit (~7.2GB),
  served via llama-cpp-python (Metal on Apple Silicon).
- `bge-large-en-v1.5/` — BAAI embedding model (sentence-transformers).
