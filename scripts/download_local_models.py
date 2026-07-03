"""Download local models into the gitignored ``models/`` cache (one-time).

  python scripts/download_local_models.py            # both LLM + embedder
  python scripts/download_local_models.py --llm      # just the GGUF LLM
  python scripts/download_local_models.py --embedder # just the embedder

- LLM: Gemma 4 12B instruct, QAT 4-bit GGUF (~7.2GB) — served via
  llama-cpp-python (Metal). NOT gated, no HF token required.
- Embedder: BAAI/bge-large-en-v1.5 (~1.3GB) — served via sentence-transformers.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from syringe.utils.model_cache import models_dir  # noqa: E402

# GGUF LLM: repo + the specific quantized file to pull.
GGUF_REPO = "google/gemma-4-12B-it-qat-q4_0-gguf"
GGUF_LOCAL_NAME = "gemma-4-12b-it-qat-q4_0.gguf"

# Embedder repo (sentence-transformers layout).
EMBED_REPO = "BAAI/bge-large-en-v1.5"
EMBED_LOCAL_DIR = "bge-large-en-v1.5"


def _pick_gguf_file(repo: str) -> str:
    """Find the q4_0 .gguf file in the repo (repos sometimes shard/rename)."""
    from huggingface_hub import HfApi
    files = [f for f in HfApi().list_repo_files(repo) if f.endswith(".gguf")]
    if not files:
        raise RuntimeError(f"no .gguf files in {repo}")
    # prefer a q4_0 single-file; else the first
    for f in files:
        if "q4_0" in f.lower():
            return f
    return files[0]


def download_llm() -> Path:
    from huggingface_hub import hf_hub_download
    dest_dir = models_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    remote = _pick_gguf_file(GGUF_REPO)
    print(f"[llm] downloading {GGUF_REPO}/{remote} -> {dest_dir/GGUF_LOCAL_NAME}")
    path = hf_hub_download(repo_id=GGUF_REPO, filename=remote,
                           local_dir=str(dest_dir))
    # normalize to the canonical local name the registry expects
    target = dest_dir / GGUF_LOCAL_NAME
    src = Path(path)
    if src != target:
        if target.exists():
            target.unlink()
        src.replace(target)
    print(f"[llm] ready: {target}")
    return target


def download_embedder() -> Path:
    from huggingface_hub import snapshot_download
    dest = models_dir() / EMBED_LOCAL_DIR
    print(f"[embed] downloading {EMBED_REPO} -> {dest}")
    snapshot_download(repo_id=EMBED_REPO, local_dir=str(dest),
                      ignore_patterns=["*.onnx", "*.h5", "*.msgpack",
                                       "onnx/*", "openvino/*"])
    print(f"[embed] ready: {dest}")
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="download only the GGUF LLM")
    ap.add_argument("--embedder", action="store_true", help="download only the embedder")
    args = ap.parse_args()
    both = not (args.llm or args.embedder)
    if args.llm or both:
        download_llm()
    if args.embedder or both:
        download_embedder()
    print("\nDone. Use provider 'gguf' (SYRINGE_LLM_PROVIDER=gguf) + "
          "SentenceTransformerEmbeddingModel(models/bge-large-en-v1.5).")


if __name__ == "__main__":
    main()
