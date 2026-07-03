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

# GGUF LLM variants: local_name -> repo. QAT 4-bit, served via llama.cpp.
#   12b  — highest quality, slower (~7GB)
#   e4b  — edge 4B, much faster cascade tier (~5GB)
#   e2b  — edge 2B, fastest (~3GB)
GGUF_MODELS = {
    "12b": ("google/gemma-4-12B-it-qat-q4_0-gguf", "gemma-4-12b-it-qat-q4_0.gguf"),
    "e4b": ("google/gemma-4-E4B-it-qat-q4_0-gguf", "gemma-4-e4b-it-qat-q4_0.gguf"),
    "e2b": ("google/gemma-4-E2B-it-qat-q4_0-gguf", "gemma-4-e2b-it-qat-q4_0.gguf"),
}

# Embedder repo (sentence-transformers layout).
EMBED_REPO = "BAAI/bge-large-en-v1.5"
EMBED_LOCAL_DIR = "bge-large-en-v1.5"


def _pick_gguf_file(repo: str) -> str:
    """Find the main q4_0 LLM .gguf in the repo, skipping mmproj (vision
    projector) sidecar files."""
    from huggingface_hub import HfApi
    files = [f for f in HfApi().list_repo_files(repo)
             if f.endswith(".gguf") and "mmproj" not in f.lower()]
    if not files:
        raise RuntimeError(f"no LLM .gguf files in {repo}")
    for f in files:
        if "q4_0" in f.lower():
            return f
    return files[0]


def download_llm(which: str = "12b") -> Path:
    from huggingface_hub import hf_hub_download
    repo, local_name = GGUF_MODELS[which]
    dest_dir = models_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / local_name
    if target.exists():
        print(f"[llm:{which}] already present: {target}")
        return target
    remote = _pick_gguf_file(repo)
    print(f"[llm:{which}] downloading {repo}/{remote} -> {target}")
    path = hf_hub_download(repo_id=repo, filename=remote, local_dir=str(dest_dir))
    src = Path(path)
    if src != target:
        if target.exists():
            target.unlink()
        src.replace(target)
    print(f"[llm:{which}] ready: {target}")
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
    ap.add_argument("--model", default="12b",
                    choices=list(GGUF_MODELS) + ["all"],
                    help="which GGUF LLM(s) to download (default: 12b)")
    ap.add_argument("--llm", action="store_true", help="download only the GGUF LLM(s)")
    ap.add_argument("--embedder", action="store_true", help="download only the embedder")
    args = ap.parse_args()
    both = not (args.llm or args.embedder)
    if args.llm or both:
        which = list(GGUF_MODELS) if args.model == "all" else [args.model]
        for w in which:
            download_llm(w)
    if args.embedder or both:
        download_embedder()
    print("\nDone. Use provider 'gguf' (SYRINGE_LLM_PROVIDER=gguf) + "
          "SentenceTransformerEmbeddingModel(models/bge-large-en-v1.5).")


if __name__ == "__main__":
    main()
