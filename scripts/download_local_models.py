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

# GGUF LLM variants: local_name -> repo. Served via llama.cpp.
#   oss-20b — OpenAI gpt-oss-20B, MoE (21B total / 3.6B active params, native
#             MXFP4 experts). unsloth's UD-Q8_K_XL is ~13.2GB -- barely bigger
#             than their smallest UD quant (~11.9GB) because the MoE expert
#             weights stay in native MXFP4 regardless of nominal quant level;
#             only the small dense components (attention etc.) actually get
#             quantized differently. UD-Q8_K_XL is effectively top-quality at
#             near-zero extra size cost -- needs an L4/A100-class GPU (24GB+).
#   12b-q8 — Gemma 4 12B, near-lossless 8-bit dense model (~13.6GB) --
#            needs an L4/A100-class GPU (24GB+), too big for a T4's 15GB.
#   12b    — Gemma 4 12B, QAT 4-bit, highest quality still practical on a T4 (~7GB)
#   e4b    — edge 4B, much faster cascade tier (~5GB)
#   e2b    — edge 2B, fastest (~3GB)
GGUF_MODELS = {
    "oss-20b": ("unsloth/gpt-oss-20b-GGUF", "gpt-oss-20b-UD-Q8_K_XL.gguf"),
    "12b-q8": ("unsloth/gemma-4-12b-it-GGUF", "gemma-4-12b-it-UD-Q8_K_XL.gguf"),
    "12b": ("google/gemma-4-12B-it-qat-q4_0-gguf", "gemma-4-12b-it-qat-q4_0.gguf"),
    "e4b": ("google/gemma-4-E4B-it-qat-q4_0-gguf", "gemma-4-e4b-it-qat-q4_0.gguf"),
    "e2b": ("google/gemma-4-E2B-it-qat-q4_0-gguf", "gemma-4-e2b-it-qat-q4_0.gguf"),
}

# Embedder variants (sentence-transformers layout). base is the memory/quality
# sweet spot (~440MB, 768-dim); small is tiniest (~130MB, 384-dim); large is
# highest quality (~1.3GB, 1024-dim).
EMBED_MODELS = {
    "small": ("BAAI/bge-small-en-v1.5", "bge-small-en-v1.5"),
    "base": ("BAAI/bge-base-en-v1.5", "bge-base-en-v1.5"),
    "large": ("BAAI/bge-large-en-v1.5", "bge-large-en-v1.5"),
}


def _pick_gguf_file(repo: str) -> str:
    """Fallback ONLY for repos where GGUF_MODELS' local_name doesn't match
    the remote filename exactly. Prefers a q4_0 file, else takes the first
    .gguf found -- unreliable on a multi-quant repo (e.g. unsloth's, which
    lists 20+ variants), so every GGUF_MODELS entry should give
    download_llm() an exact remote filename instead of relying on this."""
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
    # local_name IS the exact remote filename for every entry above (single-
    # file repos where source==dest name); use it directly rather than
    # re-guessing via _pick_gguf_file, which picks the WRONG file on a
    # multi-quant repo like unsloth's (20+ .gguf files, none containing
    # "q4_0" for the Q8 entry, so it would silently fall back to files[0]).
    remote = local_name
    print(f"[llm:{which}] downloading {repo}/{remote} -> {target}")
    path = hf_hub_download(repo_id=repo, filename=remote, local_dir=str(dest_dir))
    src = Path(path)
    if src != target:
        if target.exists():
            target.unlink()
        src.replace(target)
    print(f"[llm:{which}] ready: {target}")
    return target


def download_embedder(which: str = "base") -> Path:
    from huggingface_hub import snapshot_download
    repo, local_dir = EMBED_MODELS[which]
    dest = models_dir() / local_dir
    if dest.exists() and any(dest.iterdir()):
        print(f"[embed:{which}] already present: {dest}")
        return dest
    print(f"[embed:{which}] downloading {repo} -> {dest}")
    snapshot_download(repo_id=repo, local_dir=str(dest),
                      ignore_patterns=["*.onnx", "*.h5", "*.msgpack",
                                       "onnx/*", "openvino/*"])
    print(f"[embed:{which}] ready: {dest}")
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="e4b",
                    choices=list(GGUF_MODELS) + ["all"],
                    help="which GGUF LLM(s) to download (default: e4b)")
    ap.add_argument("--embed", default="base",
                    choices=list(EMBED_MODELS) + ["all"],
                    help="which embedder to download (default: base)")
    ap.add_argument("--llm", action="store_true", help="download only the GGUF LLM(s)")
    ap.add_argument("--embedder", action="store_true", help="download only the embedder")
    args = ap.parse_args()
    both = not (args.llm or args.embedder)
    if args.llm or both:
        which = list(GGUF_MODELS) if args.model == "all" else [args.model]
        for w in which:
            download_llm(w)
    if args.embedder or both:
        which = list(EMBED_MODELS) if args.embed == "all" else [args.embed]
        for w in which:
            download_embedder(w)
    print("\nDone. Use provider 'gguf' (SYRINGE_LLM_PROVIDER=gguf) + "
          "SentenceTransformerEmbeddingModel(models/bge-base-en-v1.5).")


if __name__ == "__main__":
    main()
