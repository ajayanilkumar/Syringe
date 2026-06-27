"""Download the conversational-memory benchmark datasets (LongMemEval + LoCoMo).

Both are required by the convmem harness (`syringe/eval/convmem/`). Neither is
vendored — this script fetches them into ``data/convmem/`` (gitignored).

    python examples/download_convmem.py            # both datasets, default variants
    python examples/download_convmem.py --lme-variant m   # also grab longmemeval_m

Sources:
  - LongMemEval (MIT): HF dataset ``xiaowu0162/longmemeval-cleaned`` — cleaned JSON.
    Default variant ``s`` (~115k tokens / ~40 sessions per instance). ``m`` is the
    ~500-session scaling stress; ``oracle`` is gold-retrieval.
  - LoCoMo (snap-research/locomo): ``data/locomo10.json`` (10 long conversations;
    public release is multimodal — the harness uses the text-QA portion only).

After this runs, the convmem notebook/loaders find the files at:
  data/convmem/longmemeval_s.json   and   data/convmem/locomo10.json
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(HERE), "data", "convmem")

LME_REPO = "xiaowu0162/longmemeval-cleaned"
LME_FILES = {  # variant -> (remote filename, local filename)
    "s": ("longmemeval_s_cleaned.json", "longmemeval_s.json"),
    "m": ("longmemeval_m_cleaned.json", "longmemeval_m.json"),
    "oracle": ("longmemeval_oracle.json", "longmemeval_oracle.json"),
}
LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
LOCOMO_LOCAL = "locomo10.json"


def _human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f}{unit}"
        n /= 1024
    return f"{n:.0f}TB"


def download_longmemeval(variant: str) -> str:
    from huggingface_hub import hf_hub_download
    remote, local = LME_FILES[variant]
    dest = os.path.join(DATA_DIR, local)
    if os.path.exists(dest):
        print(f"  [skip] {local} already present ({_human(os.path.getsize(dest))})")
        return dest
    print(f"  fetching {LME_REPO}:{remote} ...")
    cached = hf_hub_download(repo_id=LME_REPO, filename=remote, repo_type="dataset")
    shutil.copy(cached, dest)
    print(f"  [ok] {local} ({_human(os.path.getsize(dest))})")
    return dest


def download_locomo() -> str:
    dest = os.path.join(DATA_DIR, LOCOMO_LOCAL)
    if os.path.exists(dest):
        print(f"  [skip] {LOCOMO_LOCAL} already present ({_human(os.path.getsize(dest))})")
        return dest
    print(f"  fetching {LOCOMO_URL} ...")
    tmp = dest + ".tmp"
    urllib.request.urlretrieve(LOCOMO_URL, tmp)
    os.replace(tmp, dest)
    print(f"  [ok] {LOCOMO_LOCAL} ({_human(os.path.getsize(dest))})")
    return dest


def _verify(path: str, loader) -> None:
    samples = loader(path, limit=3)
    n_qa = sum(len(s.qa) for s in samples)
    n_turns = sum(s.n_turns for s in samples)
    print(f"  [verify] parsed {len(samples)} samples, {n_turns} turns, {n_qa} QA")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lme-variant", default="s", choices=list(LME_FILES),
                    help="LongMemEval variant to download (default: s)")
    ap.add_argument("--skip-lme", action="store_true")
    ap.add_argument("--skip-locomo", action="store_true")
    args = ap.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    print(f"convmem data dir: {DATA_DIR}")

    # loaders for a post-download sanity check
    sys.path.insert(0, os.path.dirname(HERE))
    from syringe.eval.convmem import load_longmemeval, load_locomo

    if not args.skip_lme:
        print("LongMemEval:")
        p = download_longmemeval(args.lme_variant)
        _verify(p, load_longmemeval)
    if not args.skip_locomo:
        print("LoCoMo:")
        p = download_locomo()
        _verify(p, load_locomo)

    print("\nDone. The convmem notebook auto-discovers these under data/convmem/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
