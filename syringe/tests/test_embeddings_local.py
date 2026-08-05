"""HashingEmbeddingModel must be deterministic ACROSS processes.

The embedder previously used the builtin ``hash()`` on token strings. CPython
randomises str/bytes hashing per process (PEP 456), and tuple hashing inherits
that randomisation, so ``hash((seed, tok))`` produced different feature indices
on every interpreter start — silently shifting every downstream similarity,
cluster assignment and turn ranking. The `seed` argument pinned nothing.

These tests have to cross a real process boundary: any in-process assertion
passes even with the bug, because a single process uses one hash key throughout.
"""
import hashlib
import os
import subprocess
import sys

import numpy as np

from syringe.embeddings import HashingEmbeddingModel

_TEXT = "analyze the quarterly revenue metric number 3 across regional markets"

_CHILD = f"""
import hashlib
from syringe.embeddings import HashingEmbeddingModel
v = HashingEmbeddingModel(dim=64).embed({_TEXT!r})
print(hashlib.sha1(v.tobytes()).hexdigest())
"""


def _embed_in_subprocess(hash_seed: str) -> str:
    """Return the SHA-1 of the embedding computed in a fresh interpreter."""
    env = {**os.environ, "PYTHONHASHSEED": hash_seed}
    proc = subprocess.run([sys.executable, "-c", _CHILD], env=env,
                          capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def test_embedding_is_stable_across_hash_seeds():
    # Three interpreters, three different PYTHONHASHSEED values, one vector.
    digests = {_embed_in_subprocess(s) for s in ("0", "5", "42")}
    assert len(digests) == 1, (
        f"embedding depends on PYTHONHASHSEED; got {len(digests)} distinct "
        f"vectors: {digests}")


def test_seed_actually_changes_the_projection():
    # Regression guard on the inverse: `seed` must be a real parameter, not a
    # decoy. Under the old builtin-hash implementation the randomised string
    # hash dominated, so this distinction was meaningless.
    a = HashingEmbeddingModel(dim=64, seed=17).embed(_TEXT)
    b = HashingEmbeddingModel(dim=64, seed=18).embed(_TEXT)
    assert not np.array_equal(a, b)


def test_same_seed_reproduces_within_process():
    a = HashingEmbeddingModel(dim=64, seed=17).embed(_TEXT)
    b = HashingEmbeddingModel(dim=64, seed=17).embed(_TEXT)
    assert np.array_equal(a, b)


def test_embedding_is_l2_normalised():
    v = HashingEmbeddingModel(dim=64).embed(_TEXT)
    assert np.isclose(np.linalg.norm(v), 1.0)


def test_empty_text_gives_zero_vector_without_dividing_by_zero():
    v = HashingEmbeddingModel(dim=64).embed("")
    assert v.shape == (64,)
    assert np.count_nonzero(v) == 0