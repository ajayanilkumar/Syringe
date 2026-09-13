"""Recompute embeddings + t-SNE coords for an arbitrary pulled session JSON
(same {"turns":[...], "clusters":[...]} shape as pull_session.py produces).
Reuses Syringe's own enriched-key construction, exactly like the LoCoMo
version -- deterministic, free, no API calls.

Usage: _cluster_topology_embed_generic.py <in_raw.json> <out_coords.json> \
    <perplexity> [early_exaggeration=16]

The LoCoMo figure (200 turns) used perplexity=9, early_exaggeration=20 --
lower perplexity than the sklearn default because at 200 points spread over
30 clusters, the default over-smooths local cluster structure. CORAL/CoSQL
sessions here are much smaller (33-53 turns), so perplexity=6-8 with the
early_exaggeration default (16) is tight enough without over-fitting noise.
"""
import json, os, sys
import numpy as np

REPO = "/Users/anilrao/Documents/GitHub/Syringe"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)
os.chdir(REPO)

IN_JSON = sys.argv[1]
OUT_JSON = sys.argv[2]
PERPLEXITY = float(sys.argv[3])
EARLY_EXAGGERATION = float(sys.argv[4]) if len(sys.argv) > 4 else 16.0

raw = json.load(open(IN_JSON))
turns = raw["turns"]

from syringe.embeddings import SentenceTransformerEmbeddingModel
from syringe.operations.metadata import build_enriched_key
embed = SentenceTransformerEmbeddingModel(os.path.join(REPO, "models/bge-base-en-v1.5"))

texts = []
for t in turns:
    base = (t["resolved_text"] or t["user_query"] or "").strip()
    ents = json.loads(t["entities"] or "[]")
    kps = json.loads(t["keyphrases"] or "[]")
    texts.append(build_enriched_key(base, ents, kps))
print(f"embedding {len(texts)} turns (enriched key: text+entities+keyphrases) ...", flush=True)
X = np.array(embed.embed_batch(texts))
print("embeddings:", X.shape, flush=True)

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
n = X.shape[0]
pca_dim = min(50, n - 1)
pca = PCA(n_components=pca_dim, random_state=13).fit_transform(X)
tsne = TSNE(n_components=2, perplexity=PERPLEXITY, init="pca", random_state=13,
            learning_rate="auto", metric="cosine", early_exaggeration=EARLY_EXAGGERATION,
            max_iter=2000)
coords = tsne.fit_transform(pca)
print("projected:", coords.shape, flush=True)

json.dump({"coords": coords.tolist(),
           "turn_ids": [t["turn_id"] for t in turns]},
          open(OUT_JSON, "w"))
print("wrote", OUT_JSON, flush=True)
