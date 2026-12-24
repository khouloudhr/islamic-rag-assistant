"""Semantic (embedding) search and hybrid search (BM25 + embeddings)."""
import json
from collections import defaultdict

import numpy as np

from search import DOCS, language, ranked

EMB = np.load("data/embeddings.npy").astype(np.float32)  # one row per passage
with open("data/embedding_ids.json", encoding="utf-8") as f:
    IDS = json.load(f)
LANG = np.array([DOCS[i]["lang"] for i in IDS])
_model = None


def encode(query):
    """The query must be embedded with the same model as the passages."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("BAAI/bge-m3", device="cpu")
    return _model.encode([query], normalize_embeddings=True)[0]


def dense(query, top=10, same_language=True):
    """Cosine similarity (vectors are normalized, so a dot product)."""
    scores = EMB @ encode(query)
    if same_language:  # set False to search Arabic passages with an English query
        scores = np.where(LANG == language(query), scores, -1.0)
    best = np.argsort(-scores)[:top]
    return [(IDS[i], float(scores[i])) for i in best]


def hybrid(query, top=10, k=60, depth=100, same_language=True):
    """Reciprocal Rank Fusion: score = sum of 1 / (k + rank) over both lists."""
    fused = defaultdict(float)
    for results in (ranked(query, top=depth, method="bm25"),
                    dense(query, top=depth, same_language=same_language)):
        for rank, (d, _) in enumerate(results, start=1):
            fused[d] += 1 / (k + rank)
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:top]


def main():
    from search import show
    print("Plain words: hybrid. Start with dense: for embeddings only. Empty line to quit.")
    while query := input("\nQuery> ").strip():
        method = hybrid
        if query.startswith("dense:"):
            method, query = dense, query[6:].strip()
        for d, score in method(query, top=5):
            show(d, query, score)


if __name__ == "__main__":
    main()
