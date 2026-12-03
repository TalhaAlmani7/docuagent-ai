"""DocuAgent AI — hybrid retrieval.

Two rankers, fused with reciprocal rank fusion (RRF):
  1. BM25 (rank-bm25) — exact keyword match over the chunks.
  2. Vector cosine similarity — sentence-transformers embeddings.

RRF score for a chunk = sum over rankers of 1 / (60 + rank).
Fusing two rankers beats either one alone: BM25 catches exact terms
("root canal", "24 hours"), vectors catch paraphrases.

The BM25 index is cached in memory and rebuilt only when the chunk
set changes (checked by count + highest chunk id).
"""

import numpy as np

from app import embeddings, store
from app.textutil import tokenize

RRF_K = 60
TOP_K = 5
# A question is "relevant" if it shares at least one content word with
# a chunk (BM25 > 0) or is very close in vector space.
MIN_VECTOR_SIM = 0.6


_BM25_CACHE: dict = {"signature": None, "index": None}


def _bm25_index(chunks: list[dict]):
    from rank_bm25 import BM25Okapi

    signature = (len(chunks), chunks[-1]["chunk_id"] if chunks else 0)
    if _BM25_CACHE["signature"] != signature:
        corpus = [tokenize(c["text"]) for c in chunks]
        _BM25_CACHE["index"] = BM25Okapi(corpus) if corpus else None
        _BM25_CACHE["signature"] = signature
    return _BM25_CACHE["index"]


def _ranked(scores: list[float]) -> list[tuple[int, int]]:
    """Return (chunk position, rank) sorted best-first, 0-based rank."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    return [(pos, rank) for rank, pos in enumerate(order)]


def retrieve(question: str, top_k: int = TOP_K) -> list[dict]:
    """Hybrid search. Returns up to `top_k` chunks, each with document,
    chunk_id, text, and the three scores. Returns [] when nothing in
    the corpus is relevant to the question.
    """
    chunks = store.get_all_chunks()
    if not chunks:
        return []

    query_tokens = tokenize(question)

    # --- BM25 -------------------------------------------------------
    bm25 = _bm25_index(chunks)
    bm25_scores = bm25.get_scores(query_tokens) if bm25 else [0.0] * len(chunks)
    bm25_rank = {pos: rank for pos, rank in _ranked(list(bm25_scores))}

    # --- Vector -----------------------------------------------------
    query_vec = embeddings.embed_query(question)
    vec_scores: list[float] = []
    for chunk in chunks:
        emb = chunk["embedding"]
        if emb is None or np.linalg.norm(emb) == 0:
            vec_scores.append(0.0)
            continue
        vec_scores.append(float(np.dot(query_vec, emb)))
    vec_rank = {pos: rank for pos, rank in _ranked(vec_scores)}

    # --- Relevance gate --------------------------------------------
    # If no keyword matches and nothing is close in vector space, the
    # corpus has no answer. This is what stops hallucinated answers.
    if max(bm25_scores) == 0 and max(vec_scores) < MIN_VECTOR_SIM:
        return []

    # --- Reciprocal rank fusion ------------------------------------
    fused: list[tuple[float, int]] = []
    for pos in range(len(chunks)):
        score = 1.0 / (RRF_K + bm25_rank[pos]) + 1.0 / (RRF_K + vec_rank[pos])
        fused.append((score, pos))
    fused.sort(key=lambda item: -item[0])

    results = []
    for score, pos in fused[:top_k]:
        chunk = chunks[pos]
        results.append(
            {
                "chunk_id": chunk["chunk_id"],
                "document": chunk["document"],
                "text": chunk["text"],
                "bm25_score": round(float(bm25_scores[pos]), 4),
                "vector_score": round(float(vec_scores[pos]), 4),
                "rrf_score": round(float(score), 4),
            }
        )
    return results


def reset_cache() -> None:
    """Test helper: drop the in-memory BM25 index."""
    _BM25_CACHE["signature"] = None
    _BM25_CACHE["index"] = None
