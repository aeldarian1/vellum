"""Pure-Python IR, faithfulness, citation precision, abstention, and latency metrics."""

from __future__ import annotations

import math

import numpy as np

from vellum.schemas import RetrievalHit


def extract_ranked_article_keys(hits: list[RetrievalHit]) -> list[str]:
    """Deduplicate retrieved clause chunks to unique '<regulation_code>:<article_num>' keys preserving first rank."""
    ranked: list[str] = []
    seen: set[str] = set()
    for hit in hits:
        key = f"{hit.chunk.regulation_code}:{hit.chunk.article_num}"
        if key not in seen:
            seen.add(key)
            ranked.append(key)
    return ranked


def recall_at_k(ranked_keys: list[str], relevant: set[str], k: int) -> float:
    """Fraction of ground-truth articles recovered within top-k unique retrieved articles."""
    if not relevant:
        return 0.0
    top_k = set(ranked_keys[:k])
    return len(top_k & relevant) / len(relevant)


def reciprocal_rank(ranked_keys: list[str], relevant: set[str], k: int | None = None) -> float:
    """Reciprocal rank of the first relevant article (1/rank), or 0.0 if absent."""
    if not relevant:
        return 0.0
    window = ranked_keys[:k] if k is not None else ranked_keys
    for rank, key in enumerate(window, start=1):
        if key in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked_keys: list[str], relevant: set[str], k: int = 10) -> float:
    """Binary Normalized Discounted Cumulative Gain at cutoff k."""
    if not relevant:
        return 0.0
    dcg = 0.0
    for idx, key in enumerate(ranked_keys[:k], start=1):
        if key in relevant:
            dcg += 1.0 / math.log2(idx + 1)

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def percentile_ms(values: list[float], p: float = 95.0) -> float:
    """Compute latency percentile in milliseconds."""
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))
