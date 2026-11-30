"""Reciprocal Rank Fusion (RRF) with full per-retriever score and rank provenance."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FusedCandidate:
    """Intermediate fused candidate retaining sparse, dense, and RRF rank/score telemetry."""

    doc_id: str
    rrf_score: float
    rrf_rank: int
    bm25_score: float | None = None
    bm25_rank: int | None = None
    dense_score: float | None = None
    dense_rank: int | None = None


def reciprocal_rank_fusion(
    bm25_results: list[tuple[str, float]],
    dense_results: list[tuple[str, float]],
    *,
    k: int = 60,
    top_k: int = 25,
    bm25_weight: float = 1.0,
    dense_weight: float = 1.0,
) -> list[FusedCandidate]:
    """Fuse sparse (BM25) and dense rankings via Reciprocal Rank Fusion: sum(w / (k + rank))."""
    bm25_map: dict[str, tuple[int, float]] = {
        doc_id: (rank, float(score)) for rank, (doc_id, score) in enumerate(bm25_results, start=1)
    }
    dense_map: dict[str, tuple[int, float]] = {
        doc_id: (rank, float(score)) for rank, (doc_id, score) in enumerate(dense_results, start=1)
    }

    all_doc_ids = set(bm25_map) | set(dense_map)
    fused: list[FusedCandidate] = []

    for doc_id in all_doc_ids:
        score = 0.0
        b_rank = b_score = None
        d_rank = d_score = None

        if doc_id in bm25_map:
            b_rank, b_score = bm25_map[doc_id]
            score += bm25_weight / (k + b_rank)
        if doc_id in dense_map:
            d_rank, d_score = dense_map[doc_id]
            score += dense_weight / (k + d_rank)

        fused.append(
            FusedCandidate(
                doc_id=doc_id,
                rrf_score=score,
                rrf_rank=0,
                bm25_score=b_score,
                bm25_rank=b_rank,
                dense_score=d_score,
                dense_rank=d_rank,
            )
        )

    fused.sort(
        key=lambda c: (
            -c.rrf_score,
            -(c.dense_score if c.dense_score is not None else -1.0),
            -(c.bm25_score if c.bm25_score is not None else -1.0),
            c.doc_id,
        )
    )
    top = fused[:top_k]
    for rank, cand in enumerate(top, start=1):
        cand.rrf_rank = rank
    return top
