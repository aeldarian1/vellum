"""3-stage Hybrid Retrieval orchestrator: BM25 + Dense (bge-m3) -> RRF -> Cross-Encoder Reranker."""

from __future__ import annotations

import time
from pathlib import Path

from vellum.config import DEFAULT_CONFIG, VellumConfig
from vellum.ingestion.parser import load_chunks
from vellum.retrieval.bm25 import BM25Index
from vellum.retrieval.dense import BgeM3Embedder, TextEmbedder
from vellum.retrieval.fusion import reciprocal_rank_fusion
from vellum.retrieval.reranker import BgeReranker, PairReranker
from vellum.retrieval.vector_store import LocalVectorStore, VectorStore
from vellum.schemas import (
    LegalChunk,
    RetrievalHit,
    RetrievalMode,
    RetrievalScores,
    StageTimingsMs,
)


class HybridRetriever:
    """Unified retriever supporting all 4 ablation modes with exact latency telemetry."""

    def __init__(
        self,
        chunks: list[LegalChunk],
        bm25_index: BM25Index,
        vector_store: VectorStore,
        embedder: TextEmbedder | None = None,
        reranker: PairReranker | None = None,
        config: VellumConfig = DEFAULT_CONFIG,
    ) -> None:
        self.chunks = chunks
        self.chunk_by_id: dict[str, LegalChunk] = {c.doc_id: c for c in chunks}
        self.bm25_index = bm25_index
        self.vector_store = vector_store
        self.config = config
        self.embedder: TextEmbedder = embedder or BgeM3Embedder(
            model_name=config.models.embedding_model,
            device=config.models.device,
            use_fp16=config.models.use_fp16,
            batch_size=config.models.embed_batch_size,
            max_seq_length=config.models.max_seq_length,
        )
        self.reranker: PairReranker = reranker or BgeReranker(
            model_name=config.models.reranker_model,
            device=config.models.device,
            use_fp16=config.models.use_fp16,
            batch_size=config.models.rerank_batch_size,
            max_length=config.models.max_seq_length,
        )

    @classmethod
    def from_disk(
        cls,
        config: VellumConfig = DEFAULT_CONFIG,
        chunks_path: Path | None = None,
        index_dir: Path | None = None,
        embedder: TextEmbedder | None = None,
        reranker: PairReranker | None = None,
    ) -> HybridRetriever:
        c_path = chunks_path or config.chunks_path
        i_dir = index_dir or config.index_dir

        chunks = load_chunks(c_path)
        bm25_path = i_dir / "bm25_index.pkl"
        if bm25_path.exists():
            bm25 = BM25Index.load(bm25_path)
        else:
            bm25 = BM25Index.from_chunks(chunks)

        vector_store = LocalVectorStore.load(i_dir)
        return cls(
            chunks=chunks,
            bm25_index=bm25,
            vector_store=vector_store,
            embedder=embedder,
            reranker=reranker,
            config=config,
        )

    def get_chunk(self, doc_id: str) -> LegalChunk | None:
        return self.chunk_by_id.get(doc_id)

    def get_article_chunks(self, regulation_code: str, article_num: str) -> list[LegalChunk]:
        return [
            c
            for c in self.chunks
            if c.regulation_code == regulation_code and c.article_num == article_num
        ]

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int | None = None,
        regulation_filter: list[str] | None = None,
        bm25_top_k: int | None = None,
        dense_top_k: int | None = None,
        rrf_top_k: int | None = None,
    ) -> tuple[list[RetrievalHit], StageTimingsMs]:
        """Execute retrieval in one of 4 modes: bm25 | dense | hybrid | hybrid_rerank."""
        t_start = time.perf_counter()
        rcfg = self.config.retrieval
        k_final = top_k or rcfg.rerank_top_n
        k_bm25 = max(bm25_top_k or rcfg.bm25_top_k, k_final)
        k_dense = max(dense_top_k or rcfg.dense_top_k, k_final)
        k_rrf = max(rrf_top_k or rcfg.rrf_top_k, k_final)

        timings = StageTimingsMs()

        # Mode 1: BM25-only
        if mode == "bm25":
            t0 = time.perf_counter()
            bm25_res = self.bm25_index.search(
                query, top_k=k_final, regulation_filter=regulation_filter
            )
            timings.bm25_ms = (time.perf_counter() - t0) * 1000.0
            hits = [
                RetrievalHit(
                    chunk=self.chunk_by_id[doc_id],
                    scores=RetrievalScores(
                        bm25_score=round(score, 4),
                        bm25_rank=rank,
                        final_score=round(score, 4),
                    ),
                )
                for rank, (doc_id, score) in enumerate(bm25_res, start=1)
                if doc_id in self.chunk_by_id
            ]
            timings.total_ms = (time.perf_counter() - t_start) * 1000.0
            return hits, timings

        # Mode 2: Dense-only
        if mode == "dense":
            t0 = time.perf_counter()
            q_vec = self.embedder.encode_query(query)
            dense_res = self.vector_store.search(
                q_vec, top_k=k_final, regulation_filter=regulation_filter
            )
            timings.dense_ms = (time.perf_counter() - t0) * 1000.0
            hits = [
                RetrievalHit(
                    chunk=self.chunk_by_id[doc_id],
                    scores=RetrievalScores(
                        dense_score=round(score, 4),
                        dense_rank=rank,
                        final_score=round(score, 4),
                    ),
                )
                for rank, (doc_id, score) in enumerate(dense_res, start=1)
                if doc_id in self.chunk_by_id
            ]
            timings.total_ms = (time.perf_counter() - t_start) * 1000.0
            return hits, timings

        # Stage 1a: Sparse BM25
        t0 = time.perf_counter()
        bm25_res = self.bm25_index.search(query, top_k=k_bm25, regulation_filter=regulation_filter)
        timings.bm25_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 1b: Dense Semantic Search (bge-m3)
        t0 = time.perf_counter()
        q_vec = self.embedder.encode_query(query)
        dense_res = self.vector_store.search(
            q_vec, top_k=k_dense, regulation_filter=regulation_filter
        )
        timings.dense_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 2: Reciprocal Rank Fusion (RRF)
        t0 = time.perf_counter()
        fused = reciprocal_rank_fusion(
            bm25_res,
            dense_res,
            k=rcfg.rrf_k,
            top_k=k_rrf if mode == "hybrid_rerank" else k_final,
        )
        timings.fusion_ms = (time.perf_counter() - t0) * 1000.0

        if mode == "hybrid":
            hits = [
                RetrievalHit(
                    chunk=self.chunk_by_id[c.doc_id],
                    scores=RetrievalScores(
                        bm25_score=round(c.bm25_score, 4) if c.bm25_score is not None else None,
                        bm25_rank=c.bm25_rank,
                        dense_score=round(c.dense_score, 4) if c.dense_score is not None else None,
                        dense_rank=c.dense_rank,
                        rrf_score=round(c.rrf_score, 6),
                        rrf_rank=c.rrf_rank,
                        final_score=round(c.rrf_score, 6),
                    ),
                )
                for c in fused[:k_final]
                if c.doc_id in self.chunk_by_id
            ]
            timings.total_ms = (time.perf_counter() - t_start) * 1000.0
            return hits, timings

        # Stage 3: Cross-Encoder Reranking (bge-reranker-v2-m3)
        valid_fused = [c for c in fused if c.doc_id in self.chunk_by_id]
        passages = [self.chunk_by_id[c.doc_id].context_text for c in valid_fused]

        t0 = time.perf_counter()
        rerank_scores = self.reranker.score_pairs(query, passages)
        timings.rerank_ms = (time.perf_counter() - t0) * 1000.0

        ranked = sorted(
            zip(valid_fused, rerank_scores, strict=True),
            key=lambda item: (-item[1], item[0].rrf_rank),
        )

        hits = [
            RetrievalHit(
                chunk=self.chunk_by_id[cand.doc_id],
                scores=RetrievalScores(
                    bm25_score=round(cand.bm25_score, 4) if cand.bm25_score is not None else None,
                    bm25_rank=cand.bm25_rank,
                    dense_score=round(cand.dense_score, 4) if cand.dense_score is not None else None,
                    dense_rank=cand.dense_rank,
                    rrf_score=round(cand.rrf_score, 6),
                    rrf_rank=cand.rrf_rank,
                    rerank_score=round(float(rr_score), 4),
                    rerank_rank=rank,
                    final_score=round(float(rr_score), 4),
                ),
            )
            for rank, (cand, rr_score) in enumerate(ranked[:k_final], start=1)
        ]
        timings.total_ms = (time.perf_counter() - t_start) * 1000.0
        return hits, timings
