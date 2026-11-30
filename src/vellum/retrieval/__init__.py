"""3-stage hybrid retrieval engine: BM25 + BGE-M3 Dense + RRF + BGE Cross-Encoder Reranker."""

from vellum.retrieval.bm25 import BM25Index, legal_tokenize
from vellum.retrieval.dense import BgeM3Embedder, TextEmbedder
from vellum.retrieval.fusion import FusedCandidate, reciprocal_rank_fusion
from vellum.retrieval.pipeline import HybridRetriever
from vellum.retrieval.reranker import BgeReranker, PairReranker
from vellum.retrieval.vector_store import LocalVectorStore, PgVectorStore, VectorStore

__all__ = [
    "BM25Index",
    "BgeM3Embedder",
    "BgeReranker",
    "FusedCandidate",
    "HybridRetriever",
    "LocalVectorStore",
    "PairReranker",
    "PgVectorStore",
    "TextEmbedder",
    "VectorStore",
    "legal_tokenize",
    "reciprocal_rank_fusion",
]
