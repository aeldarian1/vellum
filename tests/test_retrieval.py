"""CPU-safe unit tests for BM25, LocalVectorStore (FAISS/NumPy), RRF, and HybridRetriever."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vellum.retrieval.bm25 import BM25Index, legal_tokenize
from vellum.retrieval.fusion import reciprocal_rank_fusion
from vellum.retrieval.pipeline import HybridRetriever
from vellum.retrieval.vector_store import LocalVectorStore
from vellum.schemas import LegalChunk


def _sample_chunks() -> list[LegalChunk]:
    return [
        LegalChunk(
            doc_id="gdpr_art33_p1",
            citation_label="GDPR Art. 33 §1",
            regulation="GDPR",
            regulation_code="gdpr",
            celex="32016R0679",
            chapter="CHAPTER IV — Controller and processor",
            section="Section 2 — Security of personal data",
            article_num="33",
            article_title="Notification of a personal data breach to the supervisory authority",
            paragraph="1",
            text="In the case of a personal data breach, the controller shall without undue delay and not later than 72 hours notify the supervisory authority.",
            context_text="GDPR | CHAPTER IV | Article 33 (Notification of a personal data breach) | Paragraph 1\nIn the case of a personal data breach, the controller shall without undue delay and not later than 72 hours notify the supervisory authority.",
            char_count=142,
            url="https://eur-lex.europa.eu/eli/reg/2016/679/oj#art_33",
        ),
        LegalChunk(
            doc_id="ai_act_art50_p2",
            citation_label="EU AI Act Art. 50 §2",
            regulation="EU AI Act",
            regulation_code="ai_act",
            celex="32024R1689",
            chapter="CHAPTER IV — Transparency obligations",
            section="",
            article_num="50",
            article_title="Transparency obligations for providers and deployers of certain AI systems",
            paragraph="2",
            text="Providers of AI systems generating synthetic audio, image, video or text content shall ensure outputs are marked in a machine-readable format.",
            context_text="EU AI Act | CHAPTER IV | Article 50 (Transparency obligations) | Paragraph 2\nProviders of AI systems generating synthetic audio, image, video or text content shall ensure outputs are marked in a machine-readable format.",
            char_count=141,
            url="https://eur-lex.europa.eu/eli/reg/2024/1689/oj#art_50",
        ),
        LegalChunk(
            doc_id="nis2_art23_p4_a",
            citation_label="NIS2 Art. 23 §4(a)",
            regulation="NIS2",
            regulation_code="nis2",
            celex="32022L2555",
            chapter="CHAPTER IV — Cybersecurity risk-management measures and reporting obligations",
            section="",
            article_num="23",
            article_title="Reporting obligations",
            paragraph="4(a)",
            text="Entities shall submit an early warning within 24 hours of becoming aware of a significant cybersecurity incident to the CSIRT.",
            context_text="NIS2 | CHAPTER IV | Article 23 (Reporting obligations) | Paragraph 4(a)\nEntities shall submit an early warning within 24 hours of becoming aware of a significant cybersecurity incident to the CSIRT.",
            char_count=126,
            url="https://eur-lex.europa.eu/eli/dir/2022/2555/oj#art_23",
        ),
    ]


class _FakeEmbedder:
    """Deterministic bag-of-keywords 4D embedder for CPU-only unit tests."""

    def _embed(self, text: str) -> np.ndarray:
        t = text.lower()
        vec = np.array(
            [
                float("breach" in t or "72" in t or "gdpr" in t),
                float("synthetic" in t or "article 50" in t or "watermark" in t or "ai" in t),
                float("csirt" in t or "24" in t or "nis2" in t or "incident" in t),
                0.1,
            ],
            dtype=np.float32,
        )
        return vec / np.linalg.norm(vec)

    def encode_documents(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        return np.vstack([self._embed(t) for t in texts])

    def encode_query(self, query: str) -> np.ndarray:
        return self._embed(query)


class _FakeReranker:
    """Deterministic token-overlap cross-encoder stub."""

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        q_tokens = set(legal_tokenize(query))
        scores: list[float] = []
        for p in passages:
            p_tokens = set(legal_tokenize(p))
            overlap = len(q_tokens & p_tokens) / max(len(q_tokens), 1)
            scores.append(min(0.99, overlap))
        return scores


def test_legal_tokenize_preserves_statutory_anchors() -> None:
    tokens = legal_tokenize("Under EU AI Act Article 50 §2 and GDPR 72 hours breach Annex III")
    assert "article_50" in tokens
    assert "para_2" in tokens
    assert "72_hour" in tokens
    assert "annex_iii" in tokens
    assert "ai_act" in tokens
    assert "gdpr" in tokens


def test_bm25_search_and_regulation_filter(tmp_path: Path) -> None:
    chunks = _sample_chunks()
    bm25 = BM25Index.from_chunks(chunks)

    hits = bm25.search("personal data breach 72 hours", top_k=3)
    assert hits[0][0] == "gdpr_art33_p1"

    filtered = bm25.search("notification", top_k=3, regulation_filter=["nis2"])
    assert all(doc_id.startswith("nis2_") for doc_id, _ in filtered)

    saved = tmp_path / "bm25.pkl"
    bm25.save(saved)
    reloaded = BM25Index.load(saved)
    assert reloaded.search("Article 50 synthetic", top_k=1)[0][0] == "ai_act_art50_p2"


def test_local_vector_store_faiss_numpy_parity_and_persistence(tmp_path: Path) -> None:
    chunks = _sample_chunks()
    embedder = _FakeEmbedder()
    embs = embedder.encode_documents([c.context_text for c in chunks])

    store_faiss = LocalVectorStore(use_faiss=True)
    store_faiss.upsert([c.doc_id for c in chunks], embs, [c.regulation_code for c in chunks])

    store_numpy = LocalVectorStore(use_faiss=False)
    store_numpy.upsert([c.doc_id for c in chunks], embs, [c.regulation_code for c in chunks])

    q = embedder.encode_query("CSIRT 24 hours significant incident")
    res_faiss = store_faiss.search(q, top_k=3)
    res_numpy = store_numpy.search(q, top_k=3)

    assert res_faiss[0][0] == res_numpy[0][0] == "nis2_art23_p4_a"
    assert res_faiss[0][1] == pytest.approx(res_numpy[0][1], abs=1e-5)
    assert dict(res_faiss) == pytest.approx(dict(res_numpy), abs=1e-5)

    # Filtered search
    filtered = store_faiss.search(q, top_k=2, regulation_filter=["gdpr"])
    assert len(filtered) == 1
    assert filtered[0][0] == "gdpr_art33_p1"

    # Persistence round-trip
    store_faiss.save(tmp_path)
    loaded = LocalVectorStore.load(tmp_path)
    assert loaded.count == 3
    assert loaded.search(q, top_k=1)[0][0] == "nis2_art23_p4_a"


def test_reciprocal_rank_fusion_combines_ranks() -> None:
    bm25 = [("doc_a", 12.0), ("doc_b", 8.0), ("doc_c", 5.0)]
    dense = [("doc_b", 0.91), ("doc_d", 0.85), ("doc_a", 0.80)]

    fused = reciprocal_rank_fusion(bm25, dense, k=60, top_k=4)
    # doc_b has ranks (2, 1) -> 1/62 + 1/61 > doc_a ranks (1, 3) -> 1/61 + 1/63
    assert fused[0].doc_id == "doc_b"
    assert fused[0].bm25_rank == 2
    assert fused[0].dense_rank == 1
    assert fused[0].rrf_rank == 1
    assert fused[1].doc_id == "doc_a"


def test_hybrid_retriever_all_four_modes() -> None:
    chunks = _sample_chunks()
    embedder = _FakeEmbedder()
    bm25 = BM25Index.from_chunks(chunks)
    store = LocalVectorStore(use_faiss=True)
    store.upsert(
        [c.doc_id for c in chunks],
        embedder.encode_documents([c.context_text for c in chunks]),
        [c.regulation_code for c in chunks],
    )
    retriever = HybridRetriever(
        chunks=chunks,
        bm25_index=bm25,
        vector_store=store,
        embedder=embedder,
        reranker=_FakeReranker(),
    )

    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        hits, timings = retriever.retrieve(
            "72 hours personal data breach notification",
            mode=mode,
            top_k=2,
        )
        assert len(hits) >= 1
        assert hits[0].chunk.doc_id == "gdpr_art33_p1"
        assert timings.total_ms >= 0.0
        if mode == "hybrid_rerank":
            assert hits[0].scores.rerank_score is not None
            assert hits[0].scores.rrf_score is not None
