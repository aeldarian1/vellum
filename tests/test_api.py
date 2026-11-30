"""CPU-safe FastAPI endpoint tests using an in-memory mock VellumEngine."""

from __future__ import annotations

import numpy as np
from app.main import create_app
from fastapi.testclient import TestClient

from vellum.generation.generator import VellumEngine
from vellum.generation.llm import ABSTENTION_MESSAGE, ExtractiveGroundedLLM
from vellum.generation.verifier import FaithfulnessVerifier
from vellum.retrieval.bm25 import BM25Index
from vellum.retrieval.pipeline import HybridRetriever
from vellum.retrieval.vector_store import LocalVectorStore
from vellum.schemas import LegalChunk


def _build_test_engine() -> VellumEngine:
    chunks = [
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
            text="1. In the case of a personal data breach, the controller shall without undue delay and not later than 72 hours notify the supervisory authority.",
            context_text="GDPR | CHAPTER IV | Article 33 | Paragraph 1\nIn the case of a personal data breach, the controller shall without undue delay and not later than 72 hours notify the supervisory authority.",
            char_count=145,
            url="https://eur-lex.europa.eu/eli/reg/2016/679/oj#art_33",
        ),
        LegalChunk(
            doc_id="gdpr_art33_p2",
            citation_label="GDPR Art. 33 §2",
            regulation="GDPR",
            regulation_code="gdpr",
            celex="32016R0679",
            chapter="CHAPTER IV — Controller and processor",
            section="Section 2 — Security of personal data",
            article_num="33",
            article_title="Notification of a personal data breach to the supervisory authority",
            paragraph="2",
            text="2. The processor shall notify the controller without undue delay after becoming aware of a personal data breach.",
            context_text="GDPR | CHAPTER IV | Article 33 | Paragraph 2\nThe processor shall notify the controller without undue delay after becoming aware of a personal data breach.",
            char_count=112,
            url="https://eur-lex.europa.eu/eli/reg/2016/679/oj#art_33",
        ),
    ]

    class _MockEmbedder:
        def encode_documents(self, texts, show_progress=False):
            return np.ones((len(texts), 4), dtype=np.float32)

        def encode_query(self, query):
            return np.ones(4, dtype=np.float32)

    class _MockReranker:
        def score_pairs(self, query, passages):
            if "autobahn" in query.lower():
                return [0.01 for _ in passages]
            return [0.95 if "72 hours" in p else 0.55 for p in passages]

    class _MockNLI:
        def score_pairs(self, pairs):
            return [(0.94, 0.04, 0.02) for _ in pairs]

    bm25 = BM25Index.from_chunks(chunks)
    store = LocalVectorStore(use_faiss=False)
    store.upsert(
        [c.doc_id for c in chunks],
        np.ones((len(chunks), 4), dtype=np.float32),
        [c.regulation_code for c in chunks],
    )
    retriever = HybridRetriever(
        chunks=chunks,
        bm25_index=bm25,
        vector_store=store,
        embedder=_MockEmbedder(),
        reranker=_MockReranker(),
    )
    return VellumEngine(
        retriever=retriever,
        llm=ExtractiveGroundedLLM(),
        verifier=FaithfulnessVerifier(scorer=_MockNLI()),
    )


def test_fastapi_studio_endpoints() -> None:
    app = create_app(engine=_build_test_engine())
    client = TestClient(app)

    # 1. Index HTML & health
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Vellum" in r_home.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    # 2. Samples
    r_samples = client.get("/api/samples")
    assert r_samples.status_code == 200
    assert len(r_samples.json()["samples"]) >= 6

    # 3. Answerable query with NLI verification
    r_q = client.post(
        "/api/query",
        json={"query": "Within how many hours must a personal data breach be notified?", "mode": "hybrid_rerank"},
    )
    assert r_q.status_code == 200
    body = r_q.json()
    assert body["abstained"] is False
    assert "72 hours" in body["answer"]
    assert "GDPR Art. 33 §1" in body["citations"]
    assert body["verification"]["faithfulness_score"] == 1.0

    # 4. Unanswerable abstention
    r_un = client.post(
        "/api/query",
        json={"query": "What is the German Autobahn speed limit?", "mode": "hybrid_rerank"},
    )
    assert r_un.status_code == 200
    assert r_un.json()["abstained"] is True
    assert r_un.json()["answer"] == ABSTENTION_MESSAGE

    # 5. Clause inspector endpoint returns full sibling article
    r_clause = client.get("/api/clause/gdpr_art33_p1")
    assert r_clause.status_code == 200
    c_data = r_clause.json()
    assert c_data["chunk"]["doc_id"] == "gdpr_art33_p1"
    assert len(c_data["article_clauses"]) == 2

    # 6. Unknown clause returns 404
    assert client.get("/api/clause/nonexistent_doc").status_code == 404
