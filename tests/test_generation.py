"""CPU-safe unit tests for grounded generation, citation parsing, NLI verification, and abstention."""

from __future__ import annotations

import numpy as np

from vellum.generation.generator import VellumEngine
from vellum.generation.llm import (
    ABSTENTION_MESSAGE,
    ExtractiveGroundedLLM,
    split_legal_sentences,
)
from vellum.generation.verifier import FaithfulnessVerifier, extract_citations, strip_citations
from vellum.retrieval.bm25 import BM25Index
from vellum.retrieval.pipeline import HybridRetriever
from vellum.retrieval.vector_store import LocalVectorStore
from vellum.schemas import LegalChunk, RetrievalHit, RetrievalScores


def _gdpr_hit(rerank_score: float = 0.95) -> RetrievalHit:
    chunk = LegalChunk(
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
        text=(
            "1. In the case of a personal data breach, the controller shall without undue delay "
            "and, where feasible, not later than 72 hours after having become aware of it, notify "
            "the personal data breach to the supervisory authority."
        ),
        context_text=(
            "GDPR | CHAPTER IV | Article 33 (Notification of a personal data breach) | Paragraph 1\n"
            "1. In the case of a personal data breach, the controller shall without undue delay "
            "and, where feasible, not later than 72 hours after having become aware of it, notify "
            "the personal data breach to the supervisory authority."
        ),
        char_count=224,
        url="https://eur-lex.europa.eu/eli/reg/2016/679/oj#art_33",
    )
    return RetrievalHit(
        chunk=chunk,
        scores=RetrievalScores(
            bm25_score=14.2,
            bm25_rank=1,
            dense_score=0.88,
            dense_rank=1,
            rrf_score=0.032,
            rrf_rank=1,
            rerank_score=rerank_score,
            rerank_rank=1,
            final_score=rerank_score,
        ),
    )


class _KeywordNLIScorer:
    """Fast deterministic NLI mock for CPU-only unit testing."""

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[tuple[float, float, float]]:
        out: list[tuple[float, float, float]] = []
        for premise, hypothesis in pairs:
            p = premise.lower()
            h = hypothesis.lower()
            if "never" in h or "30 days" in h:
                out.append((0.05, 0.10, 0.85))  # contradiction
            elif "72 hours" in h and "72 hours" in p:
                out.append((0.92, 0.06, 0.02))  # entailment
            else:
                out.append((0.20, 0.70, 0.10))  # neutral/unsupported
        return out


def test_split_legal_sentences_preserves_abbreviations() -> None:
    text = (
        "Under GDPR Art. 33 §1, controllers must notify breaches within 72 hours [GDPR Art. 33 §1]. "
        "See also Reg. 2024/1689 Art. 50 §2 for synthetic media marking [EU AI Act Art. 50 §2]."
    )
    sents = split_legal_sentences(text)
    assert len(sents) == 2
    assert "GDPR Art. 33 §1" in sents[0]
    assert "Art. 50 §2" in sents[1]


def test_extract_and_strip_citations() -> None:
    sent = "Controllers must notify breaches within 72 hours [GDPR Art. 33 §1; GDPR Art. 33 §2]."
    cites = extract_citations(sent)
    assert cites == ["GDPR Art. 33 §1", "GDPR Art. 33 §2"]
    clean = strip_citations(sent)
    assert "[" not in clean
    assert clean == "Controllers must notify breaches within 72 hours."


def test_extractive_llm_produces_inline_citations() -> None:
    hit = _gdpr_hit()
    llm = ExtractiveGroundedLLM(max_sentences=2)
    ans = llm.generate(
        query="Within how many hours must a personal data breach be notified?",
        hits=[hit],
        system_prompt="",
        user_prompt="",
    )
    assert "72 hours" in ans
    assert "[GDPR Art. 33 §1]" in ans


def test_faithfulness_verifier_detects_supported_contradicted_and_hallucinated() -> None:
    hit = _gdpr_hit()
    verifier = FaithfulnessVerifier(scorer=_KeywordNLIScorer(), min_entailment=0.50)

    # 1. Fully supported
    good = "Controllers must notify a personal data breach within 72 hours [GDPR Art. 33 §1]."
    rep_good = verifier.verify(good, [hit])
    assert rep_good.faithfulness_score == 1.0
    assert rep_good.citation_precision == 1.0
    assert rep_good.claim_verdicts[0].verdict == "supported"

    # 2. Mixed: 1 supported + 1 contradicted + 1 hallucinated citation + 1 uncited
    mixed = (
        "Controllers must notify a personal data breach within 72 hours [GDPR Art. 33 §1]. "
        "Controllers have 30 days to report a breach [GDPR Art. 33 §1]. "
        "Fines are capped at 10 euros [GDPR Art. 999 §1]. "
        "This claim has no citation at all."
    )
    rep_mixed = verifier.verify(mixed, [hit])
    assert rep_mixed.total_claims == 4
    assert rep_mixed.supported_claims == 1
    assert rep_mixed.faithfulness_score == 0.25
    assert "GDPR Art. 999 §1" in rep_mixed.invalid_citations
    assert [v.verdict for v in rep_mixed.claim_verdicts] == [
        "supported",
        "contradicted",
        "unsupported",
        "uncited",
    ]


def test_vellum_engine_abstains_when_rerank_below_threshold() -> None:
    hit = _gdpr_hit(rerank_score=0.05)
    chunk = hit.chunk

    class _ConstEmbedder:
        def encode_documents(self, texts, show_progress=False):
            return np.ones((len(texts), 4), dtype=np.float32)

        def encode_query(self, query):
            return np.ones(4, dtype=np.float32)

    class _LowReranker:
        def score_pairs(self, query, passages):
            return [0.02 for _ in passages]

    bm25 = BM25Index.from_chunks([chunk])
    store = LocalVectorStore(use_faiss=False)
    store.upsert([chunk.doc_id], np.ones((1, 4), dtype=np.float32), [chunk.regulation_code])
    retriever = HybridRetriever(
        chunks=[chunk],
        bm25_index=bm25,
        vector_store=store,
        embedder=_ConstEmbedder(),
        reranker=_LowReranker(),
    )
    engine = VellumEngine(
        retriever=retriever,
        llm=ExtractiveGroundedLLM(),
        verifier=FaithfulnessVerifier(scorer=_KeywordNLIScorer()),
    )

    resp = engine.answer("What is the speed limit on the German Autobahn?")
    assert resp.abstained is True
    assert resp.answer == ABSTENTION_MESSAGE
    assert resp.citations == []
