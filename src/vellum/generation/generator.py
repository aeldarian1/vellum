"""End-to-end grounded RAG engine with mandatory inline citations, strict abstention, and NLI verification."""

from __future__ import annotations

import time

from vellum.config import DEFAULT_CONFIG, VellumConfig
from vellum.generation.llm import ABSTENTION_MESSAGE, LLMClient, build_llm_client
from vellum.generation.verifier import FaithfulnessVerifier, extract_citations
from vellum.retrieval.pipeline import HybridRetriever
from vellum.schemas import (
    QueryResponse,
    RegulationCode,
    RetrievalHit,
    RetrievalMode,
)

SYSTEM_PROMPT = """You are Vellum, a strict European Union regulatory compliance assistant covering the EU AI Act (Regulation (EU) 2024/1689), GDPR (Regulation (EU) 2016/679), and NIS2 Directive (Directive (EU) 2022/2555).

Rules you MUST obey:
1. Answer ONLY using the provided statutory clauses. Never use outside knowledge or extrapolate beyond the text.
2. Every factual sentence MUST end with one or more exact inline citations copied verbatim from the provided clause headers, e.g. [GDPR Art. 33 §1] or [EU AI Act Art. 50 §2].
3. Keep the answer concise, precise, and strictly in English (even if the user's question is in another EU language such as Croatian).
4. If the provided clauses do not contain sufficient evidence to answer the question, reply with the exact sentence:
Insufficient evidence in the regulatory corpus."""


def build_user_prompt(query: str, hits: list[RetrievalHit]) -> str:
    """Format retrieved legal clauses with canonical citation headers for grounded synthesis."""
    blocks: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        c = hit.chunk
        meta_line = f"[{c.citation_label}] | {c.chapter}"
        if c.section:
            meta_line += f" | {c.section}"
        if c.article_title:
            meta_line += f" | {c.article_title}"
        blocks.append(f"Clause {idx}: {meta_line}\n{c.text}")
    context = "\n\n".join(blocks)
    return (
        f"Regulatory Clauses:\n{context}\n\n"
        f"Compliance Question: {query}\n\n"
        "Answer (cite every sentence using the exact bracketed [Citation] headers above):"
    )


def _is_abstention_text(text: str) -> bool:
    low = text.lower().strip()
    return (
        "insufficient evidence in the regulatory corpus" in low
        or low.startswith("i cannot answer")
        or low.startswith("the provided clauses do not")
    )


class VellumEngine:
    """Full end-to-end Vellum pipeline: Hybrid Retrieval -> Abstention Gate -> Grounded Generation -> NLI Verification."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLMClient | None = None,
        verifier: FaithfulnessVerifier | None = None,
        config: VellumConfig = DEFAULT_CONFIG,
    ) -> None:
        self.retriever = retriever
        self.config = config
        self.llm: LLMClient = llm or build_llm_client(config.llm)
        self.verifier: FaithfulnessVerifier = verifier or FaithfulnessVerifier(
            min_entailment=config.retrieval.min_entailment_score,
            model_name=config.models.nli_model,
            device=config.models.device,
            use_fp16=config.models.use_fp16,
        )

    @classmethod
    def from_disk(
        cls,
        config: VellumConfig = DEFAULT_CONFIG,
        llm: LLMClient | None = None,
        verifier: FaithfulnessVerifier | None = None,
    ) -> VellumEngine:
        retriever = HybridRetriever.from_disk(config=config)
        return cls(retriever=retriever, llm=llm, verifier=verifier, config=config)

    def _should_abstain_pre_generation(
        self,
        hits: list[RetrievalHit],
        mode: RetrievalMode,
    ) -> tuple[bool, str | None]:
        if not hits:
            return True, "No candidate clauses retrieved from the regulatory corpus."

        top = hits[0].scores
        rcfg = self.config.retrieval

        if mode == "hybrid_rerank" and top.rerank_score is not None:
            if top.rerank_score < rcfg.abstention_rerank_threshold:
                return (
                    True,
                    f"Top cross-encoder relevance ({top.rerank_score:.3f}) fell below abstention threshold ({rcfg.abstention_rerank_threshold:.2f}).",
                )
        elif mode == "dense" and top.dense_score is not None:
            if top.dense_score < rcfg.abstention_dense_threshold:
                return (
                    True,
                    f"Top dense similarity ({top.dense_score:.3f}) fell below abstention threshold ({rcfg.abstention_dense_threshold:.2f}).",
                )
        elif mode == "bm25" and top.bm25_score is not None:
            if top.bm25_score < rcfg.abstention_bm25_threshold:
                return (
                    True,
                    f"Top BM25 score ({top.bm25_score:.2f}) fell below abstention threshold ({rcfg.abstention_bm25_threshold:.2f}).",
                )
        elif mode == "hybrid":
            # In hybrid-without-reranker mode, check dense + bm25 signal floors
            dense_ok = top.dense_score is not None and top.dense_score >= rcfg.abstention_dense_threshold
            bm25_ok = top.bm25_score is not None and top.bm25_score >= rcfg.abstention_bm25_threshold * 1.5
            if not (dense_ok or bm25_ok):
                return (
                    True,
                    "Retrieved clauses lacked sufficient lexical or semantic alignment with the regulatory corpus.",
                )

        return False, None

    def answer(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int | None = None,
        regulation_filter: list[RegulationCode] | None = None,
        verify_faithfulness: bool = True,
    ) -> QueryResponse:
        """Run the full Vellum pipeline for a compliance question."""
        t_start = time.perf_counter()
        hits, timings = self.retriever.retrieve(
            query,
            mode=mode,
            top_k=top_k,
            regulation_filter=list(regulation_filter) if regulation_filter else None,
        )

        # Gate 1: Pre-generation evidence sufficiency gate
        abstain, reason = self._should_abstain_pre_generation(hits, mode)
        if abstain:
            timings.total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return QueryResponse(
                query=query,
                mode=mode,
                regulation_filter=regulation_filter,
                abstained=True,
                abstention_reason=reason,
                answer=ABSTENTION_MESSAGE,
                citations=[],
                provider=self.llm.provider_name,
                hits=hits,
                verification=None,
                timings_ms=timings,
            )

        # Grounded Generation
        t_gen = time.perf_counter()
        user_prompt = build_user_prompt(query, hits)
        raw_answer = self.llm.generate(
            query=query,
            hits=hits,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )
        timings.generation_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)

        if _is_abstention_text(raw_answer):
            timings.total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return QueryResponse(
                query=query,
                mode=mode,
                regulation_filter=regulation_filter,
                abstained=True,
                abstention_reason="Generator abstained due to insufficient statutory evidence.",
                answer=ABSTENTION_MESSAGE,
                citations=[],
                provider=self.llm.provider_name,
                hits=hits,
                verification=None,
                timings_ms=timings,
            )

        citations = list(dict.fromkeys(extract_citations(raw_answer)))
        verification = None

        if verify_faithfulness:
            t_ver = time.perf_counter()
            verification = self.verifier.verify(raw_answer, hits)
            timings.verification_ms = round((time.perf_counter() - t_ver) * 1000.0, 2)

            # Gate 2: Post-generation NLI faithfulness gate blocks completely unsupported answers
            if verification.total_claims > 0 and verification.supported_claims == 0:
                timings.total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                return QueryResponse(
                    query=query,
                    mode=mode,
                    regulation_filter=regulation_filter,
                    abstained=True,
                    abstention_reason="NLI faithfulness verifier rejected answer: zero claims entailed by cited clauses.",
                    answer=ABSTENTION_MESSAGE,
                    citations=[],
                    provider=self.llm.provider_name,
                    hits=hits,
                    verification=verification,
                    timings_ms=timings,
                )

        timings.total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return QueryResponse(
            query=query,
            mode=mode,
            regulation_filter=regulation_filter,
            abstained=False,
            abstention_reason=None,
            answer=raw_answer,
            citations=citations,
            provider=self.llm.provider_name,
            hits=hits,
            verification=verification,
            timings_ms=timings,
        )
