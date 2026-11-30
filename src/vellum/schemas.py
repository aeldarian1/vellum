"""Typed Pydantic data models shared across Vellum's ingestion, retrieval, verification & eval layers."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RegulationCode = Literal["ai_act", "gdpr", "nis2"]
RegulationShortName = Literal["EU AI Act", "GDPR", "NIS2"]
RetrievalMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]


class RegulationMeta(BaseModel):
    """Static metadata describing an official EUR-Lex legal instrument."""

    code: RegulationCode
    short_name: RegulationShortName
    full_title: str
    celex: str
    oj_ref: str
    html_url: str
    eli_url: str


class LegalChunk(BaseModel):
    """A single legally coherent, structure-preserving clause chunk."""

    doc_id: str = Field(..., description="Deterministic unique ID, e.g. gdpr_art33_p1")
    citation_label: str = Field(..., description="Canonical citation, e.g. GDPR Art. 33 §1")
    regulation: RegulationShortName
    regulation_code: RegulationCode
    celex: str
    chapter: str = ""
    section: str = ""
    article_num: str
    article_title: str = ""
    paragraph: str = Field(..., description="Paragraph number ('1', '2', ...) or 'full'")
    text: str = Field(..., description="Clean normative clause text")
    context_text: str = Field(
        ..., description="Hierarchy-prefixed text used for BM25 and dense indexing"
    )
    char_count: int
    url: str


class RetrievalScores(BaseModel):
    """Per-stage score and rank telemetry for transparency and UI breakdown."""

    bm25_score: float | None = None
    bm25_rank: int | None = None
    dense_score: float | None = None
    dense_rank: int | None = None
    rrf_score: float | None = None
    rrf_rank: int | None = None
    rerank_score: float | None = None
    rerank_rank: int | None = None
    final_score: float = 0.0


class RetrievalHit(BaseModel):
    """A retrieved legal chunk paired with its multi-stage scoring breakdown."""

    chunk: LegalChunk
    scores: RetrievalScores


class StageTimingsMs(BaseModel):
    """Wall-clock latency breakdown in milliseconds."""

    bm25_ms: float = 0.0
    dense_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    generation_ms: float = 0.0
    verification_ms: float = 0.0
    total_ms: float = 0.0


class ClaimVerdict(BaseModel):
    """Sentence-level NLI faithfulness verdict linked to its cited clause(s)."""

    sentence: str
    citations: list[str] = Field(default_factory=list)
    matched_doc_ids: list[str] = Field(default_factory=list)
    entailment_score: float = 0.0
    contradiction_score: float = 0.0
    neutral_score: float = 0.0
    verdict: Literal["supported", "unsupported", "contradicted", "uncited"] = "unsupported"


class VerificationReport(BaseModel):
    """Aggregate faithfulness & citation precision metrics for a generated answer."""

    faithfulness_score: float = Field(..., ge=0.0, le=1.0)
    citation_precision: float = Field(..., ge=0.0, le=1.0)
    supported_claims: int = 0
    total_claims: int = 0
    invalid_citations: list[str] = Field(default_factory=list)
    claim_verdicts: list[ClaimVerdict] = Field(default_factory=list)


class QueryResponse(BaseModel):
    """Full end-to-end Vellum API response."""

    query: str
    mode: RetrievalMode = "hybrid_rerank"
    regulation_filter: list[RegulationCode] | None = None
    abstained: bool = False
    abstention_reason: str | None = None
    answer: str
    citations: list[str] = Field(default_factory=list)
    provider: str = "extractive"
    hits: list[RetrievalHit] = Field(default_factory=list)
    verification: VerificationReport | None = None
    timings_ms: StageTimingsMs = Field(default_factory=StageTimingsMs)
