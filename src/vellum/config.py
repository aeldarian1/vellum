"""Centralized configuration for Vellum."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from vellum.schemas import RegulationMeta

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "index"
EVAL_DIR = DATA_DIR / "eval"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DOCS_DIR = PROJECT_ROOT / "docs"

REGULATIONS: dict[str, RegulationMeta] = {
    "ai_act": RegulationMeta(
        code="ai_act",
        short_name="EU AI Act",
        full_title="Regulation (EU) 2024/1689 (Artificial Intelligence Act)",
        celex="32024R1689",
        oj_ref="OJ L, 2024/1689, 12.7.2024",
        html_url="https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=OJ:L_202401689",
        eli_url="https://eur-lex.europa.eu/eli/reg/2024/1689/oj",
    ),
    "gdpr": RegulationMeta(
        code="gdpr",
        short_name="GDPR",
        full_title="Regulation (EU) 2016/679 (General Data Protection Regulation)",
        celex="32016R0679",
        oj_ref="OJ L 119, 4.5.2016, p. 1–88",
        html_url="https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32016R0679",
        eli_url="https://eur-lex.europa.eu/eli/reg/2016/679/oj",
    ),
    "nis2": RegulationMeta(
        code="nis2",
        short_name="NIS2",
        full_title="Directive (EU) 2022/2555 (NIS2 Directive)",
        celex="32022L2555",
        oj_ref="OJ L 333, 27.12.2022, p. 80–152",
        html_url="https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32022L2555",
        eli_url="https://eur-lex.europa.eu/eli/dir/2022/2555/oj",
    ),
}


@dataclass(frozen=True)
class ModelConfig:
    """Model IDs and runtime settings optimized for 6 GB CUDA GPUs (FP16)."""

    embedding_model: str = field(
        default_factory=lambda: os.getenv("VELLUM_EMBED_MODEL", "BAAI/bge-m3")
    )
    reranker_model: str = field(
        default_factory=lambda: os.getenv("VELLUM_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    )
    nli_model: str = field(
        default_factory=lambda: os.getenv(
            "VELLUM_NLI_MODEL", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
        )
    )
    device: str = field(default_factory=lambda: os.getenv("VELLUM_DEVICE", "auto"))
    use_fp16: bool = True
    embed_batch_size: int = 16
    rerank_batch_size: int = 16
    max_seq_length: int = 512


@dataclass(frozen=True)
class RetrievalConfig:
    """Hyperparameters for the 3-stage hybrid retrieval pipeline."""

    bm25_top_k: int = 40
    dense_top_k: int = 40
    rrf_k: int = 60
    rrf_top_k: int = 25
    rerank_top_n: int = 6
    abstention_rerank_threshold: float = 0.25
    abstention_dense_threshold: float = 0.52
    abstention_bm25_threshold: float = 3.5
    min_entailment_score: float = 0.50


@dataclass(frozen=True)
class LLMConfig:
    """Model-agnostic LLM configuration with deterministic extractive fallback."""

    provider: str = field(default_factory=lambda: os.getenv("VELLUM_LLM_PROVIDER", "extractive"))
    model: str = field(default_factory=lambda: os.getenv("VELLUM_LLM_MODEL", "qwen2.5:7b-instruct"))
    base_url: str = field(
        default_factory=lambda: os.getenv("VELLUM_LLM_BASE_URL", "http://localhost:11434/v1")
    )
    api_key: str = field(default_factory=lambda: os.getenv("VELLUM_LLM_API_KEY", ""))
    temperature: float = 0.0
    max_tokens: int = 700
    timeout_seconds: float = 60.0


@dataclass(frozen=True)
class VellumConfig:
    """Top-level configuration bundle."""

    raw_dir: Path = RAW_DATA_DIR
    processed_dir: Path = PROCESSED_DATA_DIR
    index_dir: Path = INDEX_DIR
    eval_dir: Path = EVAL_DIR
    reports_dir: Path = REPORTS_DIR
    figures_dir: Path = FIGURES_DIR
    docs_dir: Path = DOCS_DIR
    models: ModelConfig = field(default_factory=ModelConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)

    @property
    def chunks_path(self) -> Path:
        return self.processed_dir / "chunks.jsonl"

    @property
    def corpus_stats_path(self) -> Path:
        return self.processed_dir / "corpus_stats.json"


DEFAULT_CONFIG = VellumConfig()
