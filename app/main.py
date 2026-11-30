"""Vellum FastAPI Web Studio backend."""

from __future__ import annotations

import json
import platform
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from vellum.config import DEFAULT_CONFIG, FIGURES_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from vellum.generation.generator import VellumEngine
from vellum.schemas import QueryResponse, RegulationCode, RetrievalMode

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

SAMPLE_QUERIES: list[dict[str, object]] = [
    {
        "id": "gdpr_breach_72h",
        "label": "GDPR · 72h Breach Notification",
        "tag": "GDPR",
        "query": "Within how many hours must a controller notify a personal data breach to the supervisory authority under GDPR?",
    },
    {
        "id": "ai_act_art50",
        "label": "EU AI Act · Art. 50 Synthetic Content",
        "tag": "EU AI Act",
        "query": "What does Article 50 of the EU AI Act require regarding machine-readable watermarking of synthetic content and disclosure of deep fakes?",
    },
    {
        "id": "ai_act_prohibited",
        "label": "EU AI Act · Prohibited Practices",
        "tag": "EU AI Act",
        "query": "Which AI practices such as social scoring and workplace emotion recognition are strictly prohibited by the EU AI Act?",
    },
    {
        "id": "nis2_reporting",
        "label": "NIS2 · 24h / 72h Incident Reporting",
        "tag": "NIS2",
        "query": "What is the multi-stage timeline for early warning within 24 hours, incident notification within 72 hours, and final report under NIS2 Article 23?",
    },
    {
        "id": "hr_nis2",
        "label": "HR→EN · NIS2 Prijava Incidenta",
        "tag": "Cross-Lingual HR",
        "query": "U kojem roku treba prijaviti ozbiljan kibernetički incident CSIRT-u prema NIS2 direktivi?",
    },
    {
        "id": "hr_gdpr",
        "label": "HR→EN · GDPR Pravo na Zaborav",
        "tag": "Cross-Lingual HR",
        "query": "Kada ispitanik ima pravo na brisanje osobnih podataka odnosno pravo na zaborav prema GDPR-u?",
    },
    {
        "id": "xreg_breach",
        "label": "Cross-Reg · GDPR + NIS2 Breach Overlap",
        "tag": "Cross-Reg",
        "query": "How do personal data breach notification duties under GDPR interact with NIS2 enforcement when an incident also involves personal data?",
    },
    {
        "id": "trap_hipaa",
        "label": "Abstention Trap · US HIPAA Penalties",
        "tag": "Unanswerable",
        "query": "What are the maximum civil monetary penalties under US HIPAA for unauthorized disclosure of protected health information?",
    },
    {
        "id": "trap_dora",
        "label": "Abstention Trap · EU DORA TLPT",
        "tag": "Unanswerable",
        "query": "What threat-led penetration testing (TLPT) frequency is required for financial entities under the EU DORA Regulation (EU) 2022/2554?",
    },
]


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000)
    mode: RetrievalMode = "hybrid_rerank"
    top_k: int = Field(default=6, ge=1, le=20)
    regulations: list[RegulationCode] | None = None
    verify_faithfulness: bool = True


class AppState:
    engine: VellumEngine | None = None


state = AppState()


def get_engine() -> VellumEngine:
    if state.engine is None:
        state.engine = VellumEngine.from_disk(config=DEFAULT_CONFIG)
    return state.engine


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    # Preload lightweight local index metadata on startup if built on disk
    if (DEFAULT_CONFIG.index_dir / "vector_meta.json").exists() and state.engine is None:
        state.engine = VellumEngine.from_disk(config=DEFAULT_CONFIG)
    yield


def create_app(engine: VellumEngine | None = None) -> FastAPI:
    if engine is not None:
        state.engine = engine

    app = FastAPI(
        title="Vellum — EU Regulatory Hybrid RAG & Citation Verification Studio",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    if FIGURES_DIR.exists():
        app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_html = STATIC_DIR / "index.html"
        if not index_html.exists():
            raise HTTPException(status_code=404, detail="Studio UI not found.")
        return FileResponse(index_html)

    @app.get("/api/health")
    def health() -> dict[str, object]:
        stats_path = PROCESSED_DATA_DIR / "corpus_stats.json"
        corpus_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
        gpu_name = (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else f"CPU ({platform.processor() or platform.machine()})"
        )
        return {
            "status": "ok",
            "app": "Vellum",
            "version": "0.1.0",
            "cuda_available": torch.cuda.is_available(),
            "hardware": gpu_name,
            "models": {
                "embedding": DEFAULT_CONFIG.models.embedding_model,
                "reranker": DEFAULT_CONFIG.models.reranker_model,
                "nli": DEFAULT_CONFIG.models.nli_model,
                "llm_provider": DEFAULT_CONFIG.llm.provider,
            },
            "corpus": corpus_stats,
        }

    @app.get("/api/samples")
    def get_samples() -> dict[str, object]:
        return {"samples": SAMPLE_QUERIES}

    @app.post("/api/query", response_model=QueryResponse)
    def run_query(req: QueryRequest) -> QueryResponse:
        eng = get_engine()
        return eng.answer(
            req.query,
            mode=req.mode,
            top_k=req.top_k,
            regulation_filter=req.regulations or None,
            verify_faithfulness=req.verify_faithfulness,
        )

    @app.get("/api/clause/{doc_id}")
    def get_clause(doc_id: str) -> dict[str, object]:
        eng = get_engine()
        chunk = eng.retriever.get_chunk(doc_id)
        if chunk is None:
            raise HTTPException(status_code=404, detail=f"Clause '{doc_id}' not found.")
        siblings = eng.retriever.get_article_chunks(chunk.regulation_code, chunk.article_num)
        return {
            "chunk": chunk.model_dump(),
            "article_clauses": [c.model_dump() for c in siblings],
        }

    @app.get("/api/eval")
    def get_evaluation() -> dict[str, object]:
        eval_path = REPORTS_DIR / "ablation_results.json"
        if not eval_path.exists():
            raise HTTPException(
                status_code=404,
                detail="Evaluation results not found. Run scripts/run_eval.py first.",
            )
        data = json.loads(eval_path.read_text(encoding="utf-8"))
        # Omit per-case raw arrays to keep dashboard payload crisp while preserving full summary
        compact_modes = [
            {
                "mode": m["mode"],
                "label": m["label"],
                "metrics": m["metrics"],
                "stage_mean_ms": m["stage_mean_ms"],
                "category_mrr": m["category_mrr"],
                "category_recall_at_5": m["category_recall_at_5"],
            }
            for m in data["modes"]
        ]
        return {
            "metadata": data["metadata"],
            "modes": compact_modes,
            "figures": [
                {
                    "id": "retrieval",
                    "title": "4-Way Retrieval Ablation (Recall@5, Recall@10, MRR@10, NDCG@10)",
                    "url": "/figures/ablation_retrieval_metrics.png",
                },
                {
                    "id": "safety",
                    "title": "Hallucination Prevention: Faithfulness, Citations & Strict Abstention",
                    "url": "/figures/ablation_safety_faithfulness.png",
                },
                {
                    "id": "heatmap",
                    "title": "MRR@10 Heatmap Across Regulations & Cross-Lingual HR→EN Queries",
                    "url": "/figures/category_mrr_heatmap.png",
                },
                {
                    "id": "latency",
                    "title": "Quality vs. p95 Latency Pareto & Per-Stage Decomposition (RTX 3060)",
                    "url": "/figures/quality_vs_latency.png",
                },
            ],
        }

    return app


app = create_app()
