# Vellum

**Production Hybrid RAG, Citation Verification & Evaluation Engine for European Tech Regulation**

[![Live Interactive Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-4F46E5?logo=githubpages&logoColor=white)](https://aeldarian1.github.io/vellum/)
[![Vellum CI](https://github.com/aeldarian1/vellum/actions/workflows/ci.yml/badge.svg)](https://github.com/aeldarian1/vellum/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%20FP16-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Zero Frameworks](https://img.shields.io/badge/RAG%20Stack-Pure%20Python%20(No%20LangChain)-4338CA)](#architecture)
[![FastAPI](https://img.shields.io/badge/Studio-FastAPI%20%2B%20Clause%20Inspector-009688?logo=fastapi&logoColor=white)](#web-studio--static-github-pages-demo)
[![License: MIT](https://img.shields.io/badge/License-MIT-047857)](pyproject.toml)

> **[Try the Live Interactive Demo → https://aeldarian1.github.io/vellum/](https://aeldarian1.github.io/vellum/)**

**Vellum** is an end-to-end, zero-framework AI/ML regulatory compliance system built in pure modular Python (no LangChain, no LlamaIndex) covering three cornerstone European Union digital statutes:

- **EU AI Act** — Regulation (EU) 2024/1689 (`32024R1689`, 113 articles)
- **GDPR** — Regulation (EU) 2016/679 (`32016R0679`, 99 articles)
- **NIS2 Directive** — Directive (EU) 2022/2555 (`32022L2555`, 46 articles)

It pairs **structure-aware EUR-Lex parsing** with a **3-stage Hybrid Retrieval pipeline (BM25 + `BAAI/bge-m3` + RRF + `BAAI/bge-reranker-v2-m3`)**, **mandatory inline statutory citations**, **sentence-level NLI faithfulness verification (`DeBERTa-v3`)**, and a **strict abstention gate**—engineered to run all three neural models simultaneously in **2.54 GB VRAM (FP16)** on a single consumer **NVIDIA RTX 3060 (6 GB)**.

---

## Studio Preview

**Split-Pane Compliance Q&A Studio & Highlighted Clause Inspector** (live RTX 3060 CUDA query — `100% NLI Faithfulness`, `356 ms` total latency):

![Vellum Split-Pane Q&A Studio and Clause Inspector](reports/figures/studio_qa.png)

**Evaluation & 4-Way Ablation Dashboard** (84-query compliance & adversarial trap benchmark):

![Vellum Evaluation and Ablation Dashboard](reports/figures/studio_dashboard.png)

---

## Key Highlights

- **100% Statutory Coverage via Legal-Aware Parsing:** Parses official EU Publications Office Cellar XHTML into **1,530 legally coherent clauses** across all **258 / 258 articles**, preserving *Regulation → Chapter → Section → Article → Paragraph / Sub-point* hierarchy and deep EUR-Lex links (`#art_...`).
- **3-Stage Multilingual Hybrid Retrieval:** Combines a legal-aware BM25 tokenizer (`article_50`, `72_hour`, `annex_iii`) with `BAAI/bge-m3` (1024-dim dense vectors in FAISS/NumPy + optional PostgreSQL `pgvector`), Reciprocal Rank Fusion (`k=60`), and `BAAI/bge-reranker-v2-m3` cross-encoder reranking—supporting both **English** and **Croatian (HR→EN cross-lingual)** queries.
- **Zero-Hallucination Safety & NLI Auditing:** Every factual claim is verified per sentence against its cited EUR-Lex clause via `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, achieving **100% Abstention Accuracy (84/84)** and **100% rejection (18/18)** across near-domain legal traps (US HIPAA, CCPA, EU DORA, DMA, DSA, MiCA, CRA, SEC, UK Online Safety Act) and out-of-domain queries.
- **Model-Agnostic Generation:** Includes a deterministic zero-key grounded extractive synthesizer out of the box plus a zero-SDK HTTP client for local **Ollama** (`qwen2.5:7b-instruct`) or any OpenAI-compatible API.
- **Interactive Studio & Static GitHub Pages Demo:** Split-pane FastAPI Web Studio with clickable citations, full-article **Clause Inspector**, multi-stage score telemetry, **Evaluation & Ablation Dashboard**, and a self-contained static demo in [`docs/`](docs/index.html).

---

## Architecture

```mermaid
flowchart TD
    A["Official EUR-Lex / EU Cellar XHTML<br/>(EU AI Act 2024/1689 · GDPR 2016/679 · NIS2 2022/2555)"] --> B["Legal-Aware Hierarchical Parser<br/>Regulation → Chapter → Section → Article → Paragraph<br/>(258 Articles · 1,530 Structured Clauses)"]
    B --> C1["Sparse Index: BM25Okapi<br/>Legal Tokenizer (article_50, 72_hour, annex_iii)"]
    B --> C2["Dense Index: BAAI/bge-m3 (FP16 CUDA)<br/>FAISS IndexFlatIP / NumPy · Optional pgvector"]
    C1 --> D["Reciprocal Rank Fusion (RRF, k=60)<br/>Full Per-Source Rank & Score Provenance"]
    C2 --> D
    D --> E["Cross-Encoder Reranker (FP16 CUDA)<br/>BAAI/bge-reranker-v2-m3 (Sigmoid Calibrated)"]
    E --> F{"Strict Abstention Gate<br/>(Threshold + Evidence Check)"}
    F -- "Insufficient Evidence" --> G1["Insufficient evidence in the regulatory corpus."]
    F -- "Grounded Evidence" --> G2["Model-Agnostic Grounded Generator<br/>Extractive Fallback | Ollama | OpenAI-Compatible<br/>Mandatory Inline Citations [GDPR Art. 33 §1]"]
    G2 --> H["Sentence-Level NLI Faithfulness Verifier<br/>DeBERTa-v3-base-mnli-fever-anli (FP16 CUDA)"]
    H --> I["FastAPI Split-Pane Studio + Clause Inspector<br/>+ 4-Way Ablation Dashboard + Static docs/ Demo"]
```

### Local 6 GB GPU Memory Budget (`NVIDIA GeForce RTX 3060 Laptop GPU`)

| Component | Model | Precision | Measured VRAM (Combined) | Mean Latency / Query |
| :--- | :--- | :---: | :---: | :---: |
| Dense Multilingual Encoder | `BAAI/bge-m3` | FP16 (CUDA) | ~1.12 GB | 16.7 ms |
| Cross-Encoder Reranker | `BAAI/bge-reranker-v2-m3` | FP16 (CUDA) | ~1.06 GB | 284.1 ms (25 pairs) |
| NLI Faithfulness Verifier | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | FP16 (CUDA) | ~0.36 GB | 18.2 ms |
| **Total Simultaneous Footprint** | **All 3 Neural Models Loaded** | **FP16** | **2.54 GB / 6.0 GB** | **324 ms p50 / 402 ms p95** |

---

## Corpus Summary

Parsed deterministically from official EUR-Lex Cellar XHTML (`scripts/ingest.py`):

| Regulation | CELEX | Articles Covered | Chapters | Sections | Structured Clauses | Median / p95 Length |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **EU AI Act** | `32024R1689` | 113 / 113 (100%) | 13 | 16 | 697 | 374 / 1,047 chars |
| **GDPR** | `32016R0679` | 99 / 99 (100%) | 11 | 15 | 511 | 333 / 947 chars |
| **NIS2 Directive** | `32022L2555` | 46 / 46 (100%) | 9 | 0 | 322 | 300 / 1,077 chars |
| **Total Corpus** | — | **258 / 258 (100%)** | **33** | **31** | **1,530** | **346 / 1,026 chars** |

---

## 4-Way Ablation Benchmark

Evaluated on **84 curated compliance queries** ([`data/eval/golden_dataset.jsonl`](data/eval/golden_dataset.jsonl)): **66 answerable** (22 EU AI Act, 22 GDPR, 16 NIS2, 4 Croatian cross-lingual HR→EN, 2 cross-regulation multi-act) + **18 deliberately unanswerable** (10 near-domain legal traps + 8 out-of-domain queries). Retrieval metrics are deduplicated at the canonical `(regulation, article_num)` level.

| Pipeline Variant | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | NLI Faithfulness | Citation Prec. | Abstention Acc. | Unans. Reject (n=18) | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BM25-only` | 0.955 | 0.955 | 0.907 | 0.919 | 0.974 | 0.974 | 0.762 | 0.000 | 36.6 ms |
| `Dense-only (bge-m3)` | 1.000 | 1.000 | 0.982 | 0.981 | 0.954 | 0.954 | 0.929 | 0.722 | 49.2 ms |
| `Hybrid (BM25 + Dense RRF)` | 1.000 | 1.000 | 0.958 | 0.968 | 0.955 | 0.955 | 0.798 | 0.056 | 55.0 ms |
| **`Hybrid + Reranker (Vellum)`** | **1.000** | **1.000** | **0.970** | **0.979** | **0.955** | **0.955** | **1.000** | **1.000** | **402.2 ms** |

### MRR@10 by Regulatory Slice & Cross-Lingual (HR→EN)

| Pipeline Variant | EU AI Act (n=22) | GDPR (n=22) | NIS2 (n=16) | Cross-Lingual HR→EN (n=4) | Cross-Regulation (n=2) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BM25-only` | 0.977 | 0.886 | 1.000 | 0.333 | 0.750 |
| `Dense-only (bge-m3)` | 1.000 | 0.970 | 0.969 | 1.000 | 1.000 |
| `Hybrid (BM25 + Dense RRF)` | 1.000 | 0.898 | 1.000 | 0.875 | 1.000 |
| **`Hybrid + Reranker (Vellum)`** | **1.000** | **0.977** | **0.938** | **1.000** | **0.750** |

### Publication Figures

![Retrieval Ablation](reports/figures/ablation_retrieval_metrics.png)
![Hallucination Prevention & Abstention](reports/figures/ablation_safety_faithfulness.png)
![Category MRR Heatmap](reports/figures/category_mrr_heatmap.png)
![Quality vs Latency Trade-off](reports/figures/quality_vs_latency.png)

Full quantitative breakdown: [`reports/evaluation_report.md`](reports/evaluation_report.md) and [`reports/ablation_results.json`](reports/ablation_results.json).

### Error Analysis & Engineering Trade-offs

A rigorous look at failure modes explains why Vellum defaults to **`Hybrid + Cross-Encoder Reranker`** despite the ~350 ms latency delta over bi-encoder retrieval:

1. **Bi-Encoder Cosine Concentration vs. Cross-Encoder Safety (`+27.8 pp` Unanswerable Rejection):**
   `Dense-only (bge-m3)` achieved high MRR (`0.982`) on answerable queries, yet **failed to abstain on 5 of 18 unanswerable traps**—including EU Digital Markets Act (`unans_04`, cosine `0.535`), EU Digital Services Act (`unans_05`, `0.532`), US SEC Form 8-K (`unans_08`, `0.543`), EU Copyright Directive Art. 17 (`unans_10`, `0.535`), and ISO 9001 (`unans_15`, `0.538`). Shared regulatory vocabulary causes bi-encoder scores to cluster tightly around `0.53–0.55`. Full query-clause cross-attention in `BAAI/bge-reranker-v2-m3` detects the statute mismatch and collapses those exact 5 traps by **20×–350×** (`0.0015–0.0338` vs. `0.94–0.99` on valid queries), yielding **100% Abstention Accuracy (84/84)** with zero false refusals.
2. **Sibling-Article Swaps Explain All 4 Non-Rank-1 Cases (`Recall@5 = 1.000`):**
   Zero ground-truth articles were missed in top-5. The only 4/66 queries where `Hybrid + Reranker` placed the target article at rank `#2` instead of `#1` were near-verbatim sibling statutes: `gdpr_07` (Art. 13 collection notice vs. Art. 15 right of access—where reranking still beat dense rank `#3`), `nis2_14` (Art. 33 *important* vs. Art. 32 *essential* entity supervision), and `nis2_16` / `xreg_01` (Art. 31 general supervision cross-referencing Art. 35 personal data breach cooperation).
3. **Conservative NLI Verification (`0.955` Faithfulness):**
   On 8/66 queries where long statutory enumerations (`> 420` chars) were condensed at semicolon boundaries or referenced external paragraphs (`"referred to in paragraph 1"`), `DeBERTa-v3` conservatively scored entailment below `0.50` (`neutral`) rather than rubber-stamping—confirming the NLI verifier acts as a genuine strict faithfulness critic.

---

## Docker Deployment (with Optional `pgvector`)

```bash
# Run Vellum Web Studio in Docker (http://localhost:8000)
docker compose up --build

# Or start with an accompanying PostgreSQL 16 + pgvector database container
docker compose --profile pgvector up --build
```

---

## Quickstart

### 1. Environment Setup (Python 3.11 + CUDA)

```powershell
# Create isolated Python 3.11 environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install PyTorch with CUDA 12.4 (or omit --index-url for CPU-only)
pip install torch --index-url https://download.pytorch.org/whl/cu124

# Install Vellum and dev tools
pip install -e ".[dev]"
```

### 2. Ingest Official EUR-Lex Texts & Build Indexes

```powershell
# Download & parse EU AI Act, GDPR, and NIS2 into data/processed/chunks.jsonl
python scripts/ingest.py

# Build BM25 sparse index + BAAI/bge-m3 FAISS/NumPy index on CUDA (~16s on RTX 3060)
python scripts/build_index.py
```

### 3. Run CLI Queries, Ablation Benchmark, or Web Studio

```powershell
# Single-shot retrieval inspection (English or Croatian)
python scripts/query_cli.py "U kojem roku treba prijaviti ozbiljan kibernetički incident CSIRT-u prema NIS2 direktivi?"

# Execute full 4-way ablation benchmark & regenerate 300 DPI figures
python scripts/run_eval.py

# Launch FastAPI Split-Pane Web Studio (http://127.0.0.1:8000)
uvicorn app.main:app --reload
```

---

## Optional Production Extensions

### Local Ollama or OpenAI-Compatible LLM Backend

By default, Vellum uses `ExtractiveGroundedLLM` so every demo, benchmark, and CI check works deterministically with **zero API keys**. To plug in local **Ollama** (e.g. `qwen2.5:7b-instruct`) or any OpenAI-compatible endpoint:

```powershell
$env:VELLUM_LLM_PROVIDER = "ollama"
$env:VELLUM_LLM_MODEL = "qwen2.5:7b-instruct"
$env:VELLUM_LLM_BASE_URL = "http://localhost:11434/v1"
uvicorn app.main:app --reload
```

### PostgreSQL `pgvector` Adapter

Vellum abstracts dense retrieval behind a `VectorStore` protocol (`src/vellum/retrieval/vector_store.py`). Install optional PostgreSQL extras (`pip install -e ".[pgvector]"`) and instantiate `PgVectorStore(dsn="postgresql://user:pass@localhost:5432/vellum")` with automatic HNSW cosine indexing and regulation filtering.

---

## Web Studio & Static GitHub Pages Demo

- **Live FastAPI Studio (`app/`):** Split-pane Q&A with clickable inline citations (`[GDPR Art. 33 §1]`), per-sentence DeBERTa-v3 NLI audit, BM25/Dense/RRF/Reranker score cards, full-article **Clause Inspector** with EUR-Lex links, and **Evaluation & Ablation Dashboard**.
- **Static GitHub Pages Live Demo (`docs/`):** Regenerate anytime via `python scripts/build_static_demo.py`. Enable GitHub Pages in repository **Settings → Pages → Deploy from `main` branch → `/docs`** for an instant zero-install interactive showcase.

---

## Repository Layout

```text
Vellum/
├── src/vellum/
│   ├── config.py                  # Paths, EUR-Lex registry, RTX 3060 FP16 & threshold settings
│   ├── schemas.py                 # Pydantic v2 models across ingestion, retrieval, NLI & API
│   ├── ingestion/
│   │   ├── downloader.py          # EU Cellar XHTML fetcher + SHA-256 provenance manifest
│   │   └── parser.py              # Structure-aware hierarchical EUR-Lex XML/HTML parser
│   ├── retrieval/
│   │   ├── bm25.py                # Legal-aware tokenizer + BM25Okapi sparse retriever
│   │   ├── dense.py               # CUDA FP16 BAAI/bge-m3 multilingual embedder
│   │   ├── vector_store.py        # VectorStore protocol: FAISS/NumPy + PostgreSQL pgvector
│   │   ├── fusion.py              # Reciprocal Rank Fusion (RRF) with rank/score provenance
│   │   ├── reranker.py            # CUDA FP16 BAAI/bge-reranker-v2-m3 cross-encoder
│   │   └── pipeline.py            # 3-stage HybridRetriever + per-stage latency telemetry
│   ├── generation/
│   │   ├── llm.py                 # ExtractiveGroundedLLM + Ollama/OpenAI-compatible client
│   │   ├── verifier.py            # CUDA FP16 DeBERTa-v3 sentence-level NLI citation verifier
│   │   └── generator.py           # VellumEngine + 2-layer strict abstention gate
│   └── evaluation/
│       ├── dataset.py             # Golden dataset schema + corpus cross-validator
│       ├── metrics.py             # Recall@K, MRR, NDCG@10, p95 latency
│       ├── benchmark.py           # 4-way ablation runner & Markdown/JSON report exporter
│       └── plots.py               # 300 DPI Matplotlib/Seaborn publication figures
├── app/                           # FastAPI Web Studio backend & split-pane HTML/CSS/JS UI
├── scripts/                       # CLI runners (ingest, build_index, query_cli, run_eval, build_static_demo)
├── data/                          # EUR-Lex manifest, parsed chunks.jsonl, golden_dataset.jsonl
├── reports/                       # Ablation JSON, evaluation_report.md, 300 DPI figures/
├── docs/                          # Self-contained static GitHub Pages Live Demo
├── tests/                         # Fast CPU-safe unit & FastAPI integration tests
└── .github/workflows/ci.yml       # Automated Ruff lint + Pytest CI
```

---

## Testing & CI

All unit and FastAPI tests are CPU-safe and run automatically via GitHub Actions:

```powershell
ruff check src app scripts tests
pytest -v --cov=vellum
```
