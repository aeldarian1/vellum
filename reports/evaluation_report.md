# Vellum — Hybrid RAG & Citation Verification Ablation Report

- **Generated (UTC):** `2026-11-30T10:47:05.619275+00:00`
- **Corpus:** 1,530 structure-aware EUR-Lex clauses across EU AI Act (113 arts), GDPR (99 arts), and NIS2 (46 arts)
- **Golden Dataset:** 84 queries (66 answerable + 18 deliberately unanswerable)
- **Hardware:** `NVIDIA GeForce RTX 3060 Laptop GPU` | Embedding: `BAAI/bge-m3` | Reranker: `BAAI/bge-reranker-v2-m3` | NLI: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`
- **Methodology:** Retrieval metrics (`Recall@5`, `Recall@10`, `MRR`, `NDCG@10`) are computed over deduplicated canonical `(regulation, article_num)` rankings so multi-paragraph articles never inflate top-K scores. `Faithfulness` and `Citation Precision` are verified per sentence via CUDA DeBERTa-v3 NLI entailment against cited clauses.

## 1. End-to-End 4-Way Ablation Summary

| Pipeline Variant | Recall@5 | Recall@10 | MRR | NDCG@10 | Faithfulness | Citation Prec. | Abstention Acc. | Unans. Reject | p95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25-only | 0.955 | 0.955 | 0.907 | 0.919 | 0.974 | 0.974 | 0.762 | 0.000 | 36.6 |
| Dense-only (bge-m3) | 1.000 | 1.000 | 0.982 | 0.981 | 0.954 | 0.954 | 0.929 | 0.722 | 49.2 |
| Hybrid (BM25 + Dense RRF) | 1.000 | 1.000 | 0.958 | 0.968 | 0.955 | 0.955 | 0.798 | 0.056 | 55.0 |
| **Hybrid + Reranker (Vellum)** | **1.000** | **1.000** | **0.970** | **0.979** | **0.955** | **0.955** | **1.000** | **1.000** | **402.2** |

## 2. MRR Breakdown by Query Slice

| Pipeline Variant | EU AI Act | GDPR | NIS2 | Cross-Lingual (HR→EN) | Cross-Regulation |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BM25-only | 0.977 | 0.886 | 1.000 | 0.333 | 0.750 |
| Dense-only (bge-m3) | 1.000 | 0.970 | 0.969 | 1.000 | 1.000 |
| Hybrid (BM25 + Dense RRF) | 1.000 | 0.898 | 1.000 | 0.875 | 1.000 |
| **Hybrid + Reranker (Vellum)** | 1.000 | 0.977 | 0.938 | **1.000** | 0.750 |

## 3. Mean Per-Stage Latency Breakdown (ms)

| Pipeline Variant | BM25 | Dense (bge-m3) | RRF Fusion | Cross-Encoder Rerank | Generation | NLI Verify | p50 Total | p95 Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25-only | 4.2 | 0.0 | 0.00 | 0.0 | 0.46 | 20.1 | 23.0 | 36.6 |
| Dense-only (bge-m3) | 0.0 | 16.3 | 0.00 | 0.0 | 0.51 | 18.3 | 35.8 | 49.2 |
| Hybrid (BM25 + Dense RRF) | 4.5 | 16.7 | 0.10 | 0.0 | 0.59 | 21.5 | 42.6 | 55.0 |
| Hybrid + Reranker (Vellum) | 4.6 | 16.7 | 0.11 | 284.1 | 0.53 | 18.2 | 324.2 | 402.2 |

## 4. Visual Figures

- `reports/figures/ablation_retrieval_metrics.png` — Retrieval quality across all 4 ablation stages
- `reports/figures/ablation_safety_faithfulness.png` — NLI faithfulness, citation precision, and abstention safety
- `reports/figures/category_mrr_heatmap.png` — Per-slice MRR heatmap highlighting cross-lingual HR→EN lift
- `reports/figures/quality_vs_latency.png` — NDCG@10 vs p95 latency Pareto curve and stage timing breakdown
