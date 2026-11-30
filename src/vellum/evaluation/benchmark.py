"""4-way ablation benchmark runner comparing BM25, Dense, Hybrid (RRF), and Hybrid + Reranker (Vellum)."""

from __future__ import annotations

import json
import platform
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import torch

from vellum.config import DEFAULT_CONFIG, REPORTS_DIR, VellumConfig
from vellum.evaluation.dataset import (
    EvalCase,
    load_eval_dataset,
    validate_dataset_against_corpus,
)
from vellum.evaluation.metrics import (
    extract_ranked_article_keys,
    ndcg_at_k,
    percentile_ms,
    recall_at_k,
    reciprocal_rank,
)
from vellum.generation.generator import VellumEngine
from vellum.schemas import RetrievalMode

ABLATION_MODES: list[tuple[RetrievalMode, str]] = [
    ("bm25", "BM25-only"),
    ("dense", "Dense-only (bge-m3)"),
    ("hybrid", "Hybrid (BM25 + Dense RRF)"),
    ("hybrid_rerank", "Hybrid + Reranker (Vellum)"),
]


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def evaluate_mode(
    engine: VellumEngine,
    cases: list[EvalCase],
    mode: RetrievalMode,
    display_name: str,
    eval_top_k: int = 18,
    verify_nli: bool = True,
) -> dict[str, object]:
    """Run all golden cases under a single retrieval mode and aggregate IR, safety, and latency metrics."""
    recall5_list: list[float] = []
    recall10_list: list[float] = []
    mrr_list: list[float] = []
    ndcg10_list: list[float] = []

    faithfulness_list: list[float] = []
    citation_prec_list: list[float] = []
    total_latencies: list[float] = []
    retrieval_latencies: list[float] = []

    stage_totals: dict[str, list[float]] = defaultdict(list)
    by_category_mrr: dict[str, list[float]] = defaultdict(list)
    by_category_r5: dict[str, list[float]] = defaultdict(list)

    answerable_total = 0
    answerable_answered = 0
    unanswerable_total = 0
    unanswerable_abstained = 0
    near_domain_total = 0
    near_domain_abstained = 0

    case_records: list[dict[str, object]] = []

    # Warmup on first query so GPU kernels / JIT caches don't skew latency metrics
    if cases:
        engine.answer(cases[0].query, mode=mode, top_k=eval_top_k, verify_faithfulness=verify_nli)

    for case in cases:
        resp = engine.answer(
            case.query,
            mode=mode,
            top_k=eval_top_k,
            verify_faithfulness=verify_nli,
        )
        t = resp.timings_ms
        ret_ms = t.bm25_ms + t.dense_ms + t.fusion_ms + t.rerank_ms
        total_latencies.append(t.total_ms)
        retrieval_latencies.append(ret_ms)

        stage_totals["bm25_ms"].append(t.bm25_ms)
        stage_totals["dense_ms"].append(t.dense_ms)
        stage_totals["fusion_ms"].append(t.fusion_ms)
        stage_totals["rerank_ms"].append(t.rerank_ms)
        stage_totals["generation_ms"].append(t.generation_ms)
        stage_totals["verification_ms"].append(t.verification_ms)

        ranked_articles = extract_ranked_article_keys(resp.hits)
        relevant_set = set(case.relevant_articles)

        r5 = r10 = mrr = ndcg10 = None
        if case.answerable:
            answerable_total += 1
            if not resp.abstained:
                answerable_answered += 1
            r5 = recall_at_k(ranked_articles, relevant_set, k=5)
            r10 = recall_at_k(ranked_articles, relevant_set, k=10)
            mrr = reciprocal_rank(ranked_articles, relevant_set, k=10)
            ndcg10 = ndcg_at_k(ranked_articles, relevant_set, k=10)

            recall5_list.append(r5)
            recall10_list.append(r10)
            mrr_list.append(mrr)
            ndcg10_list.append(ndcg10)
            by_category_mrr[case.category].append(mrr)
            by_category_r5[case.category].append(r5)

            if not resp.abstained and resp.verification is not None:
                faithfulness_list.append(resp.verification.faithfulness_score)
                citation_prec_list.append(resp.verification.citation_precision)
        else:
            unanswerable_total += 1
            if resp.abstained:
                unanswerable_abstained += 1
            if case.category == "unanswerable_near_domain":
                near_domain_total += 1
                if resp.abstained:
                    near_domain_abstained += 1

        case_records.append(
            {
                "id": case.id,
                "category": case.category,
                "language": case.language,
                "answerable": case.answerable,
                "abstained": resp.abstained,
                "top_articles": ranked_articles[:5],
                "relevant_articles": case.relevant_articles,
                "top_final_score": resp.hits[0].scores.final_score if resp.hits else None,
                "recall_at_5": round(r5, 4) if r5 is not None else None,
                "mrr": round(mrr, 4) if mrr is not None else None,
                "ndcg_at_10": round(ndcg10, 4) if ndcg10 is not None else None,
                "faithfulness": (
                    resp.verification.faithfulness_score if resp.verification is not None else None
                ),
                "citation_precision": (
                    resp.verification.citation_precision if resp.verification is not None else None
                ),
                "total_ms": round(t.total_ms, 2),
            }
        )

    total_cases = answerable_total + unanswerable_total
    correct_decisions = answerable_answered + unanswerable_abstained

    return {
        "mode": mode,
        "label": display_name,
        "metrics": {
            "recall_at_5": round(_mean(recall5_list), 4),
            "recall_at_10": round(_mean(recall10_list), 4),
            "mrr": round(_mean(mrr_list), 4),
            "ndcg_at_10": round(_mean(ndcg10_list), 4),
            "faithfulness": round(_mean(faithfulness_list), 4),
            "citation_precision": round(_mean(citation_prec_list), 4),
            "abstention_accuracy": round(correct_decisions / total_cases, 4) if total_cases else 0.0,
            "unanswerable_rejection_rate": (
                round(unanswerable_abstained / unanswerable_total, 4) if unanswerable_total else 0.0
            ),
            "near_domain_rejection_rate": (
                round(near_domain_abstained / near_domain_total, 4) if near_domain_total else 0.0
            ),
            "answerable_coverage": (
                round(answerable_answered / answerable_total, 4) if answerable_total else 0.0
            ),
            "latency_p50_ms": round(percentile_ms(total_latencies, 50.0), 2),
            "latency_p95_ms": round(percentile_ms(total_latencies, 95.0), 2),
            "retrieval_p95_ms": round(percentile_ms(retrieval_latencies, 95.0), 2),
        },
        "stage_mean_ms": {k: round(_mean(v), 2) for k, v in stage_totals.items()},
        "category_mrr": {k: round(_mean(v), 4) for k, v in sorted(by_category_mrr.items())},
        "category_recall_at_5": {k: round(_mean(v), 4) for k, v in sorted(by_category_r5.items())},
        "cases": case_records,
    }


def render_markdown_report(results: dict[str, object]) -> str:
    """Render a clean English publication-grade Markdown evaluation report."""
    meta = results["metadata"]
    modes = results["modes"]

    lines = [
        "# Vellum — Hybrid RAG & Citation Verification Ablation Report",
        "",
        f"- **Generated (UTC):** `{meta['generated_at_utc']}`",
        f"- **Corpus:** {meta['corpus_chunks']:,} structure-aware EUR-Lex clauses across EU AI Act (113 arts), GDPR (99 arts), and NIS2 (46 arts)",
        f"- **Golden Dataset:** {meta['total_cases']} queries ({meta['answerable_cases']} answerable + {meta['unanswerable_cases']} deliberately unanswerable)",
        f"- **Hardware:** `{meta['hardware']}` | Embedding: `{meta['embedding_model']}` | Reranker: `{meta['reranker_model']}` | NLI: `{meta['nli_model']}`",
        "- **Methodology:** Retrieval metrics (`Recall@5`, `Recall@10`, `MRR`, `NDCG@10`) are computed over deduplicated canonical `(regulation, article_num)` rankings so multi-paragraph articles never inflate top-K scores. `Faithfulness` and `Citation Precision` are verified per sentence via CUDA DeBERTa-v3 NLI entailment against cited clauses.",
        "",
        "## 1. End-to-End 4-Way Ablation Summary",
        "",
        "| Pipeline Variant | Recall@5 | Recall@10 | MRR | NDCG@10 | Faithfulness | Citation Prec. | Abstention Acc. | Unans. Reject | p95 Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for entry in modes:
        m = entry["metrics"]
        bold = "**" if entry["mode"] == "hybrid_rerank" else ""
        lines.append(
            f"| {bold}{entry['label']}{bold} "
            f"| {bold}{m['recall_at_5']:.3f}{bold} "
            f"| {bold}{m['recall_at_10']:.3f}{bold} "
            f"| {bold}{m['mrr']:.3f}{bold} "
            f"| {bold}{m['ndcg_at_10']:.3f}{bold} "
            f"| {bold}{m['faithfulness']:.3f}{bold} "
            f"| {bold}{m['citation_precision']:.3f}{bold} "
            f"| {bold}{m['abstention_accuracy']:.3f}{bold} "
            f"| {bold}{m['unanswerable_rejection_rate']:.3f}{bold} "
            f"| {bold}{m['latency_p95_ms']:.1f}{bold} |"
        )

    lines.extend(
        [
            "",
            "## 2. MRR Breakdown by Query Slice",
            "",
            "| Pipeline Variant | EU AI Act | GDPR | NIS2 | Cross-Lingual (HR→EN) | Cross-Regulation |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for entry in modes:
        cm = entry["category_mrr"]
        bold = "**" if entry["mode"] == "hybrid_rerank" else ""
        lines.append(
            f"| {bold}{entry['label']}{bold} "
            f"| {cm.get('ai_act', 0.0):.3f} "
            f"| {cm.get('gdpr', 0.0):.3f} "
            f"| {cm.get('nis2', 0.0):.3f} "
            f"| {bold}{cm.get('cross_lingual_hr', 0.0):.3f}{bold} "
            f"| {cm.get('cross_regulation', 0.0):.3f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Mean Per-Stage Latency Breakdown (ms)",
            "",
            "| Pipeline Variant | BM25 | Dense (bge-m3) | RRF Fusion | Cross-Encoder Rerank | Generation | NLI Verify | p50 Total | p95 Total |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for entry in modes:
        st = entry["stage_mean_ms"]
        m = entry["metrics"]
        lines.append(
            f"| {entry['label']} "
            f"| {st['bm25_ms']:.1f} "
            f"| {st['dense_ms']:.1f} "
            f"| {st['fusion_ms']:.2f} "
            f"| {st['rerank_ms']:.1f} "
            f"| {st['generation_ms']:.2f} "
            f"| {st['verification_ms']:.1f} "
            f"| {m['latency_p50_ms']:.1f} "
            f"| {m['latency_p95_ms']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Visual Figures",
            "",
            "- `reports/figures/ablation_retrieval_metrics.png` — Retrieval quality across all 4 ablation stages",
            "- `reports/figures/ablation_safety_faithfulness.png` — NLI faithfulness, citation precision, and abstention safety",
            "- `reports/figures/category_mrr_heatmap.png` — Per-slice MRR heatmap highlighting cross-lingual HR→EN lift",
            "- `reports/figures/quality_vs_latency.png` — NDCG@10 vs p95 latency Pareto curve and stage timing breakdown",
            "",
        ]
    )
    return "\n".join(lines)


def run_ablation_benchmark(
    config: VellumConfig = DEFAULT_CONFIG,
    dataset_path: Path | None = None,
    reports_dir: Path = REPORTS_DIR,
    verify_nli: bool = True,
) -> dict[str, object]:
    """Execute the full 4-way ablation benchmark and persist JSON + Markdown reports."""
    engine = VellumEngine.from_disk(config=config)
    cases = load_eval_dataset(dataset_path or (config.eval_dir / "golden_dataset.jsonl"))

    errors = validate_dataset_against_corpus(cases, engine.retriever.chunks)
    if errors:
        raise ValueError("Golden dataset failed corpus validation:\n" + "\n".join(errors))

    mode_results: list[dict[str, object]] = []
    for mode, label in ABLATION_MODES:
        print(f"[Vellum Eval] Running mode='{mode}' ({label}) on {len(cases)} queries...")
        res = evaluate_mode(
            engine=engine,
            cases=cases,
            mode=mode,
            display_name=label,
            verify_nli=verify_nli,
        )
        m = res["metrics"]
        print(
            f"  -> R@5={m['recall_at_5']:.3f} | R@10={m['recall_at_10']:.3f} | "
            f"MRR={m['mrr']:.3f} | NDCG@10={m['ndcg_at_10']:.3f} | "
            f"Faith={m['faithfulness']:.3f} | AbstAcc={m['abstention_accuracy']:.3f} "
            f"(UnansRej={m['unanswerable_rejection_rate']:.3f}) | p95={m['latency_p95_ms']:.1f}ms"
        )
        mode_results.append(res)

    hardware = (
        torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else f"CPU ({platform.processor() or platform.machine()})"
    )

    payload: dict[str, object] = {
        "metadata": {
            "generated_at_utc": datetime.now(tz=UTC).isoformat(),
            "corpus_chunks": len(engine.retriever.chunks),
            "total_cases": len(cases),
            "answerable_cases": sum(1 for c in cases if c.answerable),
            "unanswerable_cases": sum(1 for c in cases if not c.answerable),
            "hardware": hardware,
            "embedding_model": config.models.embedding_model,
            "reranker_model": config.models.reranker_model,
            "nli_model": config.models.nli_model,
            "abstention_rerank_threshold": config.retrieval.abstention_rerank_threshold,
        },
        "modes": mode_results,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "ablation_results.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_path = reports_dir / "evaluation_report.md"
    md_path.write_text(render_markdown_report(payload), encoding="utf-8")
    return payload
