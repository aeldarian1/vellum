"""Build a self-contained static GitHub Pages Live Demo in docs/ with real CUDA inference traces."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.main import SAMPLE_QUERIES, STATIC_DIR  # noqa: E402

from vellum.config import (  # noqa: E402
    DEFAULT_CONFIG,
    DOCS_DIR,
    FIGURES_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
)
from vellum.generation.generator import VellumEngine  # noqa: E402
from vellum.schemas import RetrievalMode  # noqa: E402

MODES: list[RetrievalMode] = ["bm25", "dense", "hybrid", "hybrid_rerank"]


def build_static_demo(docs_dir: Path = DOCS_DIR) -> None:
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "static").mkdir(parents=True, exist_ok=True)
    (docs_dir / "figures").mkdir(parents=True, exist_ok=True)

    print("[Vellum Demo] Loading VellumEngine on local hardware to generate real traces...")
    engine = VellumEngine.from_disk(config=DEFAULT_CONFIG)

    # Warmup GPU models once
    engine.answer(SAMPLE_QUERIES[0]["query"], mode="hybrid_rerank", top_k=6)

    traces: list[dict[str, object]] = []
    referenced_doc_ids: set[str] = set()

    for sample in SAMPLE_QUERIES:
        query = str(sample["query"])
        mode_map: dict[str, object] = {}
        for mode in MODES:
            resp = engine.answer(query, mode=mode, top_k=6, verify_faithfulness=True)
            mode_map[mode] = resp.model_dump()
            for hit in resp.hits:
                referenced_doc_ids.add(hit.chunk.doc_id)
        traces.append({"id": sample["id"], "query": query, "modes": mode_map})
        print(f"  - Precomputed 4 modes for '{sample['label']}'")

    # Bundle full sibling article context for every referenced clause
    clauses_bundle: dict[str, object] = {}
    for doc_id in sorted(referenced_doc_ids):
        chunk = engine.retriever.get_chunk(doc_id)
        if chunk is None:
            continue
        siblings = engine.retriever.get_article_chunks(chunk.regulation_code, chunk.article_num)
        clauses_bundle[doc_id] = {
            "chunk": chunk.model_dump(),
            "article_clauses": [c.model_dump() for c in siblings],
        }

    # Evaluation summary & figures
    eval_raw = json.loads((REPORTS_DIR / "ablation_results.json").read_text(encoding="utf-8"))
    compact_modes = [
        {
            "mode": m["mode"],
            "label": m["label"],
            "metrics": m["metrics"],
            "stage_mean_ms": m["stage_mean_ms"],
            "category_mrr": m["category_mrr"],
            "category_recall_at_5": m["category_recall_at_5"],
        }
        for m in eval_raw["modes"]
    ]
    figures_meta = [
        {
            "id": "retrieval",
            "title": "4-Way Retrieval Ablation (Recall@5, Recall@10, MRR@10, NDCG@10)",
            "url": "./figures/ablation_retrieval_metrics.png",
        },
        {
            "id": "safety",
            "title": "Hallucination Prevention: Faithfulness, Citations & Strict Abstention",
            "url": "./figures/ablation_safety_faithfulness.png",
        },
        {
            "id": "heatmap",
            "title": "MRR@10 Heatmap Across Regulations & Cross-Lingual HR→EN Queries",
            "url": "./figures/category_mrr_heatmap.png",
        },
        {
            "id": "latency",
            "title": "Quality vs. p95 Latency Pareto & Per-Stage Decomposition (RTX 3060)",
            "url": "./figures/quality_vs_latency.png",
        },
    ]

    corpus_stats = json.loads((PROCESSED_DATA_DIR / "corpus_stats.json").read_text(encoding="utf-8"))
    demo_bundle = {
        "health": {
            "status": "ok",
            "mode": "static-demo",
            "corpus": corpus_stats,
        },
        "samples": SAMPLE_QUERIES,
        "traces": traces,
        "clauses": clauses_bundle,
        "evaluation": {
            "metadata": eval_raw["metadata"],
            "modes": compact_modes,
            "figures": figures_meta,
        },
    }

    (docs_dir / "demo_data.json").write_text(
        json.dumps(demo_bundle, ensure_ascii=False), encoding="utf-8"
    )

    # Copy UI assets & inject static-mode flag into docs/index.html
    shutil.copy2(STATIC_DIR / "styles.css", docs_dir / "static" / "styles.css")
    shutil.copy2(STATIC_DIR / "app.js", docs_dir / "static" / "app.js")
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    html = html.replace(
        '<script src="./static/app.js"></script>',
        '<script>window.VELLUM_STATIC_DEMO = true;</script>\n  <script src="./static/app.js"></script>',
    )
    (docs_dir / "index.html").write_text(html, encoding="utf-8")

    # Add .nojekyll so GitHub Pages serves everything cleanly
    (docs_dir / ".nojekyll").write_text("", encoding="utf-8")

    # Copy publication figures
    for fig in FIGURES_DIR.glob("*.png"):
        shutil.copy2(fig, docs_dir / "figures" / fig.name)

    size_kb = (docs_dir / "demo_data.json").stat().st_size / 1024
    print(
        f"[Vellum Demo] Built static GitHub Pages demo in {docs_dir} "
        f"({len(traces)} queries x 4 modes, {len(clauses_bundle)} clauses, demo_data.json={size_kb:.1f} KB)"
    )


if __name__ == "__main__":
    build_static_demo()
