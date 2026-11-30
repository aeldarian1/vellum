"""Interactive / single-shot CLI to inspect Vellum 3-stage hybrid retrieval scores."""

from __future__ import annotations

import argparse

from vellum.retrieval.pipeline import HybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a retrieval query against Vellum's local BM25 + BGE-M3 + Reranker index."
    )
    parser.add_argument("query", type=str, help="Natural language or statutory query (EN or HR).")
    parser.add_argument(
        "--mode",
        choices=["bm25", "dense", "hybrid", "hybrid_rerank"],
        default="hybrid_rerank",
        help="Retrieval pipeline mode.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of top clauses to display.")
    parser.add_argument(
        "--reg",
        nargs="*",
        choices=["ai_act", "gdpr", "nis2"],
        default=None,
        help="Optional regulation filter(s).",
    )
    args = parser.parse_args()

    retriever = HybridRetriever.from_disk()
    hits, timings = retriever.retrieve(
        args.query,
        mode=args.mode,
        top_k=args.top_k,
        regulation_filter=args.reg,
    )

    print(f"\nQuery: {args.query}")
    print(
        f"Mode: {args.mode} | Latency: total={timings.total_ms:.1f}ms "
        f"(bm25={timings.bm25_ms:.1f}ms, dense={timings.dense_ms:.1f}ms, "
        f"rrf={timings.fusion_ms:.1f}ms, rerank={timings.rerank_ms:.1f}ms)"
    )
    print("-" * 100)
    for idx, hit in enumerate(hits, start=1):
        s = hit.scores
        c = hit.chunk
        print(
            f"#{idx} [{c.citation_label}] ({c.doc_id}) "
            f"| final={s.final_score:.4f} "
            f"| bm25=#{s.bm25_rank}({s.bm25_score}) "
            f"| dense=#{s.dense_rank}({s.dense_score}) "
            f"| rrf=#{s.rrf_rank}({s.rrf_score}) "
            f"| rerank=#{s.rerank_rank}({s.rerank_score})"
        )
        print(f"    {c.chapter} | {c.article_title}")
        print(f"    {c.text[:180]}...")
    print("-" * 100)


if __name__ == "__main__":
    main()
