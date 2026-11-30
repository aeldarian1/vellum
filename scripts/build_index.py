"""CLI entry point to build BM25 and CUDA BGE-M3 FAISS/NumPy indexes from parsed EUR-Lex chunks."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from vellum.config import DEFAULT_CONFIG
from vellum.ingestion.parser import load_chunks
from vellum.retrieval.bm25 import BM25Index
from vellum.retrieval.dense import BgeM3Embedder
from vellum.retrieval.vector_store import LocalVectorStore


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build BM25 sparse index and BAAI/bge-m3 dense vector index on CUDA."
    )
    parser.add_argument(
        "--chunks-path",
        type=Path,
        default=DEFAULT_CONFIG.chunks_path,
        help="Path to data/processed/chunks.jsonl",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_CONFIG.index_dir,
        help="Output directory for BM25 and FAISS/NumPy artifacts.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=DEFAULT_CONFIG.models.device,
        help="Torch device: auto, cuda, or cpu.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_CONFIG.models.embed_batch_size,
        help="Embedding batch size (default 16 for 6 GB VRAM).",
    )
    args = parser.parse_args()

    t_total = time.perf_counter()
    chunks = load_chunks(args.chunks_path)
    print(f"[Vellum] Loaded {len(chunks):,} structured legal chunks from {args.chunks_path}")

    # 1. Build & persist BM25 index
    t0 = time.perf_counter()
    bm25 = BM25Index.from_chunks(chunks)
    args.index_dir.mkdir(parents=True, exist_ok=True)
    bm25.save(args.index_dir / "bm25_index.pkl")
    bm25_s = time.perf_counter() - t0
    print(f"[Vellum] Built BM25 sparse index in {bm25_s:.2f}s -> {args.index_dir / 'bm25_index.pkl'}")

    # 2. Encode corpus with BAAI/bge-m3 on CUDA (FP16)
    embedder = BgeM3Embedder(
        model_name=DEFAULT_CONFIG.models.embedding_model,
        device=args.device,
        use_fp16=DEFAULT_CONFIG.models.use_fp16,
        batch_size=args.batch_size,
        max_seq_length=DEFAULT_CONFIG.models.max_seq_length,
    )
    print(
        f"[Vellum] Encoding {len(chunks):,} chunks with {embedder.model_name} "
        f"on {embedder.device} (fp16={embedder.use_fp16}, batch_size={embedder.batch_size})..."
    )
    t0 = time.perf_counter()
    texts = [c.context_text for c in chunks]
    embeddings = embedder.encode_documents(texts, show_progress=True)
    embed_s = time.perf_counter() - t0
    embedder.unload()

    # 3. Build & persist LocalVectorStore (FAISS IndexFlatIP + NumPy)
    store = LocalVectorStore(use_faiss=True)
    store.upsert(
        doc_ids=[c.doc_id for c in chunks],
        embeddings=embeddings,
        regulation_codes=[c.regulation_code for c in chunks],
    )
    store.save(args.index_dir)

    manifest = {
        "chunks_count": len(chunks),
        "embedding_model": embedder.model_name,
        "embedding_dim": int(embeddings.shape[1]),
        "device": embedder.device,
        "fp16": embedder.use_fp16,
        "vector_backend": store.backend_name,
        "bm25_build_seconds": round(bm25_s, 3),
        "dense_build_seconds": round(embed_s, 3),
        "total_seconds": round(time.perf_counter() - t_total, 3),
    }
    (args.index_dir / "index_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"[Vellum] Dense index saved ({store.backend_name}, dim={embeddings.shape[1]}) in {embed_s:.2f}s")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
