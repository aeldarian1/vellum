"""VectorStore protocol with local FAISS/NumPy backend and optional PostgreSQL pgvector adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

try:
    import faiss  # type: ignore[import-untyped]

    FAISS_AVAILABLE = True
except ImportError:
    faiss = None
    FAISS_AVAILABLE = False


@runtime_checkable
class VectorStore(Protocol):
    """Abstract dense vector store interface."""

    @property
    def count(self) -> int: ...

    def upsert(
        self,
        doc_ids: list[str],
        embeddings: np.ndarray,
        regulation_codes: list[str],
    ) -> None: ...

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 40,
        regulation_filter: list[str] | None = None,
    ) -> list[tuple[str, float]]: ...


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


class LocalVectorStore:
    """Exact cosine-similarity vector store backed by FAISS IndexFlatIP with NumPy fallback."""

    def __init__(self, use_faiss: bool = True) -> None:
        self.use_faiss = bool(use_faiss and FAISS_AVAILABLE)
        self.doc_ids: list[str] = []
        self.regulation_codes: list[str] = []
        self.embeddings: np.ndarray | None = None
        self._faiss_index = None

    @property
    def count(self) -> int:
        return len(self.doc_ids)

    @property
    def backend_name(self) -> str:
        return "faiss" if (self.use_faiss and self._faiss_index is not None) else "numpy"

    def upsert(
        self,
        doc_ids: list[str],
        embeddings: np.ndarray,
        regulation_codes: list[str],
    ) -> None:
        if len(doc_ids) != len(regulation_codes) or len(doc_ids) != len(embeddings):
            raise ValueError("doc_ids, embeddings, and regulation_codes must have identical length.")

        normed = np.ascontiguousarray(_l2_normalize(embeddings), dtype=np.float32)
        self.doc_ids = list(doc_ids)
        self.regulation_codes = list(regulation_codes)
        self.embeddings = normed

        if self.use_faiss and len(doc_ids) > 0:
            dim = normed.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(normed)
            self._faiss_index = index
        else:
            self._faiss_index = None

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 40,
        regulation_filter: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        if self.embeddings is None or self.count == 0:
            return []

        q = np.ascontiguousarray(_l2_normalize(query_embedding).reshape(1, -1), dtype=np.float32)
        k = min(top_k, self.count)

        # Filtered search uses exact masked NumPy dot-product so top_k is guaranteed full even on small subsets
        if regulation_filter:
            allowed = set(regulation_filter)
            mask = np.array([code in allowed for code in self.regulation_codes], dtype=bool)
            indices = np.flatnonzero(mask)
            if len(indices) == 0:
                return []
            scores = self.embeddings[indices] @ q[0]
            k_eff = min(top_k, len(indices))
            if k_eff < len(scores):
                top_local = np.argpartition(-scores, k_eff - 1)[:k_eff]
                top_local = top_local[np.argsort(-scores[top_local])]
            else:
                top_local = np.argsort(-scores)
            return [(self.doc_ids[int(indices[i])], float(scores[i])) for i in top_local]

        if self._faiss_index is not None:
            scores, ids = self._faiss_index.search(q, k)
            results: list[tuple[str, float]] = []
            for score, idx in zip(scores[0], ids[0], strict=False):
                if idx >= 0:
                    results.append((self.doc_ids[int(idx)], float(score)))
            return results

        scores = self.embeddings @ q[0]
        if k < len(scores):
            top_idx = np.argpartition(-scores, k - 1)[:k]
            top_idx = top_idx[np.argsort(-scores[top_idx])]
        else:
            top_idx = np.argsort(-scores)
        return [(self.doc_ids[int(i)], float(scores[i])) for i in top_idx]

    def save(self, index_dir: Path) -> None:
        if self.embeddings is None:
            raise RuntimeError("Cannot save an empty LocalVectorStore.")
        index_dir.mkdir(parents=True, exist_ok=True)
        np.save(index_dir / "embeddings.npy", self.embeddings)
        meta = {
            "doc_ids": self.doc_ids,
            "regulation_codes": self.regulation_codes,
            "dim": int(self.embeddings.shape[1]),
            "count": self.count,
            "backend": self.backend_name,
        }
        (index_dir / "vector_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if self._faiss_index is not None and FAISS_AVAILABLE:
            # Serialize via Python Path.write_bytes so non-ASCII Windows paths work reliably
            raw_bytes = bytes(faiss.serialize_index(self._faiss_index))
            (index_dir / "index.faiss").write_bytes(raw_bytes)

    @classmethod
    def load(cls, index_dir: Path, use_faiss: bool = True) -> LocalVectorStore:
        meta = json.loads((index_dir / "vector_meta.json").read_text(encoding="utf-8"))
        embeddings = np.load(index_dir / "embeddings.npy")
        store = cls(use_faiss=use_faiss)
        store.doc_ids = list(meta["doc_ids"])
        store.regulation_codes = list(meta["regulation_codes"])
        store.embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

        faiss_path = index_dir / "index.faiss"
        if store.use_faiss and faiss_path.exists():
            raw_arr = np.frombuffer(faiss_path.read_bytes(), dtype=np.uint8)
            store._faiss_index = faiss.deserialize_index(raw_arr)
        elif store.use_faiss and len(store.doc_ids) > 0:
            index = faiss.IndexFlatIP(store.embeddings.shape[1])
            index.add(store.embeddings)
            store._faiss_index = index
        return store


class PgVectorStore:
    """Optional PostgreSQL pgvector adapter implementing the VectorStore protocol.

    Install optional extras via ``pip install -e ".[pgvector]"`` and supply a DSN such as
    ``postgresql://user:pass@localhost:5432/vellum``.
    """

    def __init__(
        self,
        dsn: str,
        table_name: str = "vellum_clauses",
        embedding_dim: int = 1024,
    ) -> None:
        self.dsn = dsn
        self.table_name = table_name
        self.embedding_dim = embedding_dim
        self._psycopg = self._import_psycopg()
        self._ensure_schema()

    @staticmethod
    def _import_psycopg():
        try:
            import psycopg  # type: ignore[import-not-found]
            from pgvector.psycopg import register_vector  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "PgVectorStore requires optional dependencies. Install with: "
                'pip install -e ".[pgvector]"'
            ) from exc
        return psycopg, register_vector

    def _connect(self):
        psycopg, register_vector = self._psycopg
        conn = psycopg.connect(self.dsn)
        register_vector(conn)
        return conn

    def _ensure_schema(self) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table_name} (
                    doc_id TEXT PRIMARY KEY,
                    regulation_code TEXT NOT NULL,
                    embedding vector({self.embedding_dim}) NOT NULL
                );
                """
            )
            cur.execute(
                f"""
                CREATE INDEX IF NOT EXISTS {self.table_name}_hnsw_idx
                ON {self.table_name}
                USING hnsw (embedding vector_cosine_ops);
                """
            )
            conn.commit()

    @property
    def count(self) -> int:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {self.table_name};")
            row = cur.fetchone()
            return int(row[0]) if row else 0

    def upsert(
        self,
        doc_ids: list[str],
        embeddings: np.ndarray,
        regulation_codes: list[str],
    ) -> None:
        normed = _l2_normalize(embeddings)
        rows = [
            (doc_id, reg_code, emb.tolist())
            for doc_id, reg_code, emb in zip(doc_ids, regulation_codes, normed, strict=True)
        ]
        with self._connect() as conn, conn.cursor() as cur:
            cur.executemany(
                f"""
                INSERT INTO {self.table_name} (doc_id, regulation_code, embedding)
                VALUES (%s, %s, %s)
                ON CONFLICT (doc_id)
                DO UPDATE SET regulation_code = EXCLUDED.regulation_code,
                              embedding = EXCLUDED.embedding;
                """,
                rows,
            )
            conn.commit()

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 40,
        regulation_filter: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        q_vec = _l2_normalize(query_embedding).tolist()
        with self._connect() as conn, conn.cursor() as cur:
            if regulation_filter:
                cur.execute(
                    f"""
                    SELECT doc_id, 1 - (embedding <=> %s::vector) AS cosine_sim
                    FROM {self.table_name}
                    WHERE regulation_code = ANY(%s)
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s;
                    """,
                    (q_vec, list(regulation_filter), q_vec, top_k),
                )
            else:
                cur.execute(
                    f"""
                    SELECT doc_id, 1 - (embedding <=> %s::vector) AS cosine_sim
                    FROM {self.table_name}
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s;
                    """,
                    (q_vec, q_vec, top_k),
                )
            return [(str(doc_id), float(sim)) for doc_id, sim in cur.fetchall()]
