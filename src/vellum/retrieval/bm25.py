"""Legal-aware tokenizer and BM25 sparse retriever for statutory EU regulation clauses."""

from __future__ import annotations

import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from vellum.schemas import LegalChunk

STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "of",
        "to",
        "in",
        "for",
        "on",
        "at",
        "by",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "as",
        "or",
        "and",
        "from",
        "with",
        "which",
        "such",
        "their",
        "thereof",
        "thereto",
    }
)

WORD_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?", re.IGNORECASE)
ARTICLE_REF_RE = re.compile(r"\b(?:articles?|art\.?|članak|čl\.?)\s*(\d+[a-z]?)\b", re.IGNORECASE)
PARA_REF_RE = re.compile(r"(?:§|paragraph|para\.?|stavak)\s*(\d+)\b", re.IGNORECASE)
DURATION_REF_RE = re.compile(
    r"\b(\d+)\s*(hours?|days?|months?|years?|weeks?|million|percent|%)\b", re.IGNORECASE
)
CHAPTER_REF_RE = re.compile(r"\b(chapter|section|annex)\s+([ivxlc]+|\d+)\b", re.IGNORECASE)


def legal_tokenize(text: str) -> list[str]:
    """Tokenize legal text while preserving compound statutory references and numeric deadlines.

    Preserves exact legal anchors such as ``Article 50`` -> ``article_50``,
    ``72 hours`` -> ``72_hours``, ``Annex III`` -> ``annex_iii``, and ``§1`` -> ``para_1``.
    """
    lowered = text.lower().replace("\xa0", " ")
    tokens: list[str] = []

    for raw in WORD_RE.findall(lowered):
        if raw in STOPWORDS:
            continue
        tokens.append(raw)
        if "-" in raw:
            for part in raw.split("-"):
                if part and part not in STOPWORDS:
                    tokens.append(part)

    # Inject high-signal composite statutory tokens
    for art_num in ARTICLE_REF_RE.findall(lowered):
        tokens.append(f"article_{art_num}")
    for para_num in PARA_REF_RE.findall(lowered):
        tokens.append(f"para_{para_num}")
    for qty, unit in DURATION_REF_RE.findall(lowered):
        unit_norm = unit.rstrip("s") if unit not in ("%",) else "percent"
        tokens.append(f"{qty}_{unit_norm}")
    for kind, num in CHAPTER_REF_RE.findall(lowered):
        tokens.append(f"{kind}_{num}")

    if "ai act" in lowered or "2024/1689" in lowered:
        tokens.append("ai_act")
    if "gdpr" in lowered or "2016/679" in lowered:
        tokens.append("gdpr")
    if "nis2" in lowered or "nis 2" in lowered or "2022/2555" in lowered:
        tokens.append("nis2")

    return tokens


class BM25Index:
    """Sparse lexical retriever backed by BM25Okapi over hierarchy-enriched legal chunks."""

    def __init__(
        self,
        doc_ids: list[str],
        regulation_codes: list[str],
        tokenized_corpus: list[list[str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.doc_ids = doc_ids
        self.regulation_codes = regulation_codes
        self.tokenized_corpus = tokenized_corpus
        self.k1 = k1
        self.b = b
        self._bm25 = BM25Okapi(tokenized_corpus, k1=k1, b=b)

    @classmethod
    def from_chunks(
        cls,
        chunks: list[LegalChunk],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> BM25Index:
        doc_ids = [c.doc_id for c in chunks]
        reg_codes = [c.regulation_code for c in chunks]
        tokenized = [legal_tokenize(c.context_text) for c in chunks]
        return cls(
            doc_ids=doc_ids,
            regulation_codes=reg_codes,
            tokenized_corpus=tokenized,
            k1=k1,
            b=b,
        )

    def search(
        self,
        query: str,
        top_k: int = 40,
        regulation_filter: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Return top-k (doc_id, bm25_score) pairs sorted descending."""
        query_tokens = legal_tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        allowed = set(regulation_filter) if regulation_filter else None

        scored: list[tuple[str, float]] = []
        for idx, score in enumerate(scores):
            if allowed is not None and self.regulation_codes[idx] not in allowed:
                continue
            val = float(score)
            if val > 0.0:
                scored.append((self.doc_ids[idx], val))

        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "doc_ids": self.doc_ids,
            "regulation_codes": self.regulation_codes,
            "tokenized_corpus": self.tokenized_corpus,
            "k1": self.k1,
            "b": self.b,
        }
        with path.open("wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> BM25Index:
        with path.open("rb") as fh:
            payload = pickle.load(fh)
        return cls(
            doc_ids=payload["doc_ids"],
            regulation_codes=payload["regulation_codes"],
            tokenized_corpus=payload["tokenized_corpus"],
            k1=payload.get("k1", 1.5),
            b=payload.get("b", 0.75),
        )
