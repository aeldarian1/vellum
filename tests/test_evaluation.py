"""CPU-safe unit tests for IR/RAG evaluation metrics and golden dataset integrity."""

from __future__ import annotations

import pytest

from vellum.config import EVAL_DIR, PROCESSED_DATA_DIR
from vellum.evaluation.dataset import load_eval_dataset, validate_dataset_against_corpus
from vellum.evaluation.metrics import (
    ndcg_at_k,
    percentile_ms,
    recall_at_k,
    reciprocal_rank,
)
from vellum.ingestion.parser import load_chunks


def test_ir_metrics_exact_values() -> None:
    ranked = ["gdpr:32", "gdpr:33", "ai_act:50", "nis2:23", "gdpr:34"]
    relevant = {"gdpr:33", "nis2:23"}

    assert recall_at_k(ranked, relevant, k=1) == 0.0
    assert recall_at_k(ranked, relevant, k=2) == 0.5
    assert recall_at_k(ranked, relevant, k=5) == 1.0
    assert reciprocal_rank(ranked, relevant, k=10) == pytest.approx(0.5)
    # DCG = 1/log2(3) + 1/log2(5), IDCG = 1/log2(2) + 1/log2(3)
    assert 0.6 < ndcg_at_k(ranked, relevant, k=10) < 0.7
    assert percentile_ms([10.0, 20.0, 30.0, 40.0, 100.0], 95.0) == pytest.approx(88.0)


def test_golden_dataset_size_and_balance() -> None:
    cases = load_eval_dataset(EVAL_DIR / "golden_dataset.jsonl")
    answerable = [c for c in cases if c.answerable]
    unanswerable = [c for c in cases if not c.answerable]
    hr_cases = [c for c in cases if c.language == "hr"]

    assert len(answerable) >= 60
    assert len(unanswerable) >= 15
    assert len(hr_cases) >= 4


@pytest.mark.skipif(
    not (PROCESSED_DATA_DIR / "chunks.jsonl").exists(),
    reason="Processed EUR-Lex corpus not built yet",
)
def test_golden_dataset_matches_real_corpus_articles() -> None:
    cases = load_eval_dataset(EVAL_DIR / "golden_dataset.jsonl")
    chunks = load_chunks(PROCESSED_DATA_DIR / "chunks.jsonl")
    errors = validate_dataset_against_corpus(cases, chunks)
    assert errors == [], f"Dataset validation errors: {errors}"
