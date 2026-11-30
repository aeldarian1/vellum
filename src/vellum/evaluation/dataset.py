"""Golden evaluation dataset schema, loader, and corpus-integrity validator."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from vellum.config import EVAL_DIR
from vellum.schemas import LegalChunk

EvalCategory = Literal[
    "ai_act",
    "gdpr",
    "nis2",
    "cross_lingual_hr",
    "cross_regulation",
    "unanswerable_near_domain",
    "unanswerable_out_of_domain",
]


class EvalCase(BaseModel):
    """A single golden compliance evaluation example."""

    id: str
    query: str
    category: EvalCategory
    language: Literal["en", "hr"] = "en"
    answerable: bool = True
    relevant_articles: list[str] = Field(
        default_factory=list,
        description="Canonical article keys in '<regulation_code>:<article_num>' format, e.g. 'gdpr:33'.",
    )
    notes: str = ""


def load_eval_dataset(path: Path | None = None) -> list[EvalCase]:
    """Load golden evaluation cases from JSONL."""
    target = path or (EVAL_DIR / "golden_dataset.jsonl")
    cases: list[EvalCase] = []
    with target.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                cases.append(EvalCase.model_validate_json(line))
    return cases


def validate_dataset_against_corpus(
    cases: list[EvalCase],
    chunks: list[LegalChunk],
) -> list[str]:
    """Verify every ground-truth article key exists in the parsed EUR-Lex corpus."""
    corpus_articles = {f"{c.regulation_code}:{c.article_num}" for c in chunks}
    errors: list[str] = []
    seen_ids: set[str] = set()

    for case in cases:
        if case.id in seen_ids:
            errors.append(f"Duplicate eval case id: {case.id}")
        seen_ids.add(case.id)

        if case.answerable and not case.relevant_articles:
            errors.append(f"Answerable case {case.id} has empty relevant_articles.")
        if not case.answerable and case.relevant_articles:
            errors.append(f"Unanswerable case {case.id} must not list relevant_articles.")

        for art_key in case.relevant_articles:
            if art_key not in corpus_articles:
                errors.append(f"Case {case.id} references unknown article key '{art_key}'.")

    return errors
