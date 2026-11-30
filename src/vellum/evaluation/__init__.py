"""Evaluation dataset, IR/RAG metrics, 4-way ablation benchmark, and publication plots."""

from vellum.evaluation.benchmark import ABLATION_MODES, run_ablation_benchmark
from vellum.evaluation.dataset import EvalCase, load_eval_dataset, validate_dataset_against_corpus
from vellum.evaluation.metrics import (
    extract_ranked_article_keys,
    ndcg_at_k,
    percentile_ms,
    recall_at_k,
    reciprocal_rank,
)
from vellum.evaluation.plots import generate_all_figures

__all__ = [
    "ABLATION_MODES",
    "EvalCase",
    "extract_ranked_article_keys",
    "generate_all_figures",
    "load_eval_dataset",
    "ndcg_at_k",
    "percentile_ms",
    "recall_at_k",
    "reciprocal_rank",
    "run_ablation_benchmark",
    "validate_dataset_against_corpus",
]
