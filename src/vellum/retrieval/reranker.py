"""CUDA-accelerated cross-encoder reranker (BAAI/bge-reranker-v2-m3) with calibrated sigmoid scores."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch

from vellum.retrieval.dense import resolve_device


@runtime_checkable
class PairReranker(Protocol):
    """Protocol for cross-encoder rerankers."""

    def score_pairs(self, query: str, passages: list[str]) -> list[float]: ...


class BgeReranker:
    """Lazy-loading FP16 CUDA cross-encoder over BAAI/bge-reranker-v2-m3."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "auto",
        use_fp16: bool = True,
        batch_size: int = 16,
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name
        self.device = resolve_device(device)
        self.use_fp16 = bool(use_fp16 and self.device.startswith("cuda"))
        self.batch_size = batch_size
        self.max_length = max_length
        self._tokenizer = None
        self._model = None

    def _load(self):
        if self._model is not None and self._tokenizer is not None:
            return self._tokenizer, self._model

        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        dtype = torch.float16 if self.use_fp16 else torch.float32
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            dtype=dtype,
        )
        model.to(self.device)
        model.eval()
        self._tokenizer = tokenizer
        self._model = model
        return tokenizer, model

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        """Score (query, passage) pairs returning calibrated [0, 1] relevance probabilities."""
        if not passages:
            return []
        tokenizer, model = self._load()
        scores: list[float] = []

        with torch.inference_mode():
            for start in range(0, len(passages), self.batch_size):
                batch_passages = passages[start : start + self.batch_size]
                pairs = [(query, p) for p in batch_passages]
                inputs = tokenizer(
                    pairs,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                logits = model(**inputs).logits.view(-1).float()
                probs = torch.sigmoid(logits).cpu().tolist()
                scores.extend(float(p) for p in probs)

        return scores

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
            self._tokenizer = None
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()
