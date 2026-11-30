"""CUDA-accelerated BAAI/bge-m3 dense multilingual embedder (FP16 optimized for 6 GB GPUs)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import torch


@runtime_checkable
class TextEmbedder(Protocol):
    """Protocol for dense text encoders so retrieval tests can inject lightweight mocks."""

    def encode_documents(self, texts: list[str], show_progress: bool = False) -> np.ndarray: ...

    def encode_query(self, query: str) -> np.ndarray: ...


def resolve_device(preferred: str = "auto") -> str:
    if preferred != "auto":
        return preferred
    return "cuda" if torch.cuda.is_available() else "cpu"


class BgeM3Embedder:
    """Lazy-loading wrapper around BAAI/bge-m3 (1024-dim, EN + HR cross-lingual support).

    Runs in FP16 on CUDA under ``torch.inference_mode()`` to stay well within a 6 GB VRAM budget.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str = "auto",
        use_fp16: bool = True,
        batch_size: int = 16,
        max_seq_length: int = 512,
    ) -> None:
        self.model_name = model_name
        self.device = resolve_device(device)
        self.use_fp16 = bool(use_fp16 and self.device.startswith("cuda"))
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        from sentence_transformers import SentenceTransformer

        model_kwargs = {"torch_dtype": torch.float16} if self.use_fp16 else {}
        model = SentenceTransformer(
            self.model_name,
            device=self.device,
            model_kwargs=model_kwargs,
        )
        model.max_seq_length = self.max_seq_length
        model.eval()
        self._model = model
        return self._model

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def encode_documents(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        if not texts:
            return np.empty((0, 1024), dtype=np.float32)
        model = self._load()
        with torch.inference_mode():
            embeddings = model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=show_progress,
            )
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()
        return np.asarray(embeddings, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        model = self._load()
        with torch.inference_mode():
            vec = model.encode(
                [query],
                batch_size=1,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )[0]
        return np.asarray(vec, dtype=np.float32)

    def unload(self) -> None:
        """Explicitly release VRAM when running sequential indexing jobs."""
        if self._model is not None:
            del self._model
            self._model = None
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()
