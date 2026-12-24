"""Lazy-imported SentenceTransformer encoder adapter."""

from __future__ import annotations

from typing import Any, Sequence


class SentenceTransformerEncoder:
    """Wraps sentence_transformers.SentenceTransformer without requiring it at import time."""

    def __init__(
        self,
        model_name: str,
        *,
        encoder_id: str | None = None,
        revision: str = "main",
        device: str = "cpu",
        dtype: str = "float32",
        dims: int = 768,
    ) -> None:
        if not model_name:
            raise ValueError("model_name must be non-empty")
        self.model_name = model_name
        self.encoder_id = encoder_id or model_name
        self.revision = revision
        self.device = device
        self.dtype = dtype
        self._dims = dims
        self._model: Any = None

    @property
    def dims(self) -> int:
        return self._dims

    def preload(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "SentenceTransformerEncoder requires optional extra: "
                "pip install 'hybrid-classifier[sentence-transformers]'"
            ) from exc
        self._model = SentenceTransformer(
            self.model_name,
            device=self.device,
            revision=self.revision,
        )
        dim = self._model.get_sentence_embedding_dimension()
        if isinstance(dim, int) and dim > 0:
            self._dims = dim

    def encode_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        self.preload()
        raw = self._model.encode(list(texts), normalize_embeddings=True)
        return [[float(x) for x in row] for row in raw]
