"""Deterministic pure-Python feature-hashing encoder with zero ML dependencies."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Sequence

TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


class HashProjectionEncoder:
    """Projects word tokens and char 3-grams into a fixed L2-normalized vector."""

    def __init__(
        self,
        *,
        encoder_id: str = "hash-proj-v1",
        revision: str = "1",
        device: str = "cpu",
        dtype: str = "float32",
        dims: int = 128,
    ) -> None:
        if dims <= 0:
            raise ValueError("dims must be positive")
        self.encoder_id = encoder_id
        self.revision = revision
        self.device = device
        self.dtype = dtype
        self._dims = dims
        self._preloaded = False

    @property
    def dims(self) -> int:
        return self._dims

    def preload(self) -> None:
        self._preloaded = True

    def _encode_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dims
        tokens = TOKEN_RE.findall(text.lower())
        features: list[str] = []
        for tok in tokens:
            features.append(f"w:{tok}")
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append(f"c:{tok[i:i+3]}")
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw = int.from_bytes(digest, "little")
            idx = raw % self._dims
            sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            inv = 1.0 / norm
            vec = [v * inv for v in vec]
        return vec

    def encode_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not self._preloaded:
            self.preload()
        return [self._encode_one(t) for t in texts]
