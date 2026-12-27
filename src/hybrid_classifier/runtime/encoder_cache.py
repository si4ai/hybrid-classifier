"""Shared warm EncoderCache with content-hash embedding dedup and thread-safe batching."""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Callable, Sequence

from hybrid_classifier.models import Item
from hybrid_classifier.protocols import EncoderAdapter

EncoderKey = tuple[str, str, str, str]


class EncoderLoadError(ValueError):
    """an encoder failed while it was being built or preloaded.

    a ValueError subclass, so the cli boundary reports it as the standard
    exit-2 json error instead of letting a library exception (for example an
    AttributeError from an incompatible dependency) escape as a traceback.
    """


@dataclass
class _EncoderEntry:
    encoder: EncoderAdapter
    refcount: int
    lock: threading.Lock


class EncoderCache:
    """Shares one warm EncoderAdapter per (encoder_id, revision, device, dtype) across classifiers."""

    def __init__(self, *, max_batch_size: int = 64, embedding_cache: bool = True) -> None:
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be positive")
        self.max_batch_size = max_batch_size
        self.embedding_cache = embedding_cache
        self._registry_lock = threading.Lock()
        self._entries: dict[EncoderKey, _EncoderEntry] = {}
        self._embeddings: dict[tuple[str, str, str], list[float]] = {}
        self._emb_lock = threading.Lock()
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.encode_calls: int = 0

    def acquire(
        self,
        key: EncoderKey,
        factory: Callable[[], EncoderAdapter],
    ) -> EncoderAdapter:
        with self._registry_lock:
            entry = self._entries.get(key)
            if entry is not None:
                entry.refcount += 1
                return entry.encoder
            try:
                encoder = factory()
                encoder.preload()
            except Exception as exc:
                # errors the cli already reports as exit-2 json keep their type and text
                if isinstance(exc, (ValueError, KeyError, FileNotFoundError)):
                    raise
                detail = str(exc).strip() or type(exc).__name__
                raise EncoderLoadError(
                    f"encoder load failed ({type(exc).__name__}): {detail}"
                ) from exc
            self._entries[key] = _EncoderEntry(
                encoder=encoder,
                refcount=1,
                lock=threading.Lock(),
            )
            return encoder

    def release(self, key: EncoderKey) -> bool:
        with self._registry_lock:
            entry = self._entries.get(key)
            if entry is None:
                return False
            entry.refcount -= 1
            if entry.refcount <= 0:
                del self._entries[key]
                return True
            return False

    def loaded_keys(self) -> list[EncoderKey]:
        with self._registry_lock:
            return list(self._entries.keys())

    def refcount(self, key: EncoderKey) -> int:
        with self._registry_lock:
            entry = self._entries.get(key)
            return entry.refcount if entry is not None else 0

    def get_encoder(self, key: EncoderKey) -> EncoderAdapter | None:
        with self._registry_lock:
            entry = self._entries.get(key)
            return entry.encoder if entry is not None else None

    def invalidate_embeddings(self, key: EncoderKey) -> int:
        encoder_id, revision, _, _ = key
        with self._emb_lock:
            stale = [
                k for k in self._embeddings
                if k[0] == encoder_id and k[1] == revision
            ]
            for k in stale:
                del self._embeddings[k]
            return len(stale)

    def encode_items(self, key: EncoderKey, items: Sequence[Item]) -> list[list[float]]:
        if not items:
            return []
        with self._registry_lock:
            entry = self._entries.get(key)
        if entry is None:
            raise KeyError(f"Encoder key {key!r} is not loaded in EncoderCache")

        encoder_id, revision, _, _ = key
        results: list[list[float] | None] = [None] * len(items)
        missing_indices_by_sha: dict[str, list[int]] = {}
        missing_text_by_sha: dict[str, str] = {}

        if self.embedding_cache:
            with self._emb_lock:
                for idx, item in enumerate(items):
                    emb_key = (encoder_id, revision, item.content_sha)
                    cached = self._embeddings.get(emb_key)
                    if cached is not None:
                        results[idx] = cached
                        self.cache_hits += 1
                    else:
                        self.cache_misses += 1
                        missing_indices_by_sha.setdefault(item.content_sha, []).append(idx)
                        missing_text_by_sha[item.content_sha] = item.text
        else:
            for idx, item in enumerate(items):
                self.cache_misses += 1
                missing_indices_by_sha.setdefault(item.content_sha, []).append(idx)
                missing_text_by_sha[item.content_sha] = item.text

        if missing_indices_by_sha:
            shas = list(missing_indices_by_sha.keys())
            with entry.lock:
                for start in range(0, len(shas), self.max_batch_size):
                    batch_shas = shas[start : start + self.max_batch_size]
                    batch_texts = [missing_text_by_sha[s] for s in batch_shas]
                    vectors = entry.encoder.encode_texts(batch_texts)
                    self.encode_calls += 1
                    for sha, vec in zip(batch_shas, vectors):
                        if self.embedding_cache:
                            with self._emb_lock:
                                self._embeddings[(encoder_id, revision, sha)] = vec
                        for idx in missing_indices_by_sha[sha]:
                            results[idx] = vec

        return [vec for vec in results if vec is not None]
