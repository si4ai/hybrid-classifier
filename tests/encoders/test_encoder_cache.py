"""Tests for shared warm EncoderCache deduplication and thread-safe batching."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

from hybrid_classifier.encoders import HashProjectionEncoder
from hybrid_classifier.models import Item
from hybrid_classifier.runtime import EncoderCache


class CountingEncoder(HashProjectionEncoder):
    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.preload_calls = 0
        self.encoded_texts: list[str] = []

    def preload(self) -> None:
        self.preload_calls += 1
        super().preload()

    def encode_texts(self, texts: Sequence[str]) -> list[list[float]]:
        self.encoded_texts.extend(texts)
        return super().encode_texts(texts)


def test_shared_encoder_refcount_and_content_hash_dedup() -> None:
    cache = EncoderCache(max_batch_size=8, embedding_cache=True)
    key = ("hash-proj-v1", "1", "cpu", "float32")
    created: list[CountingEncoder] = []

    def factory() -> CountingEncoder:
        enc = CountingEncoder(dims=32)
        created.append(enc)
        return enc

    e1 = cache.acquire(key, factory)
    e2 = cache.acquire(key, factory)
    assert e1 is e2
    assert len(created) == 1
    assert created[0].preload_calls == 1
    assert cache.refcount(key) == 2

    item_a = Item(id="doc-1", text="def router_endpoint(): return 200")
    item_b = Item(id="doc-2", text="def router_endpoint(): return 200")
    vecs_1 = cache.encode_items(key, [item_a, item_b])
    assert vecs_1[0] == vecs_1[1]
    assert len(created[0].encoded_texts) == 1

    # Second classifier encoding the same text hits the shared embedding cache.
    vecs_2 = cache.encode_items(key, [Item(id="other-id", text=item_a.text)])
    assert vecs_2[0] == vecs_1[0]
    assert len(created[0].encoded_texts) == 1
    assert cache.cache_hits == 1

    # Releasing one classifier keeps the shared encoder warm.
    assert cache.release(key) is False
    assert cache.refcount(key) == 1
    assert cache.release(key) is True
    assert cache.loaded_keys() == []


def test_encoder_cache_thread_safety() -> None:
    cache = EncoderCache(max_batch_size=4, embedding_cache=True)
    key = ("hash-proj-v1", "1", "cpu", "float32")
    cache.acquire(key, lambda: HashProjectionEncoder(dims=32))

    items = [Item(id=f"i-{i}", text=f"sample text token_{i % 5}") for i in range(20)]

    def worker(chunk: list[Item]) -> list[list[float]]:
        return cache.encode_items(key, chunk)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(worker, items[i : i + 5]) for i in range(0, 20, 5)]
        out = [vec for fut in futs for vec in fut.result()]

    assert len(out) == 20
    assert out[0] == out[5]
