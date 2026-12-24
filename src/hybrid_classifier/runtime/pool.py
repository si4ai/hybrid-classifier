"""ClassifierPool for bounded, fair concurrent execution across multiple classifiers."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Sequence

from hybrid_classifier.models import Item, Prediction
from hybrid_classifier.runtime.catalog import ClassifierCatalog


@dataclass(frozen=True)
class PoolRequest:
    """One scoring request targeting a named classifier and one or more profiles."""

    classifier: str
    items: tuple[Item, ...]
    profiles: tuple[str, ...] | None = None
    allow_judge: bool = True


class ClassifierPool:
    """Executes concurrent multi-classifier requests with bounded workers and round-robin fairness."""

    def __init__(self, catalog: ClassifierCatalog, *, max_workers: int | None = None) -> None:
        self.catalog = catalog
        workers = max_workers if max_workers is not None else catalog.config.runtime.max_workers
        if workers <= 0:
            raise ValueError("max_workers must be positive")
        self.max_workers = workers
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hc-pool")

    def submit(self, request: PoolRequest) -> Future[list[Prediction]]:
        return self._executor.submit(
            self.catalog.predict,
            request.classifier,
            request.items,
            profiles=request.profiles,
            allow_judge=request.allow_judge,
        )

    def run_batch(self, requests: Sequence[PoolRequest]) -> list[list[Prediction]]:
        """Interleaves requests round-robin by classifier so no single classifier starves others."""

        if not requests:
            return []
        buckets: dict[str, list[tuple[int, PoolRequest]]] = {}
        order: list[str] = []
        for idx, req in enumerate(requests):
            if req.classifier not in buckets:
                buckets[req.classifier] = []
                order.append(req.classifier)
            buckets[req.classifier].append((idx, req))

        scheduled: list[tuple[int, PoolRequest]] = []
        while any(buckets.values()):
            for clf_name in order:
                if buckets[clf_name]:
                    scheduled.append(buckets[clf_name].pop(0))

        futures: list[tuple[int, Future[list[Prediction]]]] = [
            (orig_idx, self.submit(req)) for orig_idx, req in scheduled
        ]
        results: list[list[Prediction] | None] = [None] * len(requests)
        for orig_idx, fut in futures:
            results[orig_idx] = fut.result()
        return [r for r in results if r is not None]

    def close(self) -> None:
        self._executor.shutdown(wait=True)

    def __enter__(self) -> "ClassifierPool":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
