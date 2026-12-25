"""TaskRegistry: thread-safe lookup of task strategies by name or alias."""

from __future__ import annotations

import threading

from hybrid_classifier.tasks.base import TaskStrategy


class TaskRegistry:
    """maps task names and aliases to TaskStrategy instances.

    Adding a task type means adding tasks/<type>/ and calling register() from
    tasks/__init__.py; dispatch sites resolve the strategy through this registry.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._by_name: dict[str, TaskStrategy] = {}

    def register(self, strategy: TaskStrategy, *, replace: bool = False) -> TaskStrategy:
        if not strategy.name:
            raise ValueError("task strategy must declare a non-empty name")
        with self._lock:
            for key in (strategy.name, *strategy.aliases):
                existing = self._by_name.get(key)
                if existing is not None and existing is not strategy and not replace:
                    raise ValueError(
                        f"task name {key!r} is already registered to {existing.name!r}"
                    )
            for key in (strategy.name, *strategy.aliases):
                self._by_name[key] = strategy
        return strategy

    def get(self, task: str) -> TaskStrategy:
        with self._lock:
            try:
                return self._by_name[task]
            except KeyError:
                raise KeyError(
                    f"unknown task {task!r}; registered tasks: {list(self.names())}"
                ) from None

    def has(self, task: str) -> bool:
        with self._lock:
            return task in self._by_name

    def names(self) -> tuple[str, ...]:
        """canonical task names (aliases excluded), sorted."""
        with self._lock:
            return tuple(sorted({s.name for s in self._by_name.values()}))

    def keys(self) -> tuple[str, ...]:
        """every accepted task name, including aliases, sorted."""
        with self._lock:
            return tuple(sorted(self._by_name))

    def list(self) -> tuple[TaskStrategy, ...]:
        with self._lock:
            seen: dict[str, TaskStrategy] = {}
            for strategy in self._by_name.values():
                seen[strategy.name] = strategy
            return tuple(seen[name] for name in sorted(seen))

    def task_of_prediction(self, pred: object) -> TaskStrategy:
        """strategy for a prediction object; predictions without a task are classifier."""
        task = str(getattr(pred, "task", "classifier"))
        return self.get(task if self.has(task) else "classifier")

    def task_of_wire(self, payload: dict) -> TaskStrategy:
        """strategy for a serialized prediction; payloads without a task are classifier."""
        task = str(payload.get("task", "classifier"))
        return self.get(task if self.has(task) else "classifier")


_DEFAULT = TaskRegistry()


def default_registry() -> TaskRegistry:
    """process-wide registry holding the built-in task strategies."""
    return _DEFAULT
