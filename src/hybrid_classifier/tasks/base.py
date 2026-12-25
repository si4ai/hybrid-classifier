"""task strategy seam: the four per-task strategies behind one registry.

Every classifier-like task type (the multi-label classifier and the estimator today;
binary, multi-class, ranker, anomaly, and cascade later) plugs into the shared runtime
and the five-stage loop through one TaskStrategy. About 80 percent of the engine is
task-independent (encoder cache, budget ledger, artifact store, promotion protocol);
a task type supplies only:

- trainer/head: how the local model is fitted and how it scores.
- uncertainty policy/calibrator: what "gray zone" means for this task.
- JudgeContract: the compact prompt sent to the judge and how a verdict merges back.
- evaluator/promotion gate: which held-out metric decides promote versus reject.

plus its task name, aliases, and config validation. Dispatch sites (catalog, CLI,
daemon wire format, loop pipeline) look the strategy up in TaskRegistry, so a new
task type only adds tasks/<type>/ and registers it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

from hybrid_classifier.models import JudgeRequest, JudgeVerdict


class JudgeContract(ABC):
    """compact judge prompt for gray items and the parser/merger for its verdict."""

    @abstractmethod
    def build_prompt(self, request: JudgeRequest) -> str:
        """return the compact prompt text for one escalated item."""

    @abstractmethod
    def parse_verdict(self, verdict: JudgeVerdict) -> Any:
        """extract the task-specific answer from a raw judge verdict."""

    @abstractmethod
    def merge_verdict(self, local: Any, verdict: JudgeVerdict, gray: Sequence[str]) -> Any:
        """merge the judge answer into the local decision for the gray part only."""


class TaskStrategy(ABC):
    """one classifier-like task type registered under a name and optional aliases."""

    name: str = ""
    aliases: tuple[str, ...] = ()

    # -- config validation -------------------------------------------------
    @abstractmethod
    def validate_config(self, spec: Any) -> None:
        """raise ValueError when the classifier config is invalid for this task."""

    def uses_numeric_target(self) -> bool:
        """true when rows carry a numeric target instead of label sets."""
        return False

    # -- the four seams ----------------------------------------------------
    @property
    @abstractmethod
    def trainer(self) -> Any:
        """trainer/head strategy (a class or factory) for this task."""

    @property
    @abstractmethod
    def uncertainty(self) -> Any:
        """uncertainty policy/calibrator strategy for this task."""

    @property
    @abstractmethod
    def judge_contract(self) -> JudgeContract:
        """JudgeContract for this task."""

    @property
    @abstractmethod
    def evaluator(self) -> Any:
        """evaluator/promotion gate strategy for this task."""

    # -- runtime dispatch --------------------------------------------------
    @abstractmethod
    def load_handle(self, catalog: Any, spec: Any, parts: Any) -> Any:
        """build the runtime handle for one named classifier of this task."""

    @abstractmethod
    def train_labels(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        gold_labels: Sequence[Sequence[str]],
        *,
        calibrate_bands: bool = False,
    ) -> str:
        """train through the label-set training entry point (ClassifierCatalog.train)."""

    @abstractmethod
    def train_targets(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        targets: Sequence[float],
    ) -> str:
        """train through the numeric-target entry point (ClassifierCatalog.train_estimator)."""

    @abstractmethod
    def predict(
        self,
        handle: Any,
        items: Sequence[Any],
        *,
        profiles: Sequence[str] | None,
        allow_judge: bool,
        judge_all_labels: bool | None,
        ledger: Any,
    ) -> list[Any]:
        """score items with the loaded handle."""

    @abstractmethod
    def evaluate_labels(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        gold_labels: Sequence[Sequence[str]],
        *,
        profiles: Sequence[str] | None,
    ) -> Any:
        """evaluate through the label-set entry point (ClassifierCatalog.evaluate)."""

    @abstractmethod
    def evaluate_targets(
        self,
        catalog: Any,
        name: str,
        items: Sequence[Any],
        targets: Sequence[float],
        *,
        profiles: Sequence[str] | None,
    ) -> Any:
        """evaluate through the numeric-target entry point (ClassifierCatalog.evaluate_estimator)."""

    # -- loop dispatch -----------------------------------------------------
    @abstractmethod
    def make_loop(self, catalog: Any, name: str, **options: Any) -> Any:
        """build the five-stage self-improvement loop runner for this task."""

    # -- wire format -------------------------------------------------------
    def prediction_to_dict(self, pred: Any) -> dict[str, Any]:
        """serialize one prediction for CLI and daemon output."""
        raise NotImplementedError

    def prediction_from_wire(self, payload: dict[str, Any]) -> Any:
        """rebuild one prediction from daemon JSON on the client side."""
        raise NotImplementedError

    # -- CLI behavior flags (preserve existing per-task error handling) ------
    cli_catches_predict_errors: bool = False
    cli_train_catches_errors: bool = False
