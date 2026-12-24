"""Stage 5: held-out promotion gate, atomic versioned promotion, and rollback.

Gate (all must hold on held-out data, for the gate profile, usually the default profile):
- Floor: a recall-preset profile must meet its precision floor; a precision-preset profile
  must meet its recall floor; a balanced profile must have micro F1 >= min_balanced_f1.
- Improvement or floor: with an incumbent, the candidate's profile objective (recall for
  recall presets, precision for precision presets, micro F1 for balanced) must be at least
  the incumbent's minus tolerance. With no incumbent, meeting the floor is enough.
- No regression: under every active profile, micro F1 may not drop by more than tolerance.
- Disjointness: the split manifest passed the stage 1 leak check.

Rejected candidates are written as immutable version directories but never become
"current", so serving is unaffected. Promotion history is recorded in
artifacts/<classifier>/promotions.json so rollback returns to the previously promoted
version, skipping rejected candidates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from typing import Any, Mapping, Sequence

from hybrid_classifier.loop.evaluate import HeldoutEvaluation
from hybrid_classifier.models import OperatingProfile
from hybrid_classifier.protocols import HeadStrategy
from hybrid_classifier.runtime.artifacts import ArtifactStore


@dataclass(frozen=True)
class GateCheck:
    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {"name": self.name, "passed": self.passed, "detail": self.detail}


@dataclass(frozen=True)
class GateDecision:
    promote: bool
    gate_profile: str
    checks: tuple[GateCheck, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "promote": self.promote,
            "gate_profile": self.gate_profile,
            "checks": [c.to_dict() for c in self.checks],
        }


def _objective(preset: str, ev: Any) -> tuple[str, float]:
    if preset == "recall":
        return "recall", ev.metrics.recall
    if preset == "precision":
        return "precision", ev.metrics.precision
    return "micro_f1", ev.metrics.micro_f1


class PromotionGate:
    """Decides promote/reject from held-out candidate and incumbent evaluations."""

    def __init__(
        self,
        *,
        precision_floor: float = 0.45,
        recall_floor: float = 0.60,
        min_balanced_f1: float = 0.50,
        tolerance: float = 0.0,
    ) -> None:
        self.precision_floor = precision_floor
        self.recall_floor = recall_floor
        self.min_balanced_f1 = min_balanced_f1
        self.tolerance = tolerance

    def decide(
        self,
        *,
        gate_profile: str,
        candidate: HeldoutEvaluation,
        incumbent: HeldoutEvaluation | None,
        disjoint: bool = True,
    ) -> GateDecision:
        checks: list[GateCheck] = [
            GateCheck("disjoint_splits", disjoint, "held-out split disjoint from train")
        ]
        cand = candidate.by_profile[gate_profile]
        preset = cand.preset
        if preset == "recall":
            ok = cand.metrics.precision >= self.precision_floor
            checks.append(
                GateCheck(
                    "precision_floor",
                    ok,
                    f"precision {cand.metrics.precision} >= floor {self.precision_floor}"
                    " (recall preset prefers false positives over false negatives)",
                )
            )
        elif preset == "precision":
            ok = cand.metrics.recall >= self.recall_floor
            checks.append(
                GateCheck(
                    "recall_floor",
                    ok,
                    f"recall {cand.metrics.recall} >= floor {self.recall_floor}"
                    " (precision preset prefers false negatives over false positives)",
                )
            )
        else:
            ok = cand.metrics.micro_f1 >= self.min_balanced_f1
            checks.append(
                GateCheck(
                    "balanced_f1_floor",
                    ok,
                    f"micro_f1 {cand.metrics.micro_f1} >= floor {self.min_balanced_f1}",
                )
            )

        if incumbent is not None and gate_profile in incumbent.by_profile:
            inc = incumbent.by_profile[gate_profile]
            obj_name, cand_obj = _objective(preset, cand)
            _, inc_obj = _objective(preset, inc)
            checks.append(
                GateCheck(
                    "objective_not_worse",
                    cand_obj + self.tolerance >= inc_obj,
                    f"{obj_name}: candidate {cand_obj} vs incumbent {inc_obj}"
                    f" (tolerance {self.tolerance})",
                )
            )
            for p_name, inc_p in incumbent.by_profile.items():
                cand_p = candidate.by_profile.get(p_name)
                if cand_p is None:
                    continue
                drop = inc_p.metrics.micro_f1 - cand_p.metrics.micro_f1
                checks.append(
                    GateCheck(
                        f"no_regression:{p_name}",
                        drop <= self.tolerance,
                        f"micro_f1 candidate {cand_p.metrics.micro_f1} vs incumbent"
                        f" {inc_p.metrics.micro_f1}",
                    )
                )

        return GateDecision(
            promote=all(c.passed for c in checks),
            gate_profile=gate_profile,
            checks=tuple(checks),
        )


class PromotionStore:
    """Versioned candidate writes, atomic promotion, and history-aware rollback."""

    def __init__(self, store: ArtifactStore) -> None:
        self.store = store
        self.history_path = store.root / "promotions.json"

    def _read_history(self) -> list[str]:
        if self.history_path.exists():
            data = json.loads(self.history_path.read_text(encoding="utf-8"))
            return [str(v) for v in data.get("history", [])]
        current = self.store.current_version()
        return [current] if current is not None else []

    def _write_history(self, history: Sequence[str]) -> None:
        self.store.root.mkdir(parents=True, exist_ok=True)
        tmp = self.history_path.with_name(f".promotions.tmp.{os.getpid()}")
        tmp.write_text(
            json.dumps({"history": list(history)}, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(tmp, self.history_path)

    def history(self) -> list[str]:
        return self._read_history()

    def save_candidate(
        self,
        head: HeadStrategy,
        profiles: Mapping[str, OperatingProfile],
        *,
        manifest_extra: Mapping[str, Any] | None = None,
    ) -> str:
        """Write a new immutable version without changing the current pointer."""

        previous = self.store.current_version()
        version = self.store.save_and_promote(head, profiles, manifest_extra=dict(manifest_extra or {}))
        if previous is not None:
            self.store._swap_current(previous)
        else:
            # First ever version: save_and_promote made it current; undo until the gate decides.
            if self.store.current_link.is_symlink() or self.store.current_link.exists():
                self.store.current_link.unlink()
        return version

    def promote(self, version: str) -> None:
        history = self._read_history()
        self.store._swap_current(version)
        if not history or history[-1] != version:
            history.append(version)
        self._write_history(history)

    def _manifest(self, version: str) -> dict[str, Any]:
        manifest = self.store.root / version / "manifest.json"
        if not manifest.is_file():
            return {}
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _gate_promote(self, version: str) -> bool | None:
        """The loop gate decision in a version manifest (None when the version has no gate)."""

        gate = self._manifest(version).get("gate")
        if isinstance(gate, dict) and "promote" in gate:
            return bool(gate["promote"])
        return None

    def promoted_versions(self) -> set[str]:
        """Versions that were ever promoted.

        Loop candidates are written before the gate decides, so a version directory alone
        never proves promotion. A loop version counts when its manifest records a passing
        gate; it stays eligible after a rollback drops it from the recorded history.
        Versions written outside the loop (for example by `hc train`) carry no gate and
        became current when written, so they count too. Recorded history entries count
        unless their gate rejected them (an earlier release could append a rejected
        version to the history through `--to-version`).
        """

        versions = self.store.list_versions()
        promoted = {v for v in self._read_history() if v in versions}
        for v in versions:
            manifest = self._manifest(v)
            decision = self._gate_promote(v)
            if decision is True:
                promoted.add(v)
            elif decision is None and "gate" not in manifest and "loop_run_id" not in manifest:
                promoted.add(v)
        return {v for v in promoted if self._gate_promote(v) is not False}

    def promoted_history(self) -> list[str]:
        """Recorded promotion history with gate-rejected or missing entries removed."""

        promoted = self.promoted_versions()
        out: list[str] = []
        for v in self._read_history():
            if v in promoted and (not out or out[-1] != v):
                out.append(v)
        return out

    def rollback(self, target_version: str | None = None) -> str:
        """Return to the previously promoted version (or an explicit promoted target).

        Only versions that were promoted can become current through rollback: a
        gate-rejected candidate is refused, and rejected entries that an earlier release
        may have written into the history are skipped.
        """

        history = self.promoted_history()
        current = self.store.current_version()
        if target_version is not None:
            if target_version not in self.store.list_versions():
                raise FileNotFoundError(f"Unknown version {target_version!r}")
            if target_version not in self.promoted_versions():
                raise ValueError(
                    f"Cannot rollback to {target_version!r}: version was never promoted"
                    " (gate-rejected candidates cannot become current)"
                )
            self.store._swap_current(target_version)
            if target_version in history:
                history = history[: history.index(target_version) + 1]
            else:
                history.append(target_version)
            self._write_history(history)
            return target_version
        if current in history:
            idx = history.index(current)
        else:
            # current is rejected, unpromoted, or unset: step back to the latest promoted one.
            idx = len(history)
        if idx <= 0:
            raise RuntimeError("Cannot rollback: no previously promoted version")
        target = history[idx - 1]
        if target == current:
            raise RuntimeError("Cannot rollback: no previously promoted version")
        self.store._swap_current(target)
        self._write_history(history[:idx])
        return target
