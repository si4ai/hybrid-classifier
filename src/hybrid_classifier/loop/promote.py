"""stage 5: held-out promotion gate, protocol B atomic swap, and crash-safe rollback."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import json
from typing import Any, Callable, Mapping, Sequence

from hybrid_classifier.calibration.protocol import ProbabilityCalibrator
from hybrid_classifier.loop.evaluate import HeldoutEvaluation
from hybrid_classifier.models import OperatingProfile
from hybrid_classifier.protocols import HeadStrategy
from hybrid_classifier.runtime.artifacts import ArtifactStore
from hybrid_classifier.runtime.locks import ClassifierLock
from hybrid_classifier.telemetry.bundles import atomic_write_text
from hybrid_classifier.telemetry.trace import TransitionTracer
from hybrid_classifier.telemetry.violations import (
    StaleBaselineError,
    ViolationRegistry,
)

_UNSET: Any = object()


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
    """decides promote/reject from held-out candidate and incumbent evaluations."""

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
    """protocol B versioned staging, CAS promotion, and crash-safe rollback."""

    def __init__(
        self,
        store: ArtifactStore,
        *,
        lock: ClassifierLock | None = None,
        tracer: TransitionTracer | None = None,
        violations: ViolationRegistry | None = None,
    ) -> None:
        self.store = store
        self.history_path = store.root / "promotions.json"
        self.lock = lock
        self.tracer = tracer or TransitionTracer()
        self.violations = violations or ViolationRegistry()
        self.last_cleaned_temps: int = 0

    def _lock_ctx(self) -> Any:
        if self.lock is not None:
            return self.lock.acquire()
        return nullcontext()

    def _read_state(self) -> tuple[list[str], int]:
        if self.history_path.exists():
            raw_text = self.history_path.read_text(encoding="utf-8")
            data = json.loads(raw_text)
            if not isinstance(data, dict) or not isinstance(data.get("history"), list):
                raise ValueError(
                    f"corrupt promotions.json at {self.history_path}: expected object with history list"
                )
            history = [str(v) for v in data["history"]]
            seq = int(data.get("seq", 0))
            return history, seq
        current = self.store.read_current_target()
        return ([current] if current is not None else []), 0

    def _write_state(self, history: Sequence[str], seq: int) -> None:
        self.store.root.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"history": list(history), "seq": int(seq)}, indent=2, sort_keys=True) + "\n"
        atomic_write_text(self.history_path, payload)

    def _read_history(self) -> list[str]:
        history, _ = self._read_state()
        return history

    def _write_history(self, history: Sequence[str]) -> None:
        _, seq = self._read_state()
        self._write_state(history, seq + 1)

    def _emit_b(
        self,
        *,
        seq: int,
        op: str,
        version: str | None,
        current_before: str | None,
        current_after: str | None,
        history_before: Sequence[str],
        history_after: Sequence[str],
        result: str,
        actor: str = "writer",
        extra: dict[str, Any] | None = None,
    ) -> None:
        if not self.tracer.enabled:
            return
        self.tracer.emit(
            seq=seq,
            protocol="B",
            actor=actor,
            op=op,
            key={
                "classifier": self.store.classifier,
                "version": version,
                "current_before": current_before,
                "current_after": current_after,
            },
            state_before={"current": current_before, "history": list(history_before)},
            state_after={"current": current_after, "history": list(history_after)},
            result=result,
            extra=extra,
        )

    def _reconcile_unlocked(self, *, keep_temps: set[str] | None = None) -> tuple[list[str], int]:
        """W7 crash reconciliation (caller must hold writer lock)."""

        self.last_cleaned_temps = self.store.cleanup_temp_files(keep=keep_temps)
        history, seq = self._read_state()
        current = self.store.read_current_target()
        if current is None:
            return history, seq
        promoted = self.promoted_versions()
        if current not in promoted:
            self.violations.record("rejected_version_active")
            return history, seq

        if current in history:
            last_idx = len(history) - 1 - history[::-1].index(current)
            new_history = history[: last_idx + 1]
        else:
            new_history = list(history) + [current]

        if new_history != history:
            seq += 1
            self._write_state(new_history, seq)
            self._emit_b(
                seq=seq,
                op="RECONCILE",
                version=current,
                current_before=current,
                current_after=current,
                history_before=history,
                history_after=new_history,
                result="reconciled",
            )
            return new_history, seq
        return history, seq

    def reconcile_history(self) -> list[str]:
        """run W7 crash reconciliation under the writer lock."""

        with self._lock_ctx():
            history, _ = self._reconcile_unlocked()
            return history

    def current_promoted_check(self) -> bool:
        """verify readlink(current) is absent or in promoted_versions()."""

        current = self.store.read_current_target()
        if current is None:
            return True
        ok = current in self.promoted_versions()
        if not ok:
            self.violations.record("rejected_version_active")
        return ok

    def save_candidate(
        self,
        head: HeadStrategy,
        profiles: Mapping[str, OperatingProfile],
        *,
        manifest_extra: Mapping[str, Any] | None = None,
        profiles_payload: Mapping[str, Any] | None = None,
        calibrator: ProbabilityCalibrator | None = None,
    ) -> str:
        """W1+W2: stage candidate in .staging and publish vNNNN without touching current."""

        staging_dir, file_hashes = self.store.stage_version(
            head,
            profiles,
            profiles_payload=profiles_payload,
            calibrator=calibrator,
        )
        gate_info = (manifest_extra or {}).get("gate")
        gate_passed = True
        if isinstance(gate_info, Mapping) and gate_info.get("promote") is False:
            gate_passed = False
        status = "promoted-candidate" if gate_passed else "rejected"

        with self._lock_ctx():
            history, seq = self._reconcile_unlocked(keep_temps={staging_dir.name})
            current = self.store.read_current_target()
            version = self.store.publish_staged(
                staging_dir,
                head,
                profiles,
                file_hashes,
                status=status,
                manifest_extra=manifest_extra,
            )
            seq += 1
            self._write_state(history, seq)
            self._emit_b(
                seq=seq,
                op="STAGE_PUBLISH",
                version=version,
                current_before=current,
                current_after=current,
                history_before=history,
                history_after=history,
                result=status,
                extra={"gate_passed": gate_passed},
            )
            return version

    def promote(
        self,
        version: str,
        *,
        baseline_version: str | None = _UNSET,
        _after_swap_hook: Callable[[], None] | None = None,
    ) -> None:
        """W3: verify manifest/gate and baseline CAS under lock, swap current, update history."""

        with self._lock_ctx():
            history, seq = self._reconcile_unlocked()
            current_before = self.store.read_current_target()

            manifest = self.store.verify_version(version)
            gate = manifest.get("gate")
            if manifest.get("status") == "rejected" or (
                isinstance(gate, Mapping) and gate.get("promote") is False
            ):
                raise ValueError(
                    f"Cannot promote {version!r}: gate rejected candidate cannot become current"
                )

            if baseline_version is not _UNSET and current_before != baseline_version:
                raise StaleBaselineError(baseline_version, current_before)

            self.store._swap_current(version)
            if _after_swap_hook is not None:
                _after_swap_hook()

            new_history = list(history)
            if not new_history or new_history[-1] != version:
                new_history.append(version)
            seq += 1
            self._write_state(new_history, seq)
            self._emit_b(
                seq=seq,
                op="PROMOTE",
                version=version,
                current_before=current_before,
                current_after=version,
                history_before=history,
                history_after=new_history,
                result="promoted",
                extra={"baseline_version": None if baseline_version is _UNSET else baseline_version},
            )
            self.current_promoted_check()

    def train_publish(
        self,
        head: HeadStrategy,
        profiles: Mapping[str, OperatingProfile],
        *,
        manifest_extra: Mapping[str, Any] | None = None,
        profiles_payload: Mapping[str, Any] | None = None,
        calibrator: ProbabilityCalibrator | None = None,
    ) -> str:
        """W6: stage, publish non-loop train version, swap current, and record in history."""

        staging_dir, file_hashes = self.store.stage_version(
            head,
            profiles,
            profiles_payload=profiles_payload,
            calibrator=calibrator,
        )
        with self._lock_ctx():
            history, seq = self._reconcile_unlocked(keep_temps={staging_dir.name})
            current_before = self.store.read_current_target()
            version = self.store.publish_staged(
                staging_dir,
                head,
                profiles,
                file_hashes,
                status="promoted",
                manifest_extra=manifest_extra,
            )
            self.store._swap_current(version)
            new_history = list(history)
            if not new_history or new_history[-1] != version:
                new_history.append(version)
            seq += 1
            self._write_state(new_history, seq)
            self._emit_b(
                seq=seq,
                op="TRAIN_PUBLISH",
                version=version,
                current_before=current_before,
                current_after=version,
                history_before=history,
                history_after=new_history,
                result="promoted",
            )
            self.current_promoted_check()
            return version

    def history(self) -> list[str]:
        return self._read_history()

    def _manifest(self, version: str) -> dict[str, Any]:
        path = self.store.root / version / "manifest.json"
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def promoted_versions(self) -> set[str]:
        """return versions that passed the gate (or were published by hc train without a gate)."""

        promoted: set[str] = set()
        for v in self.store.list_versions():
            manifest = self._manifest(v)
            if manifest.get("status") == "rejected":
                continue
            gate = manifest.get("gate")
            if isinstance(gate, dict):
                if gate.get("promote") is True:
                    promoted.add(v)
            elif "loop_run_id" not in manifest:
                promoted.add(v)
        return promoted

    def promoted_history(self) -> list[str]:
        """return promotion history filtered to actually-promoted versions, deduplicating runs."""

        promoted = self.promoted_versions()
        out: list[str] = []
        for v in self._read_history():
            if v in promoted and (not out or out[-1] != v):
                out.append(v)
        return out

    def rollback(
        self,
        target_version: str | None = None,
        *,
        _after_swap_hook: Callable[[], None] | None = None,
    ) -> str:
        """W4/W5: return to previously promoted version or an explicit promoted target."""

        with self._lock_ctx():
            raw_history, seq = self._reconcile_unlocked()
            promoted = self.promoted_versions()
            history = [v for v in raw_history if v in promoted]
            # collapse consecutive duplicates
            dedup: list[str] = []
            for v in history:
                if not dedup or dedup[-1] != v:
                    dedup.append(v)
            history = dedup

            current = self.store.read_current_target()
            if target_version is not None:
                if target_version not in self.store.list_versions():
                    raise FileNotFoundError(f"Unknown version {target_version!r}")
                if target_version not in promoted:
                    raise ValueError(
                        f"Cannot rollback to {target_version!r}: version was never promoted"
                        " (gate-rejected candidates cannot become current)"
                    )
                self.store.verify_version(target_version)
                self.store._swap_current(target_version)
                if _after_swap_hook is not None:
                    _after_swap_hook()
                if target_version in history:
                    new_history = history[: history.index(target_version) + 1]
                else:
                    new_history = history + [target_version]
                seq += 1
                self._write_state(new_history, seq)
                self._emit_b(
                    seq=seq,
                    op="ROLLBACK",
                    version=target_version,
                    current_before=current,
                    current_after=target_version,
                    history_before=raw_history,
                    history_after=new_history,
                    result="rolled_back",
                )
                self.current_promoted_check()
                return target_version

            if current in history:
                idx = history.index(current)
            else:
                idx = len(history)
            if idx <= 0:
                raise RuntimeError("Cannot rollback: no previously promoted version")
            target = history[idx - 1]
            if target == current:
                raise RuntimeError("Cannot rollback: no previously promoted version")
            self.store.verify_version(target)
            self.store._swap_current(target)
            if _after_swap_hook is not None:
                _after_swap_hook()
            new_history = history[:idx]
            seq += 1
            self._write_state(new_history, seq)
            self._emit_b(
                seq=seq,
                op="ROLLBACK",
                version=target,
                current_before=current,
                current_after=target,
                history_before=raw_history,
                history_after=new_history,
                result="rolled_back",
            )
            self.current_promoted_check()
            return target
