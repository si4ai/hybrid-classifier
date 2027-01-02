"""Pre-flight anti-leakage, locked-test hash, hygiene, and empty-input guard checks."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping, Sequence

from hybrid_classifier.config.schema import HygieneConfig
from hybrid_classifier.models import Item


class PreflightError(ValueError):
    """raised when a fail-closed pre-flight check fails."""


@dataclass(frozen=True)
class PreflightReport:
    ok: bool
    test_sha256: str | None = None
    test_hash_verified: bool = False
    overlap_counts: dict[str, int] = field(default_factory=dict)
    hygiene_violations: tuple[str, ...] = ()
    label_leakage_rate: float = 0.0
    empty_input_guard_ok: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "test_sha256": self.test_sha256,
            "test_hash_verified": self.test_hash_verified,
            "overlap_counts": dict(self.overlap_counts),
            "hygiene_violations": list(self.hygiene_violations),
            "label_leakage_rate": round(self.label_leakage_rate, 6),
            "empty_input_guard_ok": self.empty_input_guard_ok,
        }


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_text(text: str) -> str:
    return " ".join(str(text or "").strip().lower().split())


def _resolve_expected_hash(
    test_path: Path,
    *,
    expected_sha256: str | None = None,
    hashes_file: str | Path | None = None,
    ledger_path: str | Path | None = None,
    classifier: str | None = None,
) -> str | None:
    if expected_sha256:
        return expected_sha256.strip().lower()
    candidates = {test_path.name, str(test_path), str(test_path.resolve())}
    if hashes_file:
        raw = json.loads(Path(hashes_file).read_text(encoding="utf-8"))
        splits = raw.get("splits", raw) if isinstance(raw, dict) else {}
        if isinstance(splits, Mapping):
            for key, val in splits.items():
                if key in candidates or Path(str(key)).name == test_path.name:
                    return str(val).strip().lower()
        raise PreflightError(
            f"locked test file {test_path.name!r} not found in hashes file {hashes_file}"
        )
    if ledger_path:
        raw = json.loads(Path(ledger_path).read_text(encoding="utf-8"))
        if isinstance(raw, Mapping):
            loops = raw.get("loops")
            if isinstance(loops, Mapping) and classifier and classifier in loops:
                loop_entry = loops[classifier]
                if isinstance(loop_entry, Mapping):
                    for key in ("locked_test_sha256", "test_sha256"):
                        if loop_entry.get(key):
                            return str(loop_entry[key]).strip().lower()
                    split_hashes = loop_entry.get("split_hashes")
                    if isinstance(split_hashes, Mapping):
                        for k, v in split_hashes.items():
                            if k in candidates or Path(str(k)).name == test_path.name:
                                return str(v).strip().lower()
            split_hashes = raw.get("split_hashes") or raw.get("splits")
            if isinstance(split_hashes, Mapping):
                for k, v in split_hashes.items():
                    if k in candidates or Path(str(k)).name == test_path.name:
                        return str(v).strip().lower()
        raise PreflightError(
            f"locked test hash for {test_path.name!r} not found in ledger {ledger_path}"
        )
    return None


def verify_locked_test_hash(
    test_path: str | Path,
    *,
    expected_sha256: str | None = None,
    hashes_file: str | Path | None = None,
    ledger_path: str | Path | None = None,
    classifier: str | None = None,
) -> tuple[str, bool]:
    """compute SHA-256 of test_path and verify against expected hash if supplied."""
    path = Path(test_path)
    if not path.is_file():
        raise PreflightError(f"locked test split not found: {path}")
    actual = sha256_file(path)
    expected = _resolve_expected_hash(
        path,
        expected_sha256=expected_sha256,
        hashes_file=hashes_file,
        ledger_path=ledger_path,
        classifier=classifier,
    )
    if expected is None:
        return actual, False
    if len(expected) < 8:
        raise PreflightError(f"expected test SHA-256 prefix must be at least 8 hex chars, got {expected!r}")
    if not actual.startswith(expected):
        raise PreflightError(
            f"locked test SHA-256 mismatch for {path.name}: expected {expected}, got {actual}"
        )
    return actual, True


def check_split_overlap(
    train_items: Sequence[Item],
    *,
    val_items: Sequence[Item] | None = None,
    test_items: Sequence[Item] | None = None,
) -> dict[str, int]:
    """Fail closed on train/test or val/test overlap by item_id or normalized text."""

    def _keys(items: Sequence[Item]) -> tuple[set[str], set[str]]:
        ids = {it.id for it in items if it.id}
        texts = {_normalize_text(it.text) for it in items if _normalize_text(it.text)}
        return ids, texts

    tr_ids, tr_texts = _keys(train_items)
    counts: dict[str, int] = {
        "train_val_id": 0,
        "train_val_text": 0,
        "train_test_id": 0,
        "train_test_text": 0,
        "val_test_id": 0,
        "val_test_text": 0,
    }
    if val_items:
        va_ids, va_texts = _keys(val_items)
        counts["train_val_id"] = len(tr_ids & va_ids)
        counts["train_val_text"] = len(tr_texts & va_texts)
    else:
        va_ids, va_texts = set(), set()

    if test_items:
        te_ids, te_texts = _keys(test_items)
        counts["train_test_id"] = len(tr_ids & te_ids)
        counts["train_test_text"] = len(tr_texts & te_texts)
        counts["val_test_id"] = len(va_ids & te_ids)
        counts["val_test_text"] = len(va_texts & te_texts)

    leaks = [
        f"{k}={v}"
        for k, v in counts.items()
        if k != "train_val_id" and k != "train_val_text" and v > 0
    ]
    if leaks:
        raise PreflightError(
            "split overlap leakage detected against locked test split: " + ", ".join(leaks)
        )
    if counts["train_val_id"] > 0 or counts["train_val_text"] > 0:
        raise PreflightError(
            f"split overlap leakage detected between train and val: "
            f"train_val_id={counts['train_val_id']}, train_val_text={counts['train_val_text']}"
        )
    return counts


def run_hygiene_scan(
    items: Sequence[Item],
    gold_labels: Sequence[Sequence[str]],
    hygiene: HygieneConfig,
    *,
    extra_patterns: Sequence[str] = (),
    extra_hook: Sequence[str] = (),
    check_label_leakage: bool = False,
    input_path: str | Path | None = None,
) -> tuple[tuple[str, ...], float]:
    """Run generic configurable regex, hook, and label-word leakage checks."""
    violations: list[str] = []
    patterns = list(hygiene.forbidden_patterns) + list(extra_patterns)
    compiled: list[tuple[str, re.Pattern[str]]] = []
    for pat in patterns:
        try:
            compiled.append((pat, re.compile(pat)))
        except re.error as exc:
            raise PreflightError(f"invalid hygiene regex {pat!r}: {exc}") from exc

    for idx, item in enumerate(items):
        text = str(item.text or "")
        for pat_str, rx in compiled:
            if rx.search(text):
                violations.append(f"row {idx} ({item.id}) matched forbidden pattern {pat_str!r}")
                if len(violations) >= 20:
                    break
        if len(violations) >= 20:
            break

    leak_rate = 0.0
    do_leak = bool(hygiene.check_label_leakage or check_label_leakage)
    if do_leak and items and gold_labels:
        leaked = 0
        for item, labels in zip(items, gold_labels):
            low = str(item.text or "").lower()
            for lbl in labels:
                tok = str(lbl).strip().lower()
                if len(tok) >= 3 and re.search(rf"\b{re.escape(tok)}\b", low):
                    leaked += 1
                    break
        leak_rate = leaked / float(len(items))
        if leak_rate > hygiene.max_label_leakage_rate:
            violations.append(
                f"label-word leakage rate {leak_rate:.4f} exceeds max_label_leakage_rate "
                f"{hygiene.max_label_leakage_rate:.4f} ({leaked}/{len(items)} rows)"
            )

    hook = list(extra_hook) if extra_hook else list(hygiene.hook_command)
    if hook:
        cmd = list(hook)
        if input_path is not None:
            cmd.append(str(input_path))
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise PreflightError(f"hygiene hook failed to execute: {exc}") from exc
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
            violations.append(f"hygiene hook exited {proc.returncode}: {detail[:200]}")

    if violations:
        raise PreflightError("pre-flight hygiene check failed: " + "; ".join(violations[:5]))
    return tuple(violations), leak_rate


def check_empty_input_guard(
    catalog: Any,
    classifier_name: str,
    *,
    profile: str | None = None,
    version: str | None = None,
) -> bool:
    """Verify the trained classifier handles empty/whitespace/empty-signals rows safely."""
    task = getattr(catalog.config.classifiers.get(classifier_name), "task", "classifier")
    if task in ("pairwise", "similarity"):
        probes = [
            Item(id="__empty_guard_1", text="", metadata={"left": "", "right": ""}),
            Item(id="__empty_guard_2", text="   ", metadata={"left": "  ", "right": "  ", "signals": {}}),
        ]
    else:
        probes = [
            Item(id="__empty_guard_1", text="", metadata={}),
            Item(id="__empty_guard_2", text="   ", metadata={"signals": {}}),
        ]
    profiles = (profile,) if profile else None
    try:
        if version is not None:
            preds = catalog.predict(classifier_name, probes, profiles=profiles, allow_judge=False, version=version)
        else:
            preds = catalog.predict(classifier_name, probes, profiles=profiles, allow_judge=False)
    except Exception as exc:
        raise PreflightError(f"empty_input_guard failed during prediction: {exc}") from exc
    if len(preds) != len(probes):
        raise PreflightError("empty_input_guard returned unexpected prediction count")
    for pred in preds:
        for score in getattr(pred, "scores", {}).values():
            val = float(score)
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise PreflightError(f"empty_input_guard produced invalid probability: {val!r}")
    return True


def run_preflight(
    *,
    train_items: Sequence[Item],
    train_gold: Sequence[Sequence[str]],
    hygiene: HygieneConfig,
    val_items: Sequence[Item] | None = None,
    test_items: Sequence[Item] | None = None,
    test_path: str | Path | None = None,
    expected_test_sha256: str | None = None,
    hashes_file: str | Path | None = None,
    ledger_path: str | Path | None = None,
    classifier: str | None = None,
    extra_patterns: Sequence[str] = (),
    extra_hook: Sequence[str] = (),
    check_label_leakage: bool = False,
    input_path: str | Path | None = None,
) -> PreflightReport:
    """Run all pre-training anti-leakage and hygiene checks (fail closed)."""
    test_sha: str | None = None
    verified = False
    if test_path is not None:
        test_sha, verified = verify_locked_test_hash(
            test_path,
            expected_sha256=expected_test_sha256,
            hashes_file=hashes_file,
            ledger_path=ledger_path,
            classifier=classifier,
        )
    overlaps = check_split_overlap(train_items, val_items=val_items, test_items=test_items)
    violations, leak_rate = run_hygiene_scan(
        train_items,
        train_gold,
        hygiene,
        extra_patterns=extra_patterns,
        extra_hook=extra_hook,
        check_label_leakage=check_label_leakage,
        input_path=input_path,
    )
    return PreflightReport(
        ok=True,
        test_sha256=test_sha,
        test_hash_verified=verified,
        overlap_counts=overlaps,
        hygiene_violations=violations,
        label_leakage_rate=leak_rate,
    )
