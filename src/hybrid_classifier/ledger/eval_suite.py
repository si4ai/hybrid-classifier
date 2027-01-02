"""Generic deterministic eval-suite runner over TOML-declared classifier packs."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]

from contextlib import contextmanager
import os
from typing import Iterator

from hybrid_classifier.cli.main import _load_jsonl_items, _normalize_label_key_gold
from hybrid_classifier.config.loader import load_config
from hybrid_classifier.models import Item
from hybrid_classifier.runtime.catalog import ClassifierCatalog
from hybrid_classifier.training.gates import compute_eval_metrics


class EvalSuiteError(ValueError):
    """error for invalid eval-suite manifests."""


@contextmanager
def _working_directory(path: Path) -> Iterator[None]:
    prev = Path.cwd()
    os.chdir(str(path))
    try:
        yield
    finally:
        os.chdir(str(prev))


def _load_jsonl(
    path: Path,
    *,
    cfg: Any | None = None,
    classifier: str | None = None,
    include_top_level_signals: bool = True,
) -> tuple[list[Item], list[list[str]]]:
    items, gold = _load_jsonl_items(path, include_top_level_signals=include_top_level_signals)
    if cfg is not None and classifier is not None:
        gold = _normalize_label_key_gold(cfg, classifier, gold)
    return items, gold


def _eval_pack_inprocess(
    pack: Mapping[str, Any],
    base_dir: Path,
) -> dict[str, Any]:
    cwd = Path(pack["cwd"]) if pack.get("cwd") else base_dir
    if not cwd.is_absolute():
        cwd = (base_dir / cwd).resolve()
    cfg_path = Path(pack["config"])
    if not cfg_path.is_absolute():
        cfg_path = (cwd / cfg_path).resolve()
    input_path = Path(pack["input"])
    if not input_path.is_absolute():
        input_path = (cwd / input_path).resolve()

    classifier = str(pack["classifier"])
    profile = str(pack.get("profile", "balanced"))
    with _working_directory(cwd):
        cfg = load_config(cfg_path)
        catalog = ClassifierCatalog(cfg)
        include_signals = catalog.artifact_includes_top_level_signals(classifier)
        items, gold = _load_jsonl(
            input_path,
            cfg=cfg,
            classifier=classifier,
            include_top_level_signals=include_signals,
        )
        spec = cfg.classifiers[classifier]

        t0 = time.perf_counter()
        preds = catalog.predict(classifier, items, profiles=(profile,), allow_judge=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_item_ms = [elapsed_ms / max(1, len(items))] * len(items)
    metrics = compute_eval_metrics(
        preds,
        gold,
        spec.labels,
        profile,
        latencies_ms=per_item_ms,
    )
    return {
        "n_samples": len(items),
        "metrics": metrics,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def _eval_pack_subprocess(
    pack: Mapping[str, Any],
    base_dir: Path,
    hc_bin: str,
) -> dict[str, Any]:
    cwd = Path(pack["cwd"]) if pack.get("cwd") else base_dir
    if not cwd.is_absolute():
        cwd = (base_dir / cwd).resolve()
    cfg_path = Path(pack["config"])
    if not cfg_path.is_absolute():
        cfg_path = (cwd / cfg_path).resolve()
    input_path = Path(pack["input"])
    if not input_path.is_absolute():
        input_path = (cwd / input_path).resolve()

    classifier = str(pack["classifier"])
    profile = str(pack.get("profile", "balanced"))
    cmd = [
        hc_bin,
        "predict",
        "--config",
        str(cfg_path),
        "--classifier",
        classifier,
        "--profile",
        profile,
        "--input",
        str(input_path),
        "--no-judge",
        "--json",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, check=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise EvalSuiteError(
            f"candidate binary exited {proc.returncode} on pack {pack.get('name')}: {proc.stderr.strip()}"
        )
    rows = json.loads(proc.stdout)
    with _working_directory(cwd):
        cfg = load_config(cfg_path)
    _, gold = _load_jsonl(input_path, cfg=cfg, classifier=classifier)
    tp = fp = fn = 0
    for row, g in zip(rows, gold):
        gset = set(g)
        prof_data = (row.get("profiles") or {}).get(profile, {})
        accepted = set(prof_data.get("accepted") or row.get("accepted_labels") or [])
        tp += len(accepted & gset)
        fp += len(accepted - gset)
        fn += len(gset - accepted)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "n_samples": len(gold),
        "metrics": {"micro_f1": round(f1, 6), "precision": round(prec, 6), "recall": round(rec, 6)},
        "elapsed_ms": round(elapsed_ms, 2),
    }


def run_eval_suite(
    suite_path: str | Path,
    *,
    hc_bin: str | None = None,
) -> dict[str, Any]:
    """Run all packs declared in a TOML eval-suite manifest and compare against baselines."""

    spath = Path(suite_path).resolve()
    if not spath.is_file():
        raise EvalSuiteError(f"eval suite manifest not found: {spath}")
    manifest = tomllib.loads(spath.read_text(encoding="utf-8"))
    packs = manifest.get("packs")
    if not isinstance(packs, list) or not packs:
        raise EvalSuiteError(f"eval suite {spath} must define a non-empty [[packs]] array")

    suite_name = str(manifest.get("name") or spath.stem)
    default_max_reg = float(manifest.get("max_regression", 0.0))

    results: list[dict[str, Any]] = []
    all_ok = True
    for idx, pack in enumerate(packs):
        if not isinstance(pack, Mapping):
            raise EvalSuiteError(f"pack entry #{idx} must be a TOML table")
        name = str(pack.get("name") or f"pack-{idx + 1}")
        for req in ("config", "classifier", "input"):
            if not pack.get(req):
                raise EvalSuiteError(f"pack {name!r} is missing required field {req!r}")
        baseline = pack.get("baseline_metrics") if isinstance(pack.get("baseline_metrics"), Mapping) else {}
        max_reg = float(pack.get("max_regression", default_max_reg))

        try:
            outcome = (
                _eval_pack_subprocess(pack, spath.parent, hc_bin)
                if hc_bin
                else _eval_pack_inprocess(pack, spath.parent)
            )
            cand_metrics = outcome["metrics"]
            deltas: dict[str, float] = {}
            failures: list[str] = []
            for metric_name, base_val in baseline.items():
                if isinstance(base_val, bool) or not isinstance(base_val, (int, float)):
                    continue
                cand_val = cand_metrics.get(metric_name)
                if not isinstance(cand_val, (int, float)) or isinstance(cand_val, bool):
                    failures.append(f"missing_metric:{metric_name}")
                    continue
                delta = round(float(cand_val) - float(base_val), 6)
                deltas[metric_name] = delta
                if delta < -max_reg - 1e-12:
                    failures.append(
                        f"regression:{metric_name} ({float(cand_val):.4f} vs baseline {float(base_val):.4f}, delta {delta:+.4f})"
                    )
            pack_ok = len(failures) == 0
            if not pack_ok:
                all_ok = False
            results.append(
                {
                    "name": name,
                    "classifier": str(pack["classifier"]),
                    "ok": pack_ok,
                    "n_samples": outcome["n_samples"],
                    "elapsed_ms": outcome["elapsed_ms"],
                    "candidate_metrics": cand_metrics,
                    "baseline_metrics": dict(baseline),
                    "deltas": deltas,
                    "failures": failures,
                }
            )
        except Exception as exc:
            all_ok = False
            results.append(
                {
                    "name": name,
                    "classifier": str(pack.get("classifier", "")),
                    "ok": False,
                    "failures": [str(exc)],
                }
            )

    return {
        "suite": suite_name,
        "manifest": str(spath),
        "ok": all_ok,
        "passed": sum(1 for r in results if r["ok"]),
        "total": len(results),
        "packs": results,
    }
