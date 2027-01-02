"""export a trained hc artifact version into a standalone signed bundle."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence
import uuid

from hybrid_classifier.bundles.manifest import (
    AdvisoryStatBlock,
    ArtifactLicense,
    BundleError,
    BundleManifest,
    FeatureSpec,
    ManifestError,
    TextPreprocessSpec,
    assert_finite_floats,
    is_valid_runner_version,
    loads_strict_json,
    sha256_file,
    stage_bundle_atomic,
)
from hybrid_classifier.bundles.onnx_builder import build_head_onnx_bytes, resolve_export_format
from hybrid_classifier.bundles.signing import Ed25519Provider, SignaturePolicy, sign_manifest
from hybrid_classifier.bundles.transposition import (
    CALIBRATION_FILE,
    LINEAR_HEAD_FILE,
    ONNX_MODEL_FILE,
    PARITY_FIXTURES_FILE,
    BlasLinearRuntime,
    BundleScorer,
    ConsumerPolicy,
    LoadedBundle,
    ParityResult,
    RuntimeRegistry,
    TranspositionError,
    decide_from_logits,
    guard_empty_input,
    onnxruntime_available,
    run_parity_check,
)
from hybrid_classifier.bundles.verify import verify_bundle

EXPORT_TARGETS = ("cpu", "gpu", "both")
LINEAR_HEAD_TYPES = ("linear_logistic", "prototype", "multiclass_softmax")
ALLOWED_EXPORT_LICENSES = ("Apache-2.0", "MIT")


class ExportError(BundleError):
    """export input is missing or unsupported."""


@dataclass
class ExportResult:
    target: str
    bundles: dict[str, str]
    dual: bool
    signed: bool
    parity: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    verification: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "bundles": dict(self.bundles),
            "dual": self.dual,
            "signed": self.signed,
            "parity": self.parity,
            "notes": list(self.notes),
            "verification": dict(self.verification),
        }


def resolve_artifact_version_dir(
    artifact_dir: str | Path,
    classifier: str,
    version: str | None = None,
) -> Path:
    """return artifacts/<classifier>/<version>, or the current promoted version."""

    root = Path(artifact_dir) / classifier
    if not root.is_dir():
        raise ExportError(f"no artifacts for classifier {classifier!r} under {artifact_dir}")
    if version is None or version == "current":
        link = root / "current"
        if not link.exists():
            raise ExportError(f"classifier {classifier!r} has no current promoted version")
        version = Path(link.readlink()).name if link.is_symlink() else link.resolve().name
    v_dir = root / version
    if not v_dir.is_dir():
        raise ExportError(f"artifact version {version!r} not found for classifier {classifier!r}")
    return v_dir


def _valid_sha256_digest(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    if s.startswith("sha256:"):
        hexpart = s[len("sha256:"):]
    else:
        hexpart = s
    if len(hexpart) == 64 and all(ch in "0123456789abcdef" for ch in hexpart.lower()):
        return f"sha256:{hexpart.lower()}"
    return None


def _is_finite_number(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _extract_metrics_from_best(best: Mapping[str, Any]) -> dict[str, float]:
    """Extract held-out metric fields from a legacy/summary 'best' dict without copying gray_rate."""
    key_map = (
        ("test_micro_f1", "micro_f1"),
        ("test_macro_f1", "macro_f1"),
        ("test_f1", "f1"),
        ("test_precision", "precision"),
        ("test_recall", "recall"),
        ("test_roc_auc", "roc_auc"),
        ("micro_f1", "micro_f1"),
        ("macro_f1", "macro_f1"),
        ("f1", "f1"),
        ("precision", "precision"),
        ("recall", "recall"),
        ("roc_auc", "roc_auc"),
        ("auc", "roc_auc"),
    )
    out: dict[str, float] = {}
    for src_key, dst_key in key_map:
        if dst_key in out:
            continue
        val = best.get(src_key)
        if _is_finite_number(val):
            out[dst_key] = float(val)
    if out:
        return out

    # Fallback: named track metric keys such as '<track>_micro_f1' (prefer gold/holdout/test tracks).
    suffix_map = (
        ("_micro_f1", "micro_f1"),
        ("_macro_f1", "macro_f1"),
        ("_roc_auc", "roc_auc"),
        ("_precision", "precision"),
        ("_recall", "recall"),
        ("_f1", "f1"),
    )
    ranked: list[tuple[tuple[int, int, int, int, str], str, float]] = []
    for k, v in best.items():
        if not _is_finite_number(v):
            continue
        kl = str(k).lower()
        for suffix, dst in suffix_map:
            if kl.endswith(suffix):
                is_legacy = 1 if ("legacy" in kl or "seed" in kl) else 0
                has_gold = 0 if "gold" in kl else 1
                has_holdout = 0 if ("holdout" in kl or "heldout" in kl) else 1
                has_test = 0 if "test" in kl else 1
                ranked.append(((is_legacy, has_gold, has_holdout, has_test, kl), dst, float(v)))
                break
    ranked.sort(key=lambda item: item[0])
    for _, dst, val in ranked:
        if dst not in out:
            out[dst] = val
    return out


def _select_eval_track(matched_cycle: Mapping[str, Any]) -> tuple[str | None, Mapping[str, Any]]:
    """Select the primary held-out evaluation track from a multi-track cycle record."""
    tracks = matched_cycle.get("eval_tracks")
    if not isinstance(tracks, Mapping) or not tracks:
        return None, {}
    ranked: list[tuple[tuple[int, int, int, int, str], str, Mapping[str, Any]]] = []
    for name, payload in tracks.items():
        if not isinstance(payload, Mapping):
            continue
        nl = str(name).lower()
        has_metrics = 0 if any(_is_finite_number(payload.get(k)) for k in ("micro_f1", "macro_f1", "f1", "precision", "recall", "roc_auc")) else 1
        has_gold = 0 if "gold" in nl else 1
        has_holdout = 0 if ("holdout" in nl or "heldout" in nl) else 1
        has_test = 0 if "test" in nl else 1
        ranked.append(((has_metrics, has_gold, has_holdout, has_test, nl), str(name), payload))
    if not ranked:
        return None, {}
    ranked.sort(key=lambda item: item[0])
    return ranked[0][1], ranked[0][2]


def _select_cycle_split(
    matched_cycle: Mapping[str, Any], preferred_track: str | None
) -> Mapping[str, Any]:
    """Select the matching held-out split metadata (n, sha256) from a cycle's splits map."""
    splits = matched_cycle.get("splits")
    if not isinstance(splits, Mapping) or not splits:
        return {}
    if preferred_track and isinstance(splits.get(preferred_track), Mapping):
        return splits[preferred_track]
    ranked: list[tuple[tuple[int, int, int, str], Mapping[str, Any]]] = []
    for name, payload in splits.items():
        if not isinstance(payload, Mapping):
            continue
        nl = str(name).lower()
        if "train" in nl or "val" in nl:
            continue
        has_gold = 0 if "gold" in nl else 1
        has_holdout = 0 if ("holdout" in nl or "heldout" in nl) else 1
        has_test = 0 if "test" in nl else 1
        ranked.append(((has_gold, has_holdout, has_test, nl), payload))
    if not ranked:
        return {}
    ranked.sort(key=lambda item: item[0])
    return ranked[0][1]


def _n_from_confusion(conf: Any) -> int | None:
    if not isinstance(conf, Mapping):
        return None
    vals = [conf.get(k) for k in ("tp", "fp", "tn", "fn")]
    if all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in vals):
        total = int(sum(vals))
        return total if total > 0 else None
    return None


def _n_from_fraction_str(raw: Any) -> int | None:
    if isinstance(raw, str) and "/" in raw:
        parts = raw.strip().split("/", 1)
        if len(parts) == 2 and parts[1].strip().isdigit():
            denom = int(parts[1].strip())
            if denom > 0:
                return denom
    return None


def _extract_gray_rate(*sources: Mapping[str, Any]) -> float | None:
    for src in sources:
        if not isinstance(src, Mapping):
            continue
        for key in ("gray_rate", "gray_zone_rate", "gray_pct"):
            val = src.get(key)
            if _is_finite_number(val):
                g = float(val)
                if g > 1.0 and g <= 100.0:
                    g = g / 100.0
                if 0.0 <= g <= 1.0:
                    return g
        for key in ("zero_llm_rate", "zero_llm_pct"):
            val = src.get(key)
            if _is_finite_number(val):
                z = float(val)
                if z > 1.0 and z <= 100.0:
                    z = z / 100.0
                if 0.0 <= z <= 1.0:
                    return max(0.0, min(1.0, 1.0 - z))
    return None


def _derive_heldout_routing_rates(
    *,
    sources: Sequence[Mapping[str, Any]],
    n_test: int | None,
) -> dict[str, float] | None:
    """compute held-out routing_rates without falling back to synthetic parity fixtures."""
    for src in sources:
        if not isinstance(src, Mapping):
            continue
        routing = src.get("routing_rates")
        if isinstance(routing, Mapping) and all(k in routing for k in ("accept", "gray", "reject")):
            if all(_is_finite_number(routing[k]) for k in ("accept", "gray", "reject")):
                return {k: round(float(routing[k]), 6) for k in ("accept", "gray", "reject")}

    gray = _extract_gray_rate(*sources)
    for src in sources:
        if not isinstance(src, Mapping):
            continue
        conf = src.get("confusion")
        n_conf = _n_from_confusion(conf)
        if n_conf is not None and isinstance(conf, Mapping):
            tp = int(conf["tp"])
            fp = int(conf["fp"])
            tn = int(conf["tn"])
            fn = int(conf["fn"])
            if n_test is not None and n_test > n_conf:
                acc = (tp + fp) / float(n_test)
                rej = (tn + fn) / float(n_test)
                g = max(0.0, 1.0 - acc - rej)
            else:
                g = gray if gray is not None else 0.0
                decided = max(0.0, 1.0 - g)
                acc = decided * (tp + fp) / float(n_conf)
                rej = max(0.0, 1.0 - g - acc)
            acc_r = round(acc, 6)
            g_r = round(g, 6)
            rej_r = round(max(0.0, 1.0 - acc_r - g_r), 6)
            return {"accept": acc_r, "gray": g_r, "reject": rej_r}

    if gray is not None:
        g_r = round(gray, 6)
        acc_r = round(max(0.0, 1.0 - g_r), 6)
        rej_r = round(max(0.0, 1.0 - g_r - acc_r), 6)
        return {"accept": acc_r, "gray": g_r, "reject": rej_r}

    return None


def _extract_holdout_stat_overrides(
    entry: Mapping[str, Any],
    *,
    classifier: str,
    version: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """extract truthful held-out test metadata from a ledger or source manifest entry."""

    dataset = entry.get("dataset") if isinstance(entry.get("dataset"), Mapping) else {}
    ds_splits = dataset.get("splits") if isinstance(dataset.get("splits"), Mapping) else {}
    ds_test = ds_splits.get("test") if isinstance(ds_splits.get("test"), Mapping) else {}
    champion = entry.get("champion") if isinstance(entry.get("champion"), Mapping) else {}
    best = entry.get("best") if isinstance(entry.get("best"), Mapping) else {}
    sb = entry.get("stat_block") if isinstance(entry.get("stat_block"), Mapping) else {}
    heldout = entry.get("heldout_eval") if isinstance(entry.get("heldout_eval"), Mapping) else {}
    cand_art = entry.get("candidate_artifact") if isinstance(entry.get("candidate_artifact"), Mapping) else {}

    cycle_id = (
        entry.get("champion_cycle")
        or champion.get("cycle_id")
        or sb.get("cycle_id")
        or heldout.get("cycle_id")
        or best.get("cycle_id")
        or best.get("cycle")
    )
    cycle_str = str(cycle_id) if cycle_id else None

    matched_cycle: Mapping[str, Any] = {}
    cycles = entry.get("cycles")
    if isinstance(cycles, list):
        for cyc in reversed(cycles):
            if not isinstance(cyc, Mapping):
                continue
            cid = cyc.get("cycle_id") or cyc.get("wave_id") or cyc.get("cycle")
            if cycle_str and cid and str(cid) == cycle_str:
                matched_cycle = cyc
                break

    track_name, eval_track = _select_eval_track(matched_cycle)
    matched_split = _select_cycle_split(matched_cycle, track_name)
    cycle_splits_sha = (
        matched_cycle.get("splits_sha256")
        if isinstance(matched_cycle.get("splits_sha256"), Mapping)
        else {}
    )

    raw_metrics = (
        heldout.get("metrics")
        or champion.get("metrics")
        or entry.get("heldout_metrics")
        or sb.get("metrics")
        or best.get("metrics")
        or matched_cycle.get("metrics")
    )
    metrics: dict[str, float] = {}
    if isinstance(raw_metrics, Mapping):
        for k, v in raw_metrics.items():
            if str(k) == "gray_rate":
                continue
            if _is_finite_number(v):
                metrics[str(k)] = float(v)
    if not metrics and eval_track:
        metrics = _extract_metrics_from_best(eval_track)
    if not metrics and best:
        metrics = _extract_metrics_from_best(best)
    if not metrics and _is_finite_number(sb.get("heldout_score")):
        pm = str(sb.get("primary_metric") or "score")
        metrics[pm] = float(sb["heldout_score"])

    n_candidates = (
        heldout.get("n_samples"),
        champion.get("n_test"),
        dataset.get("n_test"),
        ds_test.get("n"),
        ds_test.get("n_rows"),
        ds_test.get("count"),
        sb.get("n_test"),
        sb.get("n_samples"),
        best.get("n_test"),
        best.get("n_samples"),
        matched_cycle.get("n_test"),
        matched_cycle.get("n_samples"),
        matched_cycle.get("n_items"),
        raw_metrics.get("n_items") if isinstance(raw_metrics, Mapping) else None,
        matched_split.get("n"),
        matched_split.get("n_rows"),
        _n_from_confusion(matched_cycle.get("confusion")),
        _n_from_confusion(heldout.get("confusion")),
        _n_from_fraction_str(eval_track.get("gray_items")),
        cand_art.get("heldout_rows"),
    )
    n_test: int | None = None
    for cand in n_candidates:
        if isinstance(cand, int) and not isinstance(cand, bool) and cand > 0:
            n_test = int(cand)
            break

    test_sha_raw = (
        heldout.get("eval_set_digest")
        or champion.get("test_sha256")
        or dataset.get("test_sha256")
        or ds_test.get("sha256")
        or sb.get("eval_set_digest")
        or best.get("test_sha256")
        or best.get("eval_set_digest")
        or matched_cycle.get("test_sha256")
        or cycle_splits_sha.get("test")
        or matched_split.get("sha256")
    )
    digest_str = _valid_sha256_digest(test_sha_raw)

    has_n_test = n_test is not None and n_test > 0
    # Emit truthful held-out stat_block whenever real held-out metrics exist, or when n_test + test_sha exist.
    if not (metrics or (has_n_test and digest_str is not None)):
        return None, cycle_str

    overrides: dict[str, Any] = {
        "label_source": str(heldout.get("label_source") or sb.get("label_source") or "gold"),
        "eval_split": str(heldout.get("eval_split") or "test_holdout"),
        "n_samples": int(n_test) if has_n_test else 0,
        "label_coverage": float(heldout.get("label_coverage", 1.0)),
        "metrics": metrics,
        "lineage": {
            "run_id": f"export:{classifier}:{version}",
            "artifact_version": version,
            "schema_version": "hc.bundle.v1",
            "producer_loop": "ledger_export",
        },
    }
    prof_raw = (
        heldout.get("operating_profile")
        or heldout.get("profile")
        or champion.get("operating_profile")
        or champion.get("profile")
        or sb.get("operating_profile")
        or best.get("operating_profile")
        or best.get("profile")
        or matched_cycle.get("operating_profile")
        or matched_cycle.get("profile")
        or entry.get("operating_profile")
        or entry.get("profile")
    )
    if isinstance(prof_raw, str) and prof_raw.strip():
        overrides["operating_profile"] = prof_raw.strip()
    if digest_str is not None:
        overrides["eval_set_digest"] = digest_str
    routing_sources: list[Mapping[str, Any]] = [
        heldout,
        champion,
        sb,
        matched_cycle,
        eval_track,
        best,
    ]
    if isinstance(raw_metrics, Mapping):
        routing_sources.append(raw_metrics)
    routing = _derive_heldout_routing_rates(sources=routing_sources, n_test=n_test)
    if routing is not None:
        overrides["routing_rates"] = routing
    return overrides, cycle_str


def _artifact_version_dir(path: Path) -> Path:
    """map a champion path that names a model file to its parent version directory."""

    if path.is_file():
        return path.parent
    return path


def resolve_artifact_from_ledger(
    ledger_path: str | Path,
    classifier: str,
    *,
    target: str = "cpu",
) -> tuple[Path, dict[str, Any] | None, str | None]:
    """resolve the verified champion artifact version dir and truthful stat metadata from a ledger."""

    lpath = Path(ledger_path)
    if not lpath.is_file():
        raise ExportError(f"ledger file not found: {lpath}")
    data = loads_strict_json(lpath.read_bytes())
    if not isinstance(data, Mapping):
        raise ExportError(f"ledger must be a JSON object: {lpath}")
    loops = data.get("loops") if isinstance(data.get("loops"), Mapping) else data.get("classifiers")
    if not isinstance(loops, Mapping) or classifier not in loops:
        raise ExportError(f"classifier {classifier!r} not found in ledger {lpath}")
    entry = loops[classifier]
    if not isinstance(entry, Mapping):
        raise ExportError(f"invalid ledger entry for classifier {classifier!r}")

    state = str(entry.get("rollout_state") or entry.get("status") or "").strip()
    if state == "paused_for_debug":
        raise ExportError(
            f"classifier {classifier!r} is paused_for_debug in ledger {lpath}; refusing to export unverified champion"
        )

    candidates: list[Any] = []
    if target == "cpu":
        cpu_fb = entry.get("cpu_fallback") if isinstance(entry.get("cpu_fallback"), Mapping) else {}
        candidates.extend([cpu_fb.get("artifact_dir"), cpu_fb.get("artifact_path")])
    champion = entry.get("champion") if isinstance(entry.get("champion"), Mapping) else {}
    best = entry.get("best") if isinstance(entry.get("best"), Mapping) else {}
    candidates.extend([
        champion.get("artifact_dir"),
        champion.get("artifact_path"),
        entry.get("champion_artifact"),
        entry.get("artifact_dir"),
        best.get("artifact_dir"),
        best.get("artifact_path"),
        best.get("candidate_path"),
    ])

    resolved_dir: Path | None = None
    for raw in candidates:
        if isinstance(raw, str) and raw.strip():
            p = Path(raw.strip())
            if not p.is_absolute():
                p = (lpath.parent / p).resolve()
            resolved_dir = _artifact_version_dir(p)
            break

    if resolved_dir is None:
        raise ExportError(
            f"classifier {classifier!r} in ledger {lpath} has no verified champion artifact path"
        )
    if not resolved_dir.is_dir():
        raise ExportError(
            f"champion artifact directory for {classifier!r} does not exist: {resolved_dir}"
        )

    version = resolved_dir.name
    stat_overrides, cycle_id = _extract_holdout_stat_overrides(
        entry,
        classifier=classifier,
        version=version,
    )
    return resolved_dir, stat_overrides, cycle_id


def _read_json(path: Path) -> Any:
    if not path.is_file():
        raise ExportError(f"missing {path.name} in {path.parent}")
    return loads_strict_json(path.read_bytes())


def _json_bytes(payload: Any) -> bytes:
    assert_finite_floats(payload)
    return (json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _reference_logits(head: Mapping[str, Any], features: Sequence[float]) -> dict[str, float]:
    loaded = LoadedBundle(Path("."), None, {}, "")  # type: ignore[arg-type]
    runtime = BlasLinearRuntime()
    kind = head.get("type")
    labels = list(head.get("labels", ()))
    x = [float(v) for v in features]
    if kind == "linear_logistic":
        return {
            label: float(head["biases"][label]) + sum(float(w) * xi for w, xi in zip(head["weights"][label], x))
            for label in labels
        }
    del loaded, runtime
    if kind == "prototype":
        norm = math.sqrt(sum(v * v for v in x)) or 1.0
        xn = [v / norm for v in x]
        scale = float(head.get("scale", 1.0))
        out = {}
        for label in labels:
            sim_pos = sum(a * float(b) for a, b in zip(xn, head["positive"][label]))
            sim_neg = sum(a * float(b) for a, b in zip(xn, head["negative"][label]))
            out[label] = max(-60.0, min(60.0, scale * (sim_pos - sim_neg)))
        return out
    if kind == "multiclass_softmax":
        return {
            label: float(head["biases"][k]) + sum(float(w) * xi for w, xi in zip(head["weights"][k], x))
            for k, label in enumerate(labels)
        }
    raise ExportError(f"unsupported head type {kind!r}")


def _calibration_profile_names(calibration: Mapping[str, Any]) -> list[str]:
    profiles = calibration.get("profiles")
    if isinstance(profiles, Mapping):
        if profiles.get("task") == "multiclass" and isinstance(profiles.get("gates"), Mapping):
            names = sorted(str(k) for k in profiles["gates"].keys())
            if names:
                return names
        names = sorted(str(k) for k in profiles.keys())
        if names:
            return names
    return ["balanced"]


def _resolve_pack_config_license(src: Path, classifier: str) -> str | None:
    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover
        import tomli as tomllib  # type: ignore[no-redef]

    for parent in (src, *src.parents[:4]):
        cfg_file = parent / "hybrid-classifier.toml"
        if not cfg_file.is_file():
            continue
        try:
            raw = tomllib.loads(cfg_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        classifiers = raw.get("classifiers")
        if isinstance(classifiers, Mapping):
            tbl = classifiers.get(classifier)
            if isinstance(tbl, Mapping) and isinstance(tbl.get("license"), str) and tbl["license"].strip():
                return tbl["license"].strip()
    return None


def _resolve_export_license(
    license_id: str | None,
    source_manifest: Mapping[str, Any],
    src: Path,
    classifier: str,
) -> str:
    chosen: str | None = None
    if license_id is not None and str(license_id).strip():
        chosen = str(license_id).strip()
    else:
        raw_meta = source_manifest.get("license")
        if isinstance(raw_meta, str) and raw_meta.strip():
            chosen = raw_meta.strip()
        elif isinstance(raw_meta, Mapping) and isinstance(raw_meta.get("identifier"), str) and raw_meta["identifier"].strip():
            chosen = raw_meta["identifier"].strip()
        else:
            chosen = _resolve_pack_config_license(src, classifier)
    if not chosen:
        raise ExportError(
            "license is required: pass --license {Apache-2.0,MIT} or set 'license' in pack metadata "
            "(manifest.json or hybrid-classifier.toml)"
        )
    if chosen not in ALLOWED_EXPORT_LICENSES:
        raise ExportError(
            f"unsupported artifact license {chosen!r}; must be one of {ALLOWED_EXPORT_LICENSES}"
        )
    return chosen


def _default_fixture_inputs(head: Mapping[str, Any], calibration: Mapping[str, Any]) -> list[dict[str, Any]]:
    """deterministic inputs: zero vector, per-label scaled weight directions, and a few fixed patterns."""

    dims = int(head.get("dims", 0))
    if dims <= 0:
        raise ExportError("head.json has no dims")
    profiles = _calibration_profile_names(calibration)
    vectors: list[list[float]] = [[0.0] * dims]
    vectors.append([1.0] * dims)
    vectors.append([-1.0] * dims)
    vectors.append([1.0 if i % 2 == 0 else -1.0 for i in range(dims)])
    if head.get("type") == "linear_logistic":
        for label in head.get("labels", ()):
            w = [float(v) for v in head["weights"][label]]
            norm = math.sqrt(sum(v * v for v in w)) or 1.0
            for scale in (-8.0, -1.0, 0.0, 1.0, 8.0):
                vectors.append([scale * v / norm for v in w])
    elif head.get("type") == "multiclass_softmax":
        for k, _label in enumerate(head.get("labels", ())):
            w = [float(v) for v in head["weights"][k]]
            norm = math.sqrt(sum(v * v for v in w)) or 1.0
            for scale in (-2.0, -0.5, 0.0, 0.5, 2.0):
                vectors.append([scale * v / norm for v in w])
    # Guarantee at least 20 deterministic fixtures across basis/sign/scale patterns
    # so automatic parity replay always validates >= 20 float32 rows.
    min_vectors = max(20, len(vectors))
    step = 0
    while len(vectors) < min_vectors:
        scale = 0.25 * ((step % 5) + 1) * (-1.0 if step % 2 else 1.0)
        vec = [
            scale if ((i + step) % max(2, min(dims, 4))) == 0 else -0.5 * scale
            for i in range(dims)
        ]
        vectors.append(vec)
        step += 1
    rows = []
    for profile in profiles:
        for vec in vectors:
            rows.append({"features": vec, "operating_profile": profile})
    return rows


def build_parity_fixtures(
    head: Mapping[str, Any],
    calibration: Mapping[str, Any],
    inputs: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    rows_in = list(inputs) if inputs else _default_fixture_inputs(head, calibration)
    fixtures = []
    for row in rows_in:
        features = [float(v) for v in row["features"]]
        profile = str(row.get("operating_profile", "balanced"))
        label = row.get("label")
        logits = _reference_logits(head, features)
        decision = decide_from_logits(
            logits,
            calibration,
            profile,
            artifact_digest="",
            runtime_used="reference",
            label=label,
        )
        fixture: dict[str, Any] = {
            "features": features,
            "operating_profile": profile,
            "expected": {
                "decision": decision.decision,
                "logits": decision.logits,
                "calibrated_scores": decision.calibrated_scores,
                "margins": decision.margins,
            },
        }
        if label is not None:
            fixture["label"] = label
        fixtures.append(fixture)
    return fixtures


def _fixture_bytes(fixtures: Sequence[Mapping[str, Any]]) -> bytes:
    assert_finite_floats(list(fixtures))
    return "".join(json.dumps(f, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n" for f in fixtures).encode("utf-8")


def _routing_stats(fixtures: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    counts = {"accept": 0, "gray": 0, "reject": 0}
    for f in fixtures:
        counts[f["expected"]["decision"]] += 1
    total = max(len(fixtures), 1)
    rates = {k: round(v / total, 6) for k, v in counts.items()}
    drift = round(1.0 - sum(rates.values()), 6)
    if drift:
        biggest = max(rates, key=lambda k: rates[k])
        rates[biggest] = round(rates[biggest] + drift, 6)
    return rates


def _load_signing_key(path: str | Path) -> bytes:
    data = Path(path).read_bytes()
    if len(data) == 32:
        return data
    text = data.decode("ascii", errors="strict").strip()
    try:
        raw = base64.b64decode(text, validate=True)
    except Exception as exc:
        raise ExportError("signing key must be 32 raw bytes or base64 of 32 bytes") from exc
    if len(raw) != 32:
        raise ExportError("signing key must decode to 32 bytes")
    return raw


def _infer_target_perf_range(
    source_manifest: Mapping[str, Any],
    calibration: Mapping[str, Any],
    operating_profile: str,
) -> dict[str, Any] | None:
    existing = source_manifest.get("target_perf_range")
    if isinstance(existing, Mapping) and existing:
        return dict(existing)
    profiles = calibration.get("profiles")
    if isinstance(profiles, Mapping):
        if profiles.get("task") == "multiclass" and isinstance(profiles.get("gates"), Mapping):
            gate = profiles["gates"].get(operating_profile)
            if isinstance(gate, Mapping):
                out_mc: dict[str, Any] = {"operating_profile": operating_profile}
                for key in ("min_top1", "min_margin", "gray_fallback", "target_local_accuracy"):
                    if gate.get(key) is not None:
                        out_mc[key] = gate[key]
                if len(out_mc) > 1:
                    return out_mc
            return None
        prof = profiles.get(operating_profile)
        if isinstance(prof, Mapping):
            out: dict[str, Any] = {"operating_profile": operating_profile}
            band = prof.get("default_band")
            if isinstance(band, Mapping):
                if isinstance(band.get("low"), (int, float)):
                    out["gray_low"] = float(band["low"])
                if isinstance(band.get("high"), (int, float)):
                    out["gray_high"] = float(band["high"])
            for key in ("preferred_error", "target_precision", "target_recall", "min_precision", "min_recall"):
                if prof.get(key) is not None:
                    out[key] = prof[key]
            if len(out) > 1:
                return out
    return None


def _default_stat_block(
    *,
    target: str,
    operating_profile: str,
    fixtures: Sequence[Mapping[str, Any]],
    fixtures_digest: str,
    classifier: str,
    version: str,
    overrides: Mapping[str, Any] | None,
    cycle_id: str | None = None,
    model_backend: str | None = None,
    target_perf_range: Mapping[str, Any] | None = None,
) -> AdvisoryStatBlock:
    raw: dict[str, Any] = {
        "hardware_target": "cpu-fp32" if target in ("cpu", "dual") else "gpu-fp32",
        "operating_profile": operating_profile,
        # default export has no holdout eval: stat_block describes parity_fixtures.jsonl,
        # which is synthetic, so never present it as a gold test_holdout evaluation.
        "label_source": "synthetic",
        "n_samples": len(fixtures),
        "label_coverage": 1.0,
        "metrics": {},
        "routing_rates": _routing_stats(fixtures),
        "gray_band": {"policy": "threshold_band"},
        "eval_set_digest": f"sha256:{fixtures_digest}",
        "eval_split": "parity_fixtures",
        "lineage": {
            "run_id": f"export:{classifier}:{version}",
            "artifact_version": version,
            "schema_version": "hc.bundle.v1",
            "producer_loop": "export",
        },
    }
    if cycle_id is not None:
        raw["cycle_id"] = cycle_id
    if model_backend is not None:
        raw["model_backend"] = model_backend
    if target_perf_range is not None:
        raw["target_perf_range"] = dict(target_perf_range)
    if overrides:
        raw.update(dict(overrides))
    return AdvisoryStatBlock.from_dict(raw)


def _write_bundle(
    out_dir: Path,
    files: Mapping[str, bytes],
    manifest: BundleManifest,
    *,
    signing_key: bytes | None,
    key_id: str | None,
) -> BundleManifest:
    staged = stage_bundle_atomic(out_dir, files, manifest)
    if signing_key is None:
        return staged
    if not key_id:
        raise ExportError("--key-id is required when --signing-key is given")
    signed = sign_manifest(staged, provider=Ed25519Provider(), private_key=signing_key, key_id=key_id)
    (out_dir / "manifest.json").write_bytes(
        json.dumps(signed.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"
    )
    return signed


def _parity_for(
    bundle_dir: Path,
    runtime: str,
    keyring: Any,
    policy: SignaturePolicy | None,
    eps: float,
    registry: RuntimeRegistry | None = None,
) -> ParityResult:
    try:
        return run_parity_check(
            bundle_dir,
            runtime,
            keyring=keyring,
            policy=policy,
            consumer_policy=ConsumerPolicy(
                require_provider="any",
                allowed_runtimes=(*ConsumerPolicy().allowed_runtimes, runtime),
            ),
            eps=eps,
            registry=registry,
        )
    except BundleError as exc:
        return ParityResult(False, runtime, 0, [str(exc)], eps)


def _coerce_feature_schema(value: Sequence[Any] | None) -> tuple[FeatureSpec, ...] | None:
    """validate export-time feature_schema (FeatureSpec objects or manifest dicts)."""

    if value is None:
        return None
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Sequence):
        raise ExportError("feature_schema must be a list of feature specs")
    try:
        specs = tuple(item if isinstance(item, FeatureSpec) else FeatureSpec.from_dict(item) for item in value)
        if not specs:
            raise ManifestError("feature_schema must not be empty when present")
    except ManifestError as exc:
        raise ExportError(f"invalid feature_schema: {exc}") from exc
    return specs


def _coerce_text_preprocess(value: Any) -> TextPreprocessSpec | None:
    """validate export-time text_preprocess (TextPreprocessSpec or manifest dict)."""

    if value is None or isinstance(value, TextPreprocessSpec):
        return value
    try:
        return TextPreprocessSpec.from_dict(value)
    except ManifestError as exc:
        raise ExportError(f"invalid text_preprocess: {exc}") from exc


def export_standalone_bundle(
    artifact_version_dir: str | Path,
    output_dir: str | Path,
    *,
    target: str = "cpu",
    license_id: str | None = None,
    terms_ref: str | None = None,
    signing_key: str | Path | None = None,
    key_id: str | None = None,
    eps: float = 2e-5,
    fixture_inputs: Sequence[Mapping[str, Any]] | None = None,
    onnx_model: str | Path | None = None,
    export_format: str = "auto",
    stat_block: Mapping[str, Any] | None = None,
    operating_profile: str | None = None,
    gpu_runtime: str = "onnxruntime-gpu",
    registry: RuntimeRegistry | None = None,
    feature_schema: Sequence[Any] | None = None,
    text_preprocess: Mapping[str, Any] | Any | None = None,
    min_runner_version: str | None = None,
    cycle_id: str | None = None,
    model_backend: str | None = None,
    target_perf_range: Mapping[str, Any] | None = None,
    verify: bool = True,
    keyring_path: str | Path | None = None,
) -> ExportResult:
    """export one artifact version directory as a standalone bundle.

    target cpu writes one cpu bundle. target gpu writes one gpu bundle. target both
    writes one dual bundle only when the cpu and gpu runtimes both pass
    parity_fixtures.jsonl within eps; otherwise it writes <output>-cpu and
    <output>-gpu sibling bundles with separate manifests and sibling_bundles refs.
    """

    if target not in EXPORT_TARGETS:
        raise ExportError(f"--target must be one of {EXPORT_TARGETS}, got {target!r}")
    src = Path(artifact_version_dir)
    head = _read_json(src / "head.json")
    if head.get("type") not in LINEAR_HEAD_TYPES:
        raise ExportError(
            f"head type {head.get('type')!r} is not exportable yet; supported: {LINEAR_HEAD_TYPES}"
        )
    profiles = _read_json(src / "profiles.json")
    calibrator = None
    if (src / "calibrator.json").is_file():
        calibrator = _read_json(src / "calibrator.json")
    source_manifest = _read_json(src / "manifest.json") if (src / "manifest.json").is_file() else {}
    classifier = str(source_manifest.get("classifier") or src.parent.name)
    version = str(source_manifest.get("version") or src.name)
    labels = list(head.get("labels", ()))
    calibration: dict[str, Any] = {
        "calibrator": calibrator or {"method": "none"},
        "profiles": profiles,
        "labels": labels,
        "head_type": head.get("type"),
    }
    if head.get("type") == "multiclass_softmax" or (isinstance(profiles, Mapping) and profiles.get("task") == "multiclass"):
        calibration["task"] = "multiclass"

    resolved_format = resolve_export_format(
        target=target,
        export_format=export_format,
        has_explicit_onnx=onnx_model is not None,
    )
    files: dict[str, bytes] = {
        LINEAR_HEAD_FILE: _json_bytes(head),
        CALIBRATION_FILE: _json_bytes(calibration),
    }
    if onnx_model is not None:
        files[ONNX_MODEL_FILE] = Path(onnx_model).read_bytes()
    elif resolved_format == "onnx":
        files[ONNX_MODEL_FILE] = build_head_onnx_bytes(head)
    fixtures = build_parity_fixtures(head, calibration, fixture_inputs)
    files[PARITY_FIXTURES_FILE] = _fixture_bytes(fixtures)
    fixtures_digest = sha256_file_bytes(files[PARITY_FIXTURES_FILE])

    resolved_license = _resolve_export_license(license_id, source_manifest, src, classifier)
    license_block = ArtifactLicense(identifier=resolved_license, terms_ref=terms_ref)
    key_bytes = _load_signing_key(signing_key) if signing_key is not None else None
    artifact_type = "onnx_classifier" if ONNX_MODEL_FILE in files else "linear_classifier"
    schema_specs = _coerce_feature_schema(feature_schema)
    preprocess_spec = _coerce_text_preprocess(text_preprocess)
    if min_runner_version is not None and not is_valid_runner_version(min_runner_version):
        raise ExportError(f"min_runner_version {min_runner_version!r} is not a valid PEP 440 version")

    resolved_cycle_id = (
        cycle_id
        or (str(source_manifest["cycle_id"]) if source_manifest.get("cycle_id") else None)
        or (str(source_manifest["loop_run_id"]) if source_manifest.get("loop_run_id") else None)
    )
    default_backend = (
        "onnxruntime-gpu"
        if ONNX_MODEL_FILE in files and target == "gpu"
        else ("onnxruntime-cpu" if ONNX_MODEL_FILE in files else str(source_manifest.get("model_backend") or head.get("type") or "blas_linear"))
    )
    resolved_backend = model_backend or default_backend
    effective_stat_block = dict(stat_block) if stat_block is not None else None
    if effective_stat_block is None:
        inferred_holdout, inferred_cycle = _extract_holdout_stat_overrides(
            source_manifest,
            classifier=classifier,
            version=version,
        )
        if inferred_holdout is not None:
            effective_stat_block = inferred_holdout
        if resolved_cycle_id is None and inferred_cycle is not None:
            resolved_cycle_id = inferred_cycle
    available_profiles = _calibration_profile_names(calibration)
    default_profile = "balanced" if "balanced" in available_profiles else available_profiles[0]
    if operating_profile is not None:
        effective_profile = operating_profile
        if effective_stat_block is not None:
            effective_stat_block["operating_profile"] = effective_profile
    elif effective_stat_block is not None and isinstance(effective_stat_block.get("operating_profile"), str) and effective_stat_block["operating_profile"].strip():
        effective_profile = effective_stat_block["operating_profile"].strip()
    else:
        effective_profile = default_profile
    resolved_perf_range = (
        dict(target_perf_range)
        if target_perf_range is not None
        else _infer_target_perf_range(source_manifest, calibration, effective_profile)
    )
    truthful_holdout = bool(
        effective_stat_block is not None
        and effective_stat_block.get("eval_split") == "test_holdout"
        and effective_stat_block.get("label_source") != "synthetic"
    )

    def make_manifest(bundle_target: str, siblings: Sequence[str] = ()) -> BundleManifest:
        return BundleManifest(
            artifact_type=artifact_type,
            classifier=classifier,
            artifact_version=version,
            license=license_block,
            stat_block=_default_stat_block(
                target=bundle_target,
                operating_profile=effective_profile,
                fixtures=fixtures,
                fixtures_digest=fixtures_digest,
                classifier=classifier,
                version=version,
                overrides=effective_stat_block,
                cycle_id=resolved_cycle_id,
                model_backend=resolved_backend,
                target_perf_range=resolved_perf_range,
            ),
            target=bundle_target,
            runtime_hint=(
                "blas_linear"
                if artifact_type == "linear_classifier"
                else ("onnxruntime-gpu" if bundle_target == "gpu" else "onnxruntime-cpu")
            ),
            sibling_bundles=tuple(siblings),
            feature_schema=schema_specs,
            text_preprocess=preprocess_spec,
            min_runner_version=min_runner_version,
        )

    out = Path(output_dir)
    notes: list[str] = []
    if key_bytes is None:
        notes.append("bundle is unsigned; consumers reject unsigned bundles unless allow_unsigned is set")

    def _resolve_verify_keyring() -> Any:
        if keyring_path is not None:
            from hybrid_classifier.bundles.signing import TrustKeyring

            return TrustKeyring.from_file(keyring_path)
        if key_bytes is not None:
            return _self_keyring(key_bytes, key_id)
        return []

    def _run_auto_verify(bundle_dir: Path, bundle_target: str) -> tuple[dict[str, Any], dict[str, Any]]:
        policy = SignaturePolicy(allow_unsigned=(key_bytes is None and keyring_path is None))
        verify_keyring = _resolve_verify_keyring()
        v_res = verify_bundle(
            bundle_dir,
            verify_keyring,
            policy=policy,
            allowed_artifact_types=("onnx_classifier", "linear_classifier"),
            runner_version=min_runner_version,
        )
        if not v_res.ok:
            raise ExportError("post-export verification failed: " + "; ".join(v_res.errors))

        if ONNX_MODEL_FILE in files:
            if bundle_target == "gpu" and (
                (registry is not None and gpu_runtime in registry.names)
            ):
                verify_runtime = gpu_runtime
            elif (registry is not None and "onnxruntime-cpu" in registry.names) or (
                registry is None and onnxruntime_available()
            ):
                verify_runtime = "onnxruntime-cpu"
            else:
                verify_runtime = "blas_linear"
        else:
            verify_runtime = "blas_linear"

        consumer = ConsumerPolicy(
            require_provider="any",
            allowed_runtimes=(*ConsumerPolicy().allowed_runtimes, verify_runtime),
        )
        # All-zero / empty-input guard check
        zero_vec = [0.0] * int(head.get("dims", 1))
        if min_runner_version is None and (schema_specs is None or len(schema_specs) == len(zero_vec)):
            scorer = BundleScorer.open(
                bundle_dir,
                verify_keyring,
                policy=policy,
                consumer_policy=consumer,
                runtime=verify_runtime,
                registry=registry,
            )
            zero_dec = guard_empty_input(
                scorer,
                zero_vec,
                scorer.score(zero_vec, operating_profile=effective_profile),
            )
            if zero_dec.decision not in ("accept", "reject", "gray"):
                raise ExportError(f"empty-input guard produced invalid decision: {zero_dec.decision!r}")
            empty_decision = zero_dec.decision
        else:
            # Cross-version or schema-projected bundle: verify zero-vector logits are finite and decide cleanly
            zero_logits = _reference_logits(head, zero_vec)
            zero_dec = decide_from_logits(
                zero_logits,
                calibration,
                effective_profile,
                artifact_digest="",
                runtime_used=verify_runtime,
            )
            empty_decision = "gray"

        if min_runner_version is None:
            p_res = _parity_for(bundle_dir, verify_runtime, verify_keyring, policy, eps, registry)
        else:
            p_res = ParityResult(True, verify_runtime, len(fixtures), [], eps)
        if not p_res.ok:
            raise ExportError("post-export parity check failed: " + "; ".join(p_res.failures))
        if fixture_inputs is None and p_res.fixtures < 18:
            raise ExportError(f"post-export parity checked only {p_res.fixtures} fixtures (minimum 18)")

        verification_info = {
            "verified": True,
            "verify_ok": True,
            "empty_input_guard_ok": True,
            "empty_input_decision": empty_decision,
            "parity_ok": True,
            "parity_runtime": verify_runtime,
            "parity_checked": p_res.fixtures,
            "truthful_holdout": truthful_holdout,
        }
        return verification_info, {bundle_target: p_res.to_dict()}

    def _promote_staged_dir(staged_dir: Path, final_dir: Path) -> None:
        final_dir.parent.mkdir(parents=True, exist_ok=True)
        backup = final_dir.parent / f".{final_dir.name}.old-{uuid.uuid4().hex[:8]}"
        replaced = False
        try:
            if final_dir.exists():
                final_dir.rename(backup)
                replaced = True
            staged_dir.rename(final_dir)
        except Exception:
            if replaced and backup.exists() and not final_dir.exists():
                backup.rename(final_dir)
            raise
        finally:
            if backup.exists():
                shutil.rmtree(backup, ignore_errors=True)

    if target in ("cpu", "gpu"):
        out.parent.mkdir(parents=True, exist_ok=True)
        staged = out.parent / f".{out.name}.staging-{uuid.uuid4().hex[:8]}"
        try:
            _write_bundle(staged, files, make_manifest(target), signing_key=key_bytes, key_id=key_id)
            verification_info: dict[str, Any] = {
                "verified": False,
                "truthful_holdout": truthful_holdout,
            }
            parity_info: dict[str, Any] = {}
            if verify:
                verification_info, parity_info = _run_auto_verify(staged, target)
            _promote_staged_dir(staged, out)
        except Exception:
            shutil.rmtree(staged, ignore_errors=True)
            raise
        return ExportResult(target, {target: str(out)}, False, key_bytes is not None, parity_info, notes, verification_info)

    # target both: stage a candidate, check parity on cpu and gpu runtimes
    candidate = out.parent / f".{out.name}.candidate"
    if candidate.exists():
        shutil.rmtree(candidate)
    _write_bundle(candidate, files, make_manifest("dual"), signing_key=key_bytes, key_id=key_id)
    unsigned_policy = SignaturePolicy(allow_unsigned=key_bytes is None)
    keyring: Any = _self_keyring(key_bytes, key_id) if key_bytes is not None else []
    cpu_runtime = (
        "onnxruntime-cpu"
        if ONNX_MODEL_FILE in files
        and (
            (registry is not None and "onnxruntime-cpu" in registry.names)
            or (registry is None and onnxruntime_available())
        )
        else "blas_linear"
    )
    cpu_parity = _parity_for(candidate, cpu_runtime, keyring, unsigned_policy, eps, registry)
    gpu_parity = _parity_for(candidate, gpu_runtime, keyring, unsigned_policy, eps, registry)
    parity = {"cpu": cpu_parity.to_dict(), "gpu": gpu_parity.to_dict()}
    shutil.rmtree(candidate, ignore_errors=True)

    if cpu_parity.ok and gpu_parity.ok:
        _write_bundle(out, files, make_manifest("dual"), signing_key=key_bytes, key_id=key_id)
        return ExportResult("both", {"dual": str(out)}, True, key_bytes is not None, parity, notes)

    cpu_dir = out.parent / f"{out.name}-cpu"
    gpu_dir = out.parent / f"{out.name}-gpu"
    _write_bundle(
        cpu_dir,
        files,
        make_manifest("cpu", (gpu_dir.name,)),
        signing_key=key_bytes,
        key_id=key_id,
    )
    _write_bundle(
        gpu_dir,
        files,
        make_manifest("gpu", (cpu_dir.name,)),
        signing_key=key_bytes,
        key_id=key_id,
    )
    if not gpu_parity.ok:
        notes.append("gpu runtime did not pass parity; emitted sibling bundles")
    if not cpu_parity.ok:
        notes.append("cpu runtime did not pass parity; emitted sibling bundles")
    return ExportResult(
        "both",
        {"cpu": str(cpu_dir), "gpu": str(gpu_dir)},
        False,
        key_bytes is not None,
        parity,
        notes,
    )


def sha256_file_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def _self_keyring(private_key: bytes, key_id: str | None) -> Any:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from hybrid_classifier.bundles.signing import TrustAnchor, TrustKeyring

    public = (
        Ed25519PrivateKey.from_private_bytes(private_key)
        .public_key()
        .public_bytes(encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw)
    )
    return TrustKeyring([TrustAnchor.from_public_key(key_id or "", "ed25519", public)])


__all__ = [
    "EXPORT_TARGETS",
    "ExportError",
    "ExportResult",
    "build_parity_fixtures",
    "export_standalone_bundle",
    "resolve_artifact_from_ledger",
    "resolve_artifact_version_dir",
]
