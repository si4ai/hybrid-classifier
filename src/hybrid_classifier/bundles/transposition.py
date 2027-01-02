"""runtime and format transposition for standalone bundles.

pipeline: signed bundle -> verify_bundle -> runtime adapter (+ parity gate) ->
canonical decision -> one-way format presenter.

artifact_type (the bundle contract) stays separate from runtime (the execution
backend). consumer policy always overrides the advisory runtime_hint in manifest.json.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Protocol, Sequence, runtime_checkable

from hybrid_classifier.bundles.manifest import (
    BundleError,
    BundleManifest,
    assert_finite_floats,
    loads_strict_json,
    sha256_file,
)
from hybrid_classifier.bundles.onnx_inspect import OnnxOpPolicy
from hybrid_classifier.bundles.signing import SignaturePolicy, TrustKeyring
from hybrid_classifier.bundles.verify import verify_bundle

DecisionKind = Literal["accept", "reject", "gray"]
DECISIONS = ("accept", "reject", "gray")
EXIT_CODES = {"accept": 0, "reject": 1, "gray": 2}
FORMATS = ("json", "md", "markdown", "jsonl")
PARITY_FIXTURES_FILE = "parity_fixtures.jsonl"
CALIBRATION_FILE = "calibration.json"
LINEAR_HEAD_FILE = "head_linear.json"
ONNX_MODEL_FILE = "model.onnx"
BLEND_CONFIG_FILE = "blend.json"
ALLOWED_BUNDLE_ARTIFACT_TYPES = ("onnx_classifier", "linear_classifier", "blend_onnx")


class TranspositionError(BundleError):
    """runtime selection, execution, or parity failed."""


class FeatureSchemaError(TranspositionError):
    """named or positional input does not match the bundle feature_schema (fail closed)."""


class BundleVerificationFailed(TranspositionError):
    """bundle verification failed before any runtime loaded the model."""

    def __init__(self, stage: str, errors: Sequence[str]) -> None:
        super().__init__(f"bundle verification failed at stage {stage}: {'; '.join(errors)}")
        self.stage = stage
        self.errors = tuple(errors)


# ---------------------------------------------------------------- canonical decision


@dataclass(frozen=True)
class CanonicalDecision:
    """one canonical scoring result, independent of runtime and output format."""

    logits: Mapping[str, float]
    calibrated_scores: Mapping[str, float]
    decision: DecisionKind
    margins: Mapping[str, float]
    operating_profile: str
    artifact_digest: str
    runtime_used: str
    label: str | None = None
    label_decisions: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.decision not in DECISIONS:
            raise TranspositionError(f"decision must be one of {DECISIONS}, got {self.decision!r}")
        for name in ("logits", "calibrated_scores", "margins"):
            assert_finite_floats(getattr(self, name), path=name)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "logits": dict(self.logits),
            "calibrated_scores": dict(self.calibrated_scores),
            "decision": self.decision,
            "margins": dict(self.margins),
            "operating_profile": self.operating_profile,
            "artifact_digest": self.artifact_digest,
            "runtime_used": self.runtime_used,
            "label_decisions": dict(self.label_decisions),
        }
        if self.label is not None:
            out["label"] = self.label
        return out


def decision_exit_code(decision: str | CanonicalDecision | Sequence[CanonicalDecision]) -> int:
    """exit code for a decision: accept -> 0, reject -> 1, gray -> 2.

    for a batch, reject wins over gray, and gray wins over accept, so a caller that
    only acts on exit 0 never acts on a batch holding a reject or gray item.
    """

    if isinstance(decision, CanonicalDecision):
        return EXIT_CODES[decision.decision]
    if isinstance(decision, str):
        if decision not in EXIT_CODES:
            raise TranspositionError(f"unknown decision {decision!r}")
        return EXIT_CODES[decision]
    codes = [EXIT_CODES[item.decision] for item in decision]
    if 1 in codes:
        return 1
    if 2 in codes:
        return 2
    return 0


# ---------------------------------------------------------------- format presenter


def _as_list(payload: CanonicalDecision | Sequence[CanonicalDecision]) -> list[CanonicalDecision]:
    if isinstance(payload, CanonicalDecision):
        return [payload]
    return list(payload)


def _fmt_num(value: float) -> str:
    return f"{float(value):.6g}"


def _md_map(values: Mapping[str, float]) -> str:
    return ", ".join(f"{k}={_fmt_num(v)}" for k, v in values.items())


class JsonPresenter:
    format_name = "json"

    def present(self, items: Sequence[CanonicalDecision]) -> str:
        rows = [item.to_dict() for item in items]
        payload: Any = rows[0] if len(rows) == 1 else rows
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


class JsonLinesPresenter:
    format_name = "jsonl"

    def present(self, items: Sequence[CanonicalDecision]) -> str:
        return "\n".join(
            json.dumps(item.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False) for item in items
        )


class MarkdownPresenter:
    format_name = "md"

    def present(self, items: Sequence[CanonicalDecision]) -> str:
        lines = [
            "| # | decision | label | profile | scores | margins | runtime |",
            "|---|---|---|---|---|---|---|",
        ]
        for index, item in enumerate(items):
            lines.append(
                f"| {index} | {item.decision} | {item.label or ''} | {item.operating_profile} | "
                f"{_md_map(item.calibrated_scores)} | {_md_map(item.margins)} | {item.runtime_used} |"
            )
        return "\n".join(lines)


@runtime_checkable
class FormatPresenter(Protocol):
    format_name: str

    def present(self, items: Sequence[CanonicalDecision]) -> str: ...


_PRESENTERS: dict[str, FormatPresenter] = {
    "json": JsonPresenter(),
    "jsonl": JsonLinesPresenter(),
    "md": MarkdownPresenter(),
    "markdown": MarkdownPresenter(),
}


def format_decision(payload: CanonicalDecision | Sequence[CanonicalDecision], fmt: str = "json") -> str:
    """format canonical decisions one way at the output boundary; never mutates the payload."""

    presenter = _PRESENTERS.get(str(fmt).lower())
    if presenter is None:
        raise TranspositionError(f"unknown output format {fmt!r}; choose one of {FORMATS}")
    items = _as_list(payload)
    before = [json.dumps(item.to_dict(), sort_keys=True) for item in items]
    text = presenter.present(items)
    after = [json.dumps(item.to_dict(), sort_keys=True) for item in items]
    if before != after:
        raise TranspositionError("format presenter mutated the canonical decision")
    return text


# ---------------------------------------------------------------- scoring math (stdlib)


def _sigmoid(z: float) -> float:
    z = max(-60.0, min(60.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def _logit(p: float) -> float:
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    return math.log(p / (1.0 - p))


def calibrate(prob: float, calibrator: Mapping[str, Any] | None) -> float:
    """apply a stored calibrator (none, temperature, platt, isotonic) to one probability."""

    if not calibrator:
        return prob
    method = str(calibrator.get("method", "none"))
    if method == "none":
        return prob
    if method == "temperature":
        temp = float(calibrator.get("temperature", 1.0))
        if temp <= 0:
            raise TranspositionError("temperature must be positive")
        return _sigmoid(_logit(prob) / temp)
    if method == "platt":
        a = float(calibrator.get("slope", 1.0))
        b = float(calibrator.get("intercept", 0.0))
        return _sigmoid(a * _logit(prob) + b)
    if method == "isotonic":
        knots = [(float(x), float(y)) for x, y in calibrator.get("knots", ())]
        if not knots:
            return prob
        if prob <= knots[0][0]:
            return min(max(knots[0][1], 0.0), 1.0)
        if prob >= knots[-1][0]:
            return min(max(knots[-1][1], 0.0), 1.0)
        for (x0, y0), (x1, y1) in zip(knots, knots[1:]):
            if x0 <= prob <= x1:
                if x1 <= x0:
                    return y0
                t = (prob - x0) / (x1 - x0)
                return min(max(y0 + t * (y1 - y0), 0.0), 1.0)
        return prob
    raise TranspositionError(f"unknown calibration method {method!r}")


def _band_for(profile: Mapping[str, Any], label: str) -> tuple[float, float]:
    bands = profile.get("class_bands") or {}
    band = bands.get(label) or profile.get("default_band") or {"low": 0.5, "high": 0.5}
    return float(band["low"]), float(band["high"])


def _classify(score: float, low: float, high: float) -> DecisionKind:
    if score > high:
        return "accept"
    if score < low:
        return "reject"
    return "gray"


def _softmax_map(logits: Mapping[str, float], calibrator: Mapping[str, Any] | None = None) -> dict[str, float]:
    scaled: dict[str, float] = {k: float(v) for k, v in logits.items()}
    if calibrator and str(calibrator.get("method", "none")) == "temperature":
        temp = float(calibrator.get("temperature", 1.0))
        if temp <= 0:
            raise TranspositionError("temperature must be positive")
        scaled = {k: v / temp for k, v in scaled.items()}
    if not scaled:
        return {}
    max_z = max(scaled.values())
    exps = {k: math.exp(max(-60.0, min(60.0, v - max_z))) for k, v in scaled.items()}
    total = sum(exps.values()) or 1.0
    return {k: v / total for k, v in exps.items()}


def _is_multiclass_calibration(calibration: Mapping[str, Any]) -> bool:
    if calibration.get("head_type") == "multiclass_softmax" or calibration.get("task") == "multiclass":
        return True
    profiles = calibration.get("profiles")
    return isinstance(profiles, Mapping) and profiles.get("task") == "multiclass" and isinstance(profiles.get("gates"), Mapping)


def decide_from_logits(
    logits: Mapping[str, float],
    calibration: Mapping[str, Any],
    operating_profile: str,
    *,
    artifact_digest: str,
    runtime_used: str,
    label: str | None = None,
) -> CanonicalDecision:
    """turn per-label logits into the canonical decision using calibration.json."""

    profiles = calibration.get("profiles") or {}
    calibrator = calibration.get("calibrator")
    if _is_multiclass_calibration(calibration):
        gates = profiles.get("gates") if isinstance(profiles, Mapping) and isinstance(profiles.get("gates"), Mapping) else profiles
        if not isinstance(gates, Mapping) or operating_profile not in gates:
            avail = sorted(gates.keys()) if isinstance(gates, Mapping) else []
            raise TranspositionError(
                f"unknown operating profile {operating_profile!r}; bundle has {avail}"
            )
        gate = gates[operating_profile]
        if not isinstance(gate, Mapping):
            raise TranspositionError(f"invalid multiclass gate for profile {operating_profile!r}")
        ordered_labels = list(calibration.get("labels") or logits.keys())
        scores = _softmax_map({k: float(logits[k]) for k in ordered_labels if k in logits}, calibrator)
        ranked = sorted(range(len(ordered_labels)), key=lambda idx: (-scores[ordered_labels[idx]], idx))
        first = ordered_labels[ranked[0]]
        second = ordered_labels[ranked[1]] if len(ranked) > 1 else first
        top1_score = scores[first]
        second_score = scores[second] if len(ranked) > 1 else 0.0
        top_margin = top1_score - second_score
        min_top1 = float(gate.get("min_top1", 0.5))
        min_margin = float(gate.get("min_margin", 0.0))
        gray_fallback = str(gate.get("gray_fallback", "undecided"))
        confident = top1_score >= min_top1 and top_margin >= min_margin
        label_decisions: dict[str, str] = {name: "reject" for name in ordered_labels}
        if confident:
            label_decisions[first] = "accept"
            overall: str = "accept"
        elif gray_fallback == "accept":
            label_decisions[first] = "accept"
            overall = "accept"
        elif gray_fallback == "reject":
            overall = "reject"
        else:
            label_decisions[first] = "gray"
            label_decisions[second] = "gray"
            overall = "gray"
        margins: dict[str, float] = {name: scores[name] - min_top1 for name in ordered_labels}
        if label is not None:
            if label not in label_decisions:
                raise TranspositionError(f"unknown label {label!r}; bundle has {sorted(label_decisions)}")
            overall = label_decisions[label]
        return CanonicalDecision(
            logits={k: float(v) for k, v in logits.items()},
            calibrated_scores=scores,
            decision=overall,  # type: ignore[arg-type]
            margins=margins,
            operating_profile=operating_profile,
            artifact_digest=artifact_digest,
            runtime_used=runtime_used,
            label=label,
            label_decisions=label_decisions,
        )

    if operating_profile not in profiles:
        raise TranspositionError(
            f"unknown operating profile {operating_profile!r}; bundle has {sorted(profiles)}"
        )
    profile = profiles[operating_profile]
    scores = {}
    margins = {}
    label_decisions = {}
    for name, z in logits.items():
        prob = calibrate(_sigmoid(float(z)), calibrator)
        low, high = _band_for(profile, name)
        scores[name] = prob
        decision = _classify(prob, low, high)
        label_decisions[name] = decision
        if decision == "accept":
            margins[name] = prob - high
        elif decision == "reject":
            margins[name] = low - prob
        else:
            margins[name] = min(prob - low, high - prob)
    if label is not None:
        if label not in label_decisions:
            raise TranspositionError(f"unknown label {label!r}; bundle has {sorted(label_decisions)}")
        overall = label_decisions[label]
    else:
        values = list(label_decisions.values())
        if "accept" in values:
            overall = "accept"
        elif "gray" in values:
            overall = "gray"
        else:
            overall = "reject"
    return CanonicalDecision(
        logits={k: float(v) for k, v in logits.items()},
        calibrated_scores=scores,
        decision=overall,  # type: ignore[arg-type]
        margins=margins,
        operating_profile=operating_profile,
        artifact_digest=artifact_digest,
        runtime_used=runtime_used,
        label=label,
        label_decisions=label_decisions,
    )


# ---------------------------------------------------------------- runtime adapters


@dataclass(frozen=True)
class ConsumerPolicy:
    """consumer-side runtime policy; always overrides manifest runtime_hint."""

    require_provider: str = "cpu"
    allowed_runtimes: tuple[str, ...] = ("blas_linear", "onnxruntime-cpu", "onnxruntime-gpu")


@dataclass
class LoadedBundle:
    bundle_dir: Path
    manifest: BundleManifest
    calibration: Mapping[str, Any]
    artifact_digest: str


def manifest_digest(bundle_dir: Path) -> str:
    return sha256_file(Path(bundle_dir) / "manifest.json")


def load_verified_bundle(
    bundle_dir: str | Path,
    keyring: Any,
    *,
    policy: SignaturePolicy | None = None,
    op_policy: OnnxOpPolicy | None = None,
    providers: Mapping[str, Any] | None = None,
    runner_version: str | None = None,
) -> LoadedBundle:
    """verify the bundle (signatures first) and only then read calibration.json."""

    root = Path(bundle_dir)
    result = verify_bundle(
        root,
        keyring,
        policy=policy,
        op_policy=op_policy,
        allowed_artifact_types=ALLOWED_BUNDLE_ARTIFACT_TYPES,
        providers=providers,
        runner_version=runner_version,
    )
    if not result.ok or result.manifest is None:
        raise BundleVerificationFailed(result.stage, result.errors)
    cal_path = root / CALIBRATION_FILE
    if not cal_path.is_file():
        raise TranspositionError("bundle has no calibration.json")
    calibration = loads_strict_json(cal_path.read_bytes())
    return LoadedBundle(root, result.manifest, calibration, manifest_digest(root))


@runtime_checkable
class RuntimeAdapter(Protocol):
    """strategy interface for one execution backend."""

    runtime_name: str
    provider: str

    def supports(self, loaded: LoadedBundle) -> bool: ...

    def logits(self, loaded: LoadedBundle, features: Sequence[float]) -> dict[str, float]: ...


_ROW_META_KEYS = frozenset({"profile", "operating_profile", "label"})


def _check_feature_value(spec: Any, value: Any) -> float:
    name = spec.name
    if value is None:
        if spec.nullable:
            return 0.0
        raise FeatureSchemaError(f"feature {name!r} is null but feature_schema marks it non-nullable")
    dtype = spec.dtype
    if dtype == "float":
        ok = not isinstance(value, bool) and isinstance(value, (int, float))
    elif dtype == "int":
        ok = not isinstance(value, bool) and isinstance(value, int)
    elif dtype == "bool":
        ok = isinstance(value, bool)
    else:
        ok = isinstance(value, str)
    if not ok:
        raise FeatureSchemaError(f"feature {name!r} must be {dtype}, got {value!r}")
    if dtype == "string":
        raise FeatureSchemaError(f"feature {name!r} is a string; this runtime scores numeric feature vectors only")
    number = float(value)
    if not math.isfinite(number):
        raise FeatureSchemaError(f"feature {name!r} must be finite, got {value!r}")
    if spec.min_value is not None and number < spec.min_value:
        raise FeatureSchemaError(f"feature {name!r} value {value!r} is below min_value {spec.min_value}")
    if spec.max_value is not None and number > spec.max_value:
        raise FeatureSchemaError(f"feature {name!r} value {value!r} is above max_value {spec.max_value}")
    return number


def extract_schema_features(row: Any, schema: Sequence[Any]) -> list[float]:
    """extract features in feature_schema order; reject missing, extra, or wrong-type values."""

    names = [spec.name for spec in schema]
    if isinstance(row, Mapping):
        if "features" in row:
            body = row["features"]
        else:
            body = {key: value for key, value in row.items() if key not in _ROW_META_KEYS}
        if isinstance(body, Mapping):
            missing = [name for name in names if name not in body]
            extra = sorted(str(key) for key in body if key not in names)
            if missing or extra:
                raise FeatureSchemaError(
                    f"named features do not match feature_schema (missing {missing}, extra {extra})"
                )
            return [_check_feature_value(spec, body[spec.name]) for spec in schema]
        row = body
    if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
        raise FeatureSchemaError("features must be a JSON array or an object of named features")
    if len(row) != len(schema):
        raise FeatureSchemaError(f"expected {len(schema)} features per feature_schema, got {len(row)}")
    return [_check_feature_value(spec, value) for spec, value in zip(schema, row)]


def _features(row: Sequence[float] | Mapping[str, Any]) -> list[float]:
    if isinstance(row, Mapping):
        if "features" not in row:
            raise TranspositionError("input object must contain 'features'")
        row = row["features"]
    out = []
    for value in row:  # type: ignore[union-attr]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise TranspositionError(f"feature values must be finite numbers, got {value!r}")
        out.append(float(value))
    return out


class BlasLinearRuntime:
    """pure stdlib linear head runtime reading head_linear.json; always available."""

    runtime_name = "blas_linear"
    provider = "cpu"

    def supports(self, loaded: LoadedBundle) -> bool:
        return (loaded.bundle_dir / LINEAR_HEAD_FILE).is_file()

    def logits(self, loaded: LoadedBundle, features: Sequence[float]) -> dict[str, float]:
        head = loads_strict_json((loaded.bundle_dir / LINEAR_HEAD_FILE).read_bytes())
        x = _features(features)
        kind = head.get("type")
        dims = int(head.get("dims", len(x)))
        if len(x) != dims:
            raise TranspositionError(f"expected feature dim {dims}, got {len(x)}")
        labels = list(head.get("labels", ()))
        out: dict[str, float] = {}
        if kind == "linear_logistic":
            for label in labels:
                w = [float(v) for v in head["weights"][label]]
                b = float(head["biases"][label])
                out[label] = b + sum(wi * xi for wi, xi in zip(w, x))
            return out
        if kind == "prototype":
            norm = math.sqrt(sum(v * v for v in x)) or 1.0
            xn = [v / norm for v in x]
            scale = float(head.get("scale", 1.0))
            for label in labels:
                pos = [float(v) for v in head["positive"][label]]
                neg = [float(v) for v in head["negative"][label]]
                sim_pos = sum(a * b for a, b in zip(xn, pos))
                sim_neg = sum(a * b for a, b in zip(xn, neg))
                out[label] = max(-60.0, min(60.0, scale * (sim_pos - sim_neg)))
            return out
        if kind == "multiclass_softmax":
            weights = head["weights"]
            biases = head["biases"]
            for idx, label in enumerate(labels):
                w = [float(v) for v in weights[idx]]
                b = float(biases[idx])
                out[label] = b + sum(wi * xi for wi, xi in zip(w, x))
            return out
        raise TranspositionError(f"unsupported linear head type {kind!r}")


def onnxruntime_available() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        return False
    return True



def _load_blend_spec(loaded: LoadedBundle) -> dict[str, Any]:
    """load and validate blend.json from a verified blend_onnx bundle."""
    blend_path = loaded.bundle_dir / BLEND_CONFIG_FILE
    if not blend_path.is_file():
        raise TranspositionError(f"blend_onnx bundle has no {BLEND_CONFIG_FILE}")
    entry = next((e for e in loaded.manifest.files if e.path == BLEND_CONFIG_FILE), None)
    if entry is None or sha256_file(blend_path) != entry.sha256:
        raise TranspositionError("blend.json digest does not match the verified manifest")
    payload = loads_strict_json(blend_path.read_bytes())
    if not isinstance(payload, dict):
        raise TranspositionError("blend.json must be a JSON object")
    combine = payload.get("combine")
    if combine not in ("logit_weighted_sum", "softmax_avg"):
        raise TranspositionError(f"unsupported blend combine mode {combine!r}")
    members = payload.get("members")
    if not isinstance(members, list) or not members:
        raise TranspositionError("blend.json must contain a non-empty members list")
    return payload


def _combine_blend_rows(
    member_rows: Sequence[Sequence[list[float]]],
    members: Sequence[Mapping[str, Any]],
    combine: str,
    is_multiclass: bool,
) -> list[list[float]]:
    """combine per-member calibrated logits across rows using logit_weighted_sum or softmax_avg."""
    if not member_rows or not member_rows[0]:
        return []
    n_rows = len(member_rows[0])
    n_labels = len(member_rows[0][0])
    weights = [float(m["weight"]) for m in members]
    total_w = sum(weights)
    if total_w <= 0.0:
        raise TranspositionError("blend member weights must sum to > 0")
    norm_w = [w / total_w for w in weights]
    out: list[list[float]] = []
    for r_idx in range(n_rows):
        if combine == "logit_weighted_sum":
            acc = [0.0] * n_labels
            for m_idx, w in enumerate(norm_w):
                a = float(members[m_idx].get("platt_a", 1.0))
                b = float(members[m_idx].get("platt_b", 0.0))
                row = member_rows[m_idx][r_idx]
                for c_idx in range(n_labels):
                    acc[c_idx] += w * (a * float(row[c_idx]) + b)
            out.append(acc)
        else:
            # softmax_avg: average member probabilities then map back to canonical logits
            probs_acc = [0.0] * n_labels
            for m_idx, w in enumerate(norm_w):
                a = float(members[m_idx].get("platt_a", 1.0))
                b = float(members[m_idx].get("platt_b", 0.0))
                cal_z = [a * float(v) + b for v in member_rows[m_idx][r_idx]]
                if is_multiclass and n_labels > 1:
                    m_max = max(cal_z)
                    exps = [math.exp(z - m_max) for z in cal_z]
                    denom = sum(exps) or 1.0
                    probs = [e / denom for e in exps]
                else:
                    probs = [_sigmoid(z) for z in cal_z]
                for c_idx in range(n_labels):
                    probs_acc[c_idx] += w * probs[c_idx]
            eps = 1e-7
            if is_multiclass and n_labels > 1:
                out.append([math.log(max(eps, min(1.0 - eps, p))) for p in probs_acc])
            else:
                out.append([math.log(max(eps, min(1.0 - eps, p)) / (1.0 - max(eps, min(1.0 - eps, p)))) for p in probs_acc])
    return out


class OnnxRuntimeAdapter:
    """onnx runtime adapter for model.onnx taking a float feature vector input."""

    def __init__(self, provider: str = "cpu") -> None:
        if provider not in ("cpu", "gpu"):
            raise TranspositionError(f"unknown onnx provider {provider!r}")
        self.provider = provider
        self.runtime_name = f"onnxruntime-{provider}"
        self._sessions: dict[str, Any] = {}

    @staticmethod
    def gpu_providers() -> list[str]:
        if not onnxruntime_available():
            return []
        import onnxruntime

        available = set(onnxruntime.get_available_providers())
        return [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider") if p in available]

    def supports(self, loaded: LoadedBundle) -> bool:
        if not onnxruntime_available():
            return False
        if loaded.manifest.artifact_type == "blend_onnx":
            if not (loaded.bundle_dir / BLEND_CONFIG_FILE).is_file():
                return False
        elif not (loaded.bundle_dir / ONNX_MODEL_FILE).is_file():
            return False
        if self.provider == "gpu" and not self.gpu_providers():
            return False
        return True

    def _open_verified_session(
        self,
        loaded: LoadedBundle,
        rel_path: str,
        *,
        expected_sha256: str | None = None,
    ) -> Any:
        import onnxruntime

        model_path = loaded.bundle_dir / Path(*rel_path.split("/"))
        entry = next((e for e in loaded.manifest.files if e.path == rel_path), None)
        if entry is None or not model_path.is_file():
            raise TranspositionError(f"{rel_path} is missing from verified manifest or disk")
        actual_sha = sha256_file(model_path)
        if actual_sha != entry.sha256:
            raise TranspositionError(f"{rel_path} digest does not match the verified manifest")
        if expected_sha256 is not None and actual_sha != expected_sha256:
            raise TranspositionError(f"{rel_path} digest does not match blend.json sha256")
        key = f"{model_path}:{actual_sha}"
        session = self._sessions.get(key)
        if session is None:
            providers = ["CPUExecutionProvider"] if self.provider == "cpu" else [*self.gpu_providers(), "CPUExecutionProvider"]
            session = onnxruntime.InferenceSession(str(model_path), providers=providers)
            self._sessions[key] = session
        return session

    def _blend_logits_batch(
        self,
        loaded: LoadedBundle,
        matrix: Any,
    ) -> list[dict[str, float]]:
        import numpy

        spec = _load_blend_spec(loaded)
        members = spec["members"]
        combine = str(spec["combine"])
        labels = list(loaded.calibration.get("labels") or [])
        is_multiclass = str(loaded.calibration.get("task_type") or "") == "multiclass"
        member_outputs: list[list[list[float]]] = []
        for member in members:
            rel_path = str(member["onnx"])
            expected_sha = str(member["sha256"])
            session = self._open_verified_session(loaded, rel_path, expected_sha256=expected_sha)
            input_name = session.get_inputs()[0].name
            outputs = session.run(None, {input_name: matrix})
            arr = numpy.asarray(outputs[0], dtype=numpy.float64)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if not labels:
                labels = [str(i) for i in range(arr.shape[1])]
            if len(labels) != arr.shape[1]:
                raise TranspositionError(
                    f"blend member {rel_path!r} output width {arr.shape[1]} != calibration labels {len(labels)}"
                )
            member_outputs.append(arr.tolist())
        combined = _combine_blend_rows(member_outputs, members, combine, is_multiclass)
        return [{label: float(v) for label, v in zip(labels, row)} for row in combined]

    def logits(self, loaded: LoadedBundle, features: Sequence[float]) -> dict[str, float]:
        # verification already happened in load_verified_bundle; re-check the model
        # digest right before opening the session so a swap after verification fails.
        try:
            import numpy
            import onnxruntime
        except ImportError as exc:
            raise TranspositionError(
                "onnxruntime is not installed; install with: pip install 'hybrid-classifier[onnx]' or 'hc-runtime[onnx]'"
            ) from exc

        x = _features(features)
        if loaded.manifest.artifact_type == "blend_onnx":
            return self._blend_logits_batch(loaded, numpy.asarray([x], dtype=numpy.float32))[0]
        session = self._open_verified_session(loaded, ONNX_MODEL_FILE)
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: numpy.asarray([x], dtype=numpy.float32)})
        labels = list(loaded.calibration.get("labels") or [])
        values = numpy.asarray(outputs[0]).reshape(-1).tolist()
        if not labels:
            labels = [str(i) for i in range(len(values))]
        if len(labels) != len(values):
            raise TranspositionError("model.onnx output width does not match calibration labels")
        return {label: float(v) for label, v in zip(labels, values)}

    def logits_batch(
        self,
        loaded: LoadedBundle,
        rows: Sequence[Sequence[float]],
    ) -> list[dict[str, float]]:
        """score a batch of feature vectors in one ONNX Runtime call (CPU or GPU)."""
        if not rows:
            return []
        try:
            import numpy
            import onnxruntime
        except ImportError as exc:
            raise TranspositionError(
                "onnxruntime is not installed; install with: pip install 'hybrid-classifier[onnx]' or 'hc-runtime[onnx]'"
            ) from exc

        matrix = numpy.asarray([_features(r) for r in rows], dtype=numpy.float32)
        if loaded.manifest.artifact_type == "blend_onnx":
            return self._blend_logits_batch(loaded, matrix)
        session = self._open_verified_session(loaded, ONNX_MODEL_FILE)
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: matrix})
        arr = numpy.asarray(outputs[0])
        labels = list(loaded.calibration.get("labels") or [])
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if not labels:
            labels = [str(i) for i in range(arr.shape[1])]
        if len(labels) != arr.shape[1]:
            raise TranspositionError("model.onnx output width does not match calibration labels")
        return [{label: float(v) for label, v in zip(labels, row)} for row in arr.tolist()]


class RuntimeRegistry:
    """selects a runtime adapter from consumer policy, artifact_type, and availability."""

    def __init__(self, adapters: Iterable[RuntimeAdapter] | None = None) -> None:
        self._adapters: dict[str, RuntimeAdapter] = {}
        for adapter in adapters if adapters is not None else default_adapters():
            self.register(adapter)

    def register(self, adapter: RuntimeAdapter) -> None:
        self._adapters[adapter.runtime_name] = adapter

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._adapters))

    def get(self, name: str) -> RuntimeAdapter:
        if name not in self._adapters:
            raise TranspositionError(f"unknown runtime {name!r}; known runtimes: {list(self.names)}")
        return self._adapters[name]

    def _unsupported_reason(self, name: str, adapter: RuntimeAdapter, loaded: LoadedBundle) -> str:
        """say why an adapter cannot run this bundle: missing package, model, or provider."""
        if name.startswith("onnxruntime"):
            if not onnxruntime_available():
                return "onnxruntime is not installed (pip install 'hc-runtime[onnx]' or 'hybrid-classifier[onnx]')"
            if loaded.manifest.artifact_type == "blend_onnx":
                if not (loaded.bundle_dir / BLEND_CONFIG_FILE).is_file():
                    return f"blend_onnx bundle has no {BLEND_CONFIG_FILE}"
            elif not (loaded.bundle_dir / ONNX_MODEL_FILE).is_file():
                return f"bundle has no {ONNX_MODEL_FILE} (linear_classifier bundles run on blas_linear)"
            if adapter.provider == "gpu":
                return "no GPU execution provider is available in this onnxruntime"
        if name == "blas_linear" and not (loaded.bundle_dir / LINEAR_HEAD_FILE).is_file():
            return f"bundle has no {LINEAR_HEAD_FILE}"
        return "not supported by this bundle or environment"

    def select(
        self,
        loaded: LoadedBundle,
        policy: ConsumerPolicy | None = None,
        *,
        runtime: str | None = None,
    ) -> RuntimeAdapter:
        policy = policy or ConsumerPolicy()
        onnx_bundle = loaded.manifest.artifact_type in ("onnx_classifier", "blend_onnx")
        if runtime:
            candidates = [runtime]
        else:
            candidates = list(policy.allowed_runtimes)
            if onnx_bundle:
                # an onnx_classifier bundle is checked on model.onnx first; blas_linear
                # stays available only when the consumer asks for it explicitly.
                candidates = [n for n in candidates if n.startswith("onnxruntime")] + [
                    n for n in candidates if not n.startswith("onnxruntime")
                ]
        reasons: list[str] = []
        for name in candidates:
            adapter = self._adapters.get(name)
            if adapter is None:
                reasons.append(
                    f"{name}: not registered; valid runtimes: {', '.join(self.names)}"
                )
                continue
            if name not in policy.allowed_runtimes:
                reasons.append(f"{name}: not allowed by consumer policy")
                continue
            if policy.require_provider == "cpu" and adapter.provider != "cpu":
                reasons.append(f"{name}: provider {adapter.provider} refused by require_provider=cpu")
                continue
            if policy.require_provider not in ("cpu", "gpu", "any"):
                raise TranspositionError(f"unknown require_provider {policy.require_provider!r}")
            if not adapter.supports(loaded):
                reasons.append(f"{name}: {self._unsupported_reason(name, adapter, loaded)}")
                continue
            if (
                runtime is None
                and onnx_bundle
                and name == "blas_linear"
                and any(n.startswith("onnxruntime") for n in policy.allowed_runtimes)
            ):
                raise TranspositionError(
                    "onnx_classifier bundle cannot run on an onnxruntime runtime, and falling back to "
                    "blas_linear would not execute model.onnx: "
                    + "; ".join(reasons)
                    + "; install onnxruntime (pip install 'hc-runtime[onnx]') or pass "
                    "--runtime blas_linear to check the linear head instead"
                )
            return adapter
        hint = loaded.manifest.runtime_hint
        raise TranspositionError(
            "no runtime satisfies consumer policy "
            f"(require_provider={policy.require_provider}, manifest runtime_hint={hint!r} is advisory only): "
            + "; ".join(reasons)
        )


def default_adapters() -> list[RuntimeAdapter]:
    return [BlasLinearRuntime(), OnnxRuntimeAdapter("cpu"), OnnxRuntimeAdapter("gpu")]


class BundleScorer:
    """verified bundle bound to one runtime adapter."""

    def __init__(self, loaded: LoadedBundle, adapter: RuntimeAdapter) -> None:
        self.loaded = loaded
        self.adapter = adapter

    @classmethod
    def open(
        cls,
        bundle_dir: str | Path,
        keyring: Any,
        *,
        policy: SignaturePolicy | None = None,
        consumer_policy: ConsumerPolicy | None = None,
        runtime: str | None = None,
        registry: RuntimeRegistry | None = None,
        providers: Mapping[str, Any] | None = None,
    ) -> "BundleScorer":
        loaded = load_verified_bundle(bundle_dir, keyring, policy=policy, providers=providers)
        adapter = (registry or RuntimeRegistry()).select(loaded, consumer_policy, runtime=runtime)
        return cls(loaded, adapter)

    def score(
        self,
        features: Sequence[float] | Mapping[str, Any],
        *,
        operating_profile: str = "balanced",
        label: str | None = None,
    ) -> CanonicalDecision:
        schema = self.loaded.manifest.feature_schema
        if schema is not None:
            features = extract_schema_features(features, schema)
        logits = self.adapter.logits(self.loaded, _features(features))
        return decide_from_logits(
            logits,
            self.loaded.calibration,
            operating_profile,
            artifact_digest=self.loaded.artifact_digest,
            runtime_used=self.adapter.runtime_name,
            label=label,
        )

    def score_batch(
        self,
        rows: Sequence[Sequence[float] | Mapping[str, Any]],
        *,
        operating_profile: str = "balanced",
        label: str | None = None,
    ) -> list[CanonicalDecision]:
        """score a batch of rows, using native batched ONNX execution when available."""
        if not rows:
            return []
        schema = self.loaded.manifest.feature_schema
        prepared = [
            _features(extract_schema_features(row, schema) if schema is not None else row)
            for row in rows
        ]
        batch_fn = getattr(self.adapter, "logits_batch", None)
        if callable(batch_fn):
            logits_list = batch_fn(self.loaded, prepared)
        else:
            logits_list = [self.adapter.logits(self.loaded, vec) for vec in prepared]
        return [
            decide_from_logits(
                logits,
                self.loaded.calibration,
                operating_profile,
                artifact_digest=self.loaded.artifact_digest,
                runtime_used=self.adapter.runtime_name,
                label=label,
            )
            for logits in logits_list
        ]


def guard_empty_input(scorer: Any, row: Any, decision: Any) -> Any:
    """abstain (gray) when a scored feature vector is all zeros.

    An empty text with zero signals hashes to the zero vector, and the head bias alone
    could then return a confident accept; such an accept becomes gray. parity replay does not use this guard, so
    parity_fixtures.jsonl keeps checking the raw model output on its zero fixture.
    """
    from dataclasses import replace

    schema = scorer.loaded.manifest.feature_schema
    vector = _features(extract_schema_features(row, schema) if schema is not None else row)
    if not vector or any(value != 0.0 for value in vector):
        return decision
    if decision.decision != "accept":
        # only a confident accept on an empty input is unsafe; reject and gray stay.
        return decision
    return replace(
        decision,
        decision="gray",
        label_decisions={name: "gray" for name in decision.label_decisions},
    )


# ---------------------------------------------------------------- parity gate


@dataclass
class ParityResult:
    ok: bool
    runtime_used: str
    fixtures: int
    failures: list[str] = field(default_factory=list)
    eps: float = 2e-5

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "runtime_used": self.runtime_used,
            "fixtures": self.fixtures,
            "failures": list(self.failures),
            "eps": self.eps,
        }


def read_parity_fixtures(bundle_dir: str | Path) -> list[dict[str, Any]]:
    path = Path(bundle_dir) / PARITY_FIXTURES_FILE
    if not path.is_file():
        raise TranspositionError(f"bundle has no {PARITY_FIXTURES_FILE}")
    rows = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = loads_strict_json(line)
        if not isinstance(row, dict) or "features" not in row or "expected" not in row:
            raise TranspositionError(f"{PARITY_FIXTURES_FILE}:{lineno} must have features and expected")
        rows.append(row)
    return rows


def compare_decision(actual: CanonicalDecision, expected: Mapping[str, Any], eps: float) -> list[str]:
    """exact decision match plus logits, scores, and margins within eps."""

    problems: list[str] = []
    if actual.decision != expected.get("decision"):
        problems.append(f"decision {actual.decision!r} != expected {expected.get('decision')!r}")
    for key in ("logits", "calibrated_scores", "margins"):
        want = expected.get(key)
        if want is None:
            continue
        got = getattr(actual, key)
        if set(want) != set(got):
            problems.append(f"{key} labels {sorted(got)} != expected {sorted(want)}")
            continue
        for label, value in want.items():
            if abs(float(got[label]) - float(value)) > eps:
                problems.append(f"{key}.{label} {got[label]} differs from expected {value} by more than {eps}")
    return problems


def run_parity_check(
    bundle_dir: str | Path,
    adapter: RuntimeAdapter | str | None = None,
    *,
    keyring: Any,
    policy: SignaturePolicy | None = None,
    consumer_policy: ConsumerPolicy | None = None,
    eps: float = 2e-5,
    providers: Mapping[str, Any] | None = None,
    registry: RuntimeRegistry | None = None,
) -> ParityResult:
    """verify the bundle, score every parity fixture, and compare with expected outputs."""

    registry = registry or RuntimeRegistry()
    loaded = load_verified_bundle(bundle_dir, keyring, policy=policy, providers=providers)
    if isinstance(adapter, RuntimeAdapter):
        chosen = adapter
    else:
        chosen = registry.select(loaded, consumer_policy, runtime=adapter)
    scorer = BundleScorer(loaded, chosen)
    fixtures = read_parity_fixtures(loaded.bundle_dir)
    failures: list[str] = []
    for index, row in enumerate(fixtures):
        try:
            actual = scorer.score(
                row["features"],
                operating_profile=row.get("operating_profile", "balanced"),
                label=row.get("label"),
            )
        except BundleError as exc:
            failures.append(f"fixture {index}: {exc}")
            continue
        for problem in compare_decision(actual, row["expected"], eps):
            failures.append(f"fixture {index}: {problem}")
    if not fixtures:
        failures.append("no parity fixtures")
    return ParityResult(not failures, chosen.runtime_name, len(fixtures), failures, eps)


def bundle_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
