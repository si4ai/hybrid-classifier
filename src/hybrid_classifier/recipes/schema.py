"""strict TOML-only flat declarative recipe schema parser and validator (zero Python plugins)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
from typing import Any, Mapping

try:
    import tomllib  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover - Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

from hybrid_classifier.gate.spec import GateSpec, parse_gate_spec

RECIPE_SCHEMA_VERSION = "hc.recipe.v1"

ALLOWED_TOP_KEYS = frozenset(
    {"recipe", "features", "views", "train", "distill", "blend", "members", "gate", "export"}
)
ALLOWED_RECIPE_KEYS = frozenset({"schema_version", "name", "description", "extends"})
ALLOWED_FEATURE_KEYS = frozenset(
    {
        "word_ngram_range",
        "word_max_features",
        "word_min_df",
        "char_ngram_range",
        "char_max_features",
        "char_min_df",
        "sublinear_tf",
        "signals",
        "signal_weight",
    }
)
ALLOWED_VIEW_KEYS = frozenset({"name", "field", "mask_token_field"})
ALLOWED_TRAIN_KEYS = frozenset(
    {
        "kind",
        "models",
        "c_grid",
        "pos_weight",
        "folds",
        "group_field",
        "seed",
        "pos_label",
        "calibration",
        "embedders",
        "backbone",
        "dtype",
        "micro_bs",
        "grad_accum",
        "max_len",
        "cache_dir",
    }
)
ALLOWED_DISTILL_KEYS = frozenset({"student_kinds", "alphas", "blend_weights"})
ALLOWED_BLEND_KEYS = frozenset({"combine"})
ALLOWED_MEMBER_KEYS = frozenset({"onnx", "sha256", "weight", "platt_a", "platt_b", "bundle_name"})
ALLOWED_EXPORT_KEYS = frozenset({"artifact_type", "license", "operating_profile", "parity_samples"})

ALLOWED_TRAIN_KINDS = ("cpu_linear", "cpu_distill", "gpu_stack", "veto_recall_1", "blend_onnx")
ALLOWED_STUDENT_KINDS = ("lr", "svc", "ridge_logit")
ALLOWED_CALIBRATIONS = ("auto", "platt", "temperature")
ALLOWED_BLEND_COMBINES = ("logit_weighted_sum", "softmax_avg")
ALLOWED_ARTIFACT_TYPES = ("onnx_classifier", "blend_onnx")
ALLOWED_LICENSES = ("Apache-2.0", "MIT")

_TABLE_RE = re.compile(r"^\s*\[\s*([A-Za-z0-9_.-]+)\s*\]\s*(?:#.*)?$")
_ARRAY_TABLE_RE = re.compile(r"^\s*\[\[\s*([A-Za-z0-9_.-]+)\s*\]\]\s*(?:#.*)?$")
_KEY_RE = re.compile(r'^\s*([A-Za-z0-9_-]+|"[^"]+")\s*=')


class RecipeValidationError(ValueError):
    """raised when a TOML recipe violates the strict flat schema (includes key and line number)."""


@dataclass(frozen=True)
class RecipeSpec:
    schema_version: str
    name: str
    description: str
    extends: str | None
    features: dict[str, Any]
    views: tuple[dict[str, Any], ...]
    train: dict[str, Any]
    distill: dict[str, Any]
    blend: dict[str, Any]
    members: tuple[dict[str, Any], ...]
    gate: GateSpec
    export: dict[str, Any]
    source_path: Path | None = None
    recipe_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "recipe": {
                "schema_version": self.schema_version,
                "name": self.name,
                "description": self.description,
                **({"extends": self.extends} if self.extends is not None else {}),
            },
            "features": dict(self.features),
            "views": [dict(v) for v in self.views],
            "train": dict(self.train),
            "gate": self.gate.to_dict(),
            "export": dict(self.export),
        }
        if self.distill:
            out["distill"] = dict(self.distill)
        if self.blend:
            out["blend"] = dict(self.blend)
        if self.members:
            out["members"] = [dict(m) for m in self.members]
        if self.source_path is not None:
            out["source_path"] = str(self.source_path)
        if self.recipe_sha256:
            out["recipe_sha256"] = self.recipe_sha256
        return out


def _index_toml_lines(text: str) -> dict[str, int]:
    """map dotted TOML keys and section names to 1-based line numbers for crisp error reporting."""
    lines_map: dict[str, int] = {}
    current_section = ""
    array_counts: dict[str, int] = {}
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        m_arr = _ARRAY_TABLE_RE.match(raw_line)
        if m_arr:
            sec = m_arr.group(1)
            idx = array_counts.get(sec, 0)
            array_counts[sec] = idx + 1
            current_section = f"{sec}[{idx}]"
            lines_map.setdefault(sec, lineno)
            lines_map[current_section] = lineno
            continue
        m_tbl = _TABLE_RE.match(raw_line)
        if m_tbl:
            sec = m_tbl.group(1)
            current_section = sec
            lines_map.setdefault(sec, lineno)
            continue
        m_key = _KEY_RE.match(raw_line)
        if m_key:
            key = m_key.group(1).strip('"')
            full = f"{current_section}.{key}" if current_section else key
            lines_map.setdefault(full, lineno)
    return lines_map


def parse_raw_toml_recipe(path: str | Path) -> tuple[dict[str, Any], dict[str, int], str]:
    """parse a TOML recipe file; reject non-.toml files and report syntax errors with line numbers."""
    p = Path(path)
    if not p.is_file():
        raise RecipeValidationError(f"recipe file not found: {p}")
    if p.suffix.lower() != ".toml":
        raise RecipeValidationError(
            f"unsupported recipe format {p.suffix!r} for {p.name}; recipes must be .toml files"
        )
    raw_bytes = p.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    text = raw_bytes.decode("utf-8")
    line_map = _index_toml_lines(text)
    try:
        data = tomllib.loads(text)
    except Exception as exc:
        raise RecipeValidationError(f"{p.name}: TOML syntax error: {exc}") from exc
    if not isinstance(data, dict):
        raise RecipeValidationError(f"{p.name}:1: recipe must be a TOML table")
    return data, line_map, sha


def _err(source: str, line_map: Mapping[str, int], key_path: str, msg: str) -> RecipeValidationError:
    lineno = line_map.get(key_path)
    if lineno is None and "." in key_path:
        lineno = line_map.get(key_path.rsplit(".", 1)[0])
    loc = f"{source}:{lineno}" if lineno is not None else source
    return RecipeValidationError(f"{loc}: key {key_path!r}: {msg}")


def deep_merge_recipe(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """merge a override override TOML dict onto a base TOML dict (flat max-2-level)."""
    out = dict(base)
    for key, val in override.items():
        if key in out and isinstance(out[key], Mapping) and isinstance(val, Mapping):
            merged = dict(out[key])
            merged.update(val)
            out[key] = merged
        else:
            out[key] = val
    return out


def _check_keys(
    obj: Mapping[str, Any],
    allowed: frozenset[str],
    section: str,
    source: str,
    line_map: Mapping[str, int],
) -> None:
    for key in sorted(obj.keys()):
        if key not in allowed:
            full = f"{section}.{key}" if section else key
            raise _err(source, line_map, full, f"unknown key (allowed: {sorted(allowed)})")


def _check_finite_num(
    val: Any,
    key_path: str,
    source: str,
    line_map: Mapping[str, int],
    *,
    lo: float | None = None,
    hi: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise _err(source, line_map, key_path, f"expected number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise _err(source, line_map, key_path, f"expected finite number, got {val!r}")
    if lo is not None and fv < lo:
        raise _err(source, line_map, key_path, f"must be >= {lo}, got {fv}")
    if hi is not None and fv > hi:
        raise _err(source, line_map, key_path, f"must be <= {hi}, got {fv}")
    return fv


def _check_int(
    val: Any,
    key_path: str,
    source: str,
    line_map: Mapping[str, int],
    *,
    lo: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise _err(source, line_map, key_path, f"expected integer, got {type(val).__name__}")
    if lo is not None and val < lo:
        raise _err(source, line_map, key_path, f"must be >= {lo}, got {val}")
    return int(val)


def validate_recipe_dict(
    raw: Mapping[str, Any],
    *,
    source_path: Path | None = None,
    line_map: Mapping[str, int] | None = None,
    recipe_sha256: str = "",
) -> RecipeSpec:
    """strictly validate a flat max-2-level TOML recipe mapping with key + line number errors."""
    src = source_path.name if source_path is not None else "<recipe>"
    lm = line_map or {}

    if not isinstance(raw, Mapping):
        raise RecipeValidationError(f"{src}:1: recipe must be a TOML table")
    _check_keys(raw, ALLOWED_TOP_KEYS, "", src, lm)

    # Enforce flat max-2-level schema: no nested tables inside [features]/[train]/etc.,
    # and at most one array-of-tables ([[views]] or [[members]]).
    for sec in ("recipe", "features", "train", "distill", "blend", "gate", "export"):
        sec_val = raw.get(sec)
        if sec_val is None:
            continue
        if not isinstance(sec_val, Mapping):
            raise _err(src, lm, sec, f"expected TOML table [{sec}], got {type(sec_val).__name__}")
        for k, v in sec_val.items():
            if isinstance(v, Mapping) and not (sec == "gate" and k == "champion"):
                raise _err(src, lm, f"{sec}.{k}", "nested sub-tables are not allowed (schema is flat, max 2 levels)")

    # [recipe]
    rec_raw = raw.get("recipe")
    if not isinstance(rec_raw, Mapping):
        raise _err(src, lm, "recipe", "missing required [recipe] table")
    _check_keys(rec_raw, ALLOWED_RECIPE_KEYS, "recipe", src, lm)
    schema_version = str(rec_raw.get("schema_version", RECIPE_SCHEMA_VERSION))
    if schema_version != RECIPE_SCHEMA_VERSION:
        raise _err(src, lm, "recipe.schema_version", f"must be {RECIPE_SCHEMA_VERSION!r}, got {schema_version!r}")
    name = rec_raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise _err(src, lm, "recipe.name", "must be a non-empty string")
    description = str(rec_raw.get("description", ""))
    extends = rec_raw.get("extends")
    if extends is not None and (not isinstance(extends, str) or not extends.strip()):
        raise _err(src, lm, "recipe.extends", "must be a non-empty string")

    # [features]
    feat_raw = raw.get("features") or {}
    _check_keys(feat_raw, ALLOWED_FEATURE_KEYS, "features", src, lm)
    features: dict[str, Any] = dict(feat_raw)
    features["signal_weight"] = _check_finite_num(
        features.get("signal_weight", 0.3), "features.signal_weight", src, lm, lo=0.0, hi=10.0
    )
    for prefix in ("word", "char"):
        ng_key = f"{prefix}_ngram_range"
        if ng_key in features:
            ng = features[ng_key]
            if (
                not isinstance(ng, list)
                or len(ng) != 2
                or any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in ng)
                or ng[0] > ng[1]
            ):
                raise _err(src, lm, f"features.{ng_key}", "must be [min_n, max_n] with 1 <= min_n <= max_n")
        mf_key = f"{prefix}_max_features"
        if mf_key in features:
            features[mf_key] = _check_int(features[mf_key], f"features.{mf_key}", src, lm, lo=1)
        md_key = f"{prefix}_min_df"
        if md_key in features:
            features[md_key] = _check_int(features[md_key], f"features.{md_key}", src, lm, lo=1)
    if "sublinear_tf" in features and not isinstance(features["sublinear_tf"], bool):
        raise _err(src, lm, "features.sublinear_tf", "expected boolean")
    signals_raw = features.get("signals", [])
    if not isinstance(signals_raw, list) or any(not isinstance(s, str) or not s.strip() for s in signals_raw):
        raise _err(src, lm, "features.signals", "must be a list of signal names (e.g. ['sig_a', 'flag_b:bool'])")
    features["signals"] = list(signals_raw)

    # [[views]]
    views_raw = raw.get("views")
    if views_raw is None:
        views: tuple[dict[str, Any], ...] = ({"name": "raw", "field": "text"},)
    else:
        if not isinstance(views_raw, list) or not views_raw:
            raise _err(src, lm, "views", "[[views]] must be a non-empty array of tables")
        norm_views: list[dict[str, Any]] = []
        for idx, vw in enumerate(views_raw):
            sec = f"views[{idx}]"
            if not isinstance(vw, Mapping):
                raise _err(src, lm, sec, "expected table")
            _check_keys(vw, ALLOWED_VIEW_KEYS, sec, src, lm)
            if not isinstance(vw.get("name"), str) or not vw["name"].strip():
                raise _err(src, lm, f"{sec}.name", "must be a non-empty string")
            if not isinstance(vw.get("field"), str) or not vw["field"].strip():
                raise _err(src, lm, f"{sec}.field", "must be a non-empty string")
            entry = {"name": vw["name"].strip(), "field": vw["field"].strip()}
            if "mask_token_field" in vw:
                if not isinstance(vw["mask_token_field"], str) or not vw["mask_token_field"].strip():
                    raise _err(src, lm, f"{sec}.mask_token_field", "must be a non-empty string")
                entry["mask_token_field"] = vw["mask_token_field"].strip()
            norm_views.append(entry)
        views = tuple(norm_views)

    # [train]
    train_raw = raw.get("train") or {}
    _check_keys(train_raw, ALLOWED_TRAIN_KEYS, "train", src, lm)
    train: dict[str, Any] = dict(train_raw)
    kind = str(train.get("kind", "blend_onnx" if raw.get("members") or raw.get("blend") else "cpu_linear"))
    if kind not in ALLOWED_TRAIN_KINDS:
        raise _err(src, lm, "train.kind", f"must be one of {ALLOWED_TRAIN_KINDS}, got {kind!r}")
    train["kind"] = kind
    cal = str(train.get("calibration", "auto"))
    if cal not in ALLOWED_CALIBRATIONS:
        raise _err(src, lm, "train.calibration", f"must be one of {ALLOWED_CALIBRATIONS}, got {cal!r}")
    train["calibration"] = cal
    train["folds"] = _check_int(train.get("folds", 5), "train.folds", src, lm, lo=2)
    train["seed"] = _check_int(train.get("seed", 42), "train.seed", src, lm)
    if "models" in train:
        if not isinstance(train["models"], list) or not train["models"] or any(m not in ALLOWED_STUDENT_KINDS for m in train["models"]):
            raise _err(src, lm, "train.models", f"must be a non-empty subset of {ALLOWED_STUDENT_KINDS}")
    if "c_grid" in train:
        if not isinstance(train["c_grid"], list) or not train["c_grid"]:
            raise _err(src, lm, "train.c_grid", "must be a non-empty list of positive numbers")
        train["c_grid"] = [_check_finite_num(c, "train.c_grid", src, lm, lo=1e-6) for c in train["c_grid"]]
    if "pos_weight" in train:
        train["pos_weight"] = _check_finite_num(train["pos_weight"], "train.pos_weight", src, lm, lo=1e-4, hi=1000.0)

    # [distill]
    distill_raw = raw.get("distill") or {}
    _check_keys(distill_raw, ALLOWED_DISTILL_KEYS, "distill", src, lm)
    distill: dict[str, Any] = dict(distill_raw)
    if "student_kinds" in distill:
        if not isinstance(distill["student_kinds"], list) or any(m not in ALLOWED_STUDENT_KINDS for m in distill["student_kinds"]):
            raise _err(src, lm, "distill.student_kinds", f"must be subset of {ALLOWED_STUDENT_KINDS}")
    if "alphas" in distill:
        if not isinstance(distill["alphas"], list):
            raise _err(src, lm, "distill.alphas", "must be a list of floats in [0, 1]")
        distill["alphas"] = [_check_finite_num(a, "distill.alphas", src, lm, lo=0.0, hi=1.0) for a in distill["alphas"]]
    if "blend_weights" in distill:
        if not isinstance(distill["blend_weights"], list):
            raise _err(src, lm, "distill.blend_weights", "must be a list of floats in [0, 1]")
        distill["blend_weights"] = [_check_finite_num(w, "distill.blend_weights", src, lm, lo=0.0, hi=1.0) for w in distill["blend_weights"]]

    # [blend] + [[members]]
    blend_raw = raw.get("blend") or {}
    _check_keys(blend_raw, ALLOWED_BLEND_KEYS, "blend", src, lm)
    blend: dict[str, Any] = {}
    members_raw = raw.get("members")
    members: tuple[dict[str, Any], ...] = ()
    if blend_raw or members_raw is not None:
        combine = str(blend_raw.get("combine", "logit_weighted_sum"))
        if combine not in ALLOWED_BLEND_COMBINES:
            raise _err(src, lm, "blend.combine", f"must be one of {ALLOWED_BLEND_COMBINES}, got {combine!r}")
        if not isinstance(members_raw, list) or not members_raw:
            raise _err(src, lm, "members", "blend-onnx recipe requires non-empty [[members]]")
        norm_members: list[dict[str, Any]] = []
        total_w = 0.0
        for idx, m in enumerate(members_raw):
            sec = f"members[{idx}]"
            if not isinstance(m, Mapping):
                raise _err(src, lm, sec, "expected table")
            _check_keys(m, ALLOWED_MEMBER_KEYS, sec, src, lm)
            onnx_p = m.get("onnx")
            if not isinstance(onnx_p, str) or not onnx_p.strip():
                raise _err(src, lm, f"{sec}.onnx", "must be a non-empty string")
            sha_v = m.get("sha256")
            if sha_v is not None and (
                not isinstance(sha_v, str) or len(sha_v) != 64 or any(c not in "0123456789abcdef" for c in sha_v)
            ):
                raise _err(src, lm, f"{sec}.sha256", "must be a 64-char lowercase hex SHA-256")
            w = _check_finite_num(m.get("weight", 1.0), f"{sec}.weight", src, lm, lo=0.0)
            pa = _check_finite_num(m.get("platt_a", 1.0), f"{sec}.platt_a", src, lm)
            pb = _check_finite_num(m.get("platt_b", 0.0), f"{sec}.platt_b", src, lm)
            total_w += w
            entry = {"onnx": onnx_p, "weight": w, "platt_a": pa, "platt_b": pb}
            if sha_v is not None:
                entry["sha256"] = sha_v
            if m.get("bundle_name") is not None:
                entry["bundle_name"] = str(m["bundle_name"])
            norm_members.append(entry)
        if total_w <= 0.0:
            raise _err(src, lm, "members", "sum of member weights must be > 0")
        blend = {"combine": combine}
        members = tuple(norm_members)
    elif kind == "blend_onnx":
        raise _err(src, lm, "train.kind", "train.kind='blend_onnx' requires [blend] and [[members]]")

    # [gate]
    gate_raw = raw.get("gate") or {}
    try:
        gate = parse_gate_spec(gate_raw)
    except ValueError as exc:
        raise _err(src, lm, "gate", str(exc)) from exc

    # [export]
    export_raw = raw.get("export") or {}
    _check_keys(export_raw, ALLOWED_EXPORT_KEYS, "export", src, lm)
    export: dict[str, Any] = dict(export_raw)
    art_type = str(export.get("artifact_type", "blend_onnx" if members else "onnx_classifier"))
    if art_type not in ALLOWED_ARTIFACT_TYPES:
        raise _err(src, lm, "export.artifact_type", f"must be one of {ALLOWED_ARTIFACT_TYPES}, got {art_type!r}")
    export["artifact_type"] = art_type
    lic = str(export.get("license", "Apache-2.0"))
    if lic not in ALLOWED_LICENSES:
        raise _err(src, lm, "export.license", f"must be one of {ALLOWED_LICENSES}, got {lic!r}")
    export["license"] = lic
    export["operating_profile"] = str(export.get("operating_profile", "balanced"))
    export["parity_samples"] = _check_int(export.get("parity_samples", 16), "export.parity_samples", src, lm, lo=0)

    return RecipeSpec(
        schema_version=schema_version,
        name=name.strip(),
        description=description,
        extends=extends.strip() if isinstance(extends, str) else None,
        features=features,
        views=views,
        train=train,
        distill=distill,
        blend=blend,
        members=members,
        gate=gate,
        export=export,
        source_path=source_path,
        recipe_sha256=recipe_sha256,
    )
