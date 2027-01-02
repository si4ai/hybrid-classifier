"""top-level bundle verification with a strict order of operations."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import os
from pathlib import Path
from typing import Any, Mapping

from hybrid_classifier.bundles import onnx_inspect
from hybrid_classifier.bundles.manifest import (
    DEFAULT_ALLOWED_ARTIFACT_TYPES,
    MANIFEST_FILENAME,
    BundleError,
    BundleManifest,
    assert_finite_floats,
    check_min_runner_version,
    check_bundle_relative_path,
    loads_strict_json,
    resolve_contained_file,
    sha256_file,
)
from hybrid_classifier.bundles.onnx_inspect import OnnxOpPolicy
from hybrid_classifier.bundles.signing import (
    SignatureDependencyError,
    SignaturePolicy,
    TrustKeyring,
    verify_manifest_signatures,
)

STAGES = (
    "manifest",
    "signatures",
    "runner_version",
    "artifact_type",
    "files",
    "contents",
    "complete",
)


@dataclass
class BundleVerificationError(BundleError):
    """bundle verification failed closed (signatures, key lifecycle, runner version, schema)."""


@dataclass
class BundleVerificationResult:
    ok: bool
    stage: str
    errors: list[str] = field(default_factory=list)
    manifest: BundleManifest | None = None
    verified_algorithms: tuple[str, ...] = ()
    verified_key_ids: tuple[str, ...] = ()
    unsigned: bool = False
    checked_files: tuple[str, ...] = ()
    inspected_models: tuple[str, ...] = ()
    warnings: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "stage": self.stage,
            "errors": list(self.errors),
            "verified_algorithms": list(self.verified_algorithms),
            "verified_key_ids": list(self.verified_key_ids),
            "unsigned": self.unsigned,
            "checked_files": list(self.checked_files),
            "inspected_models": list(self.inspected_models),
            "warnings": [dict(item) for item in self.warnings],
        }


def _fail(stage: str, errors: list[str], **extra: Any) -> BundleVerificationResult:
    return BundleVerificationResult(ok=False, stage=stage, errors=errors, **extra)


def _is_link_like(path: Path) -> bool:
    if path.is_symlink():
        return True
    check = getattr(os.path, "isjunction", None)
    return bool(check(path)) if check is not None else False


def _list_bundle_files(root: Path) -> tuple[list[str], list[str]]:
    found: list[str] = []
    problems: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        for name in list(dirnames):
            if _is_link_like(base / name):
                problems.append(f"symlink directory inside bundle rejected: {(base / name).relative_to(root).as_posix()}")
                dirnames.remove(name)
        for name in filenames:
            path = base / name
            rel = path.relative_to(root).as_posix()
            if _is_link_like(path):
                problems.append(f"symlink inside bundle rejected: {rel}")
            elif not path.is_file():
                problems.append(f"special file inside bundle rejected: {rel}")
            else:
                found.append(rel)
    return found, problems


# strict bundle file allowlist: only the manifest, detached signature files, and
# declarative weight/config/tokenizer/vocab/label/calibration files of the safe
# zero-pickle formats (fused ONNX, SafeTensors + JSON, pure-JSON linear/tree).
ALLOWED_BUNDLE_FILE_NAMES = frozenset(
    {
        MANIFEST_FILENAME,
        "calibration.json",
        "head_linear.json",
        "head.json",
        "model.json",
        "tree.json",
        "model.onnx",
        "blend.json",
        "parity_fixtures.jsonl",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "vocab.txt",
        "merges.txt",
        "labels.json",
        "label_map.json",
        "LICENSE",
        "LICENSE.txt",
        "README.md",
        "SIGNATURE",
        "signature.json",
    }
)
ALLOWED_BUNDLE_FILE_SUFFIXES = frozenset({".onnx", ".safetensors", ".json", ".jsonl"})
BANNED_BUNDLE_FILE_SUFFIXES = frozenset(
    {
        ".pkl",
        ".pickle",
        ".joblib",
        ".pt",
        ".pth",
        ".ckpt",
        ".bin",
        ".npy",
        ".npz",
        ".py",
        ".pyc",
        ".pyo",
        ".sh",
        ".bash",
        ".bat",
        ".cmd",
        ".ps1",
        ".exe",
        ".so",
        ".dll",
        ".dylib",
        ".zip",
        ".tar",
        ".gz",
        ".tgz",
    }
)


def bundle_file_allowlist_problem(rel: str) -> str | None:
    """return why a bundle-relative file name is outside the strict allowlist, or None."""

    name = rel.rsplit("/", 1)[-1]
    lowered = name.lower()
    dot = lowered.rfind(".")
    suffix = lowered[dot:] if dot > 0 else ""
    if suffix in BANNED_BUNDLE_FILE_SUFFIXES:
        return f"banned file type {suffix!r} inside bundle rejected: {rel}"
    if name in ALLOWED_BUNDLE_FILE_NAMES or suffix in ALLOWED_BUNDLE_FILE_SUFFIXES:
        return None
    return f"file not in the bundle file allowlist: {rel}"



BLEND_COMBINE_MODES = frozenset({"logit_weighted_sum", "softmax_avg"})


def _validate_blend_config(
    root: Path,
    listed: set[str],
    manifest_hashes: Mapping[str, str],
) -> list[str]:
    """validate blend.json and every member ONNX digest for blend_onnx bundles."""
    errors: list[str] = []
    if "blend.json" not in listed:
        return ["blend_onnx bundle must list blend.json in manifest files[]"]
    blend_path = root / "blend.json"
    if not blend_path.is_file():
        return ["blend_onnx bundle is missing blend.json"]
    try:
        payload = loads_strict_json(blend_path.read_bytes())
        assert_finite_floats(payload, path="blend.json")
    except BundleError as exc:
        return [f"blend.json: {exc}"]
    if not isinstance(payload, dict):
        return ["blend.json must be a JSON object"]
    schema_version = payload.get("schema_version")
    if schema_version != "hc.blend.v1":
        errors.append(f"blend.json schema_version must be 'hc.blend.v1', got {schema_version!r}")
    combine = payload.get("combine")
    if combine not in BLEND_COMBINE_MODES:
        errors.append(
            f"blend.json combine must be one of {sorted(BLEND_COMBINE_MODES)}, got {combine!r}"
        )
    members = payload.get("members")
    if not isinstance(members, list) or not members:
        errors.append("blend.json members must be a non-empty list")
        return errors
    total_weight = 0.0
    for idx, member in enumerate(members):
        prefix = f"blend.json members[{idx}]"
        if not isinstance(member, dict):
            errors.append(f"{prefix} must be a JSON object")
            continue
        onnx_rel = member.get("onnx")
        if not isinstance(onnx_rel, str) or not onnx_rel.strip():
            errors.append(f"{prefix}.onnx must be a non-empty string")
            continue
        try:
            norm = check_bundle_relative_path(onnx_rel)
            member_path = resolve_contained_file(root, onnx_rel)
        except BundleError as exc:
            errors.append(f"{prefix}.onnx: {exc}")
            continue
        if not norm.lower().endswith(".onnx"):
            errors.append(f"{prefix}.onnx must end with .onnx, got {norm!r}")
        if norm not in listed:
            errors.append(f"{prefix}.onnx {norm!r} is not listed in manifest files[]")
        sha_val = member.get("sha256")
        if not isinstance(sha_val, str) or len(sha_val) != 64 or any(c not in "0123456789abcdef" for c in sha_val):
            errors.append(f"{prefix}.sha256 must be a 64-char lowercase hex digest")
        else:
            if norm in manifest_hashes and manifest_hashes[norm] != sha_val:
                errors.append(f"{prefix}.sha256 does not match manifest files[] digest for {norm}")
            if member_path.is_file() and sha256_file(member_path) != sha_val:
                errors.append(f"{prefix}.sha256 mismatch against {norm}")
        weight = member.get("weight")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or float(weight) < 0.0:
            errors.append(f"{prefix}.weight must be a non-negative finite number")
        else:
            total_weight += float(weight)
        for pkey in ("platt_a", "platt_b"):
            pval = member.get(pkey, 1.0 if pkey == "platt_a" else 0.0)
            if isinstance(pval, bool) or not isinstance(pval, (int, float)):
                errors.append(f"{prefix}.{pkey} must be a finite number")
    if total_weight <= 0.0:
        errors.append("blend.json sum of member weights must be > 0")
    return errors


def _external_data_allowlist_problem(location: str) -> str | None:
    unified = location.replace("\\", "/")
    name = unified.rsplit("/", 1)[-1]
    lowered = name.lower()
    dot = lowered.rfind(".")
    suffix = lowered[dot:] if dot > 0 else ""
    if suffix in BANNED_BUNDLE_FILE_SUFFIXES or not (
        name in ALLOWED_BUNDLE_FILE_NAMES or suffix in ALLOWED_BUNDLE_FILE_SUFFIXES
    ):
        return f"external tensor data file not in the bundle file allowlist: {location!r}"
    return None


def verify_bundle(
    bundle_dir: str | Path,
    keyring: TrustKeyring | str | Path | Mapping[str, Any] | list[Any],
    *,
    policy: SignaturePolicy | None = None,
    op_policy: OnnxOpPolicy | None = None,
    allowed_artifact_types: tuple[str, ...] = DEFAULT_ALLOWED_ARTIFACT_TYPES,
    providers: Mapping[str, Any] | None = None,
    reject_unlisted_files: bool = True,
    runner_version: str | None = None,
    now: datetime | None = None,
) -> BundleVerificationResult:
    """verify a standalone bundle directory.

    order: manifest parse and finite floats; signatures against pinned anchors;
    artifact_type; files[] containment plus sha256 and size; calibration finite
    floats and static model.onnx inspection. returns a result; never raises for a
    bad bundle and never reports ok unless every stage passed.
    """

    root = Path(bundle_dir)

    # 1. manifest exists, parses, finite floats
    try:
        if _is_link_like(root) or not root.is_dir():
            return _fail("manifest", [f"bundle directory missing or a symlink: {root}"])
        manifest_path = root / MANIFEST_FILENAME
        if _is_link_like(manifest_path):
            return _fail("manifest", ["manifest.json is a symlink"])
        if not manifest_path.is_file():
            return _fail("manifest", ["manifest.json is missing"])
        raw = loads_strict_json(manifest_path.read_bytes())
        if not isinstance(raw, dict):
            return _fail("manifest", ["manifest.json must be a JSON object"])
        assert_finite_floats(raw)
        manifest = BundleManifest.from_dict(raw)
    except BundleError as exc:
        return _fail("manifest", [str(exc)])
    except OSError as exc:
        return _fail("manifest", [f"cannot read manifest.json: {exc}"])

    # 2. signatures against out-of-band keyring, before touching any other file
    try:
        sig = verify_manifest_signatures(raw, keyring, policy=policy, providers=providers, now=now)
    except SignatureDependencyError as exc:
        return _fail("signatures", [str(exc)], manifest=manifest)
    if not sig.ok:
        return _fail(
            "signatures",
            list(sig.errors),
            manifest=manifest,
            unsigned=sig.unsigned,
        )
    sig_fields = dict(
        manifest=manifest,
        verified_algorithms=sig.verified_algorithms,
        verified_key_ids=sig.verified_key_ids,
        unsigned=sig.unsigned,
        warnings=[dict(item) for item in sig.warnings],
    )

    # 2b. runner compatibility: fail closed when this runner is older than min_runner_version
    if manifest.min_runner_version is not None:
        if runner_version is None:
            from hybrid_classifier import __version__ as runner_version
        problem = check_min_runner_version(manifest.min_runner_version, runner_version)
        if problem is not None:
            return _fail("runner_version", [problem], **sig_fields)

    # 3. artifact_type contract check before loading any model file
    if manifest.artifact_type not in allowed_artifact_types:
        return _fail(
            "artifact_type",
            [f"artifact_type {manifest.artifact_type!r} is not allowed"],
            **sig_fields,
        )
    if manifest.schema_version != manifest.schema_version.strip() or not manifest.schema_version:
        return _fail("artifact_type", ["invalid schema_version"], **sig_fields)

    # 4. files[] containment, sha256, size
    errors: list[str] = []
    checked: list[str] = []
    listed: set[str] = set()
    for entry in manifest.files:
        try:
            norm = check_bundle_relative_path(entry.path)
            path = resolve_contained_file(root, entry.path)
        except BundleError as exc:
            errors.append(str(exc))
            continue
        listed.add(norm)
        if not path.is_file():
            errors.append(f"listed file missing: {norm}")
            continue
        size = path.stat().st_size
        if size != entry.size_bytes:
            errors.append(f"size mismatch for {norm}: manifest {entry.size_bytes}, actual {size}")
            continue
        if sha256_file(path) != entry.sha256:
            errors.append(f"sha256 mismatch for {norm}")
            continue
        checked.append(norm)
    present, problems = _list_bundle_files(root)
    errors.extend(problems)
    # strict file allowlist: applies to listed and present files alike, so a
    # manifest cannot legitimize a pickle, script, or native library by listing it
    for rel in sorted(set(present) | listed | {MANIFEST_FILENAME}):
        problem = bundle_file_allowlist_problem(rel)
        if problem is not None:
            errors.append(problem)
    if reject_unlisted_files:
        for rel in present:
            if rel != MANIFEST_FILENAME and rel not in listed:
                errors.append(f"file not listed in manifest files[]: {rel}")
    if manifest.license.license_file is not None:
        lic = check_bundle_relative_path(manifest.license.license_file)
        if lic not in listed:
            errors.append(f"license.license_file {lic!r} is not listed in files[]")
        elif manifest.license.license_sha256 is not None and lic in checked:
            if sha256_file(root / Path(*lic.split("/"))) != manifest.license.license_sha256:
                errors.append("license.license_sha256 does not match license file")
    if errors:
        return _fail("files", errors, checked_files=tuple(checked), **sig_fields)

    # 5. calibration finite floats, blend.json contract, and static ONNX inspection
    manifest_hashes = {check_bundle_relative_path(e.path): e.sha256 for e in manifest.files}
    if manifest.artifact_type == "blend_onnx":
        errors.extend(_validate_blend_config(root, listed, manifest_hashes))
    inspected: list[str] = []
    for rel in sorted(listed):
        path = root / Path(*rel.split("/"))
        name = rel.rsplit("/", 1)[-1]
        if name == "calibration.json" or name.endswith(".json") and name.startswith("calibration"):
            try:
                payload = loads_strict_json(path.read_bytes())
                assert_finite_floats(payload, path=rel)
            except BundleError as exc:
                errors.append(f"{rel}: {exc}")
        if name.endswith(".onnx"):
            result = onnx_inspect.inspect_onnx_model(path, op_policy, bundle_dir=root)
            inspected.append(rel)
            if not result.ok:
                errors.extend(f"{rel}: {err}" for err in result.errors)
            for location in result.external_data:
                problem = _external_data_allowlist_problem(location)
                if problem is not None:
                    errors.append(f"{rel}: {problem}")
    if errors:
        return _fail(
            "contents",
            errors,
            checked_files=tuple(checked),
            inspected_models=tuple(inspected),
            **sig_fields,
        )
    return BundleVerificationResult(
        ok=True,
        stage="complete",
        checked_files=tuple(checked),
        inspected_models=tuple(inspected),
        **sig_fields,
    )
