"""unified 3-tier recipe execution engine (built-ins, extends overrides, and blend-onnx)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from hybrid_classifier import __version__
from hybrid_classifier.bundles.blend_export import BlendMemberSpec, export_blend_onnx_bundle
from hybrid_classifier.bundles.manifest import (
    BUNDLE_SCHEMA_VERSION,
    MANIFEST_FILENAME,
    AdvisoryStatBlock,
    ArtifactLicense,
    BundleFileEntry,
    BundleManifest,
    canonical_json_bytes,
    sha256_file,
)
from hybrid_classifier.bundles.onnx_builder import build_head_onnx_bytes
from hybrid_classifier.bundles.signing import Ed25519Provider, SignaturePolicy, TrustKeyring, sign_manifest
from hybrid_classifier.bundles.transposition import (
    CALIBRATION_FILE,
    ONNX_MODEL_FILE,
    PARITY_FIXTURES_FILE,
    BundleScorer,
    ConsumerPolicy,
    run_parity_check,
)
from hybrid_classifier.bundles.verify import verify_bundle
from hybrid_classifier.gate.calibrate import CalibratedSelection, calibrate_oof
from hybrid_classifier.gate.labels import resolve_labels
from hybrid_classifier.gate.metrics import (
    binary_log_loss,
    binary_metrics,
    fit_platt,
    fit_temperature,
    fold_recalls,
    prob_to_logit,
    roc_auc_score,
    sigmoid,
)
from hybrid_classifier.gate.spec import GateSpec, load_gate_spec
from hybrid_classifier.recipes.featurizer import LinearBinaryModel, RecipeFeaturizer, fit_linear_student
from hybrid_classifier.recipes.gpu_stack import GpuStackConfig, run_gpu_stack_oof
from hybrid_classifier.recipes.loader import load_recipe
from hybrid_classifier.recipes.schema import RecipeSpec


@dataclass(frozen=True)
class RecipeRunResult:
    recipe_name: str
    recipe_path: Path
    recipe_sha256: str
    kind: str
    winner: str
    oof_auc: float
    oof_micro_f1: float
    thr_bal: float
    thr_hr: float
    selection_path: Path | None
    selection_sha256: str
    bundle_dir: Path | None
    bundle_digest: str | None
    oof_path: Path | None
    signed: bool
    label_mapping: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_name": self.recipe_name,
            "recipe_path": str(self.recipe_path),
            "recipe_sha256": self.recipe_sha256,
            "kind": self.kind,
            "winner": self.winner,
            "oof_auc": self.oof_auc,
            "oof_micro_f1": self.oof_micro_f1,
            "thr_bal": self.thr_bal,
            "thr_hr": self.thr_hr,
            "selection_path": str(self.selection_path) if self.selection_path else None,
            "selection_sha256": self.selection_sha256,
            "bundle_dir": str(self.bundle_dir) if self.bundle_dir else None,
            "bundle_digest": self.bundle_digest,
            "oof_path": str(self.oof_path) if self.oof_path else None,
            "signed": self.signed,
            **({"label_mapping": dict(self.label_mapping)} if self.label_mapping is not None else {}),
        }


def _atomic_publish_dir(dest: Path, populate: Any, *, overwrite: bool = True) -> None:
    import uuid
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = dest.parent / f".{dest.name}.staging-{uuid.uuid4().hex[:8]}"
    staging.mkdir(parents=True, exist_ok=False)
    try:
        populate(staging)
        if dest.exists():
            if not overwrite:
                raise FileExistsError(f"destination already exists: {dest}")
            shutil.rmtree(dest)
        staging.replace(dest)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _extract_labels(rows: Sequence[Mapping[str, Any]], pos_label: str | None) -> list[int]:
    return resolve_labels(rows, pos_label, dataset="training")[0]


def _assign_grouped_folds(rows: Sequence[Mapping[str, Any]], group_field: str, n_folds: int, seed: int) -> list[int]:
    """deterministic group-to-fold assignment by hashed group key."""
    groups: dict[str, list[int]] = {}
    for idx, row in enumerate(rows):
        if "fold" in row and isinstance(row["fold"], int):
            continue
        grp = str(row.get(group_field, row.get("repo", row.get("id", f"row-{idx}"))))
        groups.setdefault(grp, []).append(idx)
    if all("fold" in r and isinstance(r["fold"], int) for r in rows):
        return [int(r["fold"]) for r in rows]

    ordered = sorted(
        groups.keys(),
        key=lambda g: hashlib.sha256(f"{seed}:{g}".encode("utf-8")).hexdigest(),
    )
    folds = [0] * len(rows)
    for g_idx, g in enumerate(ordered):
        fold_id = g_idx % max(2, n_folds)
        for row_idx in groups[g]:
            folds[row_idx] = fold_id
    return folds


def _load_oof_vector(path: str | Path) -> list[float]:
    p = Path(path)
    obj = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(obj, list):
        return [float(x) for x in obj]
    if isinstance(obj, dict):
        for key in ("oof_probs", "probs", "winner_oof_probs"):
            if key in obj:
                return [float(x) for x in obj[key]]
    raise ValueError(f"cannot read OOF probabilities from {p}")


def _calibrate_margins(margins: Sequence[float], y: Sequence[int], mode: str) -> tuple[dict[str, Any], list[float]]:
    pa, pb = fit_platt(margins, y)
    p_platt = [sigmoid(pa * z + pb) for z in margins]
    if mode == "platt":
        return {"method": "platt", "a": pa, "b": pb}, p_platt
    temp = fit_temperature(margins, y)
    p_temp = [sigmoid(z / temp) for z in margins]
    if mode == "temperature":
        return {"method": "temperature", "temperature": temp}, p_temp
    if binary_log_loss(y, p_platt) <= binary_log_loss(y, p_temp):
        return {"method": "platt", "a": pa, "b": pb}, p_platt
    return {"method": "temperature", "temperature": temp}, p_temp


def _export_linear_onnx_bundle(
    *,
    output_dir: Path,
    classifier_id: str,
    version: str,
    model: LinearBinaryModel,
    featurizer: RecipeFeaturizer,
    cal_params: Mapping[str, Any],
    selection: CalibratedSelection,
    parity_rows: Sequence[Sequence[float]],
    license_spdx: str,
    operating_profile: str,
    signing_key_pem: bytes | None = None,
    key_id: str | None = None,
    keyring: TrustKeyring | Mapping[str, Any] | None = None,
) -> tuple[Path, str]:
    """export a linear binary student directly to a verified model.onnx standalone bundle."""
    pos_label = classifier_id
    # Fold Platt or temperature scaling directly into the linear logits so bundle calibration stays identity
    if cal_params.get("method") == "platt":
        a = float(cal_params["a"])
        b = float(cal_params["b"])
    else:
        a = 1.0 / max(1e-6, float(cal_params.get("temperature", 1.0)))
        b = 0.0
    scaled_w = [a * wi for wi in model.weights]
    scaled_b = a * model.bias + b

    head_dict = {
        "type": "linear_logistic",
        "dims": featurizer.dims,
        "labels": [pos_label],
        "weights": {pos_label: scaled_w},
        "biases": {pos_label: scaled_b},
    }
    onnx_bytes = build_head_onnx_bytes(head_dict)

    gb_bal = selection.gray_band["balanced"]
    gb_hr = selection.gray_band["high_recall"]
    calibration = {
        "labels": [pos_label],
        "calibrator": {"kind": "identity"},
        "profiles": {
            "balanced": {pos_label: {"low": float(gb_bal[0]), "high": float(gb_bal[1])}},
            "high_recall": {pos_label: {"low": float(gb_hr[0]), "high": float(gb_hr[1])}},
        },
        "default_profile": operating_profile,
    }
    feature_schema = featurizer.feature_schema()

    def _populate(staging: Path) -> None:
        file_entries: list[BundleFileEntry] = []
        onnx_path = staging / ONNX_MODEL_FILE
        onnx_path.write_bytes(onnx_bytes)
        file_entries.append(
            BundleFileEntry(path=ONNX_MODEL_FILE, sha256=sha256_file(onnx_path), size_bytes=onnx_path.stat().st_size)
        )
        cal_path = staging / CALIBRATION_FILE
        cal_path.write_bytes(canonical_json_bytes(calibration) + b"\n")
        file_entries.append(
            BundleFileEntry(path=CALIBRATION_FILE, sha256=sha256_file(cal_path), size_bytes=cal_path.stat().st_size)
        )

        def _write_manifest(entries: list[BundleFileEntry], *, sign: bool) -> None:
            gb = selection.gray_band.get(operating_profile) or selection.gray_band["balanced"]
            sb = AdvisoryStatBlock(
                hardware_target="cpu",
                operating_profile=operating_profile,
                label_source="gold",
                n_samples=max(1, int(selection.oof_balanced.get("n", 1))),
                label_coverage=1.0,
                metrics={
                    "micro_f1": float(selection.oof_balanced.get("micro_f1", 0.0)),
                    "roc_auc": float(selection.oof_balanced.get("roc_auc", 0.0)),
                },
                routing_rates={"accept": round(max(0.0, 0.5 * (1.0 - float(selection.oof_balanced.get("gray_pct", 0.0)) / 100.0)), 6), "reject": round(max(0.0, 1.0 - float(selection.oof_balanced.get("gray_pct", 0.0)) / 100.0 - round(max(0.0, 0.5 * (1.0 - float(selection.oof_balanced.get("gray_pct", 0.0)) / 100.0)), 6)), 6), "gray": round(float(selection.oof_balanced.get("gray_pct", 0.0)) / 100.0, 6)},
                gray_band={"low": float(gb[0]), "high": float(gb[1])},
                eval_set_digest=f"sha256:{selection.selection_sha256 or hashlib.sha256(b'oof').hexdigest()}",
                eval_split="grouped_oof",
                model_backend="onnxruntime-cpu",
            )
            manifest = BundleManifest(
                schema_version=BUNDLE_SCHEMA_VERSION,
                artifact_type="onnx_classifier",
                classifier=classifier_id,
                artifact_version=version,
                license=ArtifactLicense(identifier=license_spdx),
                stat_block=sb,
                files=tuple(entries),
                target="cpu",
                runtime_hint="onnxruntime-cpu",
                feature_schema=feature_schema if feature_schema else None,
                min_runner_version=__version__,
            )
            if sign and signing_key_pem is not None:
                if not key_id:
                    raise ValueError("key_id is required when signing_key_pem is provided")
                manifest = sign_manifest(
                    manifest,
                    provider=Ed25519Provider(),
                    private_key=signing_key_pem,
                    key_id=key_id,
                )
            (staging / MANIFEST_FILENAME).write_bytes(canonical_json_bytes(manifest.to_dict()) + b"\n")

        _write_manifest(file_entries, sign=False)

        fixture_lines: list[str] = []
        if parity_rows:
            scorer = BundleScorer.open(
                staging,
                keyring=TrustKeyring([]),
                policy=SignaturePolicy(allow_unsigned=True),
                consumer_policy=ConsumerPolicy(require_provider="cpu", allowed_runtimes=("onnxruntime-cpu",)),
            )
            for vec in parity_rows:
                dec = scorer.score(vec, operating_profile=operating_profile)
                fixture_lines.append(
                    json.dumps(
                        {
                            "features": list(vec),
                            "operating_profile": operating_profile,
                            "expected": {
                                "decision": dec.decision,
                                "logits": dict(dec.logits),
                                "calibrated_scores": dict(dec.calibrated_scores),
                                "margins": dict(dec.margins),
                            },
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                )
        parity_file = staging / PARITY_FIXTURES_FILE
        parity_file.write_text("\n".join(fixture_lines) + ("\n" if fixture_lines else ""), encoding="utf-8")
        file_entries.append(
            BundleFileEntry(path=PARITY_FIXTURES_FILE, sha256=sha256_file(parity_file), size_bytes=parity_file.stat().st_size)
        )
        _write_manifest(file_entries, sign=signing_key_pem is not None)

    _atomic_publish_dir(output_dir, _populate, overwrite=True)

    v_keyring = keyring if keyring is not None else TrustKeyring([])
    v_policy = (
        SignaturePolicy(allow_unsigned=False)
        if signing_key_pem is not None and keyring is not None
        else SignaturePolicy(allow_unsigned=True)
    )
    ver = verify_bundle(output_dir, v_keyring, policy=v_policy)
    if not ver.ok:
        raise RuntimeError(f"exported ONNX bundle failed verification at {ver.stage}: {ver.errors}")
    if parity_rows:
        pr = run_parity_check(
            output_dir,
            "onnxruntime-cpu",
            keyring=v_keyring,
            policy=v_policy,
            consumer_policy=ConsumerPolicy(require_provider="cpu", allowed_runtimes=("onnxruntime-cpu",)),
        )
        if not pr.ok:
            raise RuntimeError(f"exported ONNX bundle failed parity: {pr.failures}")
    return output_dir, sha256_file(output_dir / MANIFEST_FILENAME)


FEATURIZER_FILE = "featurizer.json"


def _normalize_signing_key(data: bytes) -> bytes:
    """accept raw 32-byte, base64, or PEM Ed25519 private keys (same loader as hc export)."""

    from hybrid_classifier.bundles.signing import SignatureError, load_ed25519_private_key

    try:
        return load_ed25519_private_key(bytes(data))
    except SignatureError as exc:
        raise ValueError(f"invalid signing key: {exc}") from exc


def run_recipe(
    recipe: str | Path | None = None,
    *,
    train_path: str | Path | None = None,
    output_dir: str | Path,
    recipes_dir: str | Path | None = None,
    cwd: str | Path | None = None,
    classifier: str | None = None,
    cycle: str = "cycle1",
    version: str = "0.1.0",
    teacher_oof_path: str | Path | None = None,
    prior_oof_path: str | Path | None = None,
    gate_spec_path: str | Path | None = None,
    locked_test_sha256: str | None = None,
    signing_key_pem: bytes | None = None,
    key_id: str | None = None,
    keyring: TrustKeyring | Mapping[str, Any] | None = None,
    license_spdx: str | None = None,
    gpu_hooks: Mapping[str, Callable[..., Any]] | None = None,
) -> RecipeRunResult:
    """execute any declarative recipe via the shared resolver, OOF calibration, and ONNX export pipeline."""

    spec: RecipeSpec = load_recipe(
        recipe,
        recipes_dir=recipes_dir,
        cwd=cwd,
        has_teacher_oof=teacher_oof_path is not None,
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    gate_spec: GateSpec = load_gate_spec(gate_spec_path) if gate_spec_path is not None else spec.gate
    cls_name = classifier or gate_spec.classifier or spec.name
    lic = license_spdx or str(spec.export.get("license", "Apache-2.0"))
    op_profile = str(spec.export.get("operating_profile", "balanced"))
    kind = str(spec.train["kind"])
    if signing_key_pem is not None:
        signing_key_pem = _normalize_signing_key(signing_key_pem)
    seed = int(spec.train.get("seed", gate_spec.seed))

    # Tier 3: blend-onnx ensemble export
    if kind == "blend_onnx":
        base_dir = spec.source_path.parent if spec.source_path is not None else Path.cwd()
        member_specs: list[BlendMemberSpec] = []
        for idx, m in enumerate(spec.members):
            raw_p = Path(str(m["onnx"]))
            onnx_p = raw_p if raw_p.is_absolute() else (base_dir / raw_p)
            member_specs.append(
                BlendMemberSpec(
                    onnx_path=onnx_p,
                    weight=float(m["weight"]),
                    platt_a=float(m.get("platt_a", 1.0)),
                    platt_b=float(m.get("platt_b", 0.0)),
                    sha256=m.get("sha256"),
                    bundle_name=m.get("bundle_name") or f"member_{idx:02d}.onnx",
                )
            )
        calibration = {
            "labels": [cls_name],
            "calibrator": {"kind": "identity"},
            "profiles": {
                "balanced": {cls_name: {"low": 0.42, "high": 0.58}},
                "high_recall": {cls_name: {"low": 0.20, "high": 0.36}},
            },
            "default_profile": op_profile,
        }
        bundle_dir = out / "bundle"
        exp = export_blend_onnx_bundle(
            output_dir=bundle_dir,
            classifier_id=cls_name,
            version=version,
            members=member_specs,
            combine=str(spec.blend["combine"]),
            calibration=calibration,
            operating_profile=op_profile,
            license_spdx=lic,
            signing_key_bytes=signing_key_pem,
            key_id=key_id,
            keyring=keyring,
            parity_samples=int(spec.export.get("parity_samples", 16)),
        )
        return RecipeRunResult(
            recipe_name=spec.name,
            recipe_path=spec.source_path or Path(spec.name),
            recipe_sha256=spec.recipe_sha256,
            kind=kind,
            winner=f"blend_onnx({exp.combine},{exp.member_count})",
            oof_auc=0.0,
            oof_micro_f1=0.0,
            thr_bal=0.5,
            thr_hr=0.25,
            selection_path=None,
            selection_sha256="",
            bundle_dir=exp.bundle_dir,
            bundle_digest=exp.manifest_digest,
            oof_path=None,
            signed=exp.signed,
        )

    if train_path is None:
        raise ValueError(f"train_path is required for recipe kind {kind!r}")
    train_rows = _load_jsonl(train_path)
    pos_label = spec.train.get("pos_label")
    y, label_mapping = resolve_labels(train_rows, pos_label, dataset="training")
    folds = _assign_grouped_folds(train_rows, str(spec.train.get("group_field", "group")), int(spec.train.get("folds", 5)), seed)

    # Tier 1 gpu-stack
    if kind == "gpu_stack":
        gpu_cfg = GpuStackConfig(
            embedders=tuple(spec.train.get("embedders", ("BAAI/bge-base-en-v1.5", "sentence-transformers/all-mpnet-base-v2"))),
            backbone=str(spec.train.get("backbone", "microsoft/deberta-v3-small")),
            dtype=str(spec.train.get("dtype", "bfloat16")),
            micro_bs=int(spec.train.get("micro_bs", 4)),
            grad_accum=int(spec.train.get("grad_accum", 4)),
            max_len=int(spec.train.get("max_len", 384)),
            seed=seed,
            cache_dir=str(spec.train.get("cache_dir", "embed_cache")),
        )
        hooks = gpu_hooks or {}
        gpu_res = run_gpu_stack_oof(
            rows=train_rows,
            y=y,
            folds=folds,
            cfg=gpu_cfg,
            output_dir=out,
            embed_fn=hooks.get("embed_fn"),
            embed_oof_fn=hooks.get("embed_oof_fn"),
            deberta_oof_fn=hooks.get("deberta_oof_fn"),
        )
        sel = calibrate_oof(
            y=y,
            probs=gpu_res.oof_probs,
            folds=folds,
            spec=gate_spec,
            classifier=cls_name,
            cycle=cycle,
            recipe=spec.name,
            recipe_sha256=spec.recipe_sha256,
            winner=f"gpu_stack(w_embed={gpu_res.blend_weight_embed})",
            locked_test_sha256=locked_test_sha256 or gate_spec.locked_test_sha256,
            output_dir=out,
            label_mapping=label_mapping,
        )
        return RecipeRunResult(
            recipe_name=spec.name,
            recipe_path=spec.source_path or Path(spec.name),
            recipe_sha256=spec.recipe_sha256,
            kind=kind,
            winner=sel.winner,
            oof_auc=gpu_res.oof_auc,
            oof_micro_f1=float(sel.oof_balanced["micro_f1"]),
            thr_bal=sel.thr_bal,
            thr_hr=sel.thr_hr,
            selection_path=sel.selection_path,
            selection_sha256=sel.selection_sha256,
            bundle_dir=None,
            bundle_digest=None,
            oof_path=gpu_res.teacher_oof_path,
            signed=False,
            label_mapping=label_mapping,
        )

    # Tier 1/2 CPU recipes: cpu_linear, cpu_distill, veto_recall_1
    teacher_probs = _load_oof_vector(teacher_oof_path) if teacher_oof_path is not None else None
    prior_probs = _load_oof_vector(prior_oof_path) if prior_oof_path is not None else None
    if teacher_probs is not None and len(teacher_probs) != len(y):
        raise ValueError(f"teacher_oof length ({len(teacher_probs)}) != train rows ({len(y)})")
    if prior_probs is not None and len(prior_probs) != len(y):
        raise ValueError(f"prior_oof length ({len(prior_probs)}) != train rows ({len(y)})")

    models = list(spec.distill.get("student_kinds") or spec.train.get("models") or ["lr", "svc"])
    c_grid = list(spec.train.get("c_grid") or [1.0])
    alphas = list(spec.distill.get("alphas") or ([0.6] if teacher_probs is not None else [0.0]))
    blend_weights = list(spec.distill.get("blend_weights") or ([0.6, 1.0] if prior_probs is not None else [1.0]))
    pos_weight = float(spec.train.get("pos_weight", 4.0 if kind == "veto_recall_1" else 1.0))
    cal_mode = str(spec.train.get("calibration", "auto"))

    unique_folds = sorted(set(folds))
    # Pre-fit fold featurizers once so all grid candidates share exact grouped OOF splits
    fold_cache: dict[int, tuple[list[int], list[int], list[list[float]], list[list[float]]]] = {}
    for f in unique_folds:
        tr_idx = [i for i, fi in enumerate(folds) if fi != f]
        va_idx = [i for i, fi in enumerate(folds) if fi == f]
        fz = RecipeFeaturizer.fit([train_rows[i] for i in tr_idx], features_cfg=spec.features, views=spec.views)
        fold_cache[f] = (tr_idx, va_idx, fz.transform([train_rows[i] for i in tr_idx]), fz.transform([train_rows[i] for i in va_idx]))

    best_rank: tuple[float, float, float] = (-1.0, -1.0, -1.0)
    best_meta: dict[str, Any] = {}
    best_oof_probs: list[float] = []

    for m_kind in models:
        for c_val in c_grid:
            for alpha in alphas:
                oof_margins = [0.0] * len(y)
                for f in unique_folds:
                    tr_idx, va_idx, x_tr, x_va = fold_cache[f]
                    y_tr = [y[i] for i in tr_idx]
                    t_tr = [teacher_probs[i] for i in tr_idx] if teacher_probs is not None else None
                    stu = fit_linear_student(
                        m_kind, x_tr, y_tr, c_reg=c_val, pos_weight=pos_weight, teacher_probs=t_tr, alpha=alpha
                    )
                    va_m = stu.margins(x_va)
                    for idx_pos, row_idx in enumerate(va_idx):
                        oof_margins[row_idx] = va_m[idx_pos]

                cal_params, student_oof = _calibrate_margins(oof_margins, y, cal_mode)
                for w_blend in (blend_weights if prior_probs is not None else [1.0]):
                    if prior_probs is not None and w_blend < 1.0:
                        cand_oof = [
                            sigmoid(w_blend * prob_to_logit(student_oof[i]) + (1.0 - w_blend) * prob_to_logit(prior_probs[i]))
                            for i in range(len(y))
                        ]
                    else:
                        cand_oof = student_oof
                    auc = roc_auc_score(y, cand_oof)
                    m_mid = binary_metrics(y, cand_oof, 0.5)
                    f_recs = fold_recalls(y, cand_oof, folds, 0.25)
                    wf = min(f_recs.values()) if f_recs else float(m_mid["recall"])
                    rank_key = (0.5 * auc + 0.5 * float(m_mid["micro_f1"]), auc, wf)
                    if rank_key > best_rank:
                        best_rank = rank_key
                        best_oof_probs = cand_oof
                        best_meta = {
                            "model": m_kind,
                            "c_reg": c_val,
                            "alpha": alpha,
                            "blend_weight": w_blend,
                            "calibration": cal_params,
                        }

    winner_label = (
        f"{best_meta['model']}(C={best_meta['c_reg']},alpha={best_meta['alpha']},w={best_meta['blend_weight']})"
    )
    oof_path = out / "oof_probs.json"
    oof_payload = {
        "schema_version": "hc.oof.v1",
        "recipe": spec.name,
        "recipe_sha256": spec.recipe_sha256,
        "winner": winner_label,
        "y": y,
        "label_mapping": dict(label_mapping),
        "folds": folds,
        "probs": [round(float(p), 6) for p in best_oof_probs],
    }
    oof_path.write_bytes(canonical_json_bytes(oof_payload) + b"\n")

    sel = calibrate_oof(
        y=y,
        probs=best_oof_probs,
        folds=folds,
        spec=gate_spec,
        classifier=cls_name,
        cycle=cycle,
        recipe=spec.name,
        recipe_sha256=spec.recipe_sha256,
        winner=winner_label,
        locked_test_sha256=locked_test_sha256 or gate_spec.locked_test_sha256,
        output_dir=out,
        label_mapping=label_mapping,
    )

    # Fit full-train student & export verified ONNX bundle
    full_fz = RecipeFeaturizer.fit(train_rows, features_cfg=spec.features, views=spec.views)
    featurizer_path = out / FEATURIZER_FILE
    full_fz.save_json(featurizer_path)
    x_all = full_fz.transform(train_rows)
    full_model = fit_linear_student(
        str(best_meta["model"]),
        x_all,
        y,
        c_reg=float(best_meta["c_reg"]),
        pos_weight=pos_weight,
        teacher_probs=teacher_probs,
        alpha=float(best_meta["alpha"]),
    )
    n_parity = min(int(spec.export.get("parity_samples", 16)), len(x_all))
    bundle_dir, bundle_digest = _export_linear_onnx_bundle(
        output_dir=out / "bundle",
        classifier_id=cls_name,
        version=version,
        model=full_model,
        featurizer=full_fz,
        cal_params=best_meta["calibration"],
        selection=sel,
        parity_rows=x_all[:n_parity],
        license_spdx=lic,
        operating_profile=op_profile,
        signing_key_pem=signing_key_pem,
        key_id=key_id,
        keyring=keyring,
    )

    return RecipeRunResult(
        recipe_name=spec.name,
        recipe_path=spec.source_path or Path(spec.name),
        recipe_sha256=spec.recipe_sha256,
        kind=kind,
        winner=winner_label,
        oof_auc=round(roc_auc_score(y, best_oof_probs), 4),
        oof_micro_f1=float(sel.oof_balanced["micro_f1"]),
        thr_bal=sel.thr_bal,
        thr_hr=sel.thr_hr,
        selection_path=sel.selection_path,
        selection_sha256=sel.selection_sha256,
        bundle_dir=bundle_dir,
        bundle_digest=bundle_digest,
        oof_path=oof_path,
        signed=signing_key_pem is not None,
        label_mapping=label_mapping,
    )


def score_recipe_run(
    run_dir: str | Path,
    input_path: str | Path,
    out_path: str | Path | None = None,
    *,
    bundle_dir: str | Path | None = None,
    operating_profile: str = "balanced",
    keyring: TrustKeyring | Mapping[str, Any] | None = None,
    allow_unsigned: bool = True,
) -> dict[str, Any]:
    """score JSONL rows with a finished recipe run: saved featurizer.json + exported bundle.

    Writes one JSON object per input row ({"index", "prob", "logit", "decision", optional "id"})
    as JSONL, or {"probs": [...]} when out_path ends in .json. Reads only the rows in input_path.
    """

    run = Path(run_dir)
    fz_path = run / FEATURIZER_FILE
    if not fz_path.is_file():
        raise ValueError(f"run directory has no {FEATURIZER_FILE}: {run}")
    bundle = Path(bundle_dir) if bundle_dir is not None else run / "bundle"
    if not bundle.is_dir():
        raise ValueError(f"run directory has no exported bundle: {bundle}")
    featurizer = RecipeFeaturizer.load_json(fz_path)
    rows = _load_jsonl(input_path)
    vectors = featurizer.transform(rows)
    scorer = BundleScorer.open(
        bundle,
        keyring if keyring is not None else TrustKeyring([]),
        policy=SignaturePolicy(allow_unsigned=bool(allow_unsigned) and keyring is None),
        consumer_policy=ConsumerPolicy(require_provider="cpu", allowed_runtimes=("onnxruntime-cpu",)),
    )
    decisions = scorer.score_batch(vectors, operating_profile=operating_profile) if vectors else []
    records: list[dict[str, Any]] = []
    probs: list[float] = []
    for idx, (row, dec) in enumerate(zip(rows, decisions)):
        labels = list(dec.calibrated_scores.keys())
        if not labels:
            raise ValueError("bundle returned no calibrated scores")
        label = labels[0]
        prob = float(dec.calibrated_scores[label])
        probs.append(prob)
        rec: dict[str, Any] = {"index": idx}
        if "id" in row:
            rec["id"] = row["id"]
        rec["prob"] = round(prob, 8)
        rec["logit"] = round(float(dec.logits[label]), 8)
        rec["decision"] = dec.decision
        records.append(rec)
    written: str | None = None
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.suffix.lower() == ".json":
            payload: dict[str, Any] = {"probs": [round(p, 8) for p in probs]}
            ids = [r["id"] for r in records if "id" in r]
            if len(ids) == len(records):
                payload["ids"] = ids
            dest.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
        else:
            dest.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records), encoding="utf-8")
        written = str(dest)
    return {
        "run_dir": str(run),
        "bundle_dir": str(bundle),
        "featurizer": str(fz_path),
        "input": str(input_path),
        "rows": len(records),
        "out": written,
        "records": records,
    }
