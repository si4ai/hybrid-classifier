"""hc gate verify: one-shot locked-test, overlap, champion, reload/ONNX parity, and hygiene gate."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Mapping, Sequence

from hybrid_classifier.bundles.manifest import canonical_json_bytes, sha256_file
from hybrid_classifier.gate.calibrate import compute_selection_sha256
from hybrid_classifier.gate.labels import resolve_labels
from hybrid_classifier.gate.metrics import slice_metrics
from hybrid_classifier.gate.spec import GateSpec

LOCAL_PATH_PATTERNS = (
    re.compile(r"""(?:^|[\s"'(=])/(?:home|Users|workspace)/"""),
    re.compile(r"[A-Za-z]:\\Users\\"),
)
BANNED_SUFFIXES = frozenset({".pkl", ".pickle", ".pyc", ".pyo", ".so", ".dll", ".dylib", ".exe", ".sh", ".bat"})


class OneShotSentinelError(RuntimeError):
    """raised when a cycle's atomic one-shot sentinel already exists."""


@dataclass(frozen=True)
class GateCheck:
    name: str
    ok: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "ok": self.ok, "detail": self.detail}


@dataclass(frozen=True)
class GateVerdict:
    verdict: str  # "PROMOTE" | "PAUSED_FOR_DEBUG"
    ok: bool
    checks: tuple[GateCheck, ...]
    failing_checks: tuple[str, ...]
    metrics: dict[str, Any]
    champion_comparison: dict[str, Any]
    locked_test_sha256: str
    selection_sha256: str
    bundle_digest: str | None = None
    verdict_path: Path | None = None
    label_mapping: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "hc.gate_verdict.v1",
            "verdict": self.verdict,
            "ok": self.ok,
            "failing_checks": list(self.failing_checks),
            "checks": [c.to_dict() for c in self.checks],
            "metrics": self.metrics,
            "champion_comparison": self.champion_comparison,
            "locked_test_sha256": self.locked_test_sha256,
            "selection_sha256": self.selection_sha256,
            "bundle_digest": self.bundle_digest,
            "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            **({"label_mapping": dict(self.label_mapping)} if self.label_mapping is not None else {}),
        }


def acquire_one_shot_sentinel(sentinel_path: str | Path, *, cycle_label: str = "verify") -> Path:
    """atomically create a per-cycle one-shot sentinel using O_CREAT | O_EXCL."""
    p = Path(sentinel_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        fd = os.open(str(p), flags, 0o600)
    except FileExistsError as exc:
        raise OneShotSentinelError(
            f"one-shot locked-test sentinel already exists: {p}; refusing to re-evaluate locked test"
        ) from exc
    try:
        payload = json.dumps(
            {
                "cycle": cycle_label,
                "pid": os.getpid(),
                "started_at": datetime.now(timezone.utc).isoformat(),
            },
            sort_keys=True,
        ) + "\n"
        os.write(fd, payload.encode("utf-8"))
    finally:
        os.close(fd)
    return p


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _norm_text_hash(text: str) -> str:
    norm = " ".join(str(text).strip().lower().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def check_zero_overlap(train_rows: Sequence[Mapping[str, Any]], test_rows: Sequence[Mapping[str, Any]]) -> tuple[bool, str]:
    """verify zero ID overlap and zero normalized-text overlap between train and locked test."""
    train_ids = {str(r["id"]) for r in train_rows if "id" in r}
    test_ids = {str(r["id"]) for r in test_rows if "id" in r}
    id_overlap = sorted(train_ids & test_ids)

    train_texts = {_norm_text_hash(r.get("text", "")) for r in train_rows if r.get("text")}
    test_texts = {_norm_text_hash(r.get("text", "")) for r in test_rows if r.get("text")}
    text_overlap = len(train_texts & test_texts)

    if id_overlap or text_overlap:
        return False, f"overlap detected: {len(id_overlap)} shared IDs, {text_overlap} shared normalized texts"
    return True, f"zero overlap ({len(train_rows)} train vs {len(test_rows)} test)"


def check_bundle_hygiene(bundle_dir: str | Path) -> tuple[bool, str]:
    """verify no local paths or banned files in bundle artifacts."""
    root = Path(bundle_dir)
    if not root.is_dir():
        return False, f"bundle directory missing: {root}"
    issues: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if path.suffix.lower() in BANNED_SUFFIXES:
            issues.append(f"banned file suffix: {rel}")
            continue
        if path.suffix.lower() in {".json", ".jsonl", ".md", ".txt", ".toml"}:
            text = path.read_text(encoding="utf-8", errors="replace")
            for pat in LOCAL_PATH_PATTERNS:
                if pat.search(text):
                    issues.append(f"local path reference found in {rel}")
                    break
    if issues:
        return False, "; ".join(issues[:5])
    return True, "bundle hygiene clean (no local paths or banned files)"


def check_fresh_process_onnx_parity(
    bundle_dir: str | Path,
    *,
    keyring_path: str | Path | None = None,
    allow_unsigned: bool = True,
) -> tuple[bool, str]:
    """spawn a fresh Python subprocess to verify bundle reload and ONNX parity via hc-runtime."""
    script = (
        "import json, sys; "
        "from pathlib import Path; "
        "from hybrid_classifier.bundles.signing import SignaturePolicy, TrustKeyring; "
        "from hybrid_classifier.bundles.transposition import ConsumerPolicy, run_parity_check; "
        "from hybrid_classifier.bundles.verify import verify_bundle; "
        "bdir = Path(sys.argv[1]); "
        "kr_arg = sys.argv[2]; "
        "allow_u = sys.argv[3] == '1'; "
        "kr = TrustKeyring.from_file(kr_arg) if kr_arg else TrustKeyring([]); "
        "pol = SignaturePolicy(allow_unsigned=allow_u); "
        "ver = verify_bundle(bdir, kr, policy=pol); "
        "assert ver.ok, f'verify_bundle failed at {ver.stage}: {ver.errors}'; "
        "pr = run_parity_check(bdir, 'onnxruntime-cpu', keyring=kr, policy=pol, "
        "consumer_policy=ConsumerPolicy(require_provider='cpu', allowed_runtimes=('onnxruntime-cpu',))); "
        "print(json.dumps({'verify_ok': ver.ok, 'parity_ok': pr.ok, 'fixtures': pr.fixtures, 'failures': pr.failures}))"
    )
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    py_entries = [p for p in sys.path if p]
    env["PYTHONPATH"] = os.pathsep.join(py_entries + ([existing_pp] if existing_pp else []))

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(Path(bundle_dir)),
            str(keyring_path) if keyring_path is not None else "",
            "1" if allow_unsigned else "0",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["subprocess failed"]
        return False, f"fresh-process reload failed: {err[0]}"
    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return False, f"fresh-process reload returned unparseable output: {exc}"
    if not data.get("parity_ok"):
        return False, f"ONNX parity failed: {data.get('failures')}"
    return True, f"fresh-process reload + ONNX parity passed ({data.get('fixtures', 0)} fixtures)"


def _load_probs(path: str | Path) -> list[float]:
    p = Path(path)
    text = p.read_text(encoding="utf-8").strip()
    if p.suffix.lower() == ".json":
        obj = json.loads(text)
        if isinstance(obj, list):
            return [float(x) for x in obj]
        if isinstance(obj, dict) and "probs" in obj:
            return [float(x) for x in obj["probs"]]
        raise ValueError("probs JSON must be a list or object with 'probs'")
    out: list[float] = []
    for line in text.splitlines():
        if line.strip():
            row = json.loads(line)
            out.append(float(row.get("prob", row.get("score"))))
    return out


def verify_gate(
    *,
    selection_path: str | Path,
    test_path: str | Path,
    spec: GateSpec,
    sentinel_path: str | Path,
    candidate_probs: Sequence[float] | None = None,
    candidate_probs_path: str | Path | None = None,
    champion_probs: Sequence[float] | None = None,
    champion_probs_path: str | Path | None = None,
    train_path: str | Path | None = None,
    expected_test_sha256: str | None = None,
    expected_selection_sha256: str | None = None,
    bundle_dir: str | Path | None = None,
    keyring_path: str | Path | None = None,
    allow_unsigned: bool = True,
    pos_label: str | None = None,
    seen_groups: set[str] | None = None,
    output_path: str | Path | None = None,
) -> GateVerdict:
    """run the full one-shot locked-test verification gate and emit PROMOTE or PAUSED_FOR_DEBUG."""

    acquire_one_shot_sentinel(sentinel_path)
    checks: list[GateCheck] = [GateCheck("one_shot_sentinel", True, f"acquired {Path(sentinel_path).name}")]

    t_path = Path(test_path)
    s_path = Path(selection_path)
    actual_test_sha = sha256_file(t_path)
    selection = json.loads(s_path.read_text(encoding="utf-8"))
    computed_sel_sha = compute_selection_sha256(selection)

    want_test_sha = expected_test_sha256 or spec.locked_test_sha256 or selection.get("locked_test_sha256")
    if want_test_sha is not None:
        ok = actual_test_sha == want_test_sha
        checks.append(
            GateCheck(
                "locked_test_sha256_before",
                ok,
                "matched" if ok else f"expected {want_test_sha}, actual {actual_test_sha}",
            )
        )
    else:
        checks.append(GateCheck("locked_test_sha256_before", True, f"recorded {actual_test_sha[:12]}"))

    # Verify embedded selection_sha256 AND sidecar/explicit expected sha256
    embedded_sha = selection.get("selection_sha256")
    want_sel = None
    if expected_selection_sha256 is not None:
        raw_exp = expected_selection_sha256.strip()
        if Path(raw_exp).is_file():
            want_sel = Path(raw_exp).read_text(encoding="utf-8").strip().split()[0]
        else:
            want_sel = raw_exp
    else:
        sidecar = s_path.with_suffix(".sha256")
        if sidecar.is_file():
            want_sel = sidecar.read_text(encoding="utf-8").strip().split()[0]

    sel_ok = (embedded_sha == computed_sel_sha) and (want_sel is None or want_sel == computed_sel_sha)
    if want_sel is None and embedded_sha is None:
        sel_ok = False
    checks.append(
        GateCheck(
            "selection_sha256",
            sel_ok,
            f"matched {computed_sel_sha[:12]}" if sel_ok else f"selection digest mismatch (computed {computed_sel_sha[:12]})",
        )
    )

    checks.append(
        GateCheck(
            "selection_oof_only",
            selection.get("selection_split") == "grouped_oof"
            and selection.get("test_read_during_selection") is False
            and selection.get("allow_judge") is False,
            f"split={selection.get('selection_split')}, test_read={selection.get('test_read_during_selection')}, allow_judge={selection.get('allow_judge')}",
        )
    )

    thr_bal = float(selection["thr_bal"])
    thr_hr = float(selection["thr_hr"])
    gb = selection["gray_band"]
    gb_bal = tuple(float(v) for v in gb["balanced"])
    gb_hr = tuple(float(v) for v in gb["high_recall"])
    checks.append(
        GateCheck(
            "threshold_ordering",
            thr_hr <= thr_bal + 1e-12,
            f"thr_hr={thr_hr} <= thr_bal={thr_bal}",
        )
    )

    test_rows = _load_jsonl(t_path)
    train_rows: list[dict[str, Any]] = []
    if train_path is not None:
        train_rows = _load_jsonl(train_path)
        if spec.require_zero_overlap:
            ov_ok, ov_detail = check_zero_overlap(train_rows, test_rows)
            checks.append(GateCheck("zero_train_test_overlap", ov_ok, ov_detail))
    elif spec.require_zero_overlap:
        checks.append(GateCheck("zero_train_test_overlap", False, "train_path required for zero-overlap check"))

    stored_mapping = selection.get("label_mapping")
    if stored_mapping is not None and (
        not isinstance(stored_mapping, Mapping) or "positive" not in stored_mapping
    ):
        raise ValueError("selection.json has an invalid label_mapping; rerun hc gate calibrate")

    oof_metrics = selection.get("oof_metrics")
    if isinstance(oof_metrics, Mapping):
        balanced = oof_metrics.get("balanced")
        if isinstance(balanced, Mapping) and all(k in balanced for k in ("tp", "fn", "tn", "fp")):
            oof_pos = int(balanced["tp"]) + int(balanced["fn"])
            oof_neg = int(balanced["tn"]) + int(balanced["fp"])
            if oof_pos == 0 or oof_neg == 0:
                raise ValueError(
                    f"OOF dataset recorded in selection.json contains only one class "
                    f"({oof_pos} positive, {oof_neg} negative rows); "
                    "provide both positive and negative rows and rerun hc gate calibrate"
                )

    frozen = stored_mapping
    train_mapping: dict[str, Any] | None = None
    if train_path is not None:
        train_frozen = stored_mapping if isinstance(stored_mapping, Mapping) and isinstance(stored_mapping.get("positive"), str) else None
        _, train_mapping = resolve_labels(
            train_rows,
            pos_label if train_frozen is None else None,
            dataset="training",
            frozen=train_frozen,
        )
        if frozen is None or (
            isinstance(frozen, Mapping)
            and not isinstance(frozen.get("positive"), str)
            and isinstance(train_mapping.get("positive"), str)
        ):
            frozen = train_mapping

    y_test, label_mapping = resolve_labels(test_rows, pos_label, dataset="test", frozen=frozen)

    if seen_groups is None and train_rows:
        seen_groups = {str(r.get("group", r.get("repo", ""))) for r in train_rows if r.get("group") or r.get("repo")}
    seen_mask: list[bool] = []
    for row in test_rows:
        if "seen" in row:
            seen_mask.append(bool(row["seen"]))
        elif seen_groups:
            grp = str(row.get("group", row.get("repo", "")))
            seen_mask.append(grp in seen_groups)
        else:
            seen_mask.append(True)

    cand_p = list(candidate_probs) if candidate_probs is not None else (
        _load_probs(candidate_probs_path) if candidate_probs_path is not None else []
    )
    if len(cand_p) != len(y_test):
        raise ValueError(f"candidate_probs length ({len(cand_p)}) != test rows ({len(y_test)})")

    cand_metrics = slice_metrics(y_test, cand_p, seen_mask, thr_bal, thr_hr, gb_bal, gb_hr)

    champ_p = list(champion_probs) if champion_probs is not None else (
        _load_probs(champion_probs_path) if champion_probs_path is not None else None
    )
    champion_cmp: dict[str, Any] = {}
    if champ_p is not None:
        if len(champ_p) != len(y_test):
            raise ValueError(f"champion_probs length ({len(champ_p)}) != test rows ({len(y_test)})")
        champ_metrics = slice_metrics(y_test, champ_p, seen_mask, thr_bal, thr_hr, gb_bal, gb_hr)
        c_ov = cand_metrics["overall"]["balanced"]
        ch_ov = champ_metrics["overall"]["balanced"]
        bal_f1_delta = round(c_ov["micro_f1"] - ch_ov["micro_f1"], 4)
        auc_delta = round(c_ov["roc_auc"] - ch_ov["roc_auc"], 4)
        c_un = cand_metrics["unseen"]["balanced"]
        ch_un = champ_metrics["unseen"]["balanced"]
        unseen_f1_delta = round(c_un["micro_f1"] - ch_un["micro_f1"], 4) if c_un["n"] > 0 else 0.0
        champion_cmp = {
            "champion_metrics": champ_metrics,
            "bal_f1_delta": bal_f1_delta,
            "auc_delta": auc_delta,
            "unseen_f1_delta": unseen_f1_delta,
        }
        checks.append(
            GateCheck(
                "champion_bal_f1_delta",
                bal_f1_delta >= spec.min_bal_f1_delta - 1e-12,
                f"delta={bal_f1_delta:+.4f} >= {spec.min_bal_f1_delta:+.4f}",
            )
        )
        checks.append(
            GateCheck(
                "champion_auc_delta",
                auc_delta >= spec.min_auc_delta - 1e-12,
                f"delta={auc_delta:+.4f} >= {spec.min_auc_delta:+.4f}",
            )
        )
        if c_un["n"] > 0:
            checks.append(
                GateCheck(
                    "champion_unseen_f1_delta",
                    unseen_f1_delta >= spec.min_unseen_f1_delta - 1e-12,
                    f"delta={unseen_f1_delta:+.4f} >= {spec.min_unseen_f1_delta:+.4f}",
                )
            )

    ov_hr = cand_metrics["overall"]["high_recall"]
    ov_bal = cand_metrics["overall"]["balanced"]
    if spec.max_hr_misses is not None:
        checks.append(
            GateCheck(
                "hr_misses",
                ov_hr["fn"] <= spec.max_hr_misses,
                f"fn={ov_hr['fn']} <= {spec.max_hr_misses}",
            )
        )
    if spec.fpr_guard is not None:
        checks.append(
            GateCheck(
                "hr_fpr",
                ov_hr["fpr"] <= spec.fpr_guard + 1e-12,
                f"fpr={ov_hr['fpr']:.4f} <= {spec.fpr_guard:.4f}",
            )
        )
    checks.append(
        GateCheck(
            "zero_llm_pct",
            ov_bal["zero_llm_pct"] >= spec.min_zero_llm_pct - 1e-12,
            f"zero_llm_pct={ov_bal['zero_llm_pct']:.2f}% >= {spec.min_zero_llm_pct:.2f}%",
        )
    )

    bundle_digest: str | None = None
    if bundle_dir is not None:
        bdir = Path(bundle_dir)
        mpath = bdir / "manifest.json"
        if mpath.is_file():
            bundle_digest = sha256_file(mpath)
        if spec.require_onnx_parity:
            p_ok, p_detail = check_fresh_process_onnx_parity(
                bdir, keyring_path=keyring_path, allow_unsigned=allow_unsigned
            )
            checks.append(GateCheck("fresh_process_onnx_parity", p_ok, p_detail))
        if spec.require_hygiene:
            h_ok, h_detail = check_bundle_hygiene(bdir)
            checks.append(GateCheck("bundle_hygiene", h_ok, h_detail))
    else:
        if spec.require_onnx_parity:
            checks.append(GateCheck("fresh_process_onnx_parity", False, "bundle_dir required for ONNX parity check"))
        if spec.require_hygiene:
            checks.append(GateCheck("bundle_hygiene", False, "bundle_dir required for hygiene check"))

    after_test_sha = sha256_file(t_path)
    checks.append(
        GateCheck(
            "locked_test_sha256_after",
            after_test_sha == actual_test_sha,
            "unchanged" if after_test_sha == actual_test_sha else "locked test file changed during evaluation",
        )
    )

    failing = tuple(c.name for c in checks if not c.ok)
    all_ok = len(failing) == 0
    verdict_str = "PROMOTE" if all_ok else "PAUSED_FOR_DEBUG"

    verdict = GateVerdict(
        verdict=verdict_str,
        ok=all_ok,
        checks=tuple(checks),
        failing_checks=failing,
        metrics=cand_metrics,
        champion_comparison=champion_cmp,
        locked_test_sha256=actual_test_sha,
        selection_sha256=computed_sel_sha,
        bundle_digest=bundle_digest,
        verdict_path=Path(output_path) if output_path is not None else None,
        label_mapping=label_mapping,
    )
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(canonical_json_bytes(verdict.to_dict()) + b"\n")
    return verdict
