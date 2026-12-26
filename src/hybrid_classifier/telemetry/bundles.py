"""multi-environment run envelopes, atomic bundle writes, and strict JSONL collation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence
import uuid

SCHEMA_VERSION = "0.1.1"


class CorruptAuditLineError(ValueError):
    """raised when collation encounters a torn or unparseable JSONL line."""

    def __init__(self, path: str | Path, line_number: int, detail: str) -> None:
        self.path = str(path)
        self.line_number = line_number
        self.detail = detail
        super().__init__(f"corrupt JSONL line at {self.path}:{line_number}: {detail}")


def _is_windows() -> bool:
    return os.name == "nt"


def fsync_directory(directory: Path) -> None:
    """fsync a directory descriptor so renames inside it are durable."""

    if _is_windows():
        # Windows cannot open a directory handle for fsync (PermissionError);
        # file contents are still flushed by the per-file fsync before the rename.
        return
    fd = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _replace_atomic(src: Path, dst: Path) -> None:
    """replace dst with src, retrying transient Windows sharing violations."""

    if not _is_windows():
        os.replace(src, dst)
        return
    attempts = 40
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt + 1 >= attempts:
                raise
            time.sleep(min(0.05, 0.002 * (1.25 ** attempt)))


def atomic_write_text(path: str | Path, content: str) -> Path:
    """write text to a sibling temp file, fsync, atomically replace, and fsync dir."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        _replace_atomic(tmp, target)
        fsync_directory(target.parent)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return target


def default_env_id() -> str:
    """return a non-identifying environment label (no hostnames or IP addresses)."""

    raw = os.environ.get("HC_ENV_ID", "").strip()
    if raw:
        return raw
    return "env-default"


def canonical_config_hash(config_dict: Mapping[str, Any]) -> str:
    """compute a canonical sha256 over sorted keys and resolved defaults."""

    serialized = json.dumps(config_dict, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RunEnvelope:
    """standard metadata envelope attached to every run bundle and audit stream."""

    schema_version: str = SCHEMA_VERSION
    env_id: str = field(default_factory=default_env_id)
    config_hash: str = ""
    judge_model_id: str = "none"
    pricing_table_version: str = "none"
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def append_audit_jsonl(
    audit_dir: str | Path,
    record: Mapping[str, Any],
    *,
    run_id: str,
    pid: int | None = None,
) -> Path:
    """append one complete JSONL record to a per-run/per-process audit file."""

    base = Path(audit_dir)
    base.mkdir(parents=True, exist_ok=True)
    proc_id = os.getpid() if pid is None else pid
    path = base / f"audit.{proc_id}.{run_id}.jsonl"
    payload = (json.dumps(dict(record), sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, payload)
        os.fsync(fd)
    finally:
        os.close(fd)
    return path


def write_run_bundle(
    path: str | Path,
    *,
    envelope: RunEnvelope,
    summary: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]] = (),
) -> Path:
    """atomically write a run bundle JSON file with envelope metadata."""

    payload = {
        "envelope": envelope.to_dict(),
        "summary": dict(summary),
        "records": [dict(r) for r in records],
    }
    return atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def read_strict_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """parse a JSONL file strictly, failing loudly on any torn or invalid line."""

    file_path = Path(path)
    raw_bytes = file_path.read_bytes()
    if raw_bytes and not raw_bytes.endswith(b"\n"):
        lines = raw_bytes.splitlines()
        raise CorruptAuditLineError(
            file_path,
            len(lines),
            "missing trailing newline (possible torn write)",
        )
    records: list[dict[str, Any]] = []
    text = raw_bytes.decode("utf-8")
    for idx, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            raise CorruptAuditLineError(file_path, idx, "empty line in strict JSONL stream")
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise CorruptAuditLineError(file_path, idx, str(exc)) from exc
        if not isinstance(obj, dict):
            raise CorruptAuditLineError(file_path, idx, "expected JSON object per line")
        records.append(obj)
    return records


def collate_inputs(paths: Sequence[str | Path]) -> dict[str, Any]:
    """merge multi-environment JSONL audit files and JSON run bundles strictly."""

    bundles: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    by_env: dict[str, dict[str, Any]] = {}
    config_hashes: set[str] = set()
    schema_versions: set[str] = set()
    violations: dict[str, int] = {}

    # a file named twice (directly, through a directory, or by another spelling of
    # the same path) is collated once, so repeated inputs never double-count.
    expanded: list[Path] = []
    seen_paths: set[Path] = set()

    def _add(candidate: Path) -> None:
        key = candidate.resolve()
        if key in seen_paths:
            return
        seen_paths.add(key)
        expanded.append(candidate)

    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix in {".jsonl", ".json"}:
                    _add(child)
        else:
            _add(p)

    seen_runs: set[tuple[str, ...]] = set()

    for file_path in expanded:
        if not file_path.exists():
            raise FileNotFoundError(f"collate input not found: {file_path}")
        if file_path.suffix == ".jsonl":
            rows = read_strict_jsonl(file_path)
            for line_number, row in enumerate(rows, start=1):
                if "envelope" in row and not isinstance(row["envelope"], dict):
                    raise CorruptAuditLineError(
                        file_path,
                        line_number,
                        "audit line envelope must be a JSON object",
                    )
                records.append(row)
                env_id = str(row.get("env_id") or row.get("envelope", {}).get("env_id") or "env-default")
                entry = by_env.setdefault(env_id, {"records": 0, "bundles": 0})
                entry["records"] += 1
                sv = row.get("schema_version") or row.get("envelope", {}).get("schema_version")
                if sv:
                    schema_versions.add(str(sv))
                ch = row.get("config_hash") or row.get("envelope", {}).get("config_hash")
                if ch:
                    config_hashes.add(str(ch))
        elif file_path.suffix == ".json":
            try:
                bundle = json.loads(file_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise CorruptAuditLineError(file_path, 1, str(exc)) from exc
            if not isinstance(bundle, dict) or "envelope" not in bundle:
                raise CorruptAuditLineError(file_path, 1, "bundle JSON must contain an envelope object")
            env_peek = bundle["envelope"]
            if not isinstance(env_peek, dict):
                raise CorruptAuditLineError(file_path, 1, "bundle JSON must contain an envelope object")
            # run_id is normalized before keying: surrounding whitespace is ignored, and a
            # missing, null, empty, or whitespace-only run_id all mean the bundle is runless.
            run_id = str(env_peek.get("run_id") or "").strip()
            if run_id:
                # copies of one bundle (same env_id and run_id) under different paths count once.
                run_key: tuple[str, ...] = ("run", str(env_peek.get("env_id", "env-default")), run_id)
            else:
                # a runless bundle is keyed by a content fingerprint of its canonical JSON
                # with the runless run_id dropped, so copies count once whether run_id is
                # missing, null, empty, or whitespace-only, while distinct runless bundles
                # are kept. two separately written runless bundles with identical content
                # are indistinguishable from copies and also count once.
                canonical_bundle = dict(bundle)
                canonical_bundle["envelope"] = {
                    k: v for k, v in env_peek.items() if k != "run_id"
                }
                canonical = json.dumps(
                    canonical_bundle, sort_keys=True, separators=(",", ":"), default=str
                )
                run_key = ("content", hashlib.sha256(canonical.encode("utf-8")).hexdigest())
            if run_key in seen_runs:
                continue
            seen_runs.add(run_key)
            bundles.append(bundle)
            env = bundle["envelope"]
            env_id = str(env.get("env_id", "env-default"))
            entry = by_env.setdefault(env_id, {"records": 0, "bundles": 0})
            entry["bundles"] += 1
            if env.get("schema_version"):
                schema_versions.add(str(env["schema_version"]))
            if env.get("config_hash"):
                config_hashes.add(str(env["config_hash"]))
            for rec in bundle.get("records", ()):
                records.append(rec)
                entry["records"] += 1
            summary = bundle.get("summary", {})
            for k, v in summary.get("protocol_violations", {}).items():
                violations[k] = violations.get(k, 0) + int(v)
        else:
            raise CorruptAuditLineError(file_path, 1, f"unsupported file extension {file_path.suffix!r}")

    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "input_files": [str(p) for p in expanded],
        "bundle_count": len(bundles),
        "record_count": len(records),
        "environments": dict(sorted(by_env.items())),
        "config_hashes": sorted(config_hashes),
        "source_schema_versions": sorted(schema_versions),
        "protocol_violations": dict(sorted(violations.items())),
        "bundles": bundles,
        "records": records,
    }
    from hybrid_classifier.search.collate import collate_search_bundles

    search_summary = collate_search_bundles(result)
    if search_summary is not None:
        result["search_summary"] = search_summary
    return result
