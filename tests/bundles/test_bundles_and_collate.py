"""tests for multi-environment envelopes, atomic bundles, and strict hc collate."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from hybrid_classifier.telemetry.bundles import (
    SCHEMA_VERSION,
    CorruptAuditLineError,
    RunEnvelope,
    append_audit_jsonl,
    canonical_config_hash,
    collate_inputs,
    read_strict_jsonl,
    write_run_bundle,
)


def test_canonical_config_hash_is_order_independent() -> None:
    h1 = canonical_config_hash({"b": 2, "a": {"y": 1, "x": 0}})
    h2 = canonical_config_hash({"a": {"x": 0, "y": 1}, "b": 2})
    assert h1 == h2
    assert len(h1) == 64


def test_atomic_bundle_write_and_collate_multi_env(tmp_path: Path) -> None:
    env_a = RunEnvelope(
        env_id="env-cloud-a",
        config_hash=canonical_config_hash({"k": 1}),
        judge_model_id="judge-v1",
        pricing_table_version="2026-12-24",
        run_id="run-a",
    )
    env_b = RunEnvelope(
        env_id="env-gpu-b",
        config_hash=canonical_config_hash({"k": 1}),
        judge_model_id="judge-v1",
        pricing_table_version="2026-12-24",
        run_id="run-b",
    )
    b1 = write_run_bundle(
        tmp_path / "bundle_a.json",
        envelope=env_a,
        summary={"resolved_locally_pct": 82.5, "protocol_violations": {}},
        records=[{"item_id": "1", "env_id": "env-cloud-a"}],
    )
    b2 = write_run_bundle(
        tmp_path / "bundle_b.json",
        envelope=env_b,
        summary={"resolved_locally_pct": 85.0, "protocol_violations": {}},
        records=[{"item_id": "2", "env_id": "env-gpu-b"}],
    )
    a1 = append_audit_jsonl(
        tmp_path / "audit",
        {"schema_version": SCHEMA_VERSION, "env_id": "env-cloud-a", "event": "ok"},
        run_id="run-a",
    )

    merged = collate_inputs([b1, b2, a1])
    assert merged["schema_version"] == SCHEMA_VERSION
    assert merged["bundle_count"] == 2
    assert merged["record_count"] == 3
    assert set(merged["environments"].keys()) == {"env-cloud-a", "env-gpu-b"}
    assert merged["config_hashes"] == [env_a.config_hash]




