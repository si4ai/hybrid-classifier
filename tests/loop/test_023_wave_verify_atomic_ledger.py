"""Tests for #1673: hc wave-verify deterministic hash check, collate, and atomic ledger."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import pytest

from hybrid_classifier.cli.main import main as hc_main
from hybrid_classifier.loop.wave_verify import (
    compute_path_sha256,
    update_ledger_atomic,
)


def _write_minimal_bundle(path: Path, env_id: str = 'box-cpu') -> None:
    bundle = {
        "envelope": {"env_id": env_id, "judge_model_id": "none", "schema_version": "1"},
        "summary": {"bundle_kind": "eval", "protocol_violations": {}},
        "records": [{"item_id": "1", "record_kind": "eval"}],
    }
    path.write_text(json.dumps(bundle), encoding="utf-8")






def test_wave_verify_concurrent_runs_no_duplicate_keys(tmp_path: Path) -> None:
    ledger_json = tmp_path / "ledger.json"
    ledger_md = tmp_path / "ledger.md"

    def worker(idx: int) -> None:
        loop_name = 'mill_topics' if idx % 2 == 0 else 'mill_wake'
        # intentionally reuse the same cycle name across concurrent workers
        update_ledger_atomic(
            ledger_path=ledger_json,
            ledger_md_path=ledger_md,
            loop_key=loop_name,
            loop_update={
                "status": "shadow_pending",
                "best": {"test_micro_f1": 0.41},
                "cycle": {"cycle": "gpu_wave1", "test_micro_f1": 0.41, "worker": idx},
            },
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(worker, i) for i in range(16)]
        for f in futs:
            f.result()

    data = json.loads(ledger_json.read_text(encoding="utf-8"))
    assert set(data["loops"].keys()) == {"mill_topics", "mill_wake"}
    for key in ("mill_topics", "mill_wake"):
        cycles = data["loops"][key]["cycles"]
        assert len(cycles) == 1
        assert cycles[0]["cycle"] == "gpu_wave1"
    assert ledger_md.exists()
    md_text = ledger_md.read_text(encoding="utf-8")
    assert md_text.count("| mill_topics |") == 1
    assert md_text.count("| mill_wake |") == 1


