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


def test_wave_verify_end_to_end_and_idempotent(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    split_file = tmp_path / "split.jsonl"
    split_file.write_text('{"id":"1","text":"hi","labels":["a"]}\n', encoding="utf-8")
    split_sha = compute_path_sha256(split_file)

    base_dir = tmp_path / "baseline_v0001"
    base_dir.mkdir()
    (base_dir / "weights.json").write_text('{"w":[1,2,3]}', encoding="utf-8")
    base_sha = compute_path_sha256(base_dir)

    bundle_path = tmp_path / "bundle.json"
    _write_minimal_bundle(bundle_path)

    ledger_json = tmp_path / "ledger.json"
    ledger_md = tmp_path / "ledger.md"
    # Seed an unrelated loop to prove it stays untouched.
    seed_ledger = {
        "schema": "hc-loops-ledger/1",
        "notes": [],
        "loops": {"other_loop": {"loop": "other_loop", "status": "shadow_pending", "cycles": []}},
    }
    ledger_json.write_text(json.dumps(seed_ledger), encoding="utf-8")

    upd = json.dumps({
        "status": "shadow_pending",
        "best": {"test_micro_f1": 0.4234},
        "cycle": {"cycle": "wave1", "test_micro_f1": 0.4234},
    })

    args = [
        "wave-verify",
        "--loop", "rco_concepts",
        "--ledger", str(ledger_json),
        "--split-hash", f"{split_file}={split_sha[:16]}",
        "--baseline-hash", f"{base_dir}={base_sha}",
        "--collate-input", str(bundle_path),
        "--update-json", upd,
        "--note", "wave1 verified",
    ]
    assert hc_main(args) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["ok"] is True
    assert summary["loop"] == "rco_concepts"
    assert summary["splits_verified"] == 1
    assert summary["baselines_verified"] == 1
    assert summary["collate"]["bundle_count"] == 1
    assert summary["cycle_count"] == 1
    assert summary["loop_count"] == 2

    # Rerun with the same cycle id must be idempotent (no duplicate cycles or notes).
    assert hc_main(args) == 0
    summary2 = json.loads(capsys.readouterr().out)
    assert summary2["cycle_count"] == 1

    data = json.loads(ledger_json.read_text(encoding="utf-8"))
    assert set(data["loops"].keys()) == {"other_loop", "rco_concepts"}
    assert len(data["loops"]["rco_concepts"]["cycles"]) == 1
    assert data["notes"] == ["wave1 verified"]
    assert ledger_md.exists()
    md_text = ledger_md.read_text(encoding="utf-8")
    assert "| rco_concepts | shadow_pending | 0.4234 | 1 | wave1 |" in md_text
    assert "| other_loop | shadow_pending |" in md_text


def test_wave_verify_hash_mismatch_exits_nonzero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    split_file = tmp_path / "split.jsonl"
    split_file.write_text("original\n", encoding="utf-8")
    ledger_json = tmp_path / "ledger.json"

    rc = hc_main([
        "wave-verify",
        "--loop", "mill_wake",
        "--ledger", str(ledger_json),
        "--split-hash", f"{split_file}=0000000000000000",
    ])
    assert rc == 2
    err = json.loads(capsys.readouterr().err)
    assert err["code"] == "hash_mismatch"
    assert err["hash_kind"] == "split"
    assert "mismatch" in err["error"]
    assert not ledger_json.exists()


def test_wave_verify_concurrent_runs_no_duplicate_keys(tmp_path: Path) -> None:
    ledger_json = tmp_path / "ledger.json"
    ledger_md = tmp_path / "ledger.md"

    def worker(idx: int) -> None:
        loop_name = 'mill_topics' if idx % 2 == 0 else 'mill_wake'
        # Intentionally reuse the same cycle name across concurrent workers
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


def test_wave_verify_help_is_self_describing(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        hc_main(["wave-verify", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--split-hash" in out
    assert "--baseline-hash" in out
    assert "--ledger" in out
    assert "hc wave-verify" in out
