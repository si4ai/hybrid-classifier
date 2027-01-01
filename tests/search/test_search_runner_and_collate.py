"""integration tests for parallel search runner, CLI hc search, and cross-env hc collate."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

from hybrid_classifier.config.loader import load_config
from hybrid_classifier.loop.curate import CurateStage, load_rows_jsonl
from hybrid_classifier.search import (
    ClassifierTrialEvaluator,
    MonteCarloStrategy,
    ParallelSearchRunner,
    SearchSpace,
    SuccessiveHalvingStrategy,
    TrialResult,
    TrialSpec,
    default_search_space_for_classifier,
)
from hybrid_classifier.telemetry.bundles import collate_inputs


def _write_dataset(path: Path, *, secret_marker: str = "SENSITIVE_RAW_PAYLOAD_XYZ") -> Path:
    rows = []
    templates = [
        ("layer.api", "rest http endpoint handler route controller json request"),
        ("layer.ui", "button modal css render component layout click view"),
        ("parse.codegen", "ast parser lexer grammar codegen token emit syntax"),
    ]
    for i in range(36):
        label, base_text = templates[i % len(templates)]
        rows.append(
            {
                "id": f"item-{i:03d}",
                "text": f"{base_text} sample_{i} {secret_marker}",
                "labels": [label],
                "group": f"grp-{i // 3}",
            }
        )
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_parallel_runner_respects_max_workers_cap_and_isolates_failures() -> None:
    active = 0
    peak = 0
    lock = threading.Lock()

    class _CountingEvaluator:
        def evaluate(self, spec: TrialSpec) -> TrialResult:
            nonlocal active, peak
            with lock:
                active += 1
                if active > peak:
                    peak = active
            time.sleep(0.02)
            try:
                if spec.trial_id.endswith("000-" + spec.config_key[:6]):
                    raise RuntimeError("synthetic trial failure")
                return TrialResult(
                    trial_id=spec.trial_id,
                    config_key=spec.config_key,
                    env_id="env-cap",
                    host_class="workstation",
                    rung=spec.rung,
                    data_fraction=spec.data_fraction,
                    status="ok",
                    metrics={
                        "micro_f1": 0.80,
                        "latency_ms": 1.2,
                        "gray_zone_rate": 0.1,
                        "judge_cost": 0.001,
                    },
                    spec=spec.to_dict(),
                )
            finally:
                with lock:
                    active -= 1

    space = SearchSpace(
        classifier="rco_concepts",
        encoders=({"type": "hash_projection", "dims": 64}, {"type": "hash_projection", "dims": 128}),
        heads=({"type": "linear_logistic"}, {"type": "prototype"}),
        profiles=("recall", "balanced"),
    )
    runner = ParallelSearchRunner(
        evaluator=_CountingEvaluator(),
        max_workers=8,
        max_workers_cap=2,
        env_id="env-cap",
        host_class="workstation",
        probe_gpu=False,
    )
    assert runner.effective_workers == 2
    report = runner.run(space, MonteCarloStrategy(), max_trials=6, seed=3)
    assert peak <= 2
    assert report.total_trials == 6
    assert report.failed_trials == 1
    assert report.completed_trials == 5
    assert len(report.pareto_frontier) >= 1


def test_end_to_end_halving_runner_and_no_raw_payloads_in_bundle(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_config(repo_root / "examples" / "hybrid-classifier.toml")
    secret = "SECRET_PAYLOAD_SHOULD_NOT_APPEAR"
    data_path = _write_dataset(tmp_path / "data.jsonl", secret_marker=secret)
    rows = load_rows_jsonl(data_path)
    split = CurateStage(heldout_fraction=0.25, seed=0).run("rco_concepts", rows)

    cls_cfg = cfg.classifiers["rco_concepts"]
    space = default_search_space_for_classifier(cls_cfg)
    evaluator = ClassifierTrialEvaluator(
        classifier_cfg=cls_cfg,
        split=split,
        env_id="env-workstation-1",
        host_class="workstation",
        probe_gpu=False,
        bootstrap_resamples=60,
    )
    runner = ParallelSearchRunner(
        evaluator=evaluator,
        max_workers=2,
        max_workers_cap=cfg.runtime.max_workers,
        env_id="env-workstation-1",
        host_class="workstation",
        probe_gpu=False,
    )
    bundle_path = tmp_path / "search_bundle.json"
    report = runner.run(
        space,
        SuccessiveHalvingStrategy(),
        max_trials=4,
        seed=5,
        out_bundle=bundle_path,
    )
    # 4 trials on rung 0 -> 2 on rung 1 -> 1 on rung 2 = 7 trials
    assert report.total_trials == 7
    assert report.completed_trials == 7
    assert report.failed_trials == 0
    assert len(report.pareto_frontier) >= 1
    assert report.promotion is not None

    raw_bundle_text = bundle_path.read_text(encoding="utf-8")
    assert secret not in raw_bundle_text
    bundle_obj = json.loads(raw_bundle_text)
    assert bundle_obj["envelope"]["env_id"] == "env-workstation-1"
    assert bundle_obj["summary"]["bundle_kind"] == "search_trials"
    assert len(bundle_obj["records"]) == 7
    assert all(r["host_class"] == "workstation" for r in bundle_obj["records"])
    assert all("resource_snapshot" in r and "ci" in r for r in bundle_obj["records"])


def test_cli_search_and_cross_env_collate(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cfg_path = repo_root / "examples" / "hybrid-classifier.toml"
    data_path = _write_dataset(tmp_path / "data.jsonl")
    space_path = tmp_path / "search_space.toml"
    space_path.write_text(
        """
[search]
classifier = "rco_concepts"
profiles = ["recall", "balanced", "precision"]
rungs = [0.5, 1.0]
eta = 2
promotion_margin = 0.0
bootstrap_resamples = 50

[[search.encoders]]
type = "hash_projection"
dims = 64

[[search.encoders]]
type = "hash_projection"
dims = 128

[[search.heads]]
type = "linear_logistic"
epochs = 25

[[search.heads]]
type = "prototype"
scale = 4.0

[search.hyperparams]
l2 = [0.005, 0.02]
""".strip()
        + "\n",
        encoding="utf-8",
    )

    env_specs = [
        ("env-workstation", "workstation", "monte_carlo", "1"),
        ("env-aws-c7i", "aws", "halving", "2"),
        ("env-gcp-n2", "gcp", "monte_carlo", "3"),
        ("env-azure-d4", "azure", "halving", "4"),
    ]
    bundle_paths: list[Path] = []
    for env_id, host_class, strategy, seed in env_specs:
        out_bundle = tmp_path / f"{env_id}.json"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "hybrid_classifier.cli.main",
                "search",
                "--config",
                str(cfg_path),
                "--classifier",
                "rco_concepts",
                "--input",
                str(data_path),
                "--space",
                str(space_path),
                "--strategy",
                strategy,
                "--trials",
                "4",
                "--workers",
                "2",
                "--seed",
                seed,
                "--env-id",
                env_id,
                "--host-class",
                host_class,
                "--out-bundle",
                str(out_bundle),
                "--json",
            ],
            text=True,
            capture_output=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        assert payload["strategy"] == strategy
        assert payload["env_id"] == env_id
        assert payload["host_class"] == host_class
        assert out_bundle.exists()
        bundle_paths.append(out_bundle)

    # collate across all 4 environments via API and CLI
    merged = collate_inputs(bundle_paths)
    assert "search_summary" in merged
    ss = merged["search_summary"]
    assert set(ss["by_environment"].keys()) == {e[0] for e in env_specs}
    assert ss["by_environment"]["env-aws-c7i"]["host_class"] == "aws"
    assert ss["by_environment"]["env-gcp-n2"]["host_class"] == "gcp"
    assert ss["by_environment"]["env-azure-d4"]["host_class"] == "azure"
    assert ss["frontier_count"] >= 1
    assert len(ss["leaderboard"]) >= 4
    assert ss["best_challenger"] is not None
    assert ss["best_challenger"]["preferred_error"] == "false_negative"

    collated_out = tmp_path / "collated_search.json"
    cmd = [sys.executable, "-m", "hybrid_classifier.cli.main", "collate"]
    for bp in bundle_paths:
        cmd.extend(["--input", str(bp)])
    cmd.extend(["--output", str(collated_out), "--json"])
    proc_col = subprocess.run(cmd, text=True, capture_output=True, check=True)
    assert json.loads(proc_col.stdout)["bundle_count"] == 4
    written = json.loads(collated_out.read_text(encoding="utf-8"))
    assert written["search_summary"]["frontier_count"] == ss["frontier_count"]
