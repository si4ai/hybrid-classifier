"""bundled hc meta-classifiers run in shadow mode only."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from hybrid_classifier.cli.main import main
from hybrid_classifier.config.loader import load_config
from hybrid_classifier.loop.curate import CurateStage, load_rows_jsonl
import hybrid_classifier.meta.artifacts as meta_artifacts
from hybrid_classifier.meta import (
    META_CLASSIFIERS,
    load_bundled_meta,
    score_meta_features,
)
from hybrid_classifier.meta.shadow import SHADOW_LOG_ENV, warm_start_feature_text, dataset_meta_features
from hybrid_classifier.search import (
    ClassifierTrialEvaluator,
    ParallelSearchRunner,
    SuccessiveHalvingStrategy,
    default_search_space_for_classifier,
)

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "examples" / "rco_concepts.labeled.jsonl"


@pytest.fixture(autouse=True)
def _shadow_off(monkeypatch: pytest.MonkeyPatch) -> None:
    # Shadow logging is on by default; keep unrelated cases from writing the default log.
    monkeypatch.setenv(SHADOW_LOG_ENV, "off")


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _workspace(tmp_path: Path) -> tuple[Path, Path]:
    cfg_path = tmp_path / "hc.toml"
    cfg_path.write_text(
        f"""
[runtime]
artifact_dir = "{(tmp_path / 'artifacts').as_posix()}"
state_dir = "{(tmp_path / 'state').as_posix()}"
max_workers = 2

[classifiers.demo]
labels = ["layer.api", "layer.ui", "parse.codegen"]
default_profile = "recall"
active_profiles = ["recall", "balanced", "precision"]

[classifiers.demo.encoder]
type = "hash_projection"
dims = 64
""",
        encoding="utf-8",
    )
    data = tmp_path / "data.jsonl"
    shutil.copy(DATA, data)
    assert main(["train", "--config", str(cfg_path), "--classifier", "demo", "--input", str(data), "--json"]) == 0
    return cfg_path, data


@pytest.mark.parametrize("name", META_CLASSIFIERS)
def test_bundled_meta_artifacts_load_and_verify(name: str) -> None:
    model = load_bundled_meta(name, use_cache=False)
    assert model.manifest["classifier"] == name
    assert model.manifest["shadow_only"] is True
    assert model.manifest["allow_judge"] is False
    assert model.version == "v0001"
    vdir = meta_artifacts.bundled_version_dir(name)
    for f in vdir.iterdir():
        raw = f.read_bytes()
        assert all(b < 128 for b in raw), f.name
        for prefix in (b"/" + b"home/", b"/" + b"Users/", b"/" + b"workspace"):
            assert prefix not in raw, f.name


def test_bundled_scores_match_training_predictions() -> None:
    router = load_bundled_meta("hc_judge_router")
    text = (
        "src_aed_memory_decay task_multiclass gray_1 s_aed_memory_decay__gray_1 top1_d6 top2_d3 "
        "margin_d2 dist_half_d2 entropy_norm_d7 logit_max_d2 dec_conf_d2 text_len_log_d7 n_pred_d5 "
        "pred_prior_d1 rid_aed_memory_decay_v2_m0160"
    )
    assert round(router.positive_score(text), 4) == 0.4266
    triage = load_bundled_meta("hc_label_noise_triage")
    assert 0.0 <= triage.positive_score("stack_flag_0") < 0.5 < triage.positive_score("stack_flag_1") <= 1.0
    warm = load_bundled_meta("hc_warm_start_selector")
    assert 0.0 <= warm.positive_score("rows_le2000 classes_4 task_multiclass") <= 1.0
    assert router.per_source_policy is not None
    assert router.per_source_policy["schema"] == "hc-judge-router-policy/1"


def test_score_helper_records_are_structured_and_pure() -> None:
    rows = [{"item_id": "a", "feature_text": "stack_flag_1", "status_quo_decision": "flag"}]
    snapshot = json.dumps(rows)
    out = score_meta_features("hc_label_noise_triage", rows)
    assert json.dumps(rows) == snapshot
    rec = out[0]
    assert rec["mode"] == "shadow"
    assert rec["applied"] is False
    assert rec["shadow_status"] == "scored"
    assert rec["classifier_pred"] == "accept"
    skipped = score_meta_features("hc_label_noise_triage", [{"item_id": "b"}])[0]
    assert skipped["shadow_status"] == "skipped"


def test_shadow_disabled_writes_nothing_and_predict_is_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, data = _workspace(tmp_path)
    capsys.readouterr()
    args = ["predict", "--config", str(cfg), "--classifier", "demo", "--input", str(data), "--no-judge", "--json"]
    assert main(args) == 0
    base = capsys.readouterr().out
    log = tmp_path / "shadow.jsonl"
    monkeypatch.setenv(SHADOW_LOG_ENV, str(log))
    assert main(args) == 0
    shadowed = capsys.readouterr().out
    assert shadowed == base
    rows = _rows(log)
    assert len(rows) == len(json.loads(base))
    assert {r["classifier"] for r in rows} == {"hc_judge_router"}
    assert all(r["mode"] == "shadow" and r["applied"] is False for r in rows)
    assert all(r["status_quo_decision"] in ("escalate", "local") for r in rows)


def test_judge_router_scores_supplied_feature_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hybrid_classifier.meta.shadow import observe_judge_routing
    from hybrid_classifier.models import Item, Prediction, ProfileDecision

    log = tmp_path / "shadow.jsonl"
    monkeypatch.setenv(SHADOW_LOG_ENV, str(log))
    text = "src_mill_wake task_binary gray_0 s_mill_wake__gray_0 top1_d5"
    item = Item(id="x1", text="anything", metadata={"hc_judge_router_features": text, "source": "mill_wake"})
    pred = Prediction(
        classifier="demo",
        item_id="x1",
        scores={"a": 0.9},
        by_profile={
            "balanced": ProfileDecision(
                profile="balanced",
                preset="balanced",
                accepted_labels=("a",),
                decisions={"a": "accept"},
                gray_labels=(),
                escalated=False,
            )
        },
    )
    before = repr(pred)
    rows = observe_judge_routing("demo", [item], [pred])
    assert repr(pred) == before
    assert rows[0]["shadow_status"] == "scored"
    assert rows[0]["status_quo_decision"] == "local"
    assert "policy_mode" in rows[0]
    assert _rows(log)[0]["item_id"] == "x1"


def test_eval_logs_label_triage_without_changing_metrics(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, data = _workspace(tmp_path)
    capsys.readouterr()
    args = ["eval", "--config", str(cfg), "--classifier", "demo", "--input", str(data), "--json"]
    assert main(args) == 0
    base = capsys.readouterr().out
    log = tmp_path / "shadow.jsonl"
    monkeypatch.setenv(SHADOW_LOG_ENV, str(log))
    assert main(args) == 0
    assert capsys.readouterr().out == base
    rows = [r for r in _rows(log) if r["classifier"] == "hc_label_noise_triage"]
    assert rows
    assert all(r["shadow_status"] == "scored" for r in rows)
    assert all(r["status_quo_decision"] in ("flag", "keep") for r in rows)
    assert all(r["applied"] is False for r in rows)


def _search(tmp_path: Path):
    cfg = load_config(REPO / "examples" / "hybrid-classifier.toml")
    rows = load_rows_jsonl(DATA)
    split = CurateStage(heldout_fraction=0.25, seed=0).run("rco_concepts", rows)
    cls_cfg = cfg.classifiers["rco_concepts"]
    space = default_search_space_for_classifier(cls_cfg)
    evaluator = ClassifierTrialEvaluator(
        classifier_cfg=cls_cfg,
        split=split,
        env_id="cpu-test",
        host_class="workstation",
        probe_gpu=False,
        bootstrap_resamples=20,
    )
    runner = ParallelSearchRunner(
        evaluator=evaluator,
        max_workers=1,
        max_workers_cap=1,
        env_id="cpu-test",
        host_class="workstation",
        probe_gpu=False,
    )
    return runner.run(space, SuccessiveHalvingStrategy(), max_trials=3, seed=5)


def test_search_logs_warm_start_without_changing_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _search(tmp_path)
    log = tmp_path / "shadow.jsonl"
    monkeypatch.setenv(SHADOW_LOG_ENV, str(log))
    shadowed = _search(tmp_path)
    assert [t.trial_id for t in shadowed.trials] == [t.trial_id for t in base.trials]
    strip = lambda m: {k: v for k, v in m.items() if k != "latency_ms"}
    assert [strip(t.metrics) for t in shadowed.trials] == [strip(t.metrics) for t in base.trials]
    rows = [r for r in _rows(log) if r["classifier"] == "hc_warm_start_selector"]
    assert rows
    assert all(r["shadow_status"] == "scored" for r in rows)
    assert all(r["applied"] is False for r in rows)


def test_warm_start_feature_text_shape() -> None:
    rows = load_rows_jsonl(DATA)
    meta = dataset_meta_features(rows)
    text = warm_start_feature_text(
        meta,
        {"spec": {"encoder": {"type": "hash_projection", "encoder_id": "hash-proj-v1", "dims": 128},
                  "head": {"type": "linear_logistic"}, "hyperparams": {"l2": 0.001}, "profile": "recall"},
         "calibration": {"method": "none"}},
        env_id="cpu-test",
    )
    toks = text.split()
    assert len(toks) == 19
    assert "hw_cpu" in toks and "enc_hash" in toks and "l2_le_1e3" in toks


def test_missing_artifact_degrades_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, data = _workspace(tmp_path)
    capsys.readouterr()
    args = ["predict", "--config", str(cfg), "--classifier", "demo", "--input", str(data), "--no-judge", "--json"]
    assert main(args) == 0
    base = capsys.readouterr().out
    monkeypatch.setattr(meta_artifacts, "models_root", lambda: tmp_path / "absent")
    meta_artifacts._CACHE.clear()
    log = tmp_path / "shadow.jsonl"
    monkeypatch.setenv(SHADOW_LOG_ENV, str(log))
    try:
        assert main(args) == 0
        assert capsys.readouterr().out == base
    finally:
        meta_artifacts._CACHE.clear()
    rows = _rows(log)
    assert rows
    assert all(r["shadow_status"] == "unavailable" for r in rows)


def test_unwritable_shadow_log_does_not_break_predict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, data = _workspace(tmp_path)
    capsys.readouterr()
    args = ["predict", "--config", str(cfg), "--classifier", "demo", "--input", str(data), "--no-judge", "--json"]
    assert main(args) == 0
    base = capsys.readouterr().out
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv(SHADOW_LOG_ENV, str(blocker / "shadow.jsonl"))
    assert main(args) == 0
    assert capsys.readouterr().out == base


def test_shadow_log_defaults_on_and_opt_out_values(monkeypatch: pytest.MonkeyPatch) -> None:
    from hybrid_classifier.meta.shadow import DEFAULT_SHADOW_LOG, shadow_enabled, shadow_log_path

    monkeypatch.delenv(SHADOW_LOG_ENV, raising=False)
    assert shadow_enabled() is True
    assert shadow_log_path() == DEFAULT_SHADOW_LOG
    assert DEFAULT_SHADOW_LOG.as_posix() == ".hc/shadow/meta_shadow.jsonl"

    monkeypatch.setenv(SHADOW_LOG_ENV, "")
    assert shadow_log_path() == DEFAULT_SHADOW_LOG

    for value in ("off", "OFF", "0", "false", "False"):
        monkeypatch.setenv(SHADOW_LOG_ENV, value)
        assert shadow_enabled() is False
        assert shadow_log_path() is None

    custom = "logs/custom_shadow.jsonl"
    monkeypatch.setenv(SHADOW_LOG_ENV, custom)
    assert shadow_log_path() == Path(custom)


def test_default_shadow_log_records_predict_without_changing_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, data = _workspace(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(SHADOW_LOG_ENV, raising=False)
    capsys.readouterr()
    args = ["predict", "--config", str(cfg), "--classifier", "demo", "--input", str(data), "--no-judge", "--json"]
    assert main(args) == 0
    default_out = capsys.readouterr().out
    log = tmp_path / ".hc" / "shadow" / "meta_shadow.jsonl"
    rows = _rows(log)
    assert rows
    assert {r["classifier"] for r in rows} == {"hc_judge_router"}
    assert all(r["mode"] == "shadow" and r["applied"] is False for r in rows)

    monkeypatch.setenv(SHADOW_LOG_ENV, "off")
    log.unlink()
    assert main(args) == 0
    assert capsys.readouterr().out == default_out
    assert not log.exists()
