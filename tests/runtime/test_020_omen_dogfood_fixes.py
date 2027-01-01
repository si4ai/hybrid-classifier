"""Regression tests for the four dogfooding bug groups found on the local GPU workstation.

1. Windows portability: POSIX-only imports, the current pointer swap, and fsync.
2. Feature adapter parity between hc train/predict and the loop and search.
3. hc search: sentence_transformer model_name, profile-aligned promotion gate,
   best-trial promotion delta, and resource snapshots.
4. Judge escalation scoped to the active operating profile.
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import sys
import types

import pytest

from hybrid_classifier.config.loader import load_config_dict
from hybrid_classifier.loop.curate import CurateStage, LabeledRow
from hybrid_classifier.loop.pipeline import LoopPipeline
from hybrid_classifier.models import Item, JudgeRequest, JudgeVerdict, OperatingProfile, ThresholdBand
from hybrid_classifier.runtime import ArtifactStore, ClassifierCatalog, EncoderCache, JudgeBudget, SinglePassScorer
from hybrid_classifier.runtime import artifacts as artifacts_mod
from hybrid_classifier.runtime import locks as locks_mod
from hybrid_classifier.telemetry import bundles as bundles_mod


# ---------------------------------------------------------------- 1. Windows


def test_monitor_and_locks_import_without_posix_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    """resource and fcntl are absent on Windows; both modules must still import."""

    monkeypatch.setitem(sys.modules, "resource", None)
    monkeypatch.setitem(sys.modules, "fcntl", None)
    for name in ("hybrid_classifier.monitor.system_monitor", "hybrid_classifier.runtime.locks"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monitor = importlib.import_module("hybrid_classifier.monitor.system_monitor")
    locks = importlib.import_module("hybrid_classifier.runtime.locks")
    assert monitor.resource is None
    assert locks.fcntl is None
    open_count, fd_limit = monitor._read_open_fds()
    assert fd_limit == 0
    assert open_count >= 0

    calls: list[tuple[int, int]] = []
    fake_msvcrt = types.SimpleNamespace(
        LK_LOCK=1, LK_NBLCK=2, LK_UNLCK=0, locking=lambda fd, mode, n: calls.append((mode, n))
    )
    monkeypatch.setitem(sys.modules, "msvcrt", fake_msvcrt)
    monkeypatch.setattr(locks.os, "lseek", lambda fd, off, whence: 0)
    locks._flock(3, locks._LOCK_EX | locks._LOCK_NB)
    locks._flock(3, locks._LOCK_EX)
    locks._flock(3, locks._LOCK_UN)
    assert calls == [(2, 1), (1, 1), (0, 1)]

    def busy(fd: int, mode: int, n: int) -> None:
        raise OSError("locked")

    fake_msvcrt.locking = busy
    with pytest.raises(BlockingIOError):
        locks._flock(3, locks._LOCK_EX | locks._LOCK_NB)


def test_classifier_lock_roundtrip_still_works(tmp_path: Path) -> None:
    lock = locks_mod.ClassifierLock(tmp_path, "clf")
    with lock.acquire():
        with lock.acquire():
            pass
    with lock.acquire(blocking=False):
        pass


def test_windows_current_swap_uses_junction_and_replaces_existing_junction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ArtifactStore(tmp_path / "artifacts", "clf")
    store.root.mkdir(parents=True)
    for v in ("v0001", "v0002"):
        (store.root / v).mkdir()

    junctions: dict[str, str] = {}
    created: list[str] = []

    def fake_symlink(src: object, dst: object, target_is_directory: bool = False, **kw: object) -> None:
        raise OSError("symlink privilege not held")

    def create_junction(src: str, dst: str) -> None:
        junctions[str(dst)] = src
        Path(dst).mkdir()
        created.append(str(dst))

    monkeypatch.setattr(artifacts_mod, "_is_windows", lambda: True)
    monkeypatch.setattr(artifacts_mod.os, "symlink", fake_symlink)
    monkeypatch.setitem(sys.modules, "_winapi", types.SimpleNamespace(CreateJunction=create_junction))
    monkeypatch.setattr(artifacts_mod, "_is_junction", lambda p: str(p) in junctions)

    store._swap_current("v0001")
    assert len(created) == 1
    junctions[str(store.current_link)] = junctions.pop(created[0])
    assert Path(junctions[str(store.current_link)]).name == "v0001"

    real_replace = os.replace

    def win_replace(src: object, dst: object) -> None:
        if str(dst) in junctions:
            raise PermissionError(5, "Access is denied")
        real_replace(src, dst)  # type: ignore[arg-type]
        if str(src) in junctions:
            junctions[str(dst)] = junctions.pop(str(src))

    real_rename = os.rename

    def win_rename(src: object, dst: object) -> None:
        real_rename(src, dst)  # type: ignore[arg-type]
        if str(src) in junctions:
            junctions[str(dst)] = junctions.pop(str(src))

    removed: list[str] = []
    real_rmdir = os.rmdir

    def fake_rmdir(path: object) -> None:
        removed.append(str(path))
        junctions.pop(str(path), None)
        real_rmdir(path)

    monkeypatch.setattr(artifacts_mod.os, "replace", win_replace)
    monkeypatch.setattr(artifacts_mod.os, "rmdir", fake_rmdir)
    monkeypatch.setattr(artifacts_mod.os, "rename", win_rename)
    store._swap_current("v0002")
    assert removed == [str(store.current_link)]
    assert Path(junctions[str(store.current_link)]).name == "v0002"
    assert (store.root / "v0001").is_dir()
    assert not list(store.root.glob(".current.tmp.*"))


def test_posix_current_swap_unchanged(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "artifacts", "clf")
    store.root.mkdir(parents=True)
    (store.root / "v0001").mkdir()
    (store.root / "v0002").mkdir()
    store._swap_current("v0001")
    store._swap_current("v0002")
    assert store.current_link.is_symlink()
    assert os.readlink(store.current_link) == "v0002"


def test_windows_fsync_uses_writable_handle_and_skips_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "head.json"
    target.write_text("{}", encoding="utf-8")
    modes: list[int] = []
    real_open = os.open

    def spy_open(path: object, flags: int, *a: object, **k: object) -> int:
        modes.append(flags)
        if os.path.isdir(path):  # type: ignore[arg-type]
            raise PermissionError(13, "permission denied")
        return real_open(path, flags, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(artifacts_mod, "_is_windows", lambda: True)
    monkeypatch.setattr(artifacts_mod.os, "open", spy_open)
    artifacts_mod._fsync_file(target)
    assert modes and (modes[0] & os.O_RDWR) == os.O_RDWR

    monkeypatch.setattr(bundles_mod, "_is_windows", lambda: True)
    monkeypatch.setattr(bundles_mod.os, "open", spy_open)
    bundles_mod.fsync_directory(tmp_path)
    bundles_mod.atomic_write_text(tmp_path / "bundle.json", "{}")
    assert (tmp_path / "bundle.json").read_text(encoding="utf-8") == "{}"


# ---------------------------------------------------------------- 2. features


def _feature_config(tmp_path: Path, default_profile: str = "balanced") -> object:
    return load_config_dict(
        {
            "runtime": {
                "artifact_dir": str(tmp_path / "artifacts"),
                "state_dir": str(tmp_path / "state"),
            },
            "classifiers": {
                "ast_clf": {
                    "labels": ["layer.api", "layer.ui"],
                    "default_profile": default_profile,
                    "active_profiles": ["balanced"],
                    "features": {
                        "type": "dict_signals",
                        "signal_keys": ["path_kind"],
                        "include_text": True,
                        "signal_prefix": "ast",
                    },
                }
            },
        }
    )


def _feature_rows() -> list[LabeledRow]:
    rows = []
    for i in range(12):
        kind = "http_router" if i % 2 == 0 else "react_view"
        label = "layer.api" if i % 2 == 0 else "layer.ui"
        rows.append(
            LabeledRow(
                item=Item(id=f"r{i}", text=f"same text {i}", metadata={"path_kind": kind}),
                labels=(label,),
                group=f"g{i}",
            )
        )
    return rows


def test_loop_applies_configured_feature_adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    catalog = ClassifierCatalog(_feature_config(tmp_path))  # type: ignore[arg-type]
    seen: list[str] = []
    cache = catalog.encoder_cache
    real_encode = cache.encode_items

    def spy(key: object, items: object) -> object:
        seen.extend(it.text for it in items)  # type: ignore[attr-defined]
        return real_encode(key, items)  # type: ignore[arg-type]

    monkeypatch.setattr(cache, "encode_items", spy)
    rows = _feature_rows()
    LoopPipeline(catalog, "ast_clf", heldout_fraction=0.25, seed=0).run(rows)
    assert seen, "loop encoded nothing"
    assert all("ast.path_kind=" in text for text in seen)


def test_heldout_evaluator_applies_feature_adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hybrid_classifier.features.adapter import DictSignalAdapter
    from hybrid_classifier.loop.evaluate import HeldoutEvaluator
    from hybrid_classifier.runtime.catalog import _build_encoder, _make_encoder_key

    catalog = ClassifierCatalog(_feature_config(tmp_path))  # type: ignore[arg-type]
    spec = catalog.config.classifiers["ast_clf"]
    key = _make_encoder_key(spec.encoder)
    catalog.encoder_cache.acquire(key, lambda: _build_encoder(spec.encoder))
    from hybrid_classifier.heads.prototype import PrototypeHead

    head = PrototypeHead()
    rows = _feature_rows()
    adapter = DictSignalAdapter(signal_keys=("path_kind",), include_text=True, signal_prefix="ast")
    adapted = [LabeledRow(item=it, labels=r.labels, group=r.group) for r, it in zip(rows, adapter.adapt_items([r.item for r in rows]))]
    head.fit(
        catalog.encoder_cache.encode_items(key, [r.item for r in adapted]),
        [list(r.labels) for r in adapted],
        spec.labels,
    )
    plain = HeldoutEvaluator(classifier="ast_clf", encoder_key=key, encoder_cache=catalog.encoder_cache, labels=spec.labels)
    with_adapter = HeldoutEvaluator(
        classifier="ast_clf",
        encoder_key=key,
        encoder_cache=catalog.encoder_cache,
        labels=spec.labels,
        feature_adapter=adapter,
    )
    a = plain.predict(head, spec.profiles, adapted, ("balanced",))
    b = with_adapter.predict(head, spec.profiles, rows, ("balanced",))
    assert [p.scores for p in a] == [p.scores for p in b]


def test_search_applies_configured_feature_adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hybrid_classifier.search.runner import ClassifierTrialEvaluator
    from hybrid_classifier.search.protocol import TrialSpec

    catalog = ClassifierCatalog(_feature_config(tmp_path))  # type: ignore[arg-type]
    spec_cfg = catalog.config.classifiers["ast_clf"]
    split = CurateStage(heldout_fraction=0.25, seed=0).run("ast_clf", _feature_rows())
    evaluator = ClassifierTrialEvaluator(classifier_cfg=spec_cfg, split=split, bootstrap_resamples=20)
    seen: list[str] = []
    cache = evaluator._encoder_cache
    real_encode = cache.encode_items

    def spy(key: object, items: object) -> object:
        seen.extend(it.text for it in items)  # type: ignore[attr-defined]
        return real_encode(key, items)  # type: ignore[arg-type]

    monkeypatch.setattr(cache, "encode_items", spy)
    result = evaluator.evaluate(
        TrialSpec(
            trial_id="t0",
            config_key="k0",
            rung=0,
            data_fraction=1.0,
            encoder={"type": "hash_projection"},
            head={"type": "linear_logistic"},
            profile="balanced",
            hyperparams={},
            seed=0,
        )
    )
    assert result.status == "ok", result.error
    assert seen and all("ast.path_kind=" in text for text in seen)


# ---------------------------------------------------------------- 3. search


def test_search_sentence_transformer_trial_gets_model_name(tmp_path: Path) -> None:
    from hybrid_classifier.search.runner import _build_encoder
    from hybrid_classifier.search.protocol import TrialSpec
    from hybrid_classifier.search.space_loader import default_search_space_for_classifier

    cfg = load_config_dict(
        {
            "runtime": {"artifact_dir": str(tmp_path / "a"), "state_dir": str(tmp_path / "s")},
            "classifiers": {
                "st_clf": {
                    "labels": ["x"],
                    "encoder": {
                        "type": "sentence_transformer",
                        "encoder_id": "bge-small-en-v1.5",
                        "model_name": "BAAI/bge-small-en-v1.5",
                        "dims": 384,
                    },
                }
            },
        }
    )
    cls_cfg = cfg.classifiers["st_clf"]
    space = default_search_space_for_classifier(cls_cfg)
    assert all(e.get("model_name") == "BAAI/bge-small-en-v1.5" for e in space.encoders)

    def spec_with(enc: dict) -> TrialSpec:
        return TrialSpec(
            trial_id="t",
            config_key="k",
            rung=0,
            data_fraction=1.0,
            encoder=enc,
            head={},
            profile="balanced",
            hyperparams={},
            seed=0,
        )

    enc = _build_encoder(spec_with(dict(space.encoders[0])), cls_cfg)
    assert enc.model_name == "BAAI/bge-small-en-v1.5"  # type: ignore[attr-defined]
    # A user search space that omits model_name falls back to the classifier config.
    enc2 = _build_encoder(spec_with({"type": "sentence_transformer", "encoder_id": "bge-small-en-v1.5"}), cls_cfg)
    assert enc2.model_name == "BAAI/bge-small-en-v1.5"  # type: ignore[attr-defined]


def _trial(trial_id: str, rung: int, micro: float, lo: float, hi: float) -> object:
    from hybrid_classifier.search.protocol import TrialResult
    from hybrid_classifier.search.stats import ConfidenceInterval

    return TrialResult(
        trial_id=trial_id,
        config_key=trial_id,
        env_id="env",
        host_class="workstation",
        rung=rung,
        data_fraction=1.0,
        status="ok",
        metrics={"micro_f1": micro, "latency_ms": 1.0, "gray_zone_rate": 0.1, "judge_cost": 0.001},
        ci={
            "micro_f1": ConfidenceInterval(
                metric="micro_f1", estimate=micro, lower=lo, upper=hi, confidence_level=0.95, n_items=10, resamples=50
            )
        },
        spec={"profile": "recall"},
    )


def test_promotion_gate_follows_operating_profile_preferred_error() -> None:
    from hybrid_classifier.search.stats import evaluate_promotion

    challenger = _trial("c", 0, 0.30, 0.25, 0.35)
    inc = _trial("i", 0, 0.40, 0.36, 0.44)
    precision = evaluate_promotion(challenger, inc, margin=0.0)  # type: ignore[arg-type]
    assert precision.preferred_error == "false_negative"
    assert precision.promote is False
    recall = evaluate_promotion(challenger, inc, margin=0.0, preferred_error="false_positive")  # type: ignore[arg-type]
    assert recall.preferred_error == "false_positive"
    # delta upper = 0.35 - 0.36 < 0 -> still rejected; a challenger whose upper bound clears margin promotes.
    close = _trial("c2", 0, 0.39, 0.30, 0.48)
    assert evaluate_promotion(close, inc, margin=0.0, preferred_error="false_positive").promote is True  # type: ignore[arg-type]
    assert evaluate_promotion(close, inc, margin=0.0).promote is False  # type: ignore[arg-type]
    balanced = evaluate_promotion(close, inc, margin=0.0, preferred_error="equal")  # type: ignore[arg-type]
    assert balanced.preferred_error == "equal"
    assert balanced.promote is False


class _CannedEvaluator:
    def __init__(self, results: dict, classifier_cfg: object) -> None:
        self.results = results
        self.classifier_cfg = classifier_cfg

    def evaluate(self, spec: object) -> object:
        return self.results[spec.trial_id]  # type: ignore[attr-defined]


def test_halving_promotion_delta_matches_reported_best_trial(tmp_path: Path) -> None:
    from hybrid_classifier.search.protocol import SearchSpace, TrialSpec
    from hybrid_classifier.search.runner import ParallelSearchRunner

    cfg = _feature_config(tmp_path, default_profile="recall")
    cls_cfg = cfg.classifiers["ast_clf"]  # type: ignore[attr-defined]
    assert cls_cfg.profiles["recall"].preferred_error == "false_positive"

    def mk(tid: str, rung: int) -> TrialSpec:
        return TrialSpec(
            trial_id=tid, config_key=tid, rung=rung, data_fraction=1.0,
            encoder={}, head={}, profile="recall", hyperparams={}, seed=0,
        )

    class _Strategy:
        name = "halving"

        def plan(self, space: object, *, max_trials: int, seed: int) -> list:
            return [mk("sh-r0-t000", 0), mk("sh-r0-t001", 0)]

        def next_rung(self, space: object, previous: list, *, seed: int) -> list:
            if max(r.rung for r in previous) == 0:
                return [mk("sh-r1-t000", 1)]
            return []

    results = {
        "sh-r0-t000": _trial("sh-r0-t000", 0, 0.30, 0.25, 0.35),
        "sh-r0-t001": _trial("sh-r0-t001", 0, 0.3371, 0.30, 0.37),
        "sh-r1-t000": _trial("sh-r1-t000", 1, 0.3138, 0.28, 0.34),
    }
    space = SearchSpace(classifier="ast_clf", encoders=({},), heads=({},), profiles=("recall",))
    runner = ParallelSearchRunner(evaluator=_CannedEvaluator(results, cls_cfg), max_workers=1)
    report = runner.run(space, _Strategy(), max_trials=2, seed=0)  # type: ignore[arg-type]
    assert report.promotion is not None
    assert report.promotion.challenger_id == "sh-r0-t001"
    assert round(report.promotion.delta_estimate, 4) == 0.3371
    assert report.promotion.preferred_error == "false_positive"


def test_search_cli_resource_snapshot_probes_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hybrid_classifier.monitor import system_monitor
    from hybrid_classifier.search import runner as runner_mod

    probes: list[bool] = []

    def fake_probe() -> tuple[float, float, float]:
        probes.append(True)
        return 42.0, 1024.0, 8192.0

    monkeypatch.setitem(runner_mod.SystemResourceMonitor._collect.__globals__, "_probe_gpu", fake_probe)
    captured: dict = {}
    real_eval = runner_mod.ClassifierTrialEvaluator.__init__
    real_runner = runner_mod.ParallelSearchRunner.__init__

    def eval_init(self: object, **kw: object) -> None:
        captured["eval_probe"] = kw.get("probe_gpu")
        real_eval(self, **kw)  # type: ignore[arg-type]

    def runner_init(self: object, **kw: object) -> None:
        captured["runner_probe"] = kw.get("probe_gpu")
        real_runner(self, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(runner_mod.ClassifierTrialEvaluator, "__init__", eval_init)
    monkeypatch.setattr(runner_mod.ParallelSearchRunner, "__init__", runner_init)

    cfg_path = tmp_path / "hc.toml"
    cfg_path.write_text(
        "[runtime]\n"
        f'artifact_dir = "{(tmp_path / "a").as_posix()}"\n'
        f'state_dir = "{(tmp_path / "s").as_posix()}"\n\n'
        "[classifiers.demo]\n"
        'labels = ["layer.api", "layer.ui"]\n',
        encoding="utf-8",
    )
    data = tmp_path / "rows.jsonl"
    rows = []
    for i in range(24):
        label = "layer.api" if i % 2 == 0 else "layer.ui"
        text = "rest http endpoint handler" if i % 2 == 0 else "button modal css render"
        rows.append({"id": f"i{i}", "text": f"{text} {i}", "labels": [label], "group": f"g{i}"})
    data.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    from hybrid_classifier.cli.main import main

    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = main(["search", "--config", str(cfg_path), "--classifier", "demo", "--input", str(data), "--trials", "2", "--json"])
    assert code == 0
    assert captured == {"eval_probe": True, "runner_probe": True}
    snap = json.loads(buf.getvalue())["resource_snapshot"]
    assert snap["gpu_util_percent"] == 42.0
    assert snap["ram_total_mb"] > 0
    assert probes


# ---------------------------------------------------------------- 4. judge


class _FixedHead:
    name = "fixed"

    def __init__(self, scores: dict[str, float]) -> None:
        self._scores = scores

    def predict_scores(self, features: object) -> list[dict[str, float]]:
        return [dict(self._scores) for _ in features]  # type: ignore[attr-defined]


class _StubEncoder:
    encoder_id = "stub"
    revision = "1"
    device = "cpu"
    dtype = "float32"
    dims = 4

    def preload(self) -> None:
        pass

    def encode_texts(self, texts: object) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]  # type: ignore[attr-defined]


class _Judge:
    judge_id = "rec"

    def __init__(self) -> None:
        self.requests: list[JudgeRequest] = []

    def judge(self, requests: object) -> list[JudgeVerdict]:
        self.requests.extend(requests)  # type: ignore[arg-type]
        return [
            JudgeVerdict(item_id=r.item_id, accepted_labels=("cat.alpha",), rejected_labels=(), judge_id=self.judge_id)
            for r in requests  # type: ignore[attr-defined]
        ]


def _scorer(scores: dict[str, float], judge: _Judge, default_profile: str) -> SinglePassScorer:
    enc = _StubEncoder()
    cache = EncoderCache()
    key = (enc.encoder_id, enc.revision, enc.device, enc.dtype)
    cache.acquire(key, lambda: enc)  # type: ignore[arg-type, return-value]
    profiles = {
        "recall": OperatingProfile(name="recall", preset="recall", default_band=ThresholdBand(low=0.30, high=0.60)),
        "balanced": OperatingProfile(name="balanced", preset="balanced", default_band=ThresholdBand(low=0.40, high=0.70)),
        # precision band starts above the score, so precision is gray? use a band that makes it gray always
        "precision": OperatingProfile(name="precision", preset="precision", default_band=ThresholdBand(low=0.10, high=0.95)),
    }
    return SinglePassScorer(
        classifier="demo",
        encoder_key=key,
        encoder_cache=cache,
        head=_FixedHead(scores),  # type: ignore[arg-type]
        profiles=profiles,
        default_profile=default_profile,
        judge=judge,  # type: ignore[arg-type]
        budget=JudgeBudget(max_calls_per_run=10),
        escalation_mode="sync",
    )


def test_judge_escalation_uses_active_operating_profile_only() -> None:
    # 0.75: recall [0.30, 0.60] accepts confidently; precision [0.10, 0.95] is gray.
    judge = _Judge()
    scorer = _scorer({"cat.alpha": 0.75, "cat.beta": 0.05}, judge, "recall")
    preds = scorer.score_items(
        [Item(id="a", text="confident under recall")],
        profiles=("recall", "balanced", "precision"),
    )
    assert judge.requests == []
    assert preds[0].escalations == ()

    # requesting only the precision profile makes it the active operating profile.
    judge2 = _Judge()
    scorer2 = _scorer({"cat.alpha": 0.75, "cat.beta": 0.05}, judge2, "recall")
    scorer2.score_items([Item(id="a", text="x")], profiles=("precision",))
    assert len(judge2.requests) == 1
    assert judge2.requests[0].profiles == ("precision",)

    # When the operating profile itself is gray, the item escalates once.
    judge3 = _Judge()
    scorer3 = _scorer({"cat.alpha": 0.45, "cat.beta": 0.05}, judge3, "recall")
    scorer3.score_items([Item(id="a", text="x")], profiles=("recall", "balanced", "precision"))
    assert len(judge3.requests) == 1
    assert judge3.requests[0].profiles == ("recall",)
