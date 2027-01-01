"""Regression tests for 0.1.3 loop fixes: L-BFGS, OOF calibration, full-label curation, per-cycle budget, compact prompts."""

from __future__ import annotations

from pathlib import Path
import time

from hybrid_classifier.calibration import BandCalibrator, compute_oof_scores, group_kfold_indices
from hybrid_classifier.config import BUILTIN_PRESETS, load_config_dict
from hybrid_classifier.encoders import HashProjectionEncoder
from hybrid_classifier.heads.linear_logistic import LinearLogisticHead, _fit_label_python_lbfgs
from hybrid_classifier.judges.base import DispatchResult, ManagedJudgeBase
from hybrid_classifier.judges.openai_compatible import OpenAICompatibleJudge, build_judge_prompt
from hybrid_classifier.loop import (
    CalibrateStage,
    LabeledRow,
    LinearLogisticTrainer,
    curate_judged_rows,
    mine_gray_items,
)
from hybrid_classifier.models import Item, JudgeRequest, JudgeVerdict, OperatingProfile, ThresholdBand
from hybrid_classifier.runtime import ClassifierCatalog
from hybrid_classifier.runtime.encoder_cache import EncoderCache


class _FullOracleJudge(ManagedJudgeBase):
    """Test judge that answers gold labels restricted to request.candidate_labels."""

    judge_id = "test_full_oracle"
    cost_bearing = True

    def __init__(self, gold_by_id: dict[str, tuple[str, ...]]) -> None:
        self.gold_by_id = gold_by_id
        self.requests: list[JudgeRequest] = []

    def _send_one(self, request: JudgeRequest) -> DispatchResult:
        self.requests.append(request)
        gold = set(self.gold_by_id[request.item_id])
        accepted = tuple(c for c in request.candidate_labels if c in gold)
        rejected = tuple(c for c in request.candidate_labels if c not in gold)
        verdict = JudgeVerdict(
            item_id=request.item_id,
            accepted_labels=accepted,
            rejected_labels=rejected,
            judge_id=self.judge_id,
            confidence=1.0,
        )
        return DispatchResult(verdicts=(verdict,), actual_tokens=40, tokens_known=True)


def test_lbfgs_converges_fast_and_handles_degenerate_labels(tmp_path: Path) -> None:
    enc = HashProjectionEncoder(dims=64)
    texts = [
        "http router rest endpoint json api",
        "fastapi controller api route handler",
        "graphql schema api resolver response",
        "react button widget dom component ui",
        "css stylesheet layout modal screen ui",
        "dropdown menu frontend view page ui",
    ]
    labels = [["api"], ["api"], ["api"], ["ui"], ["ui"], ["ui"]]
    vecs = enc.encode_texts(texts)

    t0 = time.perf_counter()
    head = LinearLogisticHead(l2=0.01)
    head.fit(vecs, labels, ["api", "ui", "never_seen", "always_seen"])
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0

    scores = head.predict_scores(vecs)
    # Converged L-BFGS separates training classes cleanly (not stuck near 0.5).
    assert scores[0]["api"] > 0.75
    assert scores[0]["ui"] < 0.25
    assert scores[3]["ui"] > 0.75
    assert scores[3]["api"] < 0.25
    # Unseen label gets near-zero probability.
    assert scores[0]["never_seen"] < 0.01

    # Round-trip head.json format remains backward-compatible.
    head.save(tmp_path)
    loaded = LinearLogisticHead.load(tmp_path)
    reloaded_scores = loaded.predict_scores(vecs)
    assert abs(reloaded_scores[0]["api"] - scores[0]["api"]) < 1e-9

    # Pure-Python L-BFGS fallback also converges cleanly.
    py_w, py_b = _fit_label_python_lbfgs(
        vecs, [1.0, 1.0, 1.0, 0.0, 0.0, 0.0], 1.0, 1.0, 0.01, 200, 1e-5
    )
    assert len(py_w) == 64
    assert isinstance(py_b, float)


def test_group_kfold_disjoint_and_oof_calibration_avoids_insample_overfit() -> None:
    groups = [f"repo-{i // 2}" for i in range(10)]
    folds = group_kfold_indices(groups, n_splits=5, seed=0)
    assert len(folds) == 5
    for tr, va in folds:
        tr_groups = {groups[i] for i in tr}
        va_groups = {groups[i] for i in va}
        assert tr_groups.isdisjoint(va_groups)

    # High-dimensional features with 12 rows across 6 groups: in-sample scores
    # are near 1.0/0.0, while OOF scores reflect true generalization.
    enc = HashProjectionEncoder(dims=128)
    rows: list[LabeledRow] = []
    for g in range(6):
        rows.append(
            LabeledRow(
                item=Item(id=f"api-{g}", text=f"http rest api route handler token_{g}"),
                labels=("api",),
                group=f"repo-{g}",
            )
        )
        rows.append(
            LabeledRow(
                item=Item(id=f"ui-{g}", text=f"react css widget modal view item_{g}"),
                labels=("ui",),
                group=f"repo-{g}",
            )
        )
    cache = EncoderCache()
    key = (enc.encoder_id, enc.revision, enc.device, enc.dtype)
    cache.acquire(key, lambda: enc)
    trainer = LinearLogisticTrainer(l2=0.01)
    vecs = cache.encode_items(key, [r.item for r in rows])
    head = trainer.fit(vecs, [list(r.labels) for r in rows], ["api", "ui"])

    profiles = {
        "recall": OperatingProfile(
            name="recall",
            preset="recall",
            default_band=BUILTIN_PRESETS["recall"].default_band,
        ),
    }
    stage = CalibrateStage(
        encoder_key=key,
        encoder_cache=cache,
        trainer=trainer,
        labels=("api", "ui"),
        n_folds=5,
        seed=0,
    )
    tuned, report = stage.run(head, profiles, rows)
    assert report["recall"].calibration_mode == "oof"
    assert report["recall"].oof_folds == 5
    assert tuned["recall"].default_band.source == "calibrated:oof:recall"

    # Tiny dataset (<4 rows) falls back safely to in-sample calibration.
    tiny_tuned, tiny_report = stage.run(head, profiles, rows[:2])
    assert tiny_report["recall"].calibration_mode == "in_sample"
    assert tiny_report["recall"].oof_folds == 0
    assert tiny_tuned["recall"].default_band.source == "calibrated:recall"


def test_full_label_curation_and_per_cycle_budget_window(tmp_path: Path) -> None:
    cfg = load_config_dict(
        {
            "runtime": {
                "artifact_dir": str(tmp_path / "artifacts"),
                "state_dir": str(tmp_path / "state"),
            },
            "classifiers": {
                "demo": {
                    "labels": ["a", "b", "c"],
                    "default_profile": "recall",
                    "active_profiles": ["recall", "balanced"],
                    "encoder": {"type": "hash_projection", "dims": 32},
                    "profiles": {
                        "recall": {"preset": "recall", "low": 0.05, "high": 0.95},
                        "balanced": {"preset": "balanced", "low": 0.05, "high": 0.95},
                    },
                    "judge": {
                        "adapter": "noop",
                        "mode": "sync",
                        "max_calls_per_run": 2,
                        "budget_window": "cycle",
                        "candidate_scope": "gray",
                        "include_local_scores": False,
                        "local_scores_top_k": 2,
                    },
                }
            },
        }
    )
    assert cfg.classifiers["demo"].judge.budget_window == "cycle"
    assert cfg.classifiers["demo"].judge.include_local_scores is False
    assert cfg.classifiers["demo"].judge.local_scores_top_k == 2

    catalog = ClassifierCatalog(cfg)
    seed_items = [
        Item(id="s1", text="alpha alpha"),
        Item(id="s2", text="beta beta"),
        Item(id="s3", text="gamma gamma"),
    ]
    catalog.train("demo", seed_items, [["a"], ["b"], ["c"]])

    # Pool has 3 items per cycle, cap is 2 calls per cycle.
    gold = {
        "p1": ("a", "b", "c"),
        "p2": ("a", "c"),
        "p3": ("b",),
        "p4": ("a", "b"),
        "p5": ("c",),
        "p6": ("a",),
    }
    oracle = _FullOracleJudge(gold)
    catalog.set_judge("demo", oracle)

    pool1 = [
        LabeledRow(item=Item(id=k, text=f"text {k}"), labels=(), group="g1")
        for k in ("p1", "p2", "p3")
    ]
    pool2 = [
        LabeledRow(item=Item(id=k, text=f"text {k}"), labels=(), group="g2")
        for k in ("p4", "p5", "p6")
    ]

    curated1, _ = mine_gray_items(catalog, "demo", pool1, cycle_id="1")
    curated2, _ = mine_gray_items(catalog, "demo", pool2, cycle_id="2")

    # Per-cycle budget: Cycle 1 gets 2 calls AND Cycle 2 gets its own 2 calls (4 total).
    assert len(curated1) == 2
    assert len(curated2) == 2
    assert len(oracle.requests) == 4
    # Full-label curation: every escalated request received all 3 labels as candidates,
    # and every curated row matches the full multi-label gold set exactly.
    for req in oracle.requests:
        assert req.candidate_labels == ("a", "b", "c")
    for row in curated1 + curated2:
        assert set(row.labels) == set(gold[row.item.id])


def test_shared_loop_budget_window_still_supported(tmp_path: Path) -> None:
    cfg = load_config_dict(
        {
            "runtime": {
                "artifact_dir": str(tmp_path / "artifacts"),
                "state_dir": str(tmp_path / "state"),
            },
            "classifiers": {
                "demo": {
                    "labels": ["a", "b"],
                    "default_profile": "recall",
                    "active_profiles": ["recall"],
                    "encoder": {"type": "hash_projection", "dims": 16},
                    "profiles": {
                        "recall": {"preset": "recall", "low": 0.05, "high": 0.95},
                    },
                    "judge": {
                        "adapter": "noop",
                        "mode": "sync",
                        "max_calls_per_run": 2,
                        "budget_window": "loop",
                    },
                }
            },
        }
    )
    catalog = ClassifierCatalog(cfg)
    catalog.train("demo", [Item(id="s1", text="a"), Item(id="s2", text="b")], [["a"], ["b"]])
    gold = {"p1": ("a",), "p2": ("b",), "p3": ("a",), "p4": ("b",)}
    oracle = _FullOracleJudge(gold)
    catalog.set_judge("demo", oracle)

    pool1 = [LabeledRow(item=Item(id="p1", text="x1"), labels=()), LabeledRow(item=Item(id="p2", text="x2"), labels=())]
    pool2 = [LabeledRow(item=Item(id="p3", text="x3"), labels=()), LabeledRow(item=Item(id="p4", text="x4"), labels=())]
    curated1, _ = mine_gray_items(catalog, "demo", pool1, cycle_id="1")
    curated2, _ = mine_gray_items(catalog, "demo", pool2, cycle_id="2")
    assert len(curated1) == 2
    assert len(curated2) == 0


def test_judge_prompt_omits_local_scores_by_default_and_supports_top_k() -> None:
    scores = {f"label.{i:02d}": round(i / 60.0, 6) for i in range(60)}
    req = JudgeRequest(
        classifier="rco_concepts",
        item_id="item-1",
        text="def handle_http_request(): pass",
        candidate_labels=("label.59", "label.58"),
        scores=scores,
        profiles=("recall",),
    )

    judge_default = OpenAICompatibleJudge("http://localhost/v1/chat/completions", "test-model")
    p_default = judge_default.build_prompt(req)
    assert "Local scores:" not in p_default
    assert "Candidate labels: ['label.59', 'label.58']" in p_default

    judge_full = OpenAICompatibleJudge(
        "http://localhost/v1/chat/completions",
        "test-model",
        include_local_scores=True,
    )
    p_full = judge_full.build_prompt(req)
    assert "Local scores:" in p_full
    assert len(p_default) < len(p_full) // 2

    p_topk = build_judge_prompt(req, include_local_scores=True, local_scores_top_k=3)
    assert "Local scores:" in p_topk
    assert "label.59" in p_topk
    assert "label.00" not in p_topk


def _cycle_budget_catalog(tmp_path: Path, oracle: _FullOracleJudge) -> ClassifierCatalog:
    cfg = load_config_dict(
        {
            "runtime": {
                "artifact_dir": str(tmp_path / "artifacts"),
                "state_dir": str(tmp_path / "state"),
            },
            "classifiers": {
                "demo": {
                    "labels": ["a", "b", "c"],
                    "default_profile": "recall",
                    "active_profiles": ["recall"],
                    "encoder": {"type": "hash_projection", "dims": 32},
                    "profiles": {
                        "recall": {"preset": "recall", "low": 0.05, "high": 0.95},
                    },
                    "judge": {
                        "adapter": "noop",
                        "mode": "sync",
                        "max_calls_per_run": 2,
                        "budget_window": "cycle",
                    },
                }
            },
        }
    )
    catalog = ClassifierCatalog(cfg)
    catalog.train(
        "demo",
        [Item(id="s1", text="alpha alpha"), Item(id="s2", text="beta beta"), Item(id="s3", text="gamma gamma")],
        [["a"], ["b"], ["c"]],
    )
    catalog.set_judge("demo", oracle)
    return catalog


def _budget_windows(tmp_path: Path) -> list[str]:
    import sqlite3

    db = tmp_path / "state" / "demo" / "judge_budget.sqlite3"
    con = sqlite3.connect(db)
    try:
        rows = con.execute("SELECT DISTINCT window_id FROM reservations").fetchall()
    finally:
        con.close()
    return sorted(str(r[0]) for r in rows)


def test_catalog_predict_without_cycle_id_shares_default_cycle_budget(tmp_path: Path) -> None:
    gold = {f"p{i}": ("a",) for i in range(1, 7)}
    oracle = _FullOracleJudge(gold)
    catalog = _cycle_budget_catalog(tmp_path, oracle)

    # Cap is 2 calls per cycle. Three separate predict calls with no cycle named
    # must share one stable default cycle window, so the third call is refused.
    for i in range(1, 4):
        catalog.predict("demo", [Item(id=f"p{i}", text=f"text p{i}")])
    assert len(oracle.requests) == 2
    assert _budget_windows(tmp_path) == ["cycle:default"]


def test_mine_gray_items_without_cycle_id_shares_default_cycle_budget(tmp_path: Path) -> None:
    gold = {f"p{i}": ("a",) for i in range(1, 7)}
    oracle = _FullOracleJudge(gold)
    catalog = _cycle_budget_catalog(tmp_path, oracle)

    pool1 = [LabeledRow(item=Item(id="p1", text="x1"), labels=()), LabeledRow(item=Item(id="p2", text="x2"), labels=())]
    pool2 = [LabeledRow(item=Item(id="p3", text="x3"), labels=()), LabeledRow(item=Item(id="p4", text="x4"), labels=())]
    curated1, _ = mine_gray_items(catalog, "demo", pool1)
    curated2, _ = mine_gray_items(catalog, "demo", pool2)
    assert len(curated1) == 2
    assert len(curated2) == 0
    assert _budget_windows(tmp_path) == ["cycle:default"]


def test_explicit_cycle_ids_keep_separate_cycle_budgets(tmp_path: Path) -> None:
    gold = {f"p{i}": ("a",) for i in range(1, 9)}
    oracle = _FullOracleJudge(gold)
    catalog = _cycle_budget_catalog(tmp_path, oracle)

    # Unnamed calls exhaust the default cycle window.
    for i in (1, 2, 3):
        catalog.predict("demo", [Item(id=f"p{i}", text=f"text p{i}")])
    assert len(oracle.requests) == 2

    # Explicit distinct cycle ids each get a fresh per-cycle budget of 2 calls.
    for cycle in ("1", "2"):
        for i in (4, 5, 6):
            catalog.predict(
                "demo",
                [Item(id=f"p{i}", text=f"text p{i}")],
                budget_window=f"cycle:{cycle}",
            )
    assert len(oracle.requests) == 6
    assert _budget_windows(tmp_path) == ["cycle:1", "cycle:2", "cycle:default"]

    # The loop path with explicit cycle ids still isolates cycles.
    pool = [LabeledRow(item=Item(id="p7", text="x7"), labels=()), LabeledRow(item=Item(id="p8", text="x8"), labels=())]
    curated3, _ = mine_gray_items(catalog, "demo", pool, cycle_id="3")
    assert len(curated3) == 2
    assert "cycle:3" in _budget_windows(tmp_path)


def _band_source_catalog(tmp_path: Path) -> tuple[ClassifierCatalog, list[Item], list[list[str]]]:
    cfg = load_config_dict(
        {
            "runtime": {
                "artifact_dir": str(tmp_path / "artifacts"),
                "state_dir": str(tmp_path / "state"),
            },
            "classifiers": {
                "demo": {
                    "labels": ["api", "ui"],
                    "default_profile": "recall",
                    "active_profiles": ["recall"],
                    "encoder": {"type": "hash_projection", "dims": 128},
                    "profiles": {"recall": {"preset": "recall"}},
                }
            },
        }
    )
    items: list[Item] = []
    gold: list[list[str]] = []
    for g in range(6):
        items.append(
            Item(
                id=f"api-{g}",
                text=f"http rest api route handler token_{g}",
                metadata={"group": f"repo-{g}"},
            )
        )
        items.append(
            Item(
                id=f"ui-{g}",
                text=f"react css widget modal view item_{g}",
                metadata={"group": f"repo-{g}"},
            )
        )
        gold.extend([["api"], ["ui"]])
    return ClassifierCatalog(cfg), items, gold


def test_catalog_train_band_source_matches_loop_calibration_mode(tmp_path: Path) -> None:
    catalog, items, gold = _band_source_catalog(tmp_path)
    rows = [
        LabeledRow(item=it, labels=tuple(lbl), group=str(it.metadata["group"]))
        for it, lbl in zip(items, gold)
    ]
    profiles = {
        "recall": OperatingProfile(
            name="recall",
            preset="recall",
            default_band=BUILTIN_PRESETS["recall"].default_band,
        ),
    }
    enc = HashProjectionEncoder(dims=128)
    key = (enc.encoder_id, enc.revision, enc.device, enc.dtype)
    cache = EncoderCache()
    cache.acquire(key, lambda: enc)
    trainer = LinearLogisticTrainer(l2=0.01)
    stage = CalibrateStage(
        encoder_key=key,
        encoder_cache=cache,
        trainer=trainer,
        labels=("api", "ui"),
        n_folds=5,
        seed=0,
    )

    # OOF-capable data: both paths label the band as out-of-fold calibrated.
    catalog.train("demo", items, gold, calibrate_bands=True)
    train_source = catalog.load("demo").profiles["recall"].default_band.source
    vecs = cache.encode_items(key, [r.item for r in rows])
    head = trainer.fit(vecs, [list(r.labels) for r in rows], ["api", "ui"])
    tuned, report = stage.run(head, profiles, rows)
    assert report["recall"].calibration_mode == "oof"
    assert train_source == tuned["recall"].default_band.source == "calibrated:oof:recall"

    # Tiny data falls back to in-sample calibration on both paths.
    catalog.train("demo", items[:2], gold[:2], calibrate_bands=True)
    tiny_train_source = catalog.load("demo").profiles["recall"].default_band.source
    tiny_head = trainer.fit(
        cache.encode_items(key, [r.item for r in rows[:2]]),
        [list(r.labels) for r in rows[:2]],
        ["api", "ui"],
    )
    tiny_tuned, tiny_report = stage.run(tiny_head, profiles, rows[:2])
    assert tiny_report["recall"].calibration_mode == "in_sample"
    assert tiny_train_source == tiny_tuned["recall"].default_band.source == "calibrated:recall"
