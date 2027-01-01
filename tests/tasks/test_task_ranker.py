"""ranker (router) task type: training, ranking, margin gray zone, presets, save/load, dispatch."""

from __future__ import annotations

import json
from pathlib import Path
import random
import threading

from hybrid_classifier.config import load_config, load_config_dict
from hybrid_classifier.daemon import DaemonClient, build_server
from hybrid_classifier.models import Item, JudgeVerdict
from hybrid_classifier.runtime import ClassifierCatalog
from hybrid_classifier.tasks import default_registry, strategy_for
from hybrid_classifier.tasks.ranker_task import (
    RankerPrediction,
    margin_of,
    normalize_scores,
    rank_scores,
)

ROUTES = ["route.billing", "route.shipping", "route.account", "route.tech"]
WORDS = {
    "route.billing": "invoice payment refund charge billing",
    "route.shipping": "delivery package tracking shipment shipping",
    "route.account": "password login profile account username",
    "route.tech": "crash error bug install update tech",
}


def _config(tmp_path: Path, *, task: str = "ranker", judge_mode: str = "off") -> Path:
    profiles = "\n".join(
        f'[classifiers.router.profiles.{p}]\npreset = "{p}"\n' for p in ("recall", "balanced", "precision")
    )
    text = f"""
[runtime]
artifact_dir = "{(tmp_path / "artifacts").as_posix()}"
state_dir = "{(tmp_path / "state").as_posix()}"

[classifiers.router]
task = "{task}"
labels = {json.dumps(ROUTES)}
default_profile = "balanced"
active_profiles = ["recall", "balanced", "precision"]

[classifiers.router.encoder]
type = "hash_projection"
dims = 128

[classifiers.router.head]
epochs = 60

[classifiers.router.judge]
mode = "{judge_mode}"

{profiles}
"""
    path = tmp_path / "hc.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _rows(n: int, seed: int, *, ambiguous: int = 0):
    rng = random.Random(seed)
    items: list[Item] = []
    gold: list[tuple[str, ...]] = []
    for i in range(n):
        label = ROUTES[i % len(ROUTES)]
        words = WORDS[label].split()
        tokens = rng.sample(words, 3) + [f"tok{rng.randrange(7)}"]
        items.append(Item(id=f"r{seed}-{i}", text=" ".join(tokens), metadata={"group": f"g{i % 11}"}))
        gold.append((label,))
    for j in range(ambiguous):
        a, b = ROUTES[j % 4], ROUTES[(j + 1) % 4]
        tokens = WORDS[a].split()[:2] + WORDS[b].split()[:2]
        items.append(Item(id=f"amb{seed}-{j}", text=" ".join(tokens), metadata={"group": f"g{j % 11}"}))
        gold.append((a,))
    return items, gold


class _RouteJudge:
    judge_id = "route-stub"

    def __init__(self, route: str) -> None:
        self.route = route
        self.calls = 0
        self.requests = []

    def judge(self, requests):
        self.calls += len(requests)
        self.requests.extend(requests)
        return [
            JudgeVerdict(
                item_id=r.item_id,
                accepted_labels=(self.route,),
                rejected_labels=(),
                judge_id=self.judge_id,
            )
            for r in requests
        ]


def _trained(tmp_path: Path, *, task: str = "ranker", judge_mode: str = "off", calibrate: bool = False):
    cfg = load_config(_config(tmp_path, task=task, judge_mode=judge_mode))
    catalog = ClassifierCatalog(cfg)
    items, gold = _rows(120, 1, ambiguous=12)
    version = catalog.train("router", items, gold, calibrate_bands=calibrate)
    return catalog, version


def test_registry_resolves_ranker_and_router_alias() -> None:
    registry = default_registry()
    assert "ranker" in registry.names()
    assert registry.get("router").name == "ranker"
    assert strategy_for("router") is strategy_for("ranker")
    assert strategy_for("ranker").uses_numeric_target() is False


def test_ranking_helpers_normalize_and_margin() -> None:
    norm = normalize_scores({"a": 0.9, "b": 0.5, "c": 0.1}, ["a", "b", "c"])
    assert abs(sum(norm.values()) - 1.0) < 1e-9
    ranked = rank_scores(norm)
    assert [lbl for lbl, _ in ranked] == ["a", "b", "c"]
    assert abs(margin_of(ranked) - (ranked[0][1] - ranked[1][1])) < 1e-12


def test_train_predict_ranks_routes_and_reports_margin(tmp_path: Path) -> None:
    catalog, version = _trained(tmp_path)
    assert version.startswith("v")
    items = [Item(id=f"q{i}", text=WORDS[r]) for i, r in enumerate(ROUTES)]
    preds = catalog.predict("router", items, profiles=["recall", "balanced", "precision"], allow_judge=False)
    assert len(preds) == 4
    for pred, route in zip(preds, ROUTES):
        assert isinstance(pred, RankerPrediction)
        assert pred.task == "ranker"
        assert pred.artifact_version == version
        labels = [lbl for lbl, _ in pred.ranked]
        assert sorted(labels) == sorted(ROUTES)
        scores = [s for _, s in pred.ranked]
        assert scores == sorted(scores, reverse=True)
        assert abs(sum(pred.scores.values()) - 1.0) < 1e-9
        assert pred.ranked[0][0] == route
        assert pred.margin >= 0.0
        for p_name, dec in pred.by_profile.items():
            assert dec.route == route
            assert dec.accepted_labels == (route,)
            assert dec.gray is False
            assert 1 <= len(dec.top_k) <= len(ROUTES)


def test_presets_order_margin_thresholds_and_top_k(tmp_path: Path) -> None:
    catalog, _ = _trained(tmp_path)
    items, _ = _rows(40, 3, ambiguous=20)
    preds = catalog.predict("router", items, profiles=["recall", "balanced", "precision"], allow_judge=False)
    gray = {"recall": 0, "balanced": 0, "precision": 0}
    for pred in preds:
        r, b, p = (pred.by_profile[k] for k in ("recall", "balanced", "precision"))
        assert p.margin_threshold >= b.margin_threshold >= r.margin_threshold
        assert len(r.top_k) >= len(b.top_k) >= len(p.top_k)
        assert len(r.top_k) == len(ROUTES) or len(r.top_k) == 5
        assert len(p.top_k) == 1
        for name, dec in (("recall", r), ("balanced", b), ("precision", p)):
            assert dec.gray == (pred.margin < dec.margin_threshold)
            gray[name] += int(dec.gray)
            if dec.gray:
                expected = {"recall": "fallback:accept", "balanced": "fallback:undecided", "precision": "fallback:reject"}[name]
                assert dec.source == expected
                if name == "recall":
                    assert dec.route == pred.ranked[0][0]
                else:
                    assert dec.route is None
    assert gray["precision"] >= gray["balanced"] >= gray["recall"]
    assert gray["precision"] > 0


def test_margin_gray_zone_escalates_to_judge_once_per_item(tmp_path: Path) -> None:
    catalog, _ = _trained(tmp_path, judge_mode="sync")
    judge = _RouteJudge("route.tech")
    catalog.set_judge("router", judge)
    items, _ = _rows(40, 3, ambiguous=20)
    profiles = ["recall", "balanced", "precision"]
    preds = catalog.predict("router", items, profiles=profiles)
    gray_items = [p for p in preds if any(d.gray for d in p.by_profile.values())]
    assert gray_items
    assert judge.calls == len(gray_items)
    for pred in gray_items:
        assert pred.escalation_status == "judged"
        for dec in pred.by_profile.values():
            if dec.gray:
                assert dec.escalated is True
                assert dec.source == "judge"
                assert dec.route == "route.tech"
            else:
                assert dec.source == "local"
    for req in judge.requests:
        assert set(req.candidate_labels) <= set(ROUTES)
    local = catalog.predict("router", items, profiles=profiles, allow_judge=False)
    assert judge.calls == len(gray_items)
    assert all(p.escalation_status in (None, "unescalated:judge_off") for p in local)


def test_oof_calibration_marks_thresholds_and_persists(tmp_path: Path) -> None:
    catalog, version = _trained(tmp_path, calibrate=True)
    handle = catalog.load("router")
    _, _, profiles = handle.artifacts.load_version_verified(version)
    for prof in profiles.values():
        assert prof.default_band.source.startswith("ranker:")
        assert prof.default_band.high == 1.0
    assert profiles["precision"].default_band.low >= profiles["recall"].default_band.low
    (tmp_path / "plain").mkdir()
    plain, plain_version = _trained(tmp_path / "plain", calibrate=False)
    _, _, plain_profiles = plain.load("router").artifacts.load_version_verified(plain_version)
    assert plain_profiles["precision"].default_band.source == "ranker:preset"
    assert plain_profiles["precision"].default_band.low == 0.30


def test_evaluate_reports_top1_mrr_and_topk_recall(tmp_path: Path) -> None:
    catalog, _ = _trained(tmp_path)
    items, gold = _rows(60, 9, ambiguous=6)
    metrics = catalog.evaluate("router", items, gold)
    assert set(metrics) == {"recall", "balanced", "precision"}
    for m in metrics.values():
        assert m.top1_accuracy > 0.7
        assert 0.0 <= m.top1_accuracy <= m.mrr <= 1.0
        assert m.topk_recall >= m.top1_accuracy
        assert m.items == len(items)
        assert "top1_accuracy" in m.to_dict()
    assert metrics["recall"].topk_recall >= metrics["precision"].topk_recall
    assert metrics["recall"].top_k >= metrics["precision"].top_k


def test_save_load_round_trip_in_fresh_catalog(tmp_path: Path) -> None:
    catalog, version = _trained(tmp_path)
    items = [Item(id=f"q{i}", text=WORDS[r]) for i, r in enumerate(ROUTES)]
    before = catalog.predict("router", items, profiles=["balanced"], allow_judge=False)
    fresh = ClassifierCatalog(load_config(tmp_path / "hc.toml"))
    after = fresh.predict("router", items, profiles=["balanced"], allow_judge=False)
    for a, b in zip(before, after):
        assert a.artifact_version == b.artifact_version == version
        assert a.ranked == b.ranked
        assert a.by_profile["balanced"].route == b.by_profile["balanced"].route


def test_router_alias_config_dispatches_to_ranker(tmp_path: Path) -> None:
    catalog, _ = _trained(tmp_path, task="router")
    assert isinstance(catalog.load("router"), strategy_for("router").load_handle.__globals__["RankerHandle"])
    preds = catalog.predict("router", [Item(id="q", text=WORDS["route.account"])])
    assert isinstance(preds[0], RankerPrediction)


def test_ranker_rejects_single_label_and_missing_targets(tmp_path: Path) -> None:
    bad = {
        "classifiers": {
            "one": {"task": "ranker", "labels": ["only"], "default_profile": "balanced"}
        }
    }
    try:
        load_config_dict(bad)
    except ValueError as exc:
        assert "at least two labels" in str(exc)
    else:
        raise AssertionError("single-label ranker config must be rejected")
    catalog, _ = _trained(tmp_path)
    try:
        catalog.train("router", [Item(id="x", text="nothing")], [()])
    except ValueError as exc:
        assert "no routing target" in str(exc)
    else:
        raise AssertionError("row without a routing target must be rejected")


def _write_jsonl(path: Path, items, gold) -> None:
    path.write_text(
        "".join(json.dumps({"id": it.id, "text": it.text, "labels": list(g), "metadata": it.metadata}) + "\n" for it, g in zip(items, gold)),
        encoding="utf-8",
    )


def test_cli_train_predict_eval_dispatch(tmp_path: Path, capsys) -> None:
    from hybrid_classifier.cli.main import main

    cfg = _config(tmp_path)
    items, gold = _rows(120, 1, ambiguous=12)
    train_path = tmp_path / "train.jsonl"
    _write_jsonl(train_path, items, gold)
    assert main(["train", "--config", str(cfg), "--classifier", "router", "--input", str(train_path), "--calibrate-bands", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["version"].startswith("v")
    assert main(["predict", "--config", str(cfg), "--classifier", "router", "--text", WORDS["route.billing"], "--profile", "recall", "--profile", "precision", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert rows[0]["by_profile"]["recall"]["accepted_labels"] == ["route.billing"]
    assert set(rows[0]["scores"]) == set(ROUTES)
    eval_path = tmp_path / "eval.jsonl"
    _write_jsonl(eval_path, *_rows(40, 5))
    assert main(["eval", "--config", str(cfg), "--classifier", "router", "--input", str(eval_path), "--json"]) == 0
    metrics = json.loads(capsys.readouterr().out)
    assert metrics["balanced"]["top1_accuracy"] > 0.7
    assert "mrr" in metrics["balanced"] and "topk_recall" in metrics["balanced"]


def test_daemon_serves_ranker_predictions(tmp_path: Path) -> None:
    catalog, version = _trained(tmp_path)
    server = build_server(catalog, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        client = DaemonClient(f"http://{host}:{port}")
        preds = client.predict("router", [Item(id="q", text=WORDS["route.shipping"])], profiles=["recall", "precision"])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    pred = preds[0]
    assert isinstance(pred, RankerPrediction)
    assert pred.artifact_version == version
    assert pred.ranked[0][0] == "route.shipping"
    assert pred.by_profile["precision"].top_k[0][0] == "route.shipping"
    assert len(pred.by_profile["recall"].top_k) >= len(pred.by_profile["precision"].top_k)
