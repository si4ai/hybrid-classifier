"""protocol B PromotionStore unit, fault-injection, and lock-free reader tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import signal
import time
import urllib.error
import urllib.request

import pytest

from hybrid_classifier.config import BUILTIN_PRESETS, load_config_dict
from hybrid_classifier.daemon.server import DaemonRunner, build_server
from hybrid_classifier.heads.linear_logistic import LinearLogisticHead
from hybrid_classifier.loop.promote import PromotionStore
from hybrid_classifier.models import Item, OperatingProfile
from hybrid_classifier.runtime.artifacts import ArtifactStore
from hybrid_classifier.runtime.catalog import ClassifierCatalog
from hybrid_classifier.runtime.locks import ClassifierLock
from hybrid_classifier.telemetry.violations import (
    ManifestHashMismatchError,
    StaleBaselineError,
)


def _fit_head(label: str) -> LinearLogisticHead:
    head = LinearLogisticHead(epochs=8)
    head.fit([[1.0, 0.0], [0.0, 1.0]], [[label], []], [label])
    return head


def _profiles() -> dict[str, OperatingProfile]:
    return {
        "balanced": OperatingProfile(
            name="balanced",
            preset="balanced",
            default_band=BUILTIN_PRESETS["balanced"].default_band,
        )
    }


def _sigkill_during_rollback_worker(
    art_dir: str, state_dir: str, classifier: str, ready_file: str
) -> None:
    store = ArtifactStore(art_dir, classifier)
    lock = ClassifierLock(state_dir, classifier)
    prom = PromotionStore(store, lock=lock)

    def kill_self() -> None:
        Path(ready_file).write_text("swapped", encoding="utf-8")
        if hasattr(signal, "SIGKILL"):
            os.kill(os.getpid(), signal.SIGKILL)
        else:
            os._exit(137)

    prom.rollback(_after_swap_hook=kill_self)


def _mt_mp_lock_worker(
    art_dir: str, state_dir: str, classifier: str, worker_id: int, iters: int
) -> None:
    store = ArtifactStore(art_dir, classifier)
    lock = ClassifierLock(state_dir, classifier)
    prom = PromotionStore(store, lock=lock)

    def thread_job(tid: int) -> None:
        for i in range(iters):
            head = _fit_head(f"lbl_{worker_id}_{tid}_{i}")
            v = prom.save_candidate(
                head,
                _profiles(),
                manifest_extra={"gate": {"promote": True}},
            )
            prom.promote(v)
            if i % 2 == 1:
                try:
                    prom.rollback()
                except RuntimeError:
                    pass

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(thread_job, tid) for tid in range(3)]
        for f in futs:
            f.result()


def test_save_candidate_never_touches_current_and_w3_cas_blocks_stale_baseline(
    tmp_path: Path,
) -> None:
    store = ArtifactStore(tmp_path / "artifacts", "demo")
    lock = ClassifierLock(tmp_path / "state", "demo")
    prom = PromotionStore(store, lock=lock)

    v1 = prom.train_publish(_fit_head("a"), _profiles())
    assert store.read_current_target() == v1

    # Save a rejected candidate: current must never change, and W3 promote must refuse it.
    v_rej = prom.save_candidate(
        _fit_head("b"),
        _profiles(),
        manifest_extra={"gate": {"promote": False}},
    )
    assert store.read_current_target() == v1
    with pytest.raises(ValueError, match="gate rejected"):
        prom.promote(v_rej)

    # Save two passing candidates against baseline v1; first promotes, second hits StaleBaselineError.
    v2 = prom.save_candidate(
        _fit_head("c"),
        _profiles(),
        manifest_extra={"gate": {"promote": True}},
    )
    v3 = prom.save_candidate(
        _fit_head("d"),
        _profiles(),
        manifest_extra={"gate": {"promote": True}},
    )
    assert store.read_current_target() == v1

    prom.promote(v2, baseline_version=v1)
    assert store.read_current_target() == v2

    with pytest.raises(StaleBaselineError):
        prom.promote(v3, baseline_version=v1)
    assert store.read_current_target() == v2
    assert prom.history() == [v1, v2]


def test_sigkill_during_rollback_w7_reconcile_no_duplicate_no_resurrection(
    tmp_path: Path,
) -> None:
    """SPIN follow-up #3: SIGKILL after rollback swap before history write -> W7 truncates cleanly."""

    art_dir = tmp_path / "artifacts"
    state_dir = tmp_path / "state"
    store = ArtifactStore(art_dir, "demo")
    lock = ClassifierLock(state_dir, "demo")
    prom = PromotionStore(store, lock=lock)

    v1 = prom.train_publish(_fit_head("v1"), _profiles())
    v2 = prom.train_publish(_fit_head("v2"), _profiles())
    v3 = prom.train_publish(_fit_head("v3"), _profiles())
    assert prom.history() == [v1, v2, v3]
    assert store.read_current_target() == v3

    # Spawn a process that swaps current -> v2 then SIGKILLs itself before rewriting promotions.json.
    ready = tmp_path / "swapped"
    ctx = multiprocessing.get_context("spawn")
    p = ctx.Process(
        target=_sigkill_during_rollback_worker,
        args=(str(art_dir), str(state_dir), "demo", str(ready)),
    )
    p.start()
    p.join(timeout=15)
    assert ready.exists()
    if hasattr(signal, "SIGKILL"):
        assert p.exitcode == -signal.SIGKILL
    else:
        assert p.exitcode == 137

    # Disk now has current=v2 while promotions.json still lags at [v1, v2, v3].
    assert store.read_current_target() == v2
    assert prom.history() == [v1, v2, v3]

    # W7 reconciliation must truncate to [v1, v2] (NEVER [v1, v2, v3, v2]).
    reconciled = prom.reconcile_history()
    assert reconciled == [v1, v2]

    # Subsequent default rollback must go to v1 and NEVER resurrect v3.
    target = prom.rollback()
    assert target == v1
    assert store.read_current_target() == v1
    assert prom.history() == [v1]


def test_torn_promotions_json_fails_loudly_and_corrupted_manifest_hard_refuses(
    tmp_path: Path,
) -> None:
    cfg = load_config_dict(
        {
            "runtime": {
                "artifact_dir": str(tmp_path / "artifacts"),
                "state_dir": str(tmp_path / "state"),
            },
            "classifiers": {
                "demo": {
                    "labels": ["a"],
                    "default_profile": "balanced",
                    "active_profiles": ["balanced"],
                }
            },
        }
    )
    catalog = ClassifierCatalog(cfg)
    items = [Item(id="1", text="alpha"), Item(id="2", text="beta")]
    v1 = catalog.train("demo", items, [["a"], []])
    assert v1 == "v0001"

    # Torn promotions.json must fail loudly.
    store = ArtifactStore(tmp_path / "artifacts", "demo")
    prom = PromotionStore(store, lock=ClassifierLock(tmp_path / "state", "demo"))
    prom.history_path.write_text('{"history": ["v0001"', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        prom.history()

    # Restore valid promotions.json, then corrupt head.json in v0001.
    prom._write_state(["v0001"], 1)
    head_path = store.root / "v0001" / "head.json"
    head_path.write_text(head_path.read_text(encoding="utf-8") + " ", encoding="utf-8")

    # Fresh reader must hard-refuse with ManifestHashMismatchError.
    fresh_catalog = ClassifierCatalog(cfg)
    with pytest.raises(ManifestHashMismatchError):
        fresh_catalog.predict("demo", [Item(id="q", text="alpha")])

    # hc serve must return HTTP 500 with code="artifact_integrity".
    server = build_server(fresh_catalog, host="127.0.0.1", port=0, preload=False)
    with DaemonRunner(server) as runner:
        req = urllib.request.Request(
            f"{runner.url}/classify",
            data=json.dumps({"classifier_id": "demo", "text": "alpha"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=5.0)
        assert exc_info.value.code == 500
        err_body = json.loads(exc_info.value.read().decode("utf-8"))
        assert err_body["error"]["code"] == "artifact_integrity"


def test_combined_multithread_multiprocess_classifier_lock_stress(tmp_path: Path) -> None:
    """SPIN follow-up #4: several processes x several threads promote and roll back concurrently."""

    art_dir = tmp_path / "artifacts"
    state_dir = tmp_path / "state"
    store = ArtifactStore(art_dir, "demo")
    lock = ClassifierLock(state_dir, "demo")
    prom = PromotionStore(store, lock=lock)
    prom.train_publish(_fit_head("init"), _profiles())

    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(
            target=_mt_mp_lock_worker,
            args=(str(art_dir), str(state_dir), "demo", wid, 3),
        )
        for wid in range(3)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0

    assert prom.current_promoted_check() is True
    hist = prom.history()
    assert len(hist) >= 1
    assert store.read_current_target() == hist[-1]
    assert store.read_current_target() in prom.promoted_versions()
