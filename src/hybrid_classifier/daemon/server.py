"""optional local HTTP daemon serving warm classifiers with protocol A & B instrumentation."""

from __future__ import annotations

from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlsplit

from hybrid_classifier import __version__
from hybrid_classifier.daemon import protocol as wire
from hybrid_classifier.dashboard.api import DashboardRoutes
from hybrid_classifier.dashboard.provider import DashboardProvider
from hybrid_classifier.dashboard.stats import PredictionStats
from hybrid_classifier.loop.promote import PromotionStore
from hybrid_classifier.monitor.system_monitor import SystemResourceMonitor
from hybrid_classifier.protocols import ResourceMonitor
from hybrid_classifier.runtime.artifacts import ArtifactStore
from hybrid_classifier.runtime.catalog import ClassifierCatalog
from hybrid_classifier.telemetry.violations import (
    ManifestHashMismatchError,
    UnrecordedJudgeCallError,
)


class DaemonService:
    """request handlers over a shared catalog; lock-free per-request R1 artifact reads."""

    def __init__(
        self,
        catalog: ClassifierCatalog,
        *,
        monitor: ResourceMonitor | None = None,
        ledger_path: str | Path | None = None,
        avg_tokens_per_llm_call: int | None = None,
    ) -> None:
        self.catalog = catalog
        self.monitor = monitor or SystemResourceMonitor(probe_gpu=False)
        self.started_at = time.monotonic()
        stats_path = Path(catalog.config.runtime.state_dir) / "dashboard" / "prediction_stats.json"
        stats_kwargs: dict[str, Any] = {"persist_path": stats_path}
        if avg_tokens_per_llm_call is not None:
            stats_kwargs["avg_tokens_per_llm_call"] = avg_tokens_per_llm_call
        self.predictions = PredictionStats(**stats_kwargs)
        self.dashboard = DashboardRoutes(
            DashboardProvider(
                catalog,
                self.monitor,
                self.predictions,
                started_at=self.started_at,
                ledger_path=ledger_path,
                avg_tokens_per_llm_call=avg_tokens_per_llm_call,
            )
        )
        self._counter_lock = threading.Lock()
        self._requests = 0
        self._classified_items = 0
        self._errors = 0

    def start(self) -> None:
        if isinstance(self.monitor, SystemResourceMonitor):
            self.monitor.start()

    def stop(self) -> None:
        if isinstance(self.monitor, SystemResourceMonitor):
            self.monitor.stop()

    def _count(self, *, items: int = 0, error: bool = False) -> None:
        with self._counter_lock:
            self._requests += 1
            self._classified_items += items
            if error:
                self._errors += 1

    def health(self) -> dict[str, Any]:
        self._count()
        return {
            "status": "ok",
            "version": __version__,
            "protocol": wire.PROTOCOL_VERSION,
            "uptime_s": round(time.monotonic() - self.started_at, 3),
        }

    def metrics(self) -> dict[str, Any]:
        self._count()
        snap = asdict(self.monitor.snapshot(stage="daemon"))
        with self._counter_lock:
            counters = {
                "requests": self._requests,
                "classified_items": self._classified_items,
                "errors": self._errors,
            }
        budgets: dict[str, Any] = {}
        promotion_checks: dict[str, Any] = {}
        violations = self.catalog.violations.snapshot()
        for info in self.catalog.list():
            ledger = self.catalog.budget_ledger(info.name)
            bsum = ledger.summary()
            budgets[info.name] = bsum.to_dict()
            for k, v in bsum.protocol_violations.items():
                violations[k] = max(violations.get(k, 0), v)
            store = ArtifactStore(self.catalog.config.runtime.artifact_dir, info.name)
            prom = PromotionStore(store, violations=self.catalog.violations)
            ok = prom.current_promoted_check()
            promotion_checks[info.name] = {
                "artifact_version": store.read_current_target(),
                "current_promoted_ok": ok,
            }
        for k, v in self.catalog.violations.snapshot().items():
            violations[k] = max(violations.get(k, 0), v)
        return {
            "resources": snap,
            "daemon": counters,
            "budgets": budgets,
            "promotion_checks": promotion_checks,
            "protocol_violations": dict(sorted(violations.items())),
        }

    def models(self) -> dict[str, Any]:
        self._count()
        rows = []
        for info in self.catalog.list():
            rows.append(
                {
                    "classifier_id": info.name,
                    "labels": list(info.labels),
                    "default_profile": info.default_profile,
                    "active_profiles": list(info.active_profiles),
                    "warm": info.loaded,
                    "artifact_version": info.artifact_version,
                }
            )
        encoders = [
            {
                "encoder_id": key[0],
                "revision": key[1],
                "device": key[2],
                "dtype": key[3],
                "refcount": self.catalog.encoder_cache.refcount(key),
            }
            for key in self.catalog.encoder_cache.loaded_keys()
        ]
        return {
            "classifiers": rows,
            "warm_count": sum(1 for r in rows if r["warm"]),
            "encoders": encoders,
        }

    def classify(self, body: bytes) -> dict[str, Any]:
        try:
            request = wire.parse_classify_request(wire.decode_json(body))
            if request.classifier_id not in self.catalog.config.classifiers and not _known(
                self.catalog, request.classifier_id
            ):
                raise wire.ProtocolError(
                    f"unknown classifier_id {request.classifier_id!r}", status=404
                )
            try:
                from hybrid_classifier.tasks import default_registry

                # resolve the task strategy before scoring so hc serve dispatches
                # through the same registry as the catalog, CLI, and loop.
                if request.classifier_id in self.catalog.config.classifiers:
                    default_registry().get(
                        self.catalog.config.classifiers[request.classifier_id].task
                    )
                t0 = time.monotonic()
                preds = self.catalog.predict(
                    request.classifier_id,
                    list(request.items),
                    profiles=request.profiles,
                    allow_judge=request.allow_judge,
                )
                latency_ms = (time.monotonic() - t0) * 1000.0
            except ManifestHashMismatchError as exc:
                raise wire.ProtocolError(
                    str(exc), status=500, code="artifact_integrity"
                ) from exc
            except UnrecordedJudgeCallError as exc:
                raise wire.ProtocolError(
                    str(exc), status=500, code="unrecorded_judge_call"
                ) from exc
            except KeyError as exc:
                raise wire.ProtocolError(str(exc).strip("\"'"), status=404) from exc
            except RuntimeError as exc:
                if "must be fitted" in str(exc):
                    raise wire.ProtocolError(
                        f"classifier {request.classifier_id!r} has no trained artifact yet",
                        status=409,
                    ) from exc
                raise
        except wire.ProtocolError:
            self._count(error=True)
            raise
        self._count(items=len(request.items))
        self.predictions.record(
            request.classifier_id,
            preds,
            stage=request.stage,
            avg_tokens_per_llm_call=request.avg_tokens_per_llm_call,
            judge_tokens_used=request.judge_tokens_used,
            latency_ms=latency_ms,
        )
        if request.status_quo_labels is not None:
            default_prof = None
            spec = self.catalog.config.classifiers.get(request.classifier_id)
            if spec is not None:
                default_prof = spec.default_profile
            for idx, pred in enumerate(preds):
                sq = request.status_quo_labels[idx]
                if sq is None:
                    continue
                by_profile = getattr(pred, "by_profile", None) or {}
                prof_key = (
                    request.profiles[0]
                    if request.profiles
                    else (default_prof if default_prof in by_profile else next(iter(by_profile), None))
                )
                decision = by_profile.get(prof_key) if prof_key else None
                pred_set = set(getattr(decision, "accepted_labels", ()) or ())
                sq_set = set(sq)
                agreed = pred_set == sq_set
                winner: str | None = None
                fn_escape = False
                if request.outcome_labels is not None and request.outcome_labels[idx] is not None:
                    truth = set(request.outcome_labels[idx] or ())
                    if not agreed:
                        if pred_set == truth and sq_set != truth:
                            winner = "classifier"
                        elif sq_set == truth and pred_set != truth:
                            winner = "status_quo"
                        else:
                            winner = "tie"
                    if truth and not (truth <= pred_set):
                        fn_escape = True
                self.predictions.record_shadow_comparison(
                    request.classifier_id,
                    agreed=agreed,
                    outcome_winner=winner,
                    false_negative_escape=fn_escape,
                )
        return {
            "classifier_id": request.classifier_id,
            "profiles": list(request.profiles) if request.profiles is not None else None,
            "single": request.single,
            "predictions": [wire.prediction_to_dict(p) for p in preds],
        }


def _known(catalog: ClassifierCatalog, name: str) -> bool:
    return any(info.name == name for info in catalog.list())


class DaemonHTTPServer(ThreadingHTTPServer):
    """threading HTTP server carrying the DaemonService for its handlers."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], service: DaemonService) -> None:
        super().__init__(address, DaemonRequestHandler)
        self.service = service


class DaemonRequestHandler(BaseHTTPRequestHandler):
    """routes HTTP requests to DaemonService and writes JSON responses."""

    server: DaemonHTTPServer
    server_version = "hybrid-classifier-daemon/" + __version__
    sys_version = ""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        return

    def _send(self, status: int, payload: Any) -> None:
        self._send_body(status, "application/json", wire.encode_json(payload))

    def _send_body(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, status: int, message: str, code: str) -> None:
        self._send(status, wire.error_payload(message, code=code))

    def _route_get(self) -> None:
        path = urlsplit(self.path).path.rstrip("/") or "/"
        service = self.server.service
        routes = {
            wire.PATH_HEALTH: service.health,
            wire.PATH_METRICS: service.metrics,
            wire.PATH_MODELS: service.models,
        }
        handler = routes.get(path)
        if handler is None and service.dashboard.handles(path):
            try:
                query = {k: v[-1] for k, v in parse_qs(urlsplit(self.path).query).items()}
                status, content_type, body = service.dashboard.get(path, query)
                self._send_body(status, content_type, body)
            except Exception as exc:
                self._send_error(500, f"internal error: {exc}", "internal_error")
            return
        if handler is None:
            if path == wire.PATH_CLASSIFY:
                self._send_error(405, "POST required for /classify", "method_not_allowed")
            else:
                self._send_error(404, f"unknown path {path!r}", "not_found")
            return
        try:
            self._send(200, handler())
        except Exception as exc:
            self._send_error(500, f"internal error: {exc}", "internal_error")

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        self._route_get()

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        path = urlsplit(self.path).path.rstrip("/") or "/"
        if path != wire.PATH_CLASSIFY:
            self._send_error(404, f"unknown path {path!r}", "not_found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_error(400, "invalid Content-Length", "bad_request")
            return
        if length > wire.MAX_BODY_BYTES:
            self._send_error(413, f"request body exceeds {wire.MAX_BODY_BYTES} bytes", "too_large")
            return
        body = self.rfile.read(length) if length > 0 else b""
        try:
            self._send(200, self.server.service.classify(body))
        except wire.ProtocolError as exc:
            code = exc.code or {404: "not_found", 409: "not_trained", 413: "too_large"}.get(
                exc.status, "bad_request"
            )
            self._send_error(exc.status, str(exc), code)
        except Exception as exc:
            self._send_error(500, f"internal error: {exc}", "internal_error")


def build_server(
    catalog: ClassifierCatalog,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    monitor: ResourceMonitor | None = None,
    preload: bool = True,
    ledger_path: str | Path | None = None,
    avg_tokens_per_llm_call: int | None = None,
) -> DaemonHTTPServer:
    """create (but do not start) a daemon server; port 0 picks an ephemeral port."""

    if preload:
        catalog.preload()
    return DaemonHTTPServer(
        (host, port),
        DaemonService(
            catalog,
            monitor=monitor,
            ledger_path=ledger_path,
            avg_tokens_per_llm_call=avg_tokens_per_llm_call,
        ),
    )


class DaemonRunner:
    """runs a DaemonHTTPServer on a background thread (used by tests and embedders)."""

    def __init__(self, server: DaemonHTTPServer) -> None:
        self.server = server
        self._thread = threading.Thread(target=server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> "DaemonRunner":
        self.server.service.start()
        self._thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.server.service.stop()
        self._thread.join(timeout=5)

    def __enter__(self) -> "DaemonRunner":
        return self.start()

    def __exit__(self, *args: object) -> None:
        self.stop()
