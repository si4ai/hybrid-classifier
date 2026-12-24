"""Optional local HTTP daemon serving warm classifiers from one ClassifierCatalog.

Uses only the Python standard library (http.server.ThreadingHTTPServer) so the core
install gains no mandatory dependency. Binds to 127.0.0.1 by default: the daemon has no
authentication, so it is meant for same-host CLI and agent callers sharing warm models.

Endpoints:
  GET  /health    liveness, version, uptime
  GET  /metrics   ResourceMonitor snapshot (CPU, RAM, disk, FDs, GPU) plus request counters
  GET  /models    warm pool status: classifiers, loaded flag, artifact version, encoders
  POST /classify  single ("text") or batch ("items"), "classifier_id", "profile"/"profiles"
"""

from __future__ import annotations

from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time
from typing import Any
from urllib.parse import urlsplit

from hybrid_classifier import __version__
from hybrid_classifier.daemon import protocol as wire
from hybrid_classifier.monitor.system_monitor import SystemResourceMonitor
from hybrid_classifier.protocols import ResourceMonitor
from hybrid_classifier.runtime.catalog import ClassifierCatalog


class DaemonService:
    """Request handlers over a shared catalog; thread-safe via the catalog's own locks."""

    def __init__(
        self,
        catalog: ClassifierCatalog,
        *,
        monitor: ResourceMonitor | None = None,
    ) -> None:
        self.catalog = catalog
        self.monitor = monitor or SystemResourceMonitor(probe_gpu=False)
        self.started_at = time.monotonic()
        self._counter_lock = threading.Lock()
        self._requests = 0
        self._classified_items = 0
        self._errors = 0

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
        return {"resources": snap, "daemon": counters}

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
                preds = self.catalog.predict(
                    request.classifier_id,
                    list(request.items),
                    profiles=request.profiles,
                    allow_judge=request.allow_judge,
                )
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
        return {
            "classifier_id": request.classifier_id,
            "profiles": list(request.profiles) if request.profiles is not None else None,
            "single": request.single,
            "predictions": [wire.prediction_to_dict(p) for p in preds],
        }


def _known(catalog: ClassifierCatalog, name: str) -> bool:
    return any(info.name == name for info in catalog.list())


class DaemonHTTPServer(ThreadingHTTPServer):
    """Threading HTTP server carrying the DaemonService for its handlers."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], service: DaemonService) -> None:
        super().__init__(address, DaemonRequestHandler)
        self.service = service


class DaemonRequestHandler(BaseHTTPRequestHandler):
    """Routes HTTP requests to DaemonService and writes JSON responses."""

    server: DaemonHTTPServer
    server_version = "hybrid-classifier-daemon/" + __version__
    sys_version = ""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        return

    def _send(self, status: int, payload: Any) -> None:
        body = wire.encode_json(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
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
        if handler is None:
            if path == wire.PATH_CLASSIFY:
                self._send_error(405, "POST required for /classify", "method_not_allowed")
            else:
                self._send_error(404, f"unknown path {path!r}", "not_found")
            return
        try:
            self._send(200, handler())
        except Exception as exc:  # keep the daemon alive on unexpected failures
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
            code = {404: "not_found", 409: "not_trained", 413: "too_large"}.get(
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
) -> DaemonHTTPServer:
    """Create (but do not start) a daemon server; port 0 picks an ephemeral port."""

    if preload:
        catalog.preload()
    return DaemonHTTPServer((host, port), DaemonService(catalog, monitor=monitor))


class DaemonRunner:
    """Runs a DaemonHTTPServer on a background thread (used by tests and embedders)."""

    def __init__(self, server: DaemonHTTPServer) -> None:
        self.server = server
        self._thread = threading.Thread(target=server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> "DaemonRunner":
        self._thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5)

    def __enter__(self) -> "DaemonRunner":
        return self.start()

    def __exit__(self, *args: object) -> None:
        self.stop()
