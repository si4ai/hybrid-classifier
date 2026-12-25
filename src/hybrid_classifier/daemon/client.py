"""Client adapter for the optional local HTTP daemon (stdlib urllib only).

Adapter pattern: DaemonClient exposes the same classify call shape as
ClassifierCatalog.predict, so CLI and library callers can switch between the warm
daemon and in-process execution without changing how results are consumed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Sequence
from urllib import error as urlerror
from urllib import request as urlrequest

from hybrid_classifier.daemon import protocol as wire
from hybrid_classifier.models import Item
from hybrid_classifier.tasks import default_registry


class DaemonClientError(RuntimeError):
    """Raised when the daemon is unreachable or returns an error response."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class RemoteProfileDecision:
    profile: str
    preset: str
    accepted_labels: tuple[str, ...]
    decisions: dict[str, str]
    gray_labels: tuple[str, ...]
    escalated: bool


@dataclass(frozen=True)
class RemotePrediction:
    """Prediction returned by the daemon, shaped like models.Prediction for CLI output."""

    classifier: str
    item_id: str
    scores: dict[str, float]
    by_profile: dict[str, RemoteProfileDecision] = field(default_factory=dict)
    artifact_version: str = "unversioned"


def _prediction_from_dict(raw: dict[str, Any]) -> RemotePrediction:
    return RemotePrediction(
        classifier=str(raw["classifier"]),
        item_id=str(raw["item_id"]),
        scores={k: float(v) for k, v in raw.get("scores", {}).items()},
        by_profile={
            name: RemoteProfileDecision(
                profile=name,
                preset=str(p["preset"]),
                accepted_labels=tuple(p.get("accepted_labels", [])),
                decisions=dict(p.get("decisions", {})),
                gray_labels=tuple(p.get("gray_labels", [])),
                escalated=bool(p.get("escalated", False)),
            )
            for name, p in raw.get("by_profile", {}).items()
        },
        artifact_version=str(raw.get("artifact_version", "unversioned")),
    )


class DaemonClient:
    """HTTP adapter to a running hc serve daemon."""

    def __init__(self, base_url: str, *, timeout_s: float = 30.0) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ValueError(f"daemon URL must start with http:// or https://: {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def _call(self, method: str, path: str, payload: Any | None = None) -> Any:
        data = wire.encode_json(payload) if payload is not None else None
        req = urlrequest.Request(
            self.base_url + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with urlrequest.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urlerror.HTTPError as exc:
            message = f"daemon returned HTTP {exc.code}"
            try:
                body = json.loads(exc.read().decode("utf-8"))
                message = str(body.get("error", {}).get("message", message))
            except Exception:
                pass
            raise DaemonClientError(message, status=exc.code) from exc
        except (urlerror.URLError, TimeoutError, ConnectionError) as exc:
            raise DaemonClientError(f"cannot reach daemon at {self.base_url}: {exc}") from exc

    def health(self) -> dict[str, Any]:
        return dict(self._call("GET", wire.PATH_HEALTH))

    def metrics(self) -> dict[str, Any]:
        return dict(self._call("GET", wire.PATH_METRICS))

    def models(self) -> dict[str, Any]:
        return dict(self._call("GET", wire.PATH_MODELS))

    def classify(
        self,
        classifier_id: str,
        items: Sequence[Item],
        *,
        profiles: Sequence[str] | None = None,
        allow_judge: bool = True,
    ) -> list[Any]:
        """Classify a batch through the warm daemon."""

        payload = wire.build_classify_payload(
            classifier_id=classifier_id,
            items=list(items),
            profiles=profiles,
            allow_judge=allow_judge,
        )
        body = self._call("POST", wire.PATH_CLASSIFY, payload)
        return [
            default_registry().task_of_wire(p).prediction_from_wire(p)
            for p in body.get("predictions", [])
        ]

    def predict(
        self,
        name: str,
        items: Sequence[Item],
        *,
        profile: str | None = None,
        profiles: Sequence[str] | None = None,
        allow_judge: bool = True,
    ) -> list[Any]:
        """Same signature as ClassifierCatalog.predict (Adapter for CLI callers)."""

        if profiles is None and profile is not None:
            profiles = (profile,)
        return self.classify(name, items, profiles=profiles, allow_judge=allow_judge)
