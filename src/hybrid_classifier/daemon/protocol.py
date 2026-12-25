"""Wire protocol for the optional local HTTP daemon (JSON over HTTP, stdlib only).

The daemon is an optional warm-model cache in front of the same ClassifierCatalog the
library and CLI use in-process. Request and response shapes are defined here so the
server and the client adapter cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Sequence

from hybrid_classifier.models import Item

PROTOCOL_VERSION = "1"
MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_BATCH_ITEMS = 10_000

PATH_HEALTH = "/health"
PATH_METRICS = "/metrics"
PATH_MODELS = "/models"
PATH_CLASSIFY = "/classify"


class ProtocolError(ValueError):
    """Raised when a request body does not match the daemon protocol."""

    def __init__(self, message: str, *, status: int = 400, code: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


@dataclass(frozen=True)
class ClassifyRequest:
    """Parsed POST /classify request: one classifier, one or more items, named profiles."""

    classifier_id: str
    items: tuple[Item, ...]
    profiles: tuple[str, ...] | None
    allow_judge: bool
    single: bool


def encode_json(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True).encode("utf-8")


def decode_json(body: bytes) -> Any:
    if not body:
        raise ProtocolError("request body is empty")
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(f"request body is not valid JSON: {exc}") from exc


def _parse_profiles(raw: dict[str, Any]) -> tuple[str, ...] | None:
    if "profiles" in raw and raw["profiles"] is not None:
        profiles = raw["profiles"]
        if isinstance(profiles, str):
            profiles = [p.strip() for p in profiles.split(",") if p.strip()]
        if not isinstance(profiles, list) or not all(isinstance(p, str) for p in profiles):
            raise ProtocolError("'profiles' must be a list of profile names")
        if not profiles:
            raise ProtocolError("'profiles' must not be empty")
        return tuple(profiles)
    if "profile" in raw and raw["profile"] is not None:
        if not isinstance(raw["profile"], str) or not raw["profile"]:
            raise ProtocolError("'profile' must be a non-empty string")
        return (raw["profile"],)
    return None


def _item_from(raw: Any, index: int) -> Item:
    if isinstance(raw, str):
        return Item(id=f"req-{index + 1}", text=raw)
    if not isinstance(raw, dict):
        raise ProtocolError(f"item {index + 1} must be a string or an object with 'text'")
    if "text" not in raw or not isinstance(raw["text"], str):
        raise ProtocolError(f"item {index + 1} is missing string field 'text'")
    metadata = raw.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ProtocolError(f"item {index + 1} 'metadata' must be an object")
    return Item(id=str(raw.get("id", f"req-{index + 1}")), text=raw["text"], metadata=dict(metadata))


def parse_classify_request(raw: Any) -> ClassifyRequest:
    """Validate a decoded /classify body.

    Accepted shapes:
      {"classifier_id": "x", "text": "..."}                       single item
      {"classifier_id": "x", "items": ["...", {"id", "text"}]}    batch
    Optional: "profile" (one name) or "profiles" (list or comma string), "allow_judge".
    "classifier" is accepted as an alias of "classifier_id".
    """

    if not isinstance(raw, dict):
        raise ProtocolError("request body must be a JSON object")
    classifier_id = raw.get("classifier_id", raw.get("classifier"))
    if not isinstance(classifier_id, str) or not classifier_id:
        raise ProtocolError("'classifier_id' is required")

    has_text = "text" in raw and raw["text"] is not None
    has_items = "items" in raw and raw["items"] is not None
    if has_text == has_items:
        raise ProtocolError("provide exactly one of 'text' (single) or 'items' (batch)")

    if has_text:
        if not isinstance(raw["text"], str):
            raise ProtocolError("'text' must be a string")
        items: list[Item] = [Item(id=str(raw.get("id", "req-1")), text=raw["text"])]
    else:
        if not isinstance(raw["items"], list):
            raise ProtocolError("'items' must be a list")
        if len(raw["items"]) > MAX_BATCH_ITEMS:
            raise ProtocolError(f"'items' exceeds {MAX_BATCH_ITEMS} entries", status=413)
        items = [_item_from(entry, i) for i, entry in enumerate(raw["items"])]

    allow_judge = raw.get("allow_judge", True)
    if not isinstance(allow_judge, bool):
        raise ProtocolError("'allow_judge' must be a boolean")

    return ClassifyRequest(
        classifier_id=classifier_id,
        items=tuple(items),
        profiles=_parse_profiles(raw),
        allow_judge=allow_judge,
        single=has_text,
    )


def build_classify_payload(
    *,
    classifier_id: str,
    items: Sequence[Item] | None = None,
    text: str | None = None,
    profiles: Sequence[str] | None = None,
    allow_judge: bool = True,
) -> dict[str, Any]:
    """Build a /classify request body (client side)."""

    if (items is None) == (text is None):
        raise ValueError("provide exactly one of items or text")
    payload: dict[str, Any] = {"classifier_id": classifier_id, "allow_judge": allow_judge}
    if text is not None:
        payload["text"] = text
    else:
        payload["items"] = [
            {"id": it.id, "text": it.text, "metadata": dict(it.metadata)} for it in items or ()
        ]
    if profiles is not None:
        payload["profiles"] = list(profiles)
    return payload


def prediction_to_dict(pred: Any) -> dict[str, Any]:
    """Serialize a Prediction the same way for daemon responses and CLI output."""

    if getattr(pred, "task", "classifier") == "estimator":
        return pred.to_dict()
    return {
        "classifier": pred.classifier,
        "item_id": pred.item_id,
        "artifact_version": pred.artifact_version,
        "scores": {k: round(v, 4) for k, v in pred.scores.items()},
        "by_profile": {
            pname: {
                "preset": pdec.preset,
                "accepted_labels": list(pdec.accepted_labels),
                "decisions": dict(pdec.decisions),
                "gray_labels": list(pdec.gray_labels),
                "escalated": pdec.escalated,
            }
            for pname, pdec in pred.by_profile.items()
        },
    }


def error_payload(message: str, *, code: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message}}
