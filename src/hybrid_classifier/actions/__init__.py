"""outbound action adapters and precision-biased action gate."""

from hybrid_classifier.actions.protocol import (
    ActionAdapter,
    ActionAdapterFactory,
    ActionEvent,
    ActionGate,
    ActionReceipt,
    ActionRegistry,
    ActionSource,
    ActionStatus,
    default_action_registry,
    get_action_adapter,
    list_action_adapters,
)
from hybrid_classifier.actions.webhook import (
    CallbackActionAdapter,
    HttpTransport,
    LogActionAdapter,
    WebhookActionAdapter,
    compute_hmac_signature,
    verify_hmac_signature,
)

__all__ = [
    "ActionAdapter",
    "ActionAdapterFactory",
    "ActionEvent",
    "ActionGate",
    "ActionReceipt",
    "ActionRegistry",
    "ActionSource",
    "ActionStatus",
    "CallbackActionAdapter",
    "HttpTransport",
    "LogActionAdapter",
    "WebhookActionAdapter",
    "compute_hmac_signature",
    "default_action_registry",
    "get_action_adapter",
    "list_action_adapters",
    "verify_hmac_signature",
]
