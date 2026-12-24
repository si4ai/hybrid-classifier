"""Optional local HTTP daemon for sharing warm models across CLI and agent calls."""

from hybrid_classifier.daemon.client import (
    DaemonClient,
    DaemonClientError,
    RemotePrediction,
    RemoteProfileDecision,
)
from hybrid_classifier.daemon.server import (
    DaemonHTTPServer,
    DaemonRunner,
    DaemonService,
    build_server,
)

__all__ = [
    "DaemonClient",
    "DaemonClientError",
    "DaemonHTTPServer",
    "DaemonRunner",
    "DaemonService",
    "RemotePrediction",
    "RemoteProfileDecision",
    "build_server",
]
