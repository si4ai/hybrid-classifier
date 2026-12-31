"""backward-compatible shim: the governor now lives in hybrid_classifier.governor."""

from __future__ import annotations

from hybrid_classifier.governor.heartbeat import LeaseHeartbeat
from hybrid_classifier.governor.host_governor import AdmissionResult, HostGovernor, ResourceGovernor
from hybrid_classifier.governor.models import (
    GovernorAction,
    GovernorDecision,
    HostLease,
    ResourceLimits,
    ResourceReservation,
    ResourceTier,
    cpu_thread_env,
    make_bundle_id,
    unique_bundle_id,
)

__all__ = [
    "AdmissionResult",
    "GovernorAction",
    "GovernorDecision",
    "HostGovernor",
    "LeaseHeartbeat",
    "HostLease",
    "ResourceGovernor",
    "ResourceLimits",
    "ResourceReservation",
    "ResourceTier",
    "cpu_thread_env",
    "make_bundle_id",
    "unique_bundle_id",
]
