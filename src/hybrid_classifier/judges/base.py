"""lease-enforced base class and error types for cost-bearing judge adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from hybrid_classifier.judge.ledger import (
    AlreadyDispatched,
    BudgetLedger,
    DispatchedLease,
    LeaseLost,
    LeaseToken,
    SqliteBudgetLedger,
)
from hybrid_classifier.models import JudgeRequest, JudgeVerdict
from hybrid_classifier.telemetry.violations import UnrecordedJudgeCallError


class PreSendError(RuntimeError):
    """provider call failed before any bytes reached the remote endpoint."""

    def __init__(self, outcome: str, message: str) -> None:
        self.outcome = outcome
        super().__init__(message)


class PostSendError(RuntimeError):
    """provider call failed after request dispatch (may have been billed)."""

    def __init__(
        self,
        outcome: str,
        message: str,
        *,
        actual_tokens: int | None = None,
    ) -> None:
        self.outcome = outcome
        self.actual_tokens = actual_tokens
        super().__init__(message)


@dataclass(frozen=True)
class DispatchResult:
    """verdict and optional authoritative token usage from one judge dispatch."""

    verdicts: tuple[JudgeVerdict, ...]
    actual_tokens: int | None = None
    tokens_known: bool = False


class ManagedJudgeBase:
    """enforces DispatchedLease verification for all cost-bearing judge adapters."""

    judge_id: str = "managed"
    cost_bearing: bool = True

    def _require_dispatched_lease(
        self,
        lease: DispatchedLease | None,
        ledger: BudgetLedger | None,
    ) -> DispatchedLease:
        if not isinstance(lease, DispatchedLease):
            if isinstance(ledger, SqliteBudgetLedger):
                ledger.record_violation("unrecorded_judge_call")
            raise UnrecordedJudgeCallError(
                "cost-bearing judge dispatch requires a DispatchedLease from mark_dispatched"
            )
        if ledger is not None:
            if not ledger.verify_dispatched(lease):
                if isinstance(ledger, SqliteBudgetLedger):
                    ledger.record_violation("unrecorded_judge_call")
                raise UnrecordedJudgeCallError(
                    f"lease {lease.reservation_id!r} is not in dispatched state in ledger"
                )
            if isinstance(ledger, SqliteBudgetLedger):
                ledger.record_adapter_dispatch(lease, actor=self.judge_id)
        return lease

    def _send_one(self, request: JudgeRequest) -> DispatchResult:
        raise NotImplementedError

    def send(
        self,
        request: JudgeRequest,
        *,
        lease: DispatchedLease,
        ledger: BudgetLedger | None = None,
    ) -> DispatchResult:
        """send one request only after verifying a DispatchedLease."""

        self._require_dispatched_lease(lease, ledger)
        return self._send_one(request)

    def _dispatch_with_lease(
        self,
        request: JudgeRequest,
        *,
        ledger: BudgetLedger,
        lease: LeaseToken,
    ) -> DispatchResult | AlreadyDispatched | LeaseLost:
        """perform one-shot T2 claim and send together; refuses un-claimed tokens."""

        if not isinstance(lease, LeaseToken):
            if isinstance(ledger, SqliteBudgetLedger):
                ledger.record_violation("unrecorded_judge_call")
            raise UnrecordedJudgeCallError("dispatch_with_lease requires a LeaseToken")
        claimed = ledger.mark_dispatched(lease.reservation_id)
        if isinstance(claimed, (AlreadyDispatched, LeaseLost)):
            return claimed
        return self.send(request, lease=claimed, ledger=ledger)

    def judge(
        self,
        requests: Sequence[JudgeRequest],
        *,
        leases: Sequence[DispatchedLease] | None = None,
        ledger: BudgetLedger | None = None,
    ) -> list[JudgeVerdict]:
        """execute a batch only when every cost-bearing request has a DispatchedLease."""

        if not requests:
            return []
        if leases is None or len(leases) != len(requests):
            if isinstance(ledger, SqliteBudgetLedger):
                ledger.record_violation("unrecorded_judge_call")
            raise UnrecordedJudgeCallError(
                f"{self.judge_id}.judge requires one DispatchedLease per request"
            )
        verdicts: list[JudgeVerdict] = []
        for req, lease in zip(requests, leases):
            result = self.send(req, lease=lease, ledger=ledger)
            verdicts.extend(result.verdicts)
        return verdicts
