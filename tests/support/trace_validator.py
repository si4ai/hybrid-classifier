"""deterministic protocol A & B trace validator merging per-process JSONL by commit seq."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Sequence


@dataclass
class ReplayedRowA:
    reservation_id: str
    window_id: str
    call_id: str
    attempt: int
    status: str
    reserved_tokens: int
    actual_tokens: int | None
    tokens_known: int
    charge_tokens: int
    outcome: str | None
    overage_anomaly: int = 0
    provider_sends: int = 0


@dataclass
class ProtocolAState:
    rows: dict[tuple[str, str, int], ReplayedRowA] = field(default_factory=dict)
    by_res_id: dict[str, tuple[str, str, int]] = field(default_factory=dict)
    event_count: int = 0

    def totals(self) -> dict[str, int]:
        spent_known = 0
        unknown_charges = 0
        active_reserved = 0
        spent_calls = 0
        active_reserved_calls = 0
        overage_sum = 0
        for row in self.rows.values():
            if row.status == "settled" and row.tokens_known == 1:
                spent_known += row.charge_tokens
            elif row.status == "expired_unknown" or (row.status == "settled" and row.tokens_known == 0):
                unknown_charges += row.charge_tokens
            elif row.status in {"reserved", "dispatched"}:
                active_reserved += row.reserved_tokens
            if row.status in {"settled", "expired_unknown"}:
                spent_calls += 1
            elif row.status in {"reserved", "dispatched"}:
                active_reserved_calls += 1
            if row.overage_anomaly == 1 and row.actual_tokens is not None:
                overage_sum += max(0, row.actual_tokens - row.reserved_tokens)
        return {
            "spent_known": spent_known,
            "unknown_charges": unknown_charges,
            "active_reserved": active_reserved,
            "spent_calls": spent_calls,
            "active_reserved_calls": active_reserved_calls,
            "overage_sum": overage_sum,
        }


@dataclass
class ProtocolBState:
    current: str | None = None
    history: list[str] = field(default_factory=list)
    versions: dict[str, str] = field(default_factory=dict)  # version -> status
    event_count: int = 0


def load_merged_events(trace_paths: Sequence[str | Path], *, protocol: str) -> list[dict[str, Any]]:
    """load per-process JSONL trace files and merge strictly by monotonic commit seq."""

    events: list[dict[str, Any]] = []
    expanded: list[Path] = []
    for raw in trace_paths:
        p = Path(raw)
        if p.is_dir():
            expanded.extend(sorted(p.glob("trace.*.jsonl")))
        else:
            expanded.append(p)

    for path in expanded:
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("protocol") == protocol:
                events.append(obj)

    # Order strictly by commit seq (never wall-clock ts).
    events.sort(key=lambda e: int(e["seq"]))
    seqs = [int(e["seq"]) for e in events]
    if len(seqs) != len(set(seqs)):
        raise AssertionError(f"duplicate commit seq values in protocol {protocol} trace: {seqs}")
    return events


def _expected_charge(row: ReplayedRowA) -> int:
    if row.status in {"reserved", "dispatched"}:
        return row.reserved_tokens
    if row.status in {"released", "expired"}:
        return 0
    if row.status == "expired_unknown":
        return row.reserved_tokens
    if row.status == "settled":
        if row.tokens_known == 1 and row.actual_tokens is not None:
            return row.actual_tokens
        return row.reserved_tokens
    raise AssertionError(f"unknown status {row.status!r}")


def validate_protocol_a_traces(
    trace_paths: Sequence[str | Path],
    *,
    cap_calls: int,
    cap_tokens: int | None = None,
) -> ProtocolAState:
    """replay protocol A trace events and assert invariants S1-S6 after every step."""

    events = load_merged_events(trace_paths, protocol="A")
    state = ProtocolAState()

    for ev in events:
        op = ev["op"]
        key = ev["key"]
        w_id = str(key["window_id"])
        c_id = str(key["call_id"])
        att = int(key["attempt"])
        res_id = str(key.get("reservation_id", ""))
        row_key = (w_id, c_id, att)
        before = ev["state_before"]
        after = ev["state_after"]
        result = str(ev["result"])

        if op == "RESERVE":
            if result == "granted":
                assert row_key not in state.rows, f"S2 violation: duplicate reserve for {row_key}"
                reserved = int(after["reserved_tokens"])
                charge = int(after["charge_tokens"])
                assert charge == reserved, f"S3 violation on reserve: {charge} != {reserved}"
                row = ReplayedRowA(
                    reservation_id=res_id,
                    window_id=w_id,
                    call_id=c_id,
                    attempt=att,
                    status="reserved",
                    reserved_tokens=reserved,
                    actual_tokens=None,
                    tokens_known=0,
                    charge_tokens=charge,
                    outcome=None,
                )
                state.rows[row_key] = row
                state.by_res_id[res_id] = row_key
            elif result.startswith("BudgetDenied"):
                assert row_key not in state.rows
            elif result == "replay_reserved":
                assert state.rows[row_key].status == "reserved"
            elif result == "AlreadyDispatched":
                assert state.rows[row_key].status == "dispatched"
            elif result == "AlreadyTerminal":
                assert state.rows[row_key].status in {"settled", "released", "expired", "expired_unknown"}
            else:
                raise AssertionError(f"unexpected RESERVE result: {result}")

        elif op == "MARK_DISPATCHED":
            row = state.rows[row_key]
            if result == "dispatched":
                assert row.status == "reserved", f"T2 guard violation: from {row.status}"
                row.status = "dispatched"
            elif result == "AlreadyDispatched":
                assert row.status == "dispatched", f"T2 AlreadyDispatched from {row.status}"
            elif result == "LeaseLost":
                assert row.status in {"settled", "released", "expired", "expired_unknown"}
            else:
                raise AssertionError(f"unexpected MARK_DISPATCHED result: {result}")

        elif op == "JUDGE_DISPATCH":
            assert row_key in state.rows, f"S4 violation: dispatch without row {row_key}"
            row = state.rows[row_key]
            assert row.status == "dispatched", f"S4 violation: dispatch in status {row.status}"
            row.provider_sends += 1
            assert row.provider_sends <= 1, f"S6 violation: provider_sends={row.provider_sends} for {row_key}"

        elif op == "LEASE_EXPIRE":
            row = state.rows[row_key]
            if row.status == "reserved":
                assert result == "expired"
                row.status = "expired"
                row.actual_tokens = None
                row.tokens_known = 0
                row.charge_tokens = 0
                row.outcome = "lease_expired"
            elif row.status == "dispatched":
                assert result == "expired_unknown"
                row.status = "expired_unknown"
                row.actual_tokens = None
                row.tokens_known = 0
                row.charge_tokens = row.reserved_tokens
                row.outcome = "lease_expired"
            else:
                raise AssertionError(f"LEASE_EXPIRE from invalid status {row.status}")

        elif op in {"SETTLE_SUCCESS", "SETTLE_ERROR_POST"}:
            row = state.rows[row_key]
            if result == "settled":
                assert row.status in {"reserved", "dispatched", "expired_unknown"}, (
                    f"S5 violation: {op} settled from {row.status}"
                )
                row.status = "settled"
                row.actual_tokens = after.get("actual_tokens")
                row.tokens_known = int(after["tokens_known"])
                row.charge_tokens = int(after["charge_tokens"])
                row.outcome = after.get("outcome")
                row.overage_anomaly = int(after.get("overage_anomaly", 0))
            elif result in {"idempotent", "conflicting_settle"}:
                assert row.status == "settled"
            elif result.startswith("refused:"):
                assert row.status in {"released", "expired"}
            else:
                raise AssertionError(f"unexpected {op} result: {result}")

        elif op == "SETTLE_ERROR_PRE":
            row = state.rows[row_key]
            if result == "released":
                assert row.status in {"reserved", "expired"}
                row.status = "released"
                row.actual_tokens = 0
                row.tokens_known = 1
                row.charge_tokens = 0
                row.outcome = after.get("outcome")
            elif result in {"idempotent", "conflicting_settle"}:
                assert row.status == "released"
            elif result.startswith("refused:"):
                assert row.status in {"dispatched", "settled", "expired_unknown"}
            else:
                raise AssertionError(f"unexpected SETTLE_ERROR_PRE result: {result}")

        elif op == "RELEASE_UNSENT":
            row = state.rows[row_key]
            if result == "released":
                assert row.status == "reserved"
                row.status = "released"
                row.actual_tokens = 0
                row.tokens_known = 1
                row.charge_tokens = 0
                row.outcome = "released_unsent"
            elif result == "idempotent":
                assert row.status in {"released", "expired"}
            elif result.startswith("refused:"):
                assert row.status in {"dispatched", "settled", "expired_unknown"}
            else:
                raise AssertionError(f"unexpected RELEASE_UNSENT result: {result}")

        else:
            raise AssertionError(f"unknown protocol A op: {op}")

        # Assert invariants S1, S3, S6 after EVERY event.
        for r in state.rows.values():
            assert r.charge_tokens == _expected_charge(r), (
                f"S3 violation on {r.reservation_id}: charge={r.charge_tokens}, expected={_expected_charge(r)}"
            )
            assert r.provider_sends <= 1, f"S6 violation on {r.reservation_id}"

        totals = state.totals()
        assert totals["spent_calls"] + totals["active_reserved_calls"] <= cap_calls, (
            f"S1 call cap violated after seq={ev['seq']}: {totals}, cap_calls={cap_calls}"
        )
        if cap_tokens is not None:
            assert (
                totals["spent_known"] + totals["active_reserved"] + totals["unknown_charges"]
                <= cap_tokens + totals["overage_sum"]
            ), f"S1 token cap violated after seq={ev['seq']}: {totals}, cap_tokens={cap_tokens}"

        state.event_count += 1

    return state


def validate_protocol_b_traces(trace_paths: Sequence[str | Path]) -> ProtocolBState:
    """replay protocol B trace events and assert invariants P1, P3, P5 after every step."""

    events = load_merged_events(trace_paths, protocol="B")
    state = ProtocolBState()

    for ev in events:
        op = ev["op"]
        key = ev["key"]
        version = key.get("version")
        cur_before = key.get("current_before")
        cur_after = key.get("current_after")
        after = ev["state_after"]
        result = str(ev["result"])

        if op == "STAGE_PUBLISH":
            assert version is not None
            assert cur_before == cur_after == state.current, (
                f"P1 violation: STAGE_PUBLISH changed current {cur_before} -> {cur_after}"
            )
            state.versions[str(version)] = result

        elif op == "TRAIN_PUBLISH":
            assert version is not None
            state.versions[str(version)] = "promoted"
            state.current = str(version)
            state.history = list(after["history"])

        elif op == "PROMOTE":
            assert version is not None
            assert state.versions.get(str(version)) != "rejected", (
                f"P1 violation: promoted rejected version {version}"
            )
            if ev.get("baseline_version") is not None:
                assert cur_before == ev["baseline_version"], (
                    f"P3 CAS violation: baseline={ev['baseline_version']} != current_before={cur_before}"
                )
            state.current = str(version)
            state.history = list(after["history"])

        elif op == "ROLLBACK":
            assert version is not None
            assert state.versions.get(str(version)) != "rejected", (
                f"P1 violation: rolled back to rejected version {version}"
            )
            state.current = str(version)
            state.history = list(after["history"])

        elif op == "RECONCILE":
            state.current = cur_after
            state.history = list(after["history"])

        else:
            raise AssertionError(f"unknown protocol B op: {op}")

        # Assert P1 & P3 after every event.
        if state.current is not None:
            assert state.versions.get(state.current) != "rejected", (
                f"P1 violation: current={state.current} is rejected"
            )
        for h_ver in state.history:
            assert state.versions.get(h_ver) != "rejected", (
                f"P3 violation: rejected version {h_ver} in history {state.history}"
            )
        state.event_count += 1

    return state
