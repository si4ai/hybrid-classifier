"""cross-process SQLite WAL judge budget ledger implementing protocol A."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Protocol, Sequence, runtime_checkable
import uuid

from hybrid_classifier.telemetry.bundles import default_env_id
from hybrid_classifier.telemetry.trace import TransitionTracer
from hybrid_classifier.telemetry.violations import (
    ProtocolViolationError,
    UnrecordedJudgeCallError,
    ViolationRegistry,
)

PRE_SEND_OUTCOMES = frozenset({"connect_error", "timeout_pre_send"})
POST_SEND_OUTCOMES = frozenset(
    {"http_5xx", "timeout_post_send", "malformed_response", "caller_crash"}
)
TERMINAL_STATUSES = frozenset({"settled", "released", "expired", "expired_unknown"})
ACTIVE_STATUSES = frozenset({"reserved", "dispatched"})


def compute_call_id(
    classifier: str,
    run_or_request_id: str,
    item_id: str,
    prompt_text: str,
) -> str:
    """compute a stable sha256 call_id for one logical judge request."""

    prompt_sha = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
    raw = f"{classifier}|{run_or_request_id}|{item_id}|{prompt_sha}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def estimate_prompt_tokens(text: str) -> int:
    """conservative upper bound on prompt tokens (UTF-8 byte length)."""

    return len(text.encode("utf-8"))


@dataclass(frozen=True)
class LeaseToken:
    """un-claimed reservation lease returned by T1 reserve."""

    reservation_id: str
    window_id: str
    call_id: str
    attempt: int
    reserved_tokens: int
    lease_expires_at: float
    replay: bool = False


@dataclass(frozen=True)
class DispatchedLease:
    """distinct one-shot dispatch lease returned ONLY by T2 mark_dispatched."""

    reservation_id: str
    window_id: str
    call_id: str
    attempt: int
    reserved_tokens: int
    dispatched_at: float
    lease_expires_at: float


@dataclass(frozen=True)
class BudgetDenied:
    """returned by T1 when admission fails token or call cap."""

    reason: str
    window_id: str
    call_id: str
    attempt: int


@dataclass(frozen=True)
class AlreadyDispatched:
    """returned by T1 replay or T2 when attempt is already dispatched."""

    reservation_id: str
    window_id: str
    call_id: str
    attempt: int


@dataclass(frozen=True)
class AlreadyTerminal:
    """returned by T1 replay when attempt is already in a terminal state."""

    row: "ReservationRow"


@dataclass(frozen=True)
class LeaseLost:
    """returned by T2 when lease expired or reached a terminal state before claim."""

    reservation_id: str
    status: str


@dataclass(frozen=True)
class ReservationRow:
    """typed view of one row in the reservations table."""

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
    overage_anomaly: int
    pid: int
    host_env_id: str
    created_at: float
    dispatched_at: float | None
    lease_expires_at: float
    settled_at: float | None

    def expected_charge(self) -> int:
        if self.status in ACTIVE_STATUSES:
            return self.reserved_tokens
        if self.status in {"released", "expired"}:
            return 0
        if self.status == "expired_unknown":
            return self.reserved_tokens
        if self.status == "settled":
            if self.tokens_known == 1 and self.actual_tokens is not None:
                return self.actual_tokens
            return self.reserved_tokens
        return self.reserved_tokens

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BudgetSummary:
    """disjoint accounting and runtime instrumentation summary for a window."""

    classifier: str
    window_id: str
    cap_tokens: int | None
    cap_calls: int
    lease_ttl_s: float
    spent_known: int
    unknown_charges: int
    active_reserved: int
    spent_calls: int
    active_reserved_calls: int
    overage_tokens: int
    overage_anomaly_count: int
    unknown_token_count: int
    expired_lease_cleanup_count: int
    stale_leases: int
    dispatched_count: int
    terminal_count: int
    cap_check_ok: bool
    protocol_violations: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["reserve_settle_pairing"] = {
            "dispatched": self.dispatched_count,
            "terminal": self.terminal_count,
            "stale_leases": self.stale_leases,
        }
        return data


ReserveResult = LeaseToken | BudgetDenied | AlreadyDispatched | AlreadyTerminal
MarkDispatchedResult = DispatchedLease | AlreadyDispatched | LeaseLost


@runtime_checkable
class BudgetLedger(Protocol):
    """protocol interface for cross-process judge budget ledgers."""

    classifier: str
    window_id: str

    def reserve(
        self,
        call_id: str,
        attempt: int,
        worst_case_tokens: int,
        *,
        now: float | None = None,
    ) -> ReserveResult: ...

    def mark_dispatched(
        self,
        reservation_id: str,
        *,
        now: float | None = None,
    ) -> MarkDispatchedResult: ...

    def settle_success(
        self,
        call_id: str,
        attempt: int,
        actual_tokens: int | None,
        *,
        now: float | None = None,
    ) -> ReservationRow: ...

    def settle_error(
        self,
        call_id: str,
        attempt: int,
        outcome: str,
        actual_tokens: int | None = None,
        *,
        now: float | None = None,
    ) -> ReservationRow: ...

    def release_unsent(
        self,
        reservation_id: str,
        *,
        now: float | None = None,
    ) -> ReservationRow | None: ...

    def expire_leases(self, *, now: float | None = None) -> int: ...

    def verify_dispatched(self, lease: DispatchedLease) -> bool: ...

    def summary(self, *, now: float | None = None) -> BudgetSummary: ...


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS budget_config (
    classifier      TEXT PRIMARY KEY,
    cap_tokens      INTEGER,
    cap_calls       INTEGER NOT NULL,
    lease_ttl_s     REAL    NOT NULL,
    window_id       TEXT    NOT NULL,
    updated_at      REAL    NOT NULL
);

CREATE TABLE IF NOT EXISTS reservations (
    reservation_id   TEXT PRIMARY KEY,
    window_id        TEXT    NOT NULL,
    call_id          TEXT    NOT NULL,
    attempt          INTEGER NOT NULL,
    status           TEXT    NOT NULL CHECK (status IN
                       ('reserved','dispatched','settled','released','expired','expired_unknown')),
    reserved_tokens  INTEGER NOT NULL,
    actual_tokens    INTEGER,
    tokens_known     INTEGER NOT NULL DEFAULT 0,
    charge_tokens    INTEGER NOT NULL,
    outcome          TEXT,
    overage_anomaly  INTEGER NOT NULL DEFAULT 0,
    pid              INTEGER NOT NULL,
    host_env_id      TEXT    NOT NULL,
    created_at       REAL    NOT NULL,
    dispatched_at    REAL,
    lease_expires_at REAL    NOT NULL,
    settled_at       REAL,
    UNIQUE (window_id, call_id, attempt)
);

CREATE TABLE IF NOT EXISTS ledger_meta (
    key   TEXT PRIMARY KEY,
    value INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS ledger_violations (
    kind  TEXT PRIMARY KEY,
    count INTEGER NOT NULL DEFAULT 0
);
"""


def _row_from_tuple(row: tuple[Any, ...]) -> ReservationRow:
    return ReservationRow(
        reservation_id=str(row[0]),
        window_id=str(row[1]),
        call_id=str(row[2]),
        attempt=int(row[3]),
        status=str(row[4]),
        reserved_tokens=int(row[5]),
        actual_tokens=None if row[6] is None else int(row[6]),
        tokens_known=int(row[7]),
        charge_tokens=int(row[8]),
        outcome=None if row[9] is None else str(row[9]),
        overage_anomaly=int(row[10]),
        pid=int(row[11]),
        host_env_id=str(row[12]),
        created_at=float(row[13]),
        dispatched_at=None if row[14] is None else float(row[14]),
        lease_expires_at=float(row[15]),
        settled_at=None if row[16] is None else float(row[16]),
    )


_RESERVATION_COLS = (
    "reservation_id, window_id, call_id, attempt, status, reserved_tokens, "
    "actual_tokens, tokens_known, charge_tokens, outcome, overage_anomaly, "
    "pid, host_env_id, created_at, dispatched_at, lease_expires_at, settled_at"
)


class SqliteBudgetLedger:
    """reference SQLite WAL implementation of protocol A (BudgetLedger)."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        classifier: str,
        cap_calls: int = 200,
        cap_tokens: int | None = None,
        lease_ttl_s: float = 60.0,
        window_id: str = "default",
        busy_timeout_ms: int = 5000,
        host_env_id: str | None = None,
        tracer: TransitionTracer | None = None,
        violations: ViolationRegistry | None = None,
    ) -> None:
        if cap_calls < 0:
            raise ValueError("cap_calls must be >= 0")
        if cap_tokens is not None and cap_tokens < 0:
            raise ValueError("cap_tokens must be >= 0")
        if lease_ttl_s <= 0:
            raise ValueError("lease_ttl_s must be positive")
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.classifier = classifier
        self.cap_calls = cap_calls
        self.cap_tokens = cap_tokens
        self.lease_ttl_s = float(lease_ttl_s)
        self.window_id = window_id
        self.busy_timeout_ms = busy_timeout_ms
        self.host_env_id = host_env_id or default_env_id()
        self.tracer = tracer or TransitionTracer()
        self.violations = violations or ViolationRegistry()
        self._thread_lock = threading.Lock()
        self._observed_dispatches: list[tuple[str, str, int, str]] = []
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        deadline = time.monotonic() + max(1.0, self.busy_timeout_ms / 1000.0)
        delay = 0.01
        while True:
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=self.busy_timeout_ms / 1000.0,
                isolation_level=None,
                check_same_thread=False,
            )
            try:
                conn.execute(f"PRAGMA busy_timeout = {int(self.busy_timeout_ms)}")
                conn.execute("PRAGMA journal_mode = WAL")
                conn.execute("PRAGMA synchronous = FULL")
                return conn
            except sqlite3.OperationalError as exc:
                conn.close()
                if "locked" not in str(exc).lower() and "busy" not in str(exc).lower():
                    raise
                if time.monotonic() >= deadline:
                    raise
                time.sleep(delay)
                delay = min(0.1, delay * 1.5)

    def _next_seq(self, cur: sqlite3.Cursor) -> int:
        cur.execute("INSERT OR IGNORE INTO ledger_meta(key, value) VALUES ('seq', 0)")
        cur.execute("UPDATE ledger_meta SET value = value + 1 WHERE key = 'seq'")
        row = cur.execute("SELECT value FROM ledger_meta WHERE key = 'seq'").fetchone()
        return int(row[0])

    def _record_violation_tx(self, cur: sqlite3.Cursor, kind: str) -> None:
        key = kind if kind.startswith("protocol_violation:") else f"protocol_violation:{kind}"
        cur.execute(
            "INSERT INTO ledger_violations(kind, count) VALUES (?, 1) "
            "ON CONFLICT(kind) DO UPDATE SET count = count + 1",
            (key,),
        )
        self.violations.record(key)

    def _init_db(self) -> None:
        now = time.time()
        deadline = time.monotonic() + max(1.0, self.busy_timeout_ms / 1000.0)
        delay = 0.01
        with self._thread_lock:
            while True:
                conn = self._connect()
                try:
                    conn.executescript(_SCHEMA_SQL)
                    conn.execute("BEGIN IMMEDIATE")
                    try:
                        cur = conn.cursor()
                        existing = cur.execute(
                            "SELECT cap_tokens, cap_calls, lease_ttl_s, window_id "
                            "FROM budget_config WHERE classifier = ?",
                            (self.classifier,),
                        ).fetchone()
                        if existing is None:
                            cur.execute(
                                "INSERT INTO budget_config(classifier, cap_tokens, cap_calls, "
                                "lease_ttl_s, window_id, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                                (
                                    self.classifier,
                                    self.cap_tokens,
                                    self.cap_calls,
                                    self.lease_ttl_s,
                                    self.window_id,
                                    now,
                                ),
                            )
                        else:
                            if (
                                existing[0] != self.cap_tokens
                                or existing[1] != self.cap_calls
                                or float(existing[2]) != self.lease_ttl_s
                                or existing[3] != self.window_id
                            ):
                                cur.execute(
                                    "UPDATE budget_config SET cap_tokens = ?, cap_calls = ?, "
                                    "lease_ttl_s = ?, window_id = ?, updated_at = ? "
                                    "WHERE classifier = ?",
                                    (
                                        self.cap_tokens,
                                        self.cap_calls,
                                        self.lease_ttl_s,
                                        self.window_id,
                                        now,
                                        self.classifier,
                                    ),
                                )
                        conn.execute("COMMIT")
                    except Exception:
                        conn.execute("ROLLBACK")
                        raise
                    return
                except sqlite3.OperationalError as exc:
                    if "locked" not in str(exc).lower() and "busy" not in str(exc).lower():
                        raise
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(delay)
                    delay = min(0.1, delay * 1.5)
                finally:
                    conn.close()

    def _reap_expired_tx(
        self,
        cur: sqlite3.Cursor,
        now: float,
        events: list[dict[str, Any]],
    ) -> int:
        rows = cur.execute(
            f"SELECT {_RESERVATION_COLS} FROM reservations "
            "WHERE window_id = ? AND status IN ('reserved', 'dispatched') "
            "AND lease_expires_at <= ? ORDER BY created_at ASC, reservation_id ASC",
            (self.window_id, now),
        ).fetchall()
        count = 0
        for raw in rows:
            r = _row_from_tuple(raw)
            if r.status == "reserved":
                new_status = "expired"
                new_charge = 0
            else:
                new_status = "expired_unknown"
                new_charge = r.reserved_tokens
            cur.execute(
                "UPDATE reservations SET status = ?, actual_tokens = NULL, tokens_known = 0, "
                "charge_tokens = ?, outcome = 'lease_expired', settled_at = ? "
                "WHERE reservation_id = ?",
                (new_status, new_charge, now, r.reservation_id),
            )
            seq = self._next_seq(cur)
            events.append(
                {
                    "seq": seq,
                    "op": "LEASE_EXPIRE",
                    "key": {
                        "reservation_id": r.reservation_id,
                        "call_id": r.call_id,
                        "attempt": r.attempt,
                        "window_id": r.window_id,
                    },
                    "state_before": {"status": r.status, "charge_tokens": r.charge_tokens},
                    "state_after": {"status": new_status, "charge_tokens": new_charge},
                    "result": new_status,
                }
            )
            count += 1
        return count

    def _totals_tx(self, cur: sqlite3.Cursor) -> tuple[int, int, int, int, int, int]:
        row = cur.execute(
            """
            SELECT
                COALESCE(SUM(CASE WHEN status = 'settled' AND tokens_known = 1 THEN charge_tokens ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN status = 'expired_unknown' OR (status = 'settled' AND tokens_known = 0) THEN charge_tokens ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN status IN ('reserved', 'dispatched') THEN reserved_tokens ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN status IN ('settled', 'expired_unknown') THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN status IN ('reserved', 'dispatched') THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN overage_anomaly = 1 AND actual_tokens IS NOT NULL THEN actual_tokens - reserved_tokens ELSE 0 END), 0)
            FROM reservations
            WHERE window_id = ?
            """,
            (self.window_id,),
        ).fetchone()
        return (
            int(row[0]),
            int(row[1]),
            int(row[2]),
            int(row[3]),
            int(row[4]),
            int(row[5]),
        )

    def _emit_events(self, events: Sequence[dict[str, Any]], actor: str = "ledger") -> None:
        if not self.tracer.enabled:
            return
        for ev in events:
            self.tracer.emit(
                seq=ev["seq"],
                protocol="A",
                actor=actor,
                op=ev["op"],
                key=ev["key"],
                state_before=ev["state_before"],
                state_after=ev["state_after"],
                result=ev["result"],
            )

    def reserve(
        self,
        call_id: str,
        attempt: int,
        worst_case_tokens: int,
        *,
        now: float | None = None,
        pid: int | None = None,
        host_env_id: str | None = None,
    ) -> ReserveResult:
        if attempt < 1:
            raise ValueError("attempt must be >= 1")
        if worst_case_tokens < 0:
            raise ValueError("worst_case_tokens must be >= 0")
        ts = time.time() if now is None else float(now)
        proc_id = os.getpid() if pid is None else int(pid)
        env_id = self.host_env_id if host_env_id is None else host_env_id
        events: list[dict[str, Any]] = []

        with self._thread_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    cur = conn.cursor()
                    # Step 1: reap expired leases BEFORE replay check.
                    self._reap_expired_tx(cur, ts, events)

                    # Step 2: idempotent replay check.
                    existing_raw = cur.execute(
                        f"SELECT {_RESERVATION_COLS} FROM reservations "
                        "WHERE window_id = ? AND call_id = ? AND attempt = ?",
                        (self.window_id, call_id, attempt),
                    ).fetchone()
                    if existing_raw is not None:
                        existing = _row_from_tuple(existing_raw)
                        seq = self._next_seq(cur)
                        if existing.status == "reserved":
                            res: ReserveResult = LeaseToken(
                                reservation_id=existing.reservation_id,
                                window_id=existing.window_id,
                                call_id=existing.call_id,
                                attempt=existing.attempt,
                                reserved_tokens=existing.reserved_tokens,
                                lease_expires_at=existing.lease_expires_at,
                                replay=True,
                            )
                            res_label = "replay_reserved"
                        elif existing.status == "dispatched":
                            res = AlreadyDispatched(
                                reservation_id=existing.reservation_id,
                                window_id=existing.window_id,
                                call_id=existing.call_id,
                                attempt=existing.attempt,
                            )
                            res_label = "AlreadyDispatched"
                        else:
                            res = AlreadyTerminal(row=existing)
                            res_label = "AlreadyTerminal"
                        events.append(
                            {
                                "seq": seq,
                                "op": "RESERVE",
                                "key": {
                                    "reservation_id": existing.reservation_id,
                                    "call_id": call_id,
                                    "attempt": attempt,
                                    "window_id": self.window_id,
                                },
                                "state_before": {
                                    "status": existing.status,
                                    "charge_tokens": existing.charge_tokens,
                                },
                                "state_after": {
                                    "status": existing.status,
                                    "charge_tokens": existing.charge_tokens,
                                },
                                "result": res_label,
                            }
                        )
                        conn.execute("COMMIT")
                        self._emit_events(events)
                        return res

                    # Step 3: admission check using disjoint totals.
                    (
                        spent_known,
                        unknown_charges,
                        active_reserved,
                        spent_calls,
                        active_reserved_calls,
                        _overage,
                    ) = self._totals_tx(cur)

                    token_ok = (
                        self.cap_tokens is None
                        or (spent_known + active_reserved + unknown_charges + worst_case_tokens)
                        <= self.cap_tokens
                    )
                    calls_ok = (spent_calls + active_reserved_calls + 1) <= self.cap_calls

                    if not token_ok or not calls_ok:
                        reason = "cap_tokens" if not token_ok else "cap_calls"
                        seq = self._next_seq(cur)
                        events.append(
                            {
                                "seq": seq,
                                "op": "RESERVE",
                                "key": {
                                    "reservation_id": "",
                                    "call_id": call_id,
                                    "attempt": attempt,
                                    "window_id": self.window_id,
                                },
                                "state_before": {"status": "absent"},
                                "state_after": {"status": "absent"},
                                "result": f"BudgetDenied:{reason}",
                            }
                        )
                        conn.execute("COMMIT")
                        self._emit_events(events)
                        return BudgetDenied(
                            reason=reason,
                            window_id=self.window_id,
                            call_id=call_id,
                            attempt=attempt,
                        )

                    # Step 4b: granted.
                    res_id = uuid.uuid4().hex
                    expires_at = ts + self.lease_ttl_s
                    cur.execute(
                        "INSERT INTO reservations("
                        "reservation_id, window_id, call_id, attempt, status, "
                        "reserved_tokens, actual_tokens, tokens_known, charge_tokens, "
                        "outcome, overage_anomaly, pid, host_env_id, created_at, "
                        "dispatched_at, lease_expires_at, settled_at"
                        ") VALUES (?, ?, ?, ?, 'reserved', ?, NULL, 0, ?, NULL, 0, ?, ?, ?, NULL, ?, NULL)",
                        (
                            res_id,
                            self.window_id,
                            call_id,
                            attempt,
                            worst_case_tokens,
                            worst_case_tokens,
                            proc_id,
                            env_id,
                            ts,
                            expires_at,
                        ),
                    )
                    seq = self._next_seq(cur)
                    events.append(
                        {
                            "seq": seq,
                            "op": "RESERVE",
                            "key": {
                                "reservation_id": res_id,
                                "call_id": call_id,
                                "attempt": attempt,
                                "window_id": self.window_id,
                            },
                            "state_before": {"status": "absent"},
                            "state_after": {
                                "status": "reserved",
                                "reserved_tokens": worst_case_tokens,
                                "charge_tokens": worst_case_tokens,
                            },
                            "result": "granted",
                        }
                    )
                    conn.execute("COMMIT")
                    self._emit_events(events)
                    return LeaseToken(
                        reservation_id=res_id,
                        window_id=self.window_id,
                        call_id=call_id,
                        attempt=attempt,
                        reserved_tokens=worst_case_tokens,
                        lease_expires_at=expires_at,
                        replay=False,
                    )
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
            finally:
                conn.close()

    def mark_dispatched(
        self,
        reservation_id: str,
        *,
        now: float | None = None,
    ) -> MarkDispatchedResult:
        ts = time.time() if now is None else float(now)
        events: list[dict[str, Any]] = []

        with self._thread_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    cur = conn.cursor()
                    raw = cur.execute(
                        f"SELECT {_RESERVATION_COLS} FROM reservations WHERE reservation_id = ?",
                        (reservation_id,),
                    ).fetchone()
                    if raw is None:
                        conn.execute("COMMIT")
                        return LeaseLost(reservation_id=reservation_id, status="absent")
                    row = _row_from_tuple(raw)
                    if row.status == "reserved" and row.lease_expires_at <= ts:
                        cur.execute(
                            "UPDATE reservations SET status = 'expired', actual_tokens = NULL, "
                            "tokens_known = 0, charge_tokens = 0, outcome = 'lease_expired', "
                            "settled_at = ? WHERE reservation_id = ?",
                            (ts, reservation_id),
                        )
                        seq = self._next_seq(cur)
                        events.append(
                            {
                                "seq": seq,
                                "op": "LEASE_EXPIRE",
                                "key": {
                                    "reservation_id": row.reservation_id,
                                    "call_id": row.call_id,
                                    "attempt": row.attempt,
                                    "window_id": row.window_id,
                                },
                                "state_before": {"status": "reserved", "charge_tokens": row.charge_tokens},
                                "state_after": {"status": "expired", "charge_tokens": 0},
                                "result": "expired",
                            }
                        )
                        seq2 = self._next_seq(cur)
                        events.append(
                            {
                                "seq": seq2,
                                "op": "MARK_DISPATCHED",
                                "key": {
                                    "reservation_id": row.reservation_id,
                                    "call_id": row.call_id,
                                    "attempt": row.attempt,
                                    "window_id": row.window_id,
                                },
                                "state_before": {"status": "expired"},
                                "state_after": {"status": "expired"},
                                "result": "LeaseLost",
                            }
                        )
                        conn.execute("COMMIT")
                        self._emit_events(events)
                        return LeaseLost(reservation_id=reservation_id, status="expired")

                    if row.status == "reserved":
                        cur.execute(
                            "UPDATE reservations SET status = 'dispatched', dispatched_at = ? "
                            "WHERE reservation_id = ?",
                            (ts, reservation_id),
                        )
                        seq = self._next_seq(cur)
                        events.append(
                            {
                                "seq": seq,
                                "op": "MARK_DISPATCHED",
                                "key": {
                                    "reservation_id": row.reservation_id,
                                    "call_id": row.call_id,
                                    "attempt": row.attempt,
                                    "window_id": row.window_id,
                                },
                                "state_before": {"status": "reserved", "charge_tokens": row.charge_tokens},
                                "state_after": {"status": "dispatched", "charge_tokens": row.charge_tokens},
                                "result": "dispatched",
                            }
                        )
                        conn.execute("COMMIT")
                        self._emit_events(events)
                        return DispatchedLease(
                            reservation_id=row.reservation_id,
                            window_id=row.window_id,
                            call_id=row.call_id,
                            attempt=row.attempt,
                            reserved_tokens=row.reserved_tokens,
                            dispatched_at=ts,
                            lease_expires_at=row.lease_expires_at,
                        )

                    if row.status == "dispatched":
                        seq = self._next_seq(cur)
                        events.append(
                            {
                                "seq": seq,
                                "op": "MARK_DISPATCHED",
                                "key": {
                                    "reservation_id": row.reservation_id,
                                    "call_id": row.call_id,
                                    "attempt": row.attempt,
                                    "window_id": row.window_id,
                                },
                                "state_before": {"status": "dispatched"},
                                "state_after": {"status": "dispatched"},
                                "result": "AlreadyDispatched",
                            }
                        )
                        conn.execute("COMMIT")
                        self._emit_events(events)
                        return AlreadyDispatched(
                            reservation_id=row.reservation_id,
                            window_id=row.window_id,
                            call_id=row.call_id,
                            attempt=row.attempt,
                        )

                    seq = self._next_seq(cur)
                    events.append(
                        {
                            "seq": seq,
                            "op": "MARK_DISPATCHED",
                            "key": {
                                "reservation_id": row.reservation_id,
                                "call_id": row.call_id,
                                "attempt": row.attempt,
                                "window_id": row.window_id,
                            },
                            "state_before": {"status": row.status},
                            "state_after": {"status": row.status},
                            "result": "LeaseLost",
                        }
                    )
                    conn.execute("COMMIT")
                    self._emit_events(events)
                    return LeaseLost(reservation_id=reservation_id, status=row.status)
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
            finally:
                conn.close()

    def settle_success(
        self,
        call_id: str,
        attempt: int,
        actual_tokens: int | None,
        *,
        now: float | None = None,
        outcome: str = "success",
    ) -> ReservationRow:
        ts = time.time() if now is None else float(now)
        events: list[dict[str, Any]] = []

        with self._thread_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    cur = conn.cursor()
                    raw = cur.execute(
                        f"SELECT {_RESERVATION_COLS} FROM reservations "
                        "WHERE window_id = ? AND call_id = ? AND attempt = ?",
                        (self.window_id, call_id, attempt),
                    ).fetchone()
                    if raw is None:
                        self._record_violation_tx(cur, "settle_without_reserve")
                        conn.execute("COMMIT")
                        raise ProtocolViolationError(
                            "settle_without_reserve",
                            f"no reservation for ({self.window_id}, {call_id}, {attempt})",
                        )
                    row = _row_from_tuple(raw)
                    tokens_known = 1 if actual_tokens is not None else 0

                    if row.status in {"reserved", "dispatched", "expired_unknown"}:
                        if row.status == "reserved":
                            self._record_violation_tx(cur, "settle_without_dispatch")
                        charge = actual_tokens if tokens_known else row.reserved_tokens
                        overage = 1 if (tokens_known and actual_tokens is not None and actual_tokens > row.reserved_tokens) else 0
                        cur.execute(
                            "UPDATE reservations SET status = 'settled', actual_tokens = ?, "
                            "tokens_known = ?, charge_tokens = ?, outcome = ?, "
                            "overage_anomaly = ?, settled_at = ? WHERE reservation_id = ?",
                            (
                                actual_tokens,
                                tokens_known,
                                charge,
                                outcome,
                                overage,
                                ts,
                                row.reservation_id,
                            ),
                        )
                        updated = _row_from_tuple(
                            cur.execute(
                                f"SELECT {_RESERVATION_COLS} FROM reservations WHERE reservation_id = ?",
                                (row.reservation_id,),
                            ).fetchone()
                        )
                        seq = self._next_seq(cur)
                        events.append(
                            {
                                "seq": seq,
                                "op": "SETTLE_SUCCESS",
                                "key": {
                                    "reservation_id": row.reservation_id,
                                    "call_id": call_id,
                                    "attempt": attempt,
                                    "window_id": self.window_id,
                                },
                                "state_before": {"status": row.status, "charge_tokens": row.charge_tokens},
                                "state_after": {
                                    "status": "settled",
                                    "actual_tokens": actual_tokens,
                                    "tokens_known": tokens_known,
                                    "charge_tokens": charge,
                                    "outcome": outcome,
                                    "overage_anomaly": overage,
                                },
                                "result": "settled",
                            }
                        )
                        conn.execute("COMMIT")
                        self._emit_events(events)
                        return updated

                    if row.status == "settled":
                        if (
                            row.outcome == outcome
                            and row.actual_tokens == actual_tokens
                            and row.tokens_known == tokens_known
                        ):
                            res_label = "idempotent"
                        else:
                            self._record_violation_tx(cur, "conflicting_settle")
                            res_label = "conflicting_settle"
                        seq = self._next_seq(cur)
                        events.append(
                            {
                                "seq": seq,
                                "op": "SETTLE_SUCCESS",
                                "key": {
                                    "reservation_id": row.reservation_id,
                                    "call_id": call_id,
                                    "attempt": attempt,
                                    "window_id": self.window_id,
                                },
                                "state_before": {"status": "settled", "charge_tokens": row.charge_tokens},
                                "state_after": {"status": "settled", "charge_tokens": row.charge_tokens},
                                "result": res_label,
                            }
                        )
                        conn.execute("COMMIT")
                        self._emit_events(events)
                        return row

                    # released or expired -> refuse and log violation
                    v_kind = "settle_after_expiry" if row.status == "expired" else "settle_after_release"
                    self._record_violation_tx(cur, v_kind)
                    seq = self._next_seq(cur)
                    events.append(
                        {
                            "seq": seq,
                            "op": "SETTLE_SUCCESS",
                            "key": {
                                "reservation_id": row.reservation_id,
                                "call_id": call_id,
                                "attempt": attempt,
                                "window_id": self.window_id,
                            },
                            "state_before": {"status": row.status, "charge_tokens": row.charge_tokens},
                            "state_after": {"status": row.status, "charge_tokens": row.charge_tokens},
                            "result": f"refused:{v_kind}",
                        }
                    )
                    conn.execute("COMMIT")
                    self._emit_events(events)
                    return row
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
            finally:
                conn.close()

    def settle_error(
        self,
        call_id: str,
        attempt: int,
        outcome: str,
        actual_tokens: int | None = None,
        *,
        now: float | None = None,
    ) -> ReservationRow:
        ts = time.time() if now is None else float(now)
        events: list[dict[str, Any]] = []
        is_presend = outcome in PRE_SEND_OUTCOMES
        is_4xx = outcome == "http_4xx"
        op_name = "SETTLE_ERROR_PRE" if is_presend else "SETTLE_ERROR_POST"

        with self._thread_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    cur = conn.cursor()
                    raw = cur.execute(
                        f"SELECT {_RESERVATION_COLS} FROM reservations "
                        "WHERE window_id = ? AND call_id = ? AND attempt = ?",
                        (self.window_id, call_id, attempt),
                    ).fetchone()
                    if raw is None:
                        self._record_violation_tx(cur, "settle_without_reserve")
                        conn.execute("COMMIT")
                        raise ProtocolViolationError(
                            "settle_without_reserve",
                            f"no reservation for ({self.window_id}, {call_id}, {attempt})",
                        )
                    row = _row_from_tuple(raw)

                    if is_presend:
                        if row.status in {"reserved", "expired"}:
                            cur.execute(
                                "UPDATE reservations SET status = 'released', actual_tokens = 0, "
                                "tokens_known = 1, charge_tokens = 0, outcome = ?, settled_at = ? "
                                "WHERE reservation_id = ?",
                                (outcome, ts, row.reservation_id),
                            )
                            updated = _row_from_tuple(
                                cur.execute(
                                    f"SELECT {_RESERVATION_COLS} FROM reservations WHERE reservation_id = ?",
                                    (row.reservation_id,),
                                ).fetchone()
                            )
                            seq = self._next_seq(cur)
                            events.append(
                                {
                                    "seq": seq,
                                    "op": op_name,
                                    "key": {
                                        "reservation_id": row.reservation_id,
                                        "call_id": call_id,
                                        "attempt": attempt,
                                        "window_id": self.window_id,
                                    },
                                    "state_before": {"status": row.status, "charge_tokens": row.charge_tokens},
                                    "state_after": {
                                        "status": "released",
                                        "actual_tokens": 0,
                                        "tokens_known": 1,
                                        "charge_tokens": 0,
                                        "outcome": outcome,
                                    },
                                    "result": "released",
                                }
                            )
                            conn.execute("COMMIT")
                            self._emit_events(events)
                            return updated
                        if row.status == "released":
                            res_label = "idempotent" if row.outcome == outcome else "conflicting_settle"
                            if res_label == "conflicting_settle":
                                self._record_violation_tx(cur, "conflicting_settle")
                            seq = self._next_seq(cur)
                            events.append(
                                {
                                    "seq": seq,
                                    "op": op_name,
                                    "key": {
                                        "reservation_id": row.reservation_id,
                                        "call_id": call_id,
                                        "attempt": attempt,
                                        "window_id": self.window_id,
                                    },
                                    "state_before": {"status": "released", "charge_tokens": row.charge_tokens},
                                    "state_after": {"status": "released", "charge_tokens": row.charge_tokens},
                                    "result": res_label,
                                }
                            )
                            conn.execute("COMMIT")
                            self._emit_events(events)
                            return row
                        # dispatched, settled, expired_unknown
                        self._record_violation_tx(cur, "presend_error_after_dispatch")
                        seq = self._next_seq(cur)
                        events.append(
                            {
                                "seq": seq,
                                "op": op_name,
                                "key": {
                                    "reservation_id": row.reservation_id,
                                    "call_id": call_id,
                                    "attempt": attempt,
                                    "window_id": self.window_id,
                                },
                                "state_before": {"status": row.status, "charge_tokens": row.charge_tokens},
                                "state_after": {"status": row.status, "charge_tokens": row.charge_tokens},
                                "result": "refused:presend_error_after_dispatch",
                            }
                        )
                        conn.execute("COMMIT")
                        self._emit_events(events)
                        return row

                    # http_4xx or post-send failure
                    if is_4xx:
                        eff_actual: int | None = 0
                        tokens_known = 1
                        charge = 0
                        overage = 0
                    else:
                        eff_actual = actual_tokens
                        tokens_known = 1 if eff_actual is not None else 0
                        charge = eff_actual if tokens_known else row.reserved_tokens
                        overage = 1 if (tokens_known and eff_actual is not None and eff_actual > row.reserved_tokens) else 0

                    if row.status in {"reserved", "dispatched", "expired_unknown"}:
                        if row.status == "reserved":
                            self._record_violation_tx(cur, "settle_without_dispatch")
                        cur.execute(
                            "UPDATE reservations SET status = 'settled', actual_tokens = ?, "
                            "tokens_known = ?, charge_tokens = ?, outcome = ?, "
                            "overage_anomaly = ?, settled_at = ? WHERE reservation_id = ?",
                            (
                                eff_actual,
                                tokens_known,
                                charge,
                                outcome,
                                overage,
                                ts,
                                row.reservation_id,
                            ),
                        )
                        updated = _row_from_tuple(
                            cur.execute(
                                f"SELECT {_RESERVATION_COLS} FROM reservations WHERE reservation_id = ?",
                                (row.reservation_id,),
                            ).fetchone()
                        )
                        seq = self._next_seq(cur)
                        events.append(
                            {
                                "seq": seq,
                                "op": op_name,
                                "key": {
                                    "reservation_id": row.reservation_id,
                                    "call_id": call_id,
                                    "attempt": attempt,
                                    "window_id": self.window_id,
                                },
                                "state_before": {"status": row.status, "charge_tokens": row.charge_tokens},
                                "state_after": {
                                    "status": "settled",
                                    "actual_tokens": eff_actual,
                                    "tokens_known": tokens_known,
                                    "charge_tokens": charge,
                                    "outcome": outcome,
                                    "overage_anomaly": overage,
                                },
                                "result": "settled",
                            }
                        )
                        conn.execute("COMMIT")
                        self._emit_events(events)
                        return updated

                    if row.status == "settled":
                        if (
                            row.outcome == outcome
                            and row.actual_tokens == eff_actual
                            and row.tokens_known == tokens_known
                        ):
                            res_label = "idempotent"
                        else:
                            self._record_violation_tx(cur, "conflicting_settle")
                            res_label = "conflicting_settle"
                        seq = self._next_seq(cur)
                        events.append(
                            {
                                "seq": seq,
                                "op": op_name,
                                "key": {
                                    "reservation_id": row.reservation_id,
                                    "call_id": call_id,
                                    "attempt": attempt,
                                    "window_id": self.window_id,
                                },
                                "state_before": {"status": "settled", "charge_tokens": row.charge_tokens},
                                "state_after": {"status": "settled", "charge_tokens": row.charge_tokens},
                                "result": res_label,
                            }
                        )
                        conn.execute("COMMIT")
                        self._emit_events(events)
                        return row

                    v_kind = "settle_after_expiry" if row.status == "expired" else "settle_after_release"
                    self._record_violation_tx(cur, v_kind)
                    seq = self._next_seq(cur)
                    events.append(
                        {
                            "seq": seq,
                            "op": op_name,
                            "key": {
                                "reservation_id": row.reservation_id,
                                "call_id": call_id,
                                "attempt": attempt,
                                "window_id": self.window_id,
                            },
                            "state_before": {"status": row.status, "charge_tokens": row.charge_tokens},
                            "state_after": {"status": row.status, "charge_tokens": row.charge_tokens},
                            "result": f"refused:{v_kind}",
                        }
                    )
                    conn.execute("COMMIT")
                    self._emit_events(events)
                    return row
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
            finally:
                conn.close()

    def release_unsent(
        self,
        reservation_id: str,
        *,
        now: float | None = None,
    ) -> ReservationRow | None:
        ts = time.time() if now is None else float(now)
        events: list[dict[str, Any]] = []

        with self._thread_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    cur = conn.cursor()
                    raw = cur.execute(
                        f"SELECT {_RESERVATION_COLS} FROM reservations WHERE reservation_id = ?",
                        (reservation_id,),
                    ).fetchone()
                    if raw is None:
                        conn.execute("COMMIT")
                        return None
                    row = _row_from_tuple(raw)
                    if row.status == "reserved":
                        cur.execute(
                            "UPDATE reservations SET status = 'released', actual_tokens = 0, "
                            "tokens_known = 1, charge_tokens = 0, outcome = 'released_unsent', "
                            "settled_at = ? WHERE reservation_id = ?",
                            (ts, reservation_id),
                        )
                        updated = _row_from_tuple(
                            cur.execute(
                                f"SELECT {_RESERVATION_COLS} FROM reservations WHERE reservation_id = ?",
                                (reservation_id,),
                            ).fetchone()
                        )
                        seq = self._next_seq(cur)
                        events.append(
                            {
                                "seq": seq,
                                "op": "RELEASE_UNSENT",
                                "key": {
                                    "reservation_id": row.reservation_id,
                                    "call_id": row.call_id,
                                    "attempt": row.attempt,
                                    "window_id": row.window_id,
                                },
                                "state_before": {"status": "reserved", "charge_tokens": row.charge_tokens},
                                "state_after": {"status": "released", "charge_tokens": 0},
                                "result": "released",
                            }
                        )
                        conn.execute("COMMIT")
                        self._emit_events(events)
                        return updated

                    if row.status in {"released", "expired"}:
                        seq = self._next_seq(cur)
                        events.append(
                            {
                                "seq": seq,
                                "op": "RELEASE_UNSENT",
                                "key": {
                                    "reservation_id": row.reservation_id,
                                    "call_id": row.call_id,
                                    "attempt": row.attempt,
                                    "window_id": row.window_id,
                                },
                                "state_before": {"status": row.status, "charge_tokens": row.charge_tokens},
                                "state_after": {"status": row.status, "charge_tokens": row.charge_tokens},
                                "result": "idempotent",
                            }
                        )
                        conn.execute("COMMIT")
                        self._emit_events(events)
                        return row

                    self._record_violation_tx(cur, "release_after_dispatch")
                    seq = self._next_seq(cur)
                    events.append(
                        {
                            "seq": seq,
                            "op": "RELEASE_UNSENT",
                            "key": {
                                "reservation_id": row.reservation_id,
                                "call_id": row.call_id,
                                "attempt": row.attempt,
                                "window_id": row.window_id,
                            },
                            "state_before": {"status": row.status, "charge_tokens": row.charge_tokens},
                            "state_after": {"status": row.status, "charge_tokens": row.charge_tokens},
                            "result": "refused:release_after_dispatch",
                        }
                    )
                    conn.execute("COMMIT")
                    self._emit_events(events)
                    return row
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
            finally:
                conn.close()

    def expire_leases(self, *, now: float | None = None) -> int:
        ts = time.time() if now is None else float(now)
        events: list[dict[str, Any]] = []
        with self._thread_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    cur = conn.cursor()
                    count = self._reap_expired_tx(cur, ts, events)
                    conn.execute("COMMIT")
                    self._emit_events(events, actor="sweeper")
                    return count
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
            finally:
                conn.close()

    def verify_dispatched(self, lease: DispatchedLease) -> bool:
        if not isinstance(lease, DispatchedLease):
            return False
        with self._thread_lock:
            conn = self._connect()
            try:
                raw = conn.execute(
                    "SELECT status, window_id, call_id, attempt FROM reservations "
                    "WHERE reservation_id = ?",
                    (lease.reservation_id,),
                ).fetchone()
                if raw is None:
                    return False
                return (
                    str(raw[0]) == "dispatched"
                    and str(raw[1]) == lease.window_id
                    and str(raw[2]) == lease.call_id
                    and int(raw[3]) == lease.attempt
                )
            finally:
                conn.close()

    def record_adapter_dispatch(self, lease: DispatchedLease, *, actor: str = "adapter") -> int:
        """verify lease is dispatched, record per-process dispatch, and emit trace event."""

        if not isinstance(lease, DispatchedLease) or not self.verify_dispatched(lease):
            self.record_violation("unrecorded_judge_call")
            raise UnrecordedJudgeCallError(
                f"attempted dispatch without valid DispatchedLease: {lease!r}"
            )
        key = (lease.window_id, lease.call_id, lease.attempt, lease.reservation_id)
        with self._thread_lock:
            # Check for duplicate dispatch of same (window_id, call_id, attempt)
            for existing in self._observed_dispatches:
                if existing[:3] == key[:3]:
                    self.record_violation("unrecorded_judge_call")
                    raise UnrecordedJudgeCallError(
                        f"duplicate dispatch for ({lease.window_id}, {lease.call_id}, {lease.attempt})"
                    )
            self._observed_dispatches.append(key)
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    seq = self._next_seq(conn.cursor())
                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
            finally:
                conn.close()
        if self.tracer.enabled:
            self.tracer.emit_dispatch(
                seq=seq,
                actor=actor,
                call_id=lease.call_id,
                attempt=lease.attempt,
                reservation_id=lease.reservation_id,
                window_id=lease.window_id,
            )
        return seq

    def record_violation(self, kind: str) -> None:
        key = kind if kind.startswith("protocol_violation:") else f"protocol_violation:{kind}"
        with self._thread_lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    self._record_violation_tx(conn.cursor(), key)
                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
            finally:
                conn.close()

    def reconcile_dispatches(
        self,
        *,
        pid: int | None = None,
        host_env_id: str | None = None,
    ) -> dict[str, Any]:
        """reconcile adapter-observed dispatches against ledger rows for (window_id, pid, host_env_id)."""

        proc_id = os.getpid() if pid is None else int(pid)
        env_id = self.host_env_id if host_env_id is None else host_env_id
        with self._thread_lock:
            observed = [
                (w, c, a) for (w, c, a, _r) in self._observed_dispatches if w == self.window_id
            ]
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT window_id, call_id, attempt FROM reservations "
                    "WHERE window_id = ? AND pid = ? AND host_env_id = ? "
                    "AND dispatched_at IS NOT NULL",
                    (self.window_id, proc_id, env_id),
                ).fetchall()
            finally:
                conn.close()

        ledger_set = {(str(r[0]), str(r[1]), int(r[2])) for r in rows}
        observed_set = set(observed)
        unrecorded = sorted(observed_set - ledger_set)
        missing_adapter = sorted(ledger_set - observed_set)
        duplicates = len(observed) - len(observed_set)
        ok = not unrecorded and not missing_adapter and duplicates == 0
        if not ok:
            self.record_violation("unrecorded_judge_call")
        return {
            "ok": ok,
            "window_id": self.window_id,
            "pid": proc_id,
            "host_env_id": env_id,
            "observed_count": len(observed),
            "ledger_dispatched_count": len(ledger_set),
            "unrecorded": unrecorded,
            "missing_adapter": missing_adapter,
            "duplicates": duplicates,
        }

    def list_rows(self, *, window_id: str | None = None) -> list[ReservationRow]:
        win = self.window_id if window_id is None else window_id
        with self._thread_lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    f"SELECT {_RESERVATION_COLS} FROM reservations "
                    "WHERE window_id = ? ORDER BY created_at ASC, reservation_id ASC",
                    (win,),
                ).fetchall()
                return [_row_from_tuple(r) for r in rows]
            finally:
                conn.close()

    def summary(self, *, now: float | None = None) -> BudgetSummary:
        ts = time.time() if now is None else float(now)
        with self._thread_lock:
            conn = self._connect()
            try:
                cur = conn.cursor()
                (
                    spent_known,
                    unknown_charges,
                    active_reserved,
                    spent_calls,
                    active_reserved_calls,
                    overage_tokens,
                ) = self._totals_tx(cur)

                counts = cur.execute(
                    """
                    SELECT
                        COALESCE(SUM(CASE WHEN overage_anomaly = 1 THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN status = 'expired_unknown' OR (status = 'settled' AND tokens_known = 0) THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN status IN ('expired', 'expired_unknown') THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN status IN ('reserved', 'dispatched') AND lease_expires_at <= ? THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN dispatched_at IS NOT NULL THEN 1 ELSE 0 END), 0),
                        COALESCE(SUM(CASE WHEN status IN ('settled', 'released', 'expired', 'expired_unknown') THEN 1 ELSE 0 END), 0)
                    FROM reservations
                    WHERE window_id = ?
                    """,
                    (ts, self.window_id),
                ).fetchone()
                v_rows = cur.execute("SELECT kind, count FROM ledger_violations").fetchall()
            finally:
                conn.close()

        v_map = {str(k): int(v) for k, v in v_rows}
        for k, v in self.violations.snapshot().items():
            v_map[k] = max(v_map.get(k, 0), v)

        token_cap_ok = (
            self.cap_tokens is None
            or (spent_known + active_reserved + unknown_charges) <= (self.cap_tokens + overage_tokens)
        )
        call_cap_ok = (spent_calls + active_reserved_calls) <= self.cap_calls
        cap_ok = token_cap_ok and call_cap_ok
        if not cap_ok:
            v_map["protocol_violation:budget_overspend"] = (
                v_map.get("protocol_violation:budget_overspend", 0) + 1
            )

        return BudgetSummary(
            classifier=self.classifier,
            window_id=self.window_id,
            cap_tokens=self.cap_tokens,
            cap_calls=self.cap_calls,
            lease_ttl_s=self.lease_ttl_s,
            spent_known=spent_known,
            unknown_charges=unknown_charges,
            active_reserved=active_reserved,
            spent_calls=spent_calls,
            active_reserved_calls=active_reserved_calls,
            overage_tokens=overage_tokens,
            overage_anomaly_count=int(counts[0]),
            unknown_token_count=int(counts[1]),
            expired_lease_cleanup_count=int(counts[2]),
            stale_leases=int(counts[3]),
            dispatched_count=int(counts[4]),
            terminal_count=int(counts[5]),
            cap_check_ok=cap_ok,
            protocol_violations=dict(sorted(v_map.items())),
        )
