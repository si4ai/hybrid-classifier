# hybrid-classifier 0.1.1 concurrency protocol specification

Status: implemented in 0.1.1 and kept as the reference specification for the
concurrency protocols (SPIN modeling, code-to-protocol conformance, runtime
instrumentation). Target release: 0.1.1 (the instrumentation and budget
release after 0.1.0). The SPIN models are kept in the repository under verify/spin/.
Baseline: release/0.1.0 at commit 203069f2, package version
0.1.0 (pyproject.toml:7, src/hybrid_classifier/__init__.py:26).

This document specifies two protocols:

- Protocol A: cross-process Judge budget ledger (reserve -> dispatch -> settle /
  release, retries, crash recovery).
- Protocol B: PromotionStore atomic swap (concurrent promote, rollback, and
  lock-free readers).

Section 3 ties both to (1) a SPIN model, (2) code-to-protocol conformance checks,
and (3) runtime instrumentation checks.

Conventions: "0.1.0" means behavior observed in the baseline code, cited as
path:lines relative to src/hybrid_classifier/. "0.1.1" means the required target
behavior. Names marked NEW do not exist in 0.1.0 and are proposals for 0.1.1.
Role names only; no personal or machine names.

Revision History / SPIN Verification:
- Rev 0: initial protocol specification for review.
- Rev 1 (this revision): folds in the Auditor's SPIN 6.5.1 pass
  (SPIN models budget_ledger.pml and promotion_store.pml, driven by run.sh;
  14/14 checks matched expectation). Four counterexamples/races closed:
  1. Protocol A, Sec 1.7 T1/T2: replay of a dispatched row returned a reusable
     lease / no-op, allowing two provider sends on one (call_id, attempt)
     (counterexample depth 27). Closed by one-shot T2 claim, AlreadyDispatched
     on replay of dispatched, retries at attempt + 1, and reap-before-replay
     ordering in T1.
  2. Protocol A, Sec 1.5: settled rows with tokens_known = 0 were counted in
     both spent_committed and unknown_charges, and settled error rows were
     double-counted in spent_calls (counterexample depth 30). Closed by the
     disjoint spent_known / unknown_charges / spent_calls definitions.
  3. Protocol B, W7: crash after a rollback swapped current, followed by W7
     appending current, duplicated a history entry ([v1, v2, v1]), so the next
     default rollback resurrected v2 (counterexample depth 171). Closed by
     truncate-to-last-index reconciliation.
  4. Protocol B, W1/W2 unlocked staging/gating: stale-baseline promotion race.
     Closed by the W3 baseline_version == current CAS guard under loop.lock.
  Section 3 conformance and runtime instrumentation tightenings and the
  Section 4 decision locks from the same pass are folded in.

--------------------------------------------------------------------------------

## 0. Baseline: what 0.1.0 does today

### 0.1 Judge budget (Protocol A baseline)

| Fact | Evidence |
|---|---|
| JudgeBudget is an in-process counter guarded by threading.Lock, plus a threading.Semaphore(max_concurrency). | runtime/budget.py:8-43 |
| Fields: max_calls_per_run (default 200), max_concurrency (default 4), _used. try_consume(count=1) increments _used before the call; no token accounting exists. | runtime/budget.py:11-20, 32-39 |
| One JudgeBudget per loaded classifier handle, created at catalog load; never shared across processes and reset only by process restart. | runtime/catalog.py:197-201 |
| SinglePassScorer.score_items calls budget.try_consume(1) per gray-zone item and stops requesting Judge verdicts on the first refusal ("break"), so later items in the batch are not escalated. | runtime/scorer.py:112-118 |
| The Judge call runs under budget.semaphore; the whole batch is one judge.judge(judge_requests) call. | runtime/scorer.py:131-133 |
| Items not escalated fall back to prof.gray_fallback; EscalationRecord has judge_called and fallback_applied but no reason field, so a budget refusal is indistinguishable from "judge off" or "no verdict". | runtime/scorer.py:150-190; models.py:96-107 |
| Budget is consumed before the call and never returned on failure; retries are not implemented in any adapter. | runtime/scorer.py:116; judges/ |
| OpenAICompatibleJudge._post uses urllib.request.urlopen(req, timeout=self.timeout_s) (default 30.0 s) and does not request or read a usage block; exceptions propagate. One HTTP POST per item. | judges/openai_compatible.py:23-24, 36-48, 50-68 |
| Judge adapters: noop, file_queue, cli_stdio, openai_compatible (JudgeConfig.adapter). | runtime/catalog.py:53-66; config/schema.py:55-65 |
| JudgeConfig: adapter, mode, max_calls_per_run, max_concurrency, queue_dir, command, endpoint, model, api_key_env. No token cap, lease TTL, or ledger path. | config/schema.py:55-65; config/loader.py:100-109 |

Consequence: N concurrent hc processes can each spend up to max_calls_per_run,
so the effective cap is N * max_calls_per_run. There is no token cap, no
cross-process accounting, and no crash recovery.

### 0.2 Promotion store (Protocol B baseline)

On-disk layout (defaults from config/schema.py:23-24):

    artifacts/<classifier>/            ArtifactStore.root            runtime/artifacts.py:27-30
      v0001/, v0002/, ...              version dirs vNNNN            runtime/artifacts.py:33-41, 48-52
        head.json                      head.save(v_dir)              heads/linear_logistic.py:116-128, heads/prototype.py:70-81
        profiles.json                                                runtime/artifacts.py:98
        manifest.json                  classifier, version, head_type, labels, profiles, plus manifest_extra
      current -> vNNNN                 symlink, relative target      runtime/artifacts.py:31, 44-47
      promotions.json                  {"history": [...]}            loop/promote.py:157
    state/<classifier>/loop.lock       marker file                   runtime/locks.py:16
    state/<classifier>/audit.jsonl     loop audit, append mode       loop/pipeline.py:117, 145-157

There is no versions/ directory, no current.json, no history.json, no
store.lock, and no manifest content hash in 0.1.0. Protocol B keeps the 0.1.0
names above.

| Fact | Evidence |
|---|---|
| ArtifactStore._swap_current(version) checks the dir exists, creates symlink .current.tmp.<pid>, then os.replace onto current. No fsync of the symlink or directory. The temp name is per pid only, so two threads in one process share it. | runtime/artifacts.py:54-64 |
| ArtifactStore.save_and_promote writes the version dir, head, profiles, manifest, then swaps current to the new version. Used by hc train (catalog.train), so train output becomes current with no gate. | runtime/artifacts.py:66-118; runtime/catalog.py:258-303 |
| PromotionStore.save_candidate calls save_and_promote (candidate becomes current), then swaps current back to the previous version, or unlinks current if there was none. Between those two steps a reader that resolves current sees the un-gated candidate. | loop/promote.py:174-190 |
| Loop manifest_extra records trainer, loop_run_id, split_manifest_hash, train_items, heldout_items, gate (GateDecision.to_dict: promote, gate_profile, checks). Rejection is recorded only as gate.promote = false; the version dir is still written. | loop/pipeline.py:228-240; loop/promote.py:41-52 |
| PromotionStore.promote(version) swaps current and appends to history if not already last. It does not itself check the gate or that the version exists beyond _swap_current's is_dir check. | loop/promote.py:192-197 |
| PromotionStore._write_history writes .promotions.tmp.<pid> then os.replace; no fsync. | loop/promote.py:163-168 |
| promoted_versions(): history entries that exist, plus versions whose manifest gate.promote is true, plus non-loop versions (no gate and no loop_run_id key), minus any version whose gate.promote is false. | loop/promote.py:214-236 |
| rollback(--to-version T): FileNotFoundError if T is not a version dir; ValueError if T is not in promoted_versions(); on success swaps current and truncates history to T (or appends T). Default rollback walks promoted_history() back one promoted entry, skipping rejected or missing entries. | loop/promote.py:246-294 |
| hc loop rollback maps RuntimeError, ValueError, FileNotFoundError to a JSON error on stderr and exit code 2; success exits 0. | cli/main.py:217-234 |
| LoopPipeline.run and rollback take ClassifierLock. ClassifierLock is a threading.RLock (in-process only) plus a marker file loop.lock written on entry and unlinked on exit. It is not an OS advisory lock, so it does not serialize writers in different processes, and a crashed process leaves the marker behind (harmless, since nothing reads it as a lock). | loop/pipeline.py:170, 271-276; runtime/locks.py:11-33 |
| hc serve is a ThreadingHTTPServer; handlers call catalog.predict. ClassifierCatalog.load returns the cached handle if already loaded; predict does not re-read current. A running serve process therefore keeps serving the version loaded at first load until something in that process calls reload (loop promote/rollback reload only their own process). | daemon/server.py:17, 104-118; runtime/catalog.py:186-188, 241-245, 306-322 |
| ArtifactStore.load_current reads current, then loads head and profiles.json; manifest.json is not read or verified on load. | runtime/artifacts.py:120-128 |
| hc serve bind failure (port in use) prints JSON error and exits 2. | cli/main.py:157-169 |

Consequence for P1/P2: 0.1.0 has an exposure window in save_candidate, no
cross-process writer serialization, no durability (fsync), no content-hash
verification, and serve does not observe promotions made by other processes.

--------------------------------------------------------------------------------

## 1. Protocol A: cross-process Judge budget ledger

### 1.1 Actors

- Callers C1..CN: processes or threads that may escalate to the Judge:
  hc predict (in-process), hc predict --daemon-url (via serve), hc serve request
  threads (ThreadingHTTPServer), hc loop run (held-out evaluation uses
  allow_judge=False today, runtime/catalog.py:334, but loop Judge use is in
  scope if added). Callers may crash at any point.
- Judge adapter (JudgeAdapter.judge, protocols.py:88-93): the only component
  allowed to dispatch. Outcomes per attempt: success; HTTP 4xx (rejected, no
  generation); HTTP 5xx; connect failure / timeout before send; timeout after
  send; malformed response after a billed generation.
- Sweeper (optional, NEW): any caller or a periodic task that expires leases.
  Expiry is also performed opportunistically inside RESERVE, so no dedicated
  process is required.
- Ledger (NEW): one SQLite database per budget scope.

### 1.2 Scope, location, atomic boundary

- Ledger path (NEW): <runtime.state_dir>/<classifier>/judge_budget.sqlite3
  (default state/<classifier>/judge_budget.sqlite3). One ledger per classifier,
  matching the per-classifier budget rule (runtime/budget.py:1, 8-9).
- Scope of a cap: the ledger file. All processes on one host that share
  state_dir share the cap. Ledgers on different hosts or environments are
  independent; a cross-environment cap is out of scope for 0.1.1.
- Journal mode WAL; every transition runs in one BEGIN IMMEDIATE transaction
  (acquires the RESERVED lock before reading), with busy_timeout set (proposed
  5000 ms) and synchronous=FULL so a committed reservation survives power loss.
- Interface (NEW): typing.Protocol BudgetLedger with reserve, mark_dispatched,
  settle_success, settle_error, release_unsent, expire_leases, summary. A
  POSIX alternative (fcntl.flock/lockf on a lock file plus atomic rewrite) is
  conformant only if each transition is one critical section of that lock with
  the same pre/postconditions. SQLite is the reference implementation.
- Time: lease expiry compares wall-clock epoch seconds from the ledger host.
  Assumption: all callers share one host clock (single-host state_dir). Clock
  steps are tolerated by making TTL generous relative to judge timeout.

### 1.3 Schema (NEW)

    CREATE TABLE budget_config (
        classifier      TEXT PRIMARY KEY,
        cap_tokens      INTEGER,            -- NULL = no token cap
        cap_calls       INTEGER NOT NULL,   -- maps from judge.max_calls_per_run
        lease_ttl_s     REAL    NOT NULL,
        window_id       TEXT    NOT NULL,   -- budget window; reset starts a new window
        updated_at      REAL    NOT NULL
    );

    CREATE TABLE reservations (
        reservation_id   TEXT PRIMARY KEY,  -- uuid minted by reserve
        window_id        TEXT    NOT NULL,
        call_id          TEXT    NOT NULL,  -- one logical Judge request (one item)
        attempt          INTEGER NOT NULL,  -- 1-based
        status           TEXT    NOT NULL CHECK (status IN
                           ('reserved','dispatched','settled','released','expired','expired_unknown')),
        reserved_tokens  INTEGER NOT NULL,  -- worst case = prompt_tokens + max_tokens
        actual_tokens    INTEGER,           -- NULL = unknown or not applicable
        tokens_known     INTEGER NOT NULL DEFAULT 0,  -- 1 iff actual_tokens is authoritative
        charge_tokens    INTEGER NOT NULL,  -- tokens counted against the cap for this row
        outcome          TEXT,              -- success|http_4xx|http_5xx|timeout_pre_send|
                                            -- timeout_post_send|connect_error|malformed_response|
                                            -- caller_crash|lease_expired|budget_denied(n/a)
        overage_anomaly  INTEGER NOT NULL DEFAULT 0,
        pid              INTEGER NOT NULL,
        host_env_id      TEXT    NOT NULL,  -- non-identifying environment id
        created_at       REAL    NOT NULL,
        dispatched_at    REAL,
        lease_expires_at REAL    NOT NULL,
        settled_at       REAL,
        UNIQUE (window_id, call_id, attempt)
    );

Notes:
- The requested status set (reserved|settled|released|expired) is extended with
  dispatched and expired_unknown so pre-send and post-send loss are distinct.
- charge_tokens makes S1 a direct SUM. It is redundant with status and
  reserved/actual tokens and must equal the derivation in 1.5 (checked by S3).
- UNIQUE includes window_id so a new budget window may reuse call ids.

### 1.4 call_id and attempt identity

- call_id = sha256(classifier | run_or_request_id | item_id | prompt_sha256),
  stable across retries of the same logical request and across a replay of the
  same request by a restarted caller only if the caller persists
  run_or_request_id. Otherwise a new process gets new call_ids (replays are
  then new calls, which is safe: they reserve again).
- attempt starts at 1 and increments by 1 per retry of the same call_id.
- prompt_tokens: provider tokenizer count if available, else a conservative
  upper bound (UTF-8 byte length of the serialized request is always >= token
  count for byte-level BPE tokenizers). max_tokens: the value sent to the
  provider; 0.1.1 must send an explicit max_tokens so the bound holds.

### 1.5 Charge derivation (defines spent and reserved)

For each row in the current window:

    charge(row) =
      reserved_tokens   if status in (reserved, dispatched)
      0                 if status = released
      0                 if status = expired            (was reserved: never sent)
      reserved_tokens   if status = expired_unknown    (was dispatched: conservative)
      actual_tokens     if status = settled and tokens_known = 1
      reserved_tokens   if status = settled and tokens_known = 0

Disjoint derived totals (each row contributes to at most one token total):

    spent_known     = SUM(charge_tokens) WHERE status = 'settled' AND tokens_known = 1
    unknown_charges = SUM(charge_tokens) WHERE status = 'expired_unknown'
                                         OR (status = 'settled' AND tokens_known = 0)
    active_reserved = SUM(reserved_tokens) WHERE status IN ('reserved', 'dispatched')
    spent_calls     = COUNT(*) WHERE status IN ('settled', 'expired_unknown')
    active_reserved_calls = COUNT(*) WHERE status IN ('reserved', 'dispatched')

The former spent_committed (SUM(charge) over all settled rows) is retired: it
overlapped unknown_charges on settled rows with tokens_known = 0. There is no
spent_committed anywhere in this specification; S1, T1 admission, and the
runtime cap_check use spent_known (the revision note above names
spent_committed only to describe the retired formula).
For settled rows with tokens_known = 0, charge_tokens = reserved_tokens, so
SUM(charge_tokens) equals the conservative worst-case charge.
spent_calls counts every settled row (success or error outcome) and every
expired_unknown row exactly once; settled error rows are not counted a second
time.

Terminal states: settled, released, expired, expired_unknown.
Active states: reserved, dispatched.

### 1.6 Expiry policy (chosen: conservative for post-send, free for pre-send)

- A lease that expires in reserved (never dispatched) becomes expired with
  charge 0: the adapter marks dispatched before sending, so a row still in
  reserved provably never reached the provider.
- A lease that expires in dispatched becomes expired_unknown with
  actual_tokens NULL and charge reserved_tokens: the request may have been
  billed, so the worst case stays charged. A crash after send can therefore
  never free budget.
- Late completion: if the original caller later settles an expired_unknown
  row, the row moves to settled with the reported actual_tokens. The total
  cannot rise above the cap from this step unless the provider reports
  actual > reserved, which is recorded as overage_anomaly. A late settle of
  an expired row is refused and logged as
  protocol_violation:settle_after_expiry, because an expired row was never
  dispatched.
- Liveness assumption: lease_ttl_s > judge timeout_s + margin (proposed
  lease_ttl_s = 2 * timeout_s, timeout_s default 30.0). A live caller renews
  nothing; it must settle or release before expiry. If the provider is slower
  than the TTL, the caller's settle still applies as a late completion.

### 1.7 Transitions

Each transition is one BEGIN IMMEDIATE transaction unless noted. "Guard" is the
precondition; if a guard fails with no listed alternative, the transaction
rolls back and returns the named result.

T0 INIT (first open)
  Guard: budget_config row absent.
  Update: insert budget_config(cap_tokens, cap_calls, lease_ttl_s, window_id).
  Post: caps fixed for the window. Changing caps mid-window is a config change
  recorded with updated_at; lowering a cap below current usage blocks new
  reservations but does not revoke active leases.

T1 RESERVE(call_id, attempt, worst_case_tokens)
  1. Reap (runs FIRST): for every row with status in (reserved, dispatched)
     and lease_expires_at <= now: reserved -> expired (charge 0);
     dispatched -> expired_unknown (charge reserved_tokens).
     An expired reserved or dispatched row for this (call_id, attempt) is
     therefore already terminal before the replay check below inspects it.
  2. Idempotent replay: if a row for (window_id, call_id, attempt) exists:
     - status = reserved: return the existing LeaseToken with replay=true
       (no new charge). Only the one-shot T2 claim decides who may send.
     - status = dispatched: return AlreadyDispatched (no lease, never a
       re-usable dispatch lease). The caller must not send for this attempt;
       a retry allocates attempt + 1 via a new T1.
     - status terminal (settled, released, expired, expired_unknown): return
       AlreadyTerminal(row); the caller must not dispatch again for this
       attempt (a retry allocates attempt + 1).
  3. Admission:
       spent_known + active_reserved + unknown_charges + worst_case_tokens
         <= cap_tokens        (skipped if cap_tokens is NULL)
       AND spent_calls + active_reserved_calls + 1 <= cap_calls
  4a. Denied: insert nothing into reservations; return BudgetDenied. The
      caller records the item as unescalated:budget (see 1.9) and must not
      call the Judge.
  4b. Granted: insert row(status=reserved, reserved_tokens=worst_case_tokens,
      charge_tokens=worst_case_tokens, lease_expires_at=now+lease_ttl_s, pid,
      host_env_id). Return LeaseToken(reservation_id, call_id, attempt,
      lease_expires_at).
  Post: S1 holds; at most one row per (window_id, call_id, attempt).

T2 MARK_DISPATCHED(reservation_id)   (adapter, immediately before send)
  One-shot claim: transitions reserved -> dispatched ONLY.
  Guard: row.status = reserved.
  Update: status = dispatched, dispatched_at = now. Return a distinct
  DispatchedLease (see 1.8); only a DispatchedLease authorizes a send.
  Alternatives: status = dispatched -> AlreadyDispatched; the adapter must
  NOT send (another caller already claimed this attempt). status terminal
  (including a lease reaped to expired / expired_unknown) -> LeaseLost; the
  adapter must NOT send (the lease expired; a send now would be an unreserved
  call). After AlreadyDispatched or LeaseLost, any retry allocates
  attempt + 1 via a new T1.
  Post: from here on any loss of the caller is charged conservatively.
  Why: separates pre-send failure (provably unbilled, release to 0) from
  post-send timeout or crash (possibly billed, charge worst case).

T3 SETTLE_SUCCESS(call_id, attempt, actual_tokens)
  Guard: row.status in (reserved, dispatched, expired_unknown).
    If row.status = reserved the adapter skipped T2: accept, but log
    protocol_violation:settle_without_dispatch.
  Update: status = settled, actual_tokens = value (or NULL),
    tokens_known = 1 if the provider returned usage, else 0;
    charge_tokens = actual_tokens if known else reserved_tokens;
    if known and actual_tokens > reserved_tokens: overage_anomaly = 1 and
    charge actual_tokens (never hide real spend);
    settled_at = now.
  Idempotent replay: status = settled -> if the stored outcome and tokens
    match, return the stored row unchanged; if they differ, keep the stored
    row and log protocol_violation:conflicting_settle.
  Other terminal (released, expired): refuse, log
    protocol_violation:settle_after_release.

T4 SETTLE_ERROR(call_id, attempt, outcome, actual_tokens_or_unknown)
  Case pre-send (outcome in connect_error, timeout_pre_send; row.status =
  reserved): status = released, charge 0, actual_tokens = 0, tokens_known = 1.
  Case provider rejected before generation (http_4xx, row dispatched):
  status = settled, actual_tokens = 0, tokens_known = 1, charge 0. The call
  still counts as one call against cap_calls (a request was sent).
  Case post-send failure (http_5xx, timeout_post_send, malformed_response):
  status = settled, actual_tokens = reported usage or NULL; charge =
  actual_tokens if known else reserved_tokens (never 0 when unknown).
  Idempotent on (call_id, attempt) as in T3.
  Retry: a retry is a new RESERVE(call_id, attempt + 1, ...) and passes
  admission again; it counts against both caps. Totals are always derived
  from per-attempt rows (1.5), never from caller-side counters.

T5 RELEASE_UNSENT(reservation_id)   (caller decided not to send after reserve)
  Guard: row.status = reserved.
  Update: status = released, charge 0.
  dispatched -> refused (must settle as error instead).

T6 LEASE_EXPIRE(reservation_id)   (sweeper, or step 1 of T1)
  Guard: status in (reserved, dispatched) and lease_expires_at <= now.
  Update: reserved -> expired (charge 0); dispatched -> expired_unknown
  (actual_tokens NULL, charge reserved_tokens).

T7 LATE_SETTLE(reservation_id, ...)
  expired_unknown -> settled per T3/T4 rules. expired -> refused unless the
  adapter proves no send (then expired -> released, charge 0).

Transition table (rows = from-state, columns = event):

    from \ event     RESERVE replay     MARK_DISPATCHED    SETTLE_SUCCESS  SETTLE_ERROR pre  SETTLE_ERROR post  RELEASE_UNSENT  LEASE_EXPIRE
    (absent)         -                  -                  violation       -                 -                  -               -
    reserved         return lease       dispatched         settled*        released          settled            released        expired
    dispatched       AlreadyDispatched  AlreadyDispatched  settled         violation         settled            violation       expired_unknown
    settled          AlreadyTerminal    no-op/violation    idempotent      idempotent        idempotent         violation       no-op
    released         AlreadyTerminal    violation          violation       idempotent        violation          idempotent      no-op
    expired          AlreadyTerminal    violation          violation       late->released    violation          idempotent      no-op
    expired_unknown  AlreadyTerminal    violation          settled(late)   violation         settled(late)      violation       no-op
    * logged as protocol_violation:settle_without_dispatch
    T1 reap (step 1) runs before the RESERVE replay check, so a reserved or
    dispatched row whose lease has expired is shown in its expired or
    expired_unknown row above, not as reserved or dispatched.

### 1.8 Caller sequence (normative)

    tok = ledger.reserve(call_id, attempt, prompt_tokens + max_tokens)
    if tok is BudgetDenied: tag item unescalated:budget; use gray_fallback; stop
    if tok is AlreadyDispatched or AlreadyTerminal: do not send for this
        attempt; a retry allocates attempt + 1 and repeats from reserve
    dl = ledger.mark_dispatched(tok.reservation_id)  # inside the adapter; one-shot
    if dl is AlreadyDispatched or LeaseLost: do not send for this attempt;
        a retry allocates attempt + 1 and repeats from reserve
    try: resp = adapter.send(request, lease=dl)     # adapter refuses send without a DispatchedLease
    except PreSendError as e:  ledger.settle_error(..., pre_send)
    except PostSendError as e: ledger.settle_error(..., post_send)
    else: ledger.settle_success(..., usage_tokens_or_unknown)
    on retryable error and retries left: attempt += 1; repeat from reserve

The Judge adapter MUST require a DispatchedLease argument for any dispatch
that incurs provider cost, and MUST verify the token names a row in status
dispatched. DispatchedLease is a type distinct from LeaseToken, returned only
by a successful one-shot mark_dispatched (T2: reserved -> dispatched);
alternatively, T2 runs inside the Judge adapter base _dispatch_with_lease,
which performs the claim and the send together. Either way, an un-claimed
LeaseToken cannot be used to dispatch, and a replayed token cannot dispatch
twice. At most one provider send occurs per (call_id, attempt). Adapters with no provider cost (noop) need no lease; file_queue
and cli_stdio are treated as cost-bearing for call caps (they consume Judge
capacity) and token caps only if usage is reported.

### 1.9 Honest accounting of budget refusals

- EscalationRecord (models.py:96-107) gains NEW field escalation_status with
  values judged | unescalated:budget | unescalated:judge_off |
  unescalated:no_verdict | unescalated:error.
- Items tagged unescalated:budget are excluded from the numerator of
  resolved_locally_pct and from savings-vs-LLM-only figures; they are reported
  separately as budget_unescalated_count / rate. The LLM-only baseline is
  measured on the same sample.

### 1.10 Invariants

Safety (must hold in every reachable state):

S1 No overspend.
  spent_known + active_reserved + unknown_charges
    <= cap_tokens + SUM(actual_tokens - reserved_tokens) over rows with overage_anomaly = 1
  and
  spent_calls + active_reserved_calls <= cap_calls
  where spent_known, active_reserved, unknown_charges, spent_calls, and
  active_reserved_calls are the disjoint definitions in 1.5.
  English: committed known, held, and conservative-unknown charges never
  exceed the caps, except by provider-reported overage, which is flagged,
  never silent.

S2 Idempotency / no double count.
  For every (window_id, call_id, attempt) there is at most one row, and
  replaying any transition with identical arguments leaves every row and every
  derived total unchanged.
  A replay of T1 or T2 on a dispatched row returns AlreadyDispatched and
  changes nothing.
  English: retries and replays cannot reserve or charge twice.

S6 Single dispatch per attempt.
  For every (window_id, call_id, attempt), the number of provider sends is
  at most 1 (provider_sends <= 1).
  English: one attempt is sent to the provider at most once; a retry is a new
  attempt.

S3 Accounting conservation.
  In every state, ledger summary totals equal the SUM/COUNT derivations in 1.5
  over reservations, and every row's charge_tokens equals charge(row).
  English: summaries are views over attempt records, never independent counters.

S4 No unreserved Judge call.
  Every cost-bearing dispatch observed at the adapter corresponds to a row
  whose status was dispatched (or later settled/expired_unknown) with the
  same (call_id, attempt) at send time.
  English: no Judge request leaves without an active lease.

S5 Terminal stability.
  Once a row is settled or released, no transition other than an idempotent
  replay changes it. expired may only become released; expired_unknown may
  only become settled.

Liveness (under weak fairness of callers, sweeper, and ledger lock grants,
and assuming every Judge call returns or times out within a bounded time):

L1 Lease progress.
  Every row in reserved or dispatched eventually reaches settled, released,
  expired, or expired_unknown.
  Promela: [] (active(r) -> <> terminal(r)) for each modeled row r.

L2 No deadlock.
  The ledger lock is always eventually released (transactions are finite), so
  some caller can always make progress while work remains.

--------------------------------------------------------------------------------

## 2. Protocol B: PromotionStore atomic swap

### 2.1 Actors

- Writers: hc loop run (stages a candidate, gate decides, promotes on pass;
  loop/pipeline.py:160-243), hc loop rollback [--to-version T]
  (cli/main.py:217-234), hc train (save_and_promote, no gate;
  runtime/catalog.py:296-302). Writers may run in different processes.
- Readers: hc serve request threads, hc predict (in-process), daemon clients.
- Crashes: a writer may crash at any step; readers never write.

### 2.2 Shared state and atomic boundary (0.1.1 target, 0.1.0 names kept)

- Version directory artifacts/<classifier>/vNNNN/ containing head.json,
  profiles.json, manifest.json. Immutable after staging completes.
- manifest.json gains NEW fields:
  - "files": {"head.json": "<sha256>", "profiles.json": "<sha256>"}
  - "manifest_sha256": sha256 over the canonical JSON of the manifest without
    this field
  - "status": "staged" | "promoted" | "rejected" (loop candidates);
    non-loop versions written by hc train are treated as promoted (as
    promoted_versions() does today, loop/promote.py:232-233).
  Because a version dir is immutable, the gate outcome for a staged candidate
  is written before the directory is published (staging writes to a temp dir,
  see W1), or recorded in a separate per-version gate record. Chosen: stage
  into artifacts/<classifier>/.staging.<pid>.<nonce>/, write all files, run the
  gate, write manifest with status, fsync files and dir, then os.rename the
  staging dir to vNNNN under the writer lock. Published version dirs are
  never modified afterwards.
- Current pointer: the existing symlink artifacts/<classifier>/current.
  Swap: os.symlink(v, .current.tmp.<pid>.<nonce>) ; fsync not possible on a
  symlink itself; os.replace(tmp, current) ; fsync the directory fd. Readers
  resolve current with os.readlink, which returns either the old or the new
  target, never a partial value. (If a future change moves to a current.json
  pointer file, the same temp + fsync + os.replace + dir fsync sequence
  applies; not required for 0.1.1.)
- History: artifacts/<classifier>/promotions.json, written as
  .promotions.tmp.<pid>.<nonce>, fsync(file), os.replace, fsync(dir).
- Writer lock (NEW cross-process): exclusive fcntl.flock on
  state/<classifier>/loop.lock held for the whole write critical section.
  flock is released by the kernel when the holder exits, so a crashed writer
  never leaves a stale lock. The existing threading.RLock stays for in-process
  threads. Writers acquire the lock before choosing the next version number.
- Readers take no lock.

### 2.3 Version states

    absent -> staged(status=promoted-candidate, gate passed)   W1 then W2 pass
    absent -> staged(status=rejected)                          W1 then W2 fail
    staged(passed) -> current                                  W3 PROMOTE
    non-loop version (hc train) -> current                     W6 TRAIN_PUBLISH
    current -> previous current (still promoted)               W4/W5 ROLLBACK
    promoted, not current -> current                           W5 ROLLBACK --to-version

"Promoted set" P = promoted_versions() as defined in loop/promote.py:214-236.

### 2.4 Transitions

W1 STAGE_VERSION (no lock needed until publish; version number chosen under lock)
  Record baseline_version = os.readlink(current) (or absent) at the start of
  the loop run, before staging.
  Write head.json, profiles.json into .staging.<pid>.<nonce>/; compute sha256
  per file; fsync each file.
  Post: nothing visible under vNNNN; current unchanged.

W2 GATE_EVALUATE (unlocked staging/gating, like W1)
  PromotionGate.decide (loop/promote.py:63-150) returns GateDecision.
  Write manifest.json with gate, status = promoted-candidate if
  decision.promote else rejected, files hashes, manifest_sha256; fsync.
  Under writer lock: choose next vNNNN, rename staging dir to vNNNN, fsync
  artifacts/<classifier>/.
  If rejected: append nothing to current; current unchanged; record the
  decision in state/<classifier>/audit.jsonl (loop/pipeline.py:145-157).
  Post: current unchanged; rejected version never in P.

W3 PROMOTE(v, baseline_version)   (under writer lock)
  Guard: vNNNN exists; manifest readable; manifest_sha256 and file hashes
  verify; v in P or manifest status marks gate passed; for loop versions
  gate.promote = true.
  CAS guard (stale baseline): because W1/W2 staging and gating run unlocked,
  compare baseline_version (recorded at W1) with os.readlink(current) while
  holding loop.lock. If baseline_version != current, another writer promoted
  or rolled back while the candidate was gating: fail with
  StaleBaselineError, no change to current or history; the candidate stays
  published but not current and may be re-gated against the new baseline.
  Update: swap current -> v (temp symlink, os.replace, dir fsync); append v to
  promotions.json history if not last (atomic rewrite, fsync); release lock.
  Guard fails: no change to current or history; error.
  Serialized alternative (not chosen): keep loop.lock held across the whole
  LoopPipeline.run (W1 through W3), which excludes other writers during
  staging and gating at the cost of holding the writer lock for the gate
  duration. The CAS guard is chosen so staging and gating stay unlocked.
  Note: 0.1.0 promote() does not check the gate (loop/promote.py:192-197);
  0.1.1 adds the guard so P1 does not rely on the caller.

W4 ROLLBACK() default   (under writer lock)
  Compute promoted_history(); find the promoted entry before current (or the
  latest promoted if current is rejected/unset), loop/promote.py:276-294.
  None found: RuntimeError, exit 2, no change.
  Else swap current -> target; rewrite history to the prefix; fsync; unlock.

W5 ROLLBACK(T) explicit   (under writer lock)
  T not a version dir: FileNotFoundError, exit 2, no change.
  T not in P (gate-rejected or never promoted): ValueError, exit 2, no change.
  Else swap current -> T; history := history[: index(T) + 1] or append T;
  fsync; unlock.

W6 TRAIN_PUBLISH   (hc train; under writer lock)
  Stage as W1, manifest without gate or loop_run_id, publish vNNNN, swap
  current -> vNNNN, append history. Counts as promoted.

W7 CRASH_WRITER (any time)
  flock released by kernel. Leftover .staging.*, .current.tmp.*,
  .promotions.tmp.* files are ignored by list_versions (it requires
  directories named v<digits> and not symlinks, runtime/artifacts.py:35-41)
  and are removed by the next writer under the lock.
  Crash between current swap and history rewrite: current is a promoted
  version; history may lag (after a promote) or may still list versions after
  current (after a rollback). Recovery (W7 reconciliation): the next writer,
  under the lock, reconciles history as follows, if current is in P:
    - if current is already present in history: truncate to
      history[:last_index(current) + 1];
    - only if current is not present in history: append current.
  Never append a current that already appears in history. Appending after a
  rollback crash would produce a duplicate such as [v1, v2, v1], and the next
  default rollback would then resurrect v2. Rollback uses
  promoted_versions(), which does not depend on history alone, so a lagging
  history cannot resurrect a rejected version.

R1 SERVE_READ / PREDICT_READ   (lock-free)
  1. v = os.readlink(artifacts/<classifier>/current), read once per request.
  2. If the process holds a loaded snapshot for v with verified hashes, use it.
     Otherwise load vNNNN/manifest.json, verify manifest_sha256 and each file
     hash, load head and profiles, cache the immutable snapshot keyed by v.
     Legacy 0.1.0 compatibility: a manifest written by 0.1.0 has no
     manifest_sha256 (absent or null) and no files hash map; it is accepted
     as a legacy unhashed version when head.json and profiles.json exist and
     load cleanly. A manifest that carries a files hash map but no
     manifest_sha256, or a manifest_sha256 that is empty, malformed, or
     mismatched, still fails closed with manifest_hash_mismatch. Versions
     written by 0.1.1 always record manifest_sha256, so the next train or
     promotion moves current to a strictly verified version.
  3. Pin that snapshot for the whole request; Prediction.artifact_version = v.
  4. Verification failure: do not serve v; respond with an error (HTTP 500
     with code artifact_integrity, or CLI exit 2) and log
     protocol_violation:manifest_hash_mismatch. Never fall back silently to a
     different version.
  5. current absent (no promoted version yet): existing behavior, 409 "has no
     trained artifact yet" in serve (daemon/server.py:121-127).
  Old version dirs are never deleted or modified in place while any reader may
  hold them; 0.1.1 adds no deletion. Garbage collection, if added later, must
  keep every version that is current or was current within a grace window
  longer than the longest request.

### 2.5 Invariants

P1 No rejected or un-staged version ever active.
  Always: current is absent, or readlink(current) names an existing published
  vNNNN whose manifest status is not rejected and whose gate.promote is not
  false, and which is in P (or is a non-loop train version).
  English: current never points at a gate-rejected, staging, or missing
  version. (0.1.0 violates this transiently inside save_candidate,
  loop/promote.py:181-189.)

P2 No torn or partial read.
  For every request, all artifacts used belong to one version v, v was the
  value of current at request start or a previously verified snapshot of it,
  and v's hashes verified.
  English: a request sees one complete, hash-verified model version.

P3 Serialized writer history.
  Writer critical sections never overlap (at most one holder of the writer
  lock). promotions.json is always parseable JSON with a "history" list; every
  successful promote/rollback is reflected in history after reconciliation;
  no history entry with gate.promote = false is ever returned as a rollback
  target.
  After reconciliation, history contains no duplicate entries caused by W7,
  and a promote only applies when baseline_version == current at W3.
  English: concurrent promotes and rollbacks lose no update, never corrupt
  history, never resurrect a rejected version.

P4 Lock-free read progress.
  R1 never acquires the writer lock; a reader completes in a bounded number of
  steps regardless of writer state (except for filesystem I/O latency).
  English: readers never block on writers and never deadlock with them.

P5 Crash atomicity.
  After any writer crash, current is either its pre-transition or its
  post-transition value, and P1 holds.

--------------------------------------------------------------------------------

## 3. Verification tie-in

### 3.1 SPIN model scope and abstraction map

Model files, located under verify/spin/ in the repository:

    verify/spin/budget_ledger.pml
    verify/spin/promotion_store.pml
    verify/spin/run.sh          (runs all 14 checks and compares expectations)
    verify/spin/README.md       (assumptions, bounds, run commands, results)

Protocol A model (budget_ledger.pml):
- Bounds: N = 3 caller processes; cap_calls CAP = 4; token cap modeled in
  units where each attempt reserves W = 1 unit and actual is 0..W (plus one
  overage case W+1); at most A = 2 attempts per call; K = 2 logical calls per
  caller. Ledger lock modeled as an atomic test-and-set with bounded wait.
- Time: one global tick process or lease expiry modeled as a nondeterministic
  choice "expire now" enabled only for rows that are active, which
  over-approximates real time safely for safety properties; for L1, expiry is
  weakly fair.
- Judge outcomes per dispatch: success_known, success_unknown, reject_4xx,
  error_5xx, timeout_pre_send, timeout_post_send; caller crash enabled in
  reserved and dispatched.
- Replay: a caller may repeat RESERVE or SETTLE for the same (call_id,
  attempt).

    Promela element               Python (0.1.1 target)
    ----------------------------  ----------------------------------------------
    chan/lock ledger_lock         BEGIN IMMEDIATE on judge_budget.sqlite3
    byte status[ROWS]             reservations.status
    byte charge[ROWS]             reservations.charge_tokens
    byte row_call[ROWS], attempt  reservations.call_id, reservations.attempt
    byte cap_tokens, cap_calls    budget_config.cap_tokens, cap_calls
    inline reserve(...)           BudgetLedger.reserve
    inline mark_dispatched(...)   BudgetLedger.mark_dispatched
    inline settle_success(...)    BudgetLedger.settle_success
    inline settle_error(...)      BudgetLedger.settle_error
    inline release_unsent(...)    BudgetLedger.release_unsent
    inline lease_expire(...)      BudgetLedger.expire_leases
    proctype Caller(i)            SinglePassScorer.score_items escalation path
                                  (runtime/scorer.py:106-133) + adapter
    proctype Judge                JudgeAdapter.judge outcomes
    proctype Sweeper              BudgetLedger.expire_leases
    dispatch counter per row      adapter-observed sends (S4)
    S1..S5                        assert / never claims; L1, L2 ltl formulas

Protocol B model (promotion_store.pml):
- Bounds: M = 2 writers (one promoter/loop, one rollback; a train writer may
  replace one), R = 2 readers; V = 3 version slots; history length <= 4.
- Crash: writers may crash between any two visible steps (stage publish,
  current swap, history write); lock released on crash.
- Pointer modeled as one variable holding a version id or none (readlink is
  atomic); staging modeled as a per-slot published flag.
- Gate result per staged version is nondeterministic pass/fail.

    Promela element               Python (0.1.0 baseline -> 0.1.1 target)
    ----------------------------  ----------------------------------------------
    byte current                  artifacts/<classifier>/current symlink;
                                  ArtifactStore._swap_current (runtime/artifacts.py:54-64)
    bit published[V]              vNNNN directory exists (list_versions)
    byte vstatus[V]               manifest gate.promote / NEW status
    bit ingate_passed[V]          PromotionStore.promoted_versions (loop/promote.py:214-236)
    byte history[H], hlen         promotions.json; _read_history/_write_history
    bit writer_lock               ClassifierLock (runtime/locks.py) -> flock on loop.lock
    proctype LoopWriter           LoopPipeline.run stage 5 (loop/pipeline.py) calling
                                  PromotionStore.save_candidate / promote
    proctype RollbackWriter       LoopPipeline.rollback -> PromotionStore.rollback
    proctype TrainWriter          ClassifierCatalog.train -> save_and_promote
    proctype Reader               DaemonService.classify / ClassifierCatalog.predict
                                  -> ClassifierHandle.predict
    byte snap[R]                  version pinned by a request (NEW per-request pin)
    bit verified[R]               NEW manifest hash verification

Checks to run: safety assertions for S1-S5 and P1-P5 in exhaustive mode within
bounds; ltl L1/L2 with weak fairness; report state counts, depth reached, and
memory. Any counterexample is mapped back to a Python scenario and added as a
regression test.

### 3.2 Code-to-protocol conformance checks (CI / test suite)

Transition trace emitter (NEW, opt-in via env HC_TRACE_PATH or config):
- One JSONL file per process: state/<classifier>/trace.<pid>.<run_id>.jsonl,
  one write() per line of a complete record, fsync at process exit.
- Trace ordering: "seq" is a monotonic commit sequence number assigned
  INSIDE the BEGIN IMMEDIATE transaction (Protocol A) and INSIDE the flock
  critical section (Protocol B), from a counter stored with the ledger /
  store state, so it totally orders committed transitions across processes.
  Wall-clock "ts" is informational only and is never used for ordering,
  because it can invert across processes.
- Record: {"seq", "ts", "pid", "actor", "protocol": "A"|"B", "op",
  "key": {...}, "state_before": {...}, "state_after": {...}, "result"}.
  Protocol A keys: reservation_id, call_id, attempt, window_id.
  Protocol B keys: classifier, version, current_before, current_after.
- Adapter dispatch event: {"op": "JUDGE_DISPATCH", "call_id", "attempt",
  "reservation_id"} written by the adapter immediately before send.

Trace validator (NEW, tools/trace_validate.py or tests/support):
- Merges per-process files by the monotonic commit seq (never by wall-clock
  ts), replays each event against the
  transition tables in 1.7 and 2.4, and evaluates S1-S5 and P1-P5 after every
  event. Fails on an unknown transition, a guard violation, a duplicate row,
  totals mismatch, a dispatch without a dispatched lease, more than one
  JUDGE_DISPATCH for one (call_id, attempt), a T1/T2 replay on dispatched not
  answered with AlreadyDispatched, a W3 promote with a stale baseline, or
  current pointing at a rejected version.

Stress tests:
- A-stress-1: N = 8 processes x T threads each call reserve against
  cap_calls = 5 and a tight cap_tokens; assert admitted count <= cap and
  SUM charges <= cap at the end and from periodic summary samples.
- A-stress-2: mixed reserve/settle/retry with random outcomes; assert S2 by
  replaying 10 percent of operations.
- B-stress-1: hc serve under load while a loop writer alternates promote,
  reject, and rollback in another process; every response's
  artifact_version is a promoted version and constant within a response;
  serve observes new promotions on the next request (0.1.1 per-request read).
- B-stress-2: two writer processes promote/rollback concurrently; history
  parses, no lost entries after reconciliation.
- Post-stress state equality: after every multi-process stress test, assert
  that the final SQLite reservations rows (Protocol A) and the on-disk
  os.readlink(current) plus promotions.json (Protocol B) exactly equal the
  trace validator's replayed state.

Fault injection:
- A: connect failure before send (release, charge 0); timeout after send
  (settled, tokens unknown, charge reserved); 5xx then retry (two attempt
  rows, both counted); duplicate replay of reserve and settle (no change);
  SIGKILL of a caller in reserved and in dispatched (expired charge 0 vs
  expired_unknown charge reserved after TTL); provider usage above reserved
  (overage_anomaly = 1); direct adapter call without lease (refused).
- B: SIGKILL between staging and publish, between current swap and history
  write; torn promotions.json (must fail loudly, not silently reset);
  corrupted manifest or head hash (reader refuses with
  manifest_hash_mismatch); rollback --to-version rejected (exit 2, current
  and promotions.json byte-identical before and after, as fixed in 0.1.0);
  reader during save_candidate (never observes the candidate as current).
- Required fault-injection tests (SPIN pass follow-up):
  1. Concurrent T1/T2 replay on the same (call_id, attempt), from threads and
     processes: assert at most one provider send (provider_sends <= 1) and
     that every replay on dispatched returns AlreadyDispatched.
  2. Settled rows with tokens_known = 0 and expired_unknown rows present:
     assert exact disjoint totals for spent_known, unknown_charges, and
     spent_calls per 1.5 (no settled-unknown row counted twice, no settled
     error row counted twice in spent_calls).
  3. SIGKILL during rollback after the current swap and before the
     promotions.json rewrite, followed by W7 reconciliation and a subsequent
     default rollback: assert no duplicate history entry and no resurrection
     of the rolled-back version.
  4. Combined multi-thread + multi-process ClassifierLock stress test:
     several processes, each with several threads, promote and roll back
     concurrently; assert writer critical sections never overlap and history
     parses with no lost entries after reconciliation.
- Audit JSONL: one file per run/process, bundles written temp + fsync +
  rename; a torn trailing line makes collation fail loudly with the file and
  line number.

### 3.3 Runtime instrumentation checks (production / dogfood guardrails)

Emitted in each run summary, in hc serve /metrics, and in the NEW
hc budget status output:

Protocol A:
- reserve_settle_pairing: count of rows that reached dispatched vs rows that
  reached a terminal state; unpaired active rows older than lease_ttl_s are
  reported as stale_leases.
- cap_check: spent_known + active_reserved + unknown_charges <= cap_tokens
  (plus flagged overage) and call-cap equivalent; violation logs
  protocol_violation:budget_overspend.
- expired_lease_cleanup_count: rows moved to expired / expired_unknown.
- unknown_token_count and overage_anomaly_count.
- Bypass / unrecorded-call detection: the cost-bearing Judge adapters require
  a DispatchedLease returned by the one-shot BudgetLedger.mark_dispatched
  (T2), or run T2 inside the adapter base _dispatch_with_lease, so an
  un-claimed LeaseToken cannot dispatch. A per-process counter of
  adapter-observed dispatches is compared with ledger rows that reached
  dispatched for the same (call_id, attempt). Multi-process dispatch
  reconciliation is filtered by (window_id, pid, host_env_id), so dispatches
  from other windows, processes, or environments are not matched against
  this process's adapter records. Any dispatch without a matching row, any
  row dispatched with no adapter record after reconciliation, or more than
  one send per (call_id, attempt), logs or raises
  protocol_violation:unrecorded_judge_call.
- unescalated:budget counts reported separately; resolved_locally_pct and
  savings computed with those items excluded from "resolved locally".
- Envelope fields for later collation: schema_version, Judge model_id,
  pricing_table_version, canonical config_hash, non-identifying env_id.

Protocol B:
- manifest hash verification on every load of a version not already verified
  in this process; failures counted as manifest_hash_mismatch.
- current_promoted_check: after each promote/rollback and periodically in
  serve, confirm readlink(current) is in promoted_versions(); violation logs
  protocol_violation:rejected_version_active.
- writer_lock_wait_ms and count of leftover staging/temp files cleaned.
- serve reports the artifact_version it serves per classifier (already in
  /models, daemon/server.py:74-92) so drift from current on disk is visible.

Protocol violations surfacing and enforcement:
- protocol_violations: a count per protocol_violation:* kind, surfaced in run
  summaries, hc serve /metrics, and hc budget status.
- HC_STRICT_PROTOCOL=1: any protocol violation makes the command exit
  non-zero (and serve report the violation in /metrics).
- Hard refusal regardless of strict mode: manifest_hash_mismatch (the reader
  refuses to serve the version, R1 step 4) and unrecorded_judge_call (the
  dispatch is refused) are always refused, never downgraded to a log line.

ResourceMonitor: one sampler thread publishing immutable snapshots, with
measured overhead on vs off, so instrumentation cost is known.

--------------------------------------------------------------------------------

## 4. Decisions (all LOCKED, agreed with Auditor)

1. LOCKED (agreed with Auditor). Token cap default: NULL (disabled) keeps
   0.1.0 behavior for tokens while cap_calls maps from
   judge.max_calls_per_run. Proposed new config keys (NEW):
   judge.max_tokens_per_window, judge.lease_ttl_s, judge.budget_window.
   Rule: config load fails loudly (error, non-zero exit) if
   judge.max_tokens_per_window is set without an explicit provider max_tokens
   bound, because worst_case_tokens = prompt_tokens + max_tokens is only a
   bound when max_tokens is explicit (1.4).
2. LOCKED (agreed with Auditor). Whether cap_calls counts only attempts that
   reached dispatched (chosen here) or every reservation. Counted as
   spent_calls = COUNT(*) WHERE status IN ('settled', 'expired_unknown')
   plus active_reserved_calls (1.5).
3. LOCKED (agreed with Auditor). Whether expired_unknown charges are ever
   reconciled down after a provider usage report; chosen: only by
   LATE_SETTLE with authoritative usage.
4. LOCKED (agreed with Auditor). Whether 0.1.1 serve re-reads current on
   every request (required for P2 across processes) or watches the pointer;
   per-request readlink is cheap and chosen here.
5. LOCKED (agreed with Auditor). Whether the gate outcome lives in the
   immutable manifest (chosen: written before publish) or in a side record.
   Because W1/W2 staging and gating run unlocked, this decision is paired
   with the W3 baseline_version == current CAS guard under loop.lock
   (StaleBaselineError on mismatch; see 2.4 W3), which closes the
   stale-baseline promotion race.
