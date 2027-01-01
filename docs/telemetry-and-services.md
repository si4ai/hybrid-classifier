# Telemetry evaluation and OS service wrappers

This guide covers deterministic telemetry evaluation (`hc telemetry eval`), additive shadow-mode telemetry triage, and cross-platform service wrapper templates for `hc-artifactd` (`hc bundle service-template`).

## Telemetry JSONL schema

Each line in a scored-request telemetry JSONL file is validated by `TelemetryRecord`:

- `timestamp` (non-empty string, ISO-8601 UTC)
- `bundle_id` (non-empty string)
- `artifact_version` (non-empty string)
- `schema_version` (non-empty string, default `1.0.0`)
- `band` (`accept`, `gray`, or `reject`)
- `score` (finite float; NaN and non-finite floats are rejected)
- `latency_ms` (finite float >= 0.0)
- `provider` (non-empty string, for example `cpu` or `gpu`)
- `input_hash` (non-empty string)
- `error_code` (optional string or `null`)
- `slice_tags` (optional list of non-empty strings)

## Deterministic hard telemetry gates

`hc telemetry eval` computes:

- routing distribution (`accept_rate`, `gray_rate`, `reject_rate`) and deltas against `--baseline-routing accept,gray,reject`
- latency percentiles (`p50`, `p95`, `p99`, `mean`, `max`)
- error rate (`error_code != null`)
- corrupt line count and schema version consistency

Deterministic alert codes:

- `routing_drift`: max per-band rate delta exceeds `--max-routing-drift` (default `0.15`)
- `error_spike`: error rate exceeds `--max-error-rate` (default `0.05`)
- `latency_spike`: p95 latency exceeds `--max-p95-ms`
- `schema_mismatch`: unexpected or mixed `schema_version` values
- `corrupt_input`: corrupt JSONL lines exceed `--max-corrupt-lines` (default `0`)
- `empty_input`: zero valid records (hard gates fail closed and never fail open)

Exit codes: `0` ok (no hard alerts), `1` hard alert fired, `2` usage or input error.

## Additive shadow-mode telemetry triage

Pass `--shadow-bundle PATH --shadow-keyring PATH` (or wire `ShadowTelemetryTriager` in Python) to run an optional shadow classifier over the six compound telemetry features:

`[accept_rate_delta, gray_rate_delta, reject_rate_delta, p95_latency_ratio, error_rate, volume_ratio]`

Safety guarantees:

- **Additive only (`shadow_only=true`):** shadow triage is logged alongside deterministic metrics and never overrides hard alerts or CLI exit codes.
- **Fail-open:** if the shadow bundle is missing, fails signature verification, or raises during scoring, `shadow_triage` records `shadow_error` and leaves the deterministic evaluation intact.

```bash
hc telemetry eval \
  --input scored_requests.jsonl \
  --baseline-routing 0.7,0.2,0.1 \
  --max-routing-drift 0.15 \
  --max-error-rate 0.05 \
  --max-p95-ms 50 \
  --shadow-bundle bundles/telemetry_triage \
  --shadow-keyring keys/keyring.json \
  --format json
```

## Cross-platform service wrappers for `hc-artifactd`

Use `hc bundle service-template` to generate least-privilege OS service definitions for linux (`systemd`), macOS (`launchd`), and windows (scheduled task XML plus a powershell install/uninstall script):

```bash
# linux systemd unit
hc bundle service-template \
  --platform systemd \
  --bundle /opt/hc/bundle \
  --keyring /etc/hc/keyring.json \
  --host 127.0.0.1 \
  --port 8765 \
  --output hc-artifactd.service

# macOS launchd plist
hc bundle service-template \
  --platform launchd \
  --bundle /opt/hc/bundle \
  --keyring /etc/hc/keyring.json \
  --output ai.si4.hc-artifactd.plist

# windows scheduled task XML + install-hc-artifactd.ps1
hc bundle service-template \
  --platform windows \
  --bundle C:/hc/bundle \
  --keyring C:/hc/keyring.json \
  --output hc-artifactd.task.xml
```

Security defaults enforced by `ServiceWrapperConfig`:

- Default loopback binding (`127.0.0.1`, `::1`, or `localhost`) is required unless `--allow-non-local` is explicitly set.
- Paths, service names, and hosts reject shell metacharacters, control characters, and newlines; ports must be in `1..65535`.
- Plaintext secrets are never embedded in unit files, plists, XML, or scripts; pass `HC_ARTIFACTD_RELOAD_TOKEN` and `HC_ARTIFACTD_WEBHOOK_SECRET` via a mode-`0600` `EnvironmentFile` (systemd) or OS environment/keychain storage.

### virtualenv executable resolution

`hc bundle service-template` auto-resolves the `hc-artifactd` executable from the active Python environment (`sys.executable`'s directory) or `PATH` so virtualenv installs emit an absolute `ExecStart` / `ProgramArguments` path. Pass `--executable /path/to/hc-artifactd` to override.
