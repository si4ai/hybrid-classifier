# standalone bundles, CLI gates, and hc-artifactd

`hc export` writes a trained artifact version as a standalone bundle directory.
A runner can verify, gate, score, or serve the bundle without the hc training stack.

## bundle layout

| file | contents |
|---|---|
| `manifest.json` | `schema_version`, `artifact_type`, `target`, creator `license`, advisory `stat_block`, `files[]` sha256 digests and sizes, `signatures[]`, optional `runtime_hint`, `sibling_bundles`, `feature_schema[]`, `text_preprocess`, and `min_runner_version` |
| `head_linear.json` | linear logistic or prototype head weights (linear bundles) |
| `model.onnx` | optional onnx model taking a float feature vector |
| `calibration.json` | calibrator plus every operating profile and its threshold bands |
| `parity_fixtures.jsonl` | deterministic inputs with expected logits, calibrated scores, decision, and margins |

`artifact_type` names the contract (`linear_classifier` or `onnx_classifier`).
`runtime_hint` is advisory only.

## commands

```bash
hc export --classifier rco_concepts --output dist/rco-bundle --target cpu --license-id LicenseRef-creator
hc export --artifact artifacts/rco_concepts/v0001 --output dist/rco-bundle --signing-key creator.key --key-id creator-2026
hc bundle verify dist/rco-bundle --pubkey-file trust-keys.json
hc bundle parity dist/rco-bundle --pubkey-file trust-keys.json --eps 1e-5
hc bundle score dist/rco-bundle --pubkey-file trust-keys.json --features '[0.1, 0.2]' --format jsonl
hc bundle gate --bundle dist/rco-bundle --keyring trust-keys.json --input rows.jsonl --profile precision --format json
hc bundle serve dist/rco-bundle --keyring trust-keys.json --host 127.0.0.1 --port 8766
hc-artifactd --bundle dist/rco-bundle --keyring trust-keys.json --host 127.0.0.1 --port 8766
```

- Supported runtime x format matrix (`--target` x `--format`):
  1. Zero-dep CPU (`--target cpu --format linear`, default for CPU): `head_linear.json` + `blas_linear`.
  2. Portable CPU (`--target cpu --format onnx`): auto-exported `model.onnx` + `onnxruntime-cpu` (no PyTorch needed at inference).
  3. GPU batch (`--target gpu|both --format onnx`, default for GPU/both): auto-exported `model.onnx` + `onnxruntime-gpu` (emits `-cpu`/`-gpu` siblings if parity diverges beyond `--eps`).
  Unsupported combos (such as `--target gpu --format linear`) are rejected fail-closed.
- `--target both` replays `parity_fixtures.jsonl` on the cpu and gpu runtimes. It writes one
  `dual` bundle only when both pass within `--eps`; otherwise it writes `<output>-cpu` and
  `<output>-gpu` sibling bundles with separate manifests and `sibling_bundles` references.
- `--signing-key` is an ed25519 private key (32 raw bytes or base64) and needs `--key-id` (install with `pip install 'hybrid-classifier[signing]'`).
- `--feature-schema`, `--text-preprocess`, `--min-runner-version`, `--cycle-id`, `--model-backend`, and `--target-perf-range` freeze input/preprocessing contracts and `stat_block` metadata directly from the CLI (JSON string or `@path/to/file.json`).
  Without it the bundle is unsigned, and verification rejects unsigned bundles unless
  `--allow-unsigned` is given.
- `--pubkey-file` (alias `--keyring`) is a pinned trust keyring JSON: `{"keys": [{"key_id": ..., "alg": "ed25519", "pubkey_b64": ...}]}`.

## verification order

1. parse `manifest.json` and reject non-finite floats.
2. verify `signatures[]` against the pinned keyring before reading any other file.
3. check `artifact_type`.
4. check every `files[]` path stays inside the bundle and matches sha256 and size.
5. check `calibration.json` finite floats and statically inspect `model.onnx`.

## runtime transposition

| runtime | provider | needs |
|---|---|---|
| `blas_linear` | cpu | `head_linear.json`; pure stdlib |
| `onnxruntime-cpu` | cpu | `model.onnx`, `onnxruntime`, `numpy` |
| `onnxruntime-gpu` | gpu | `model.onnx`, a CUDA, DirectML, or CoreML provider |

Consumer policy wins over the manifest: `--require-provider cpu` (default) never selects a
gpu runtime, and `--allowed-runtime` limits the candidates. `--runtime` forces one runtime
but is still checked against consumer policy. Without `--runtime`, an `onnx_classifier` bundle
prefers `onnxruntime-cpu`/`onnxruntime-gpu`; if neither can run, the command fails and names the
reason instead of silently falling back to `blas_linear` (pass `--runtime blas_linear` to check the
linear head). An unknown `--runtime` lists the valid runtime names. `verify`, `parity`, `score`,
`gate`, and `serve` accept the bundle as `<bundle>` or `--bundle <dir>`. `score` and `gate` return
`gray` for an all-zero feature vector that the head bias alone would accept. Every runtime is loaded only after verification
passes, and `hc bundle parity` checks that the runtime reproduces the fixtures.

## format transposition

Every runtime returns the same canonical decision: `logits`, `calibrated_scores`, `decision`
(`accept`, `reject`, or `gray`), `margins`, `operating_profile`, `artifact_digest`,
`runtime_used`, and per-label decisions. `hc bundle score` and `hc bundle gate` format it
at the output boundary as `json`, `md`, or `jsonl` without changing the decision, scores,
or margins.

## exit codes

| command | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| `hc export` | exported | - | usage or export error | - | - |
| `hc bundle verify`, `hc bundle parity` | pass | fail | usage or verification error | - | - |
| `hc bundle score` | accept | reject | gray | verification, signature, trust, or schema error | runtime, input, or CLI usage error |
| `hc bundle gate` | accept | reject (or gray with `--fail-on-gray`) | gray (or `--gray-exit-code`) | verification, signature, trust, or schema error | runtime, input, or CLI usage error |

For several scored rows, reject wins over gray, and gray wins over accept.
Errors print one JSON object on stderr and never collide with gray exit code `2`.

## hc-artifactd local HTTP daemon and webhooks

`hc-artifactd` (or `hc bundle serve`) serves a verified standalone bundle using stdlib
`ThreadingHTTPServer` with zero extra dependencies.

- **loopback by default:** binds strictly to `127.0.0.1` (default port `8766`).
  Non-loopback hosts are refused unless `--allow-non-local` is explicitly passed (which
  logs a warning on stderr).
- **verify before load and atomic reload with rollback:** every startup load and
  `POST /reload` verifies signatures, manifest schema, file digests, and runtime loadability
  into a staging slot first. On success, the active handle swaps atomically. On any failure,
  `POST /reload` returns HTTP `422` with `"status": "rollback"` and the previous verified
  bundle continues serving uninterrupted.

### endpoints

| endpoint | method | behavior |
|---|---|---|
| `/health` | `GET` | `200` JSON with `status`, `bundle_id`, `artifact_version`, `schema_version`, `loaded_at`, `provider`, `runtime_used`, and `generation` |
| `/info` | `GET` | `200` JSON with full verified `manifest`, advisory `stat_block`, active `operating_profile`, and webhook stats |
| `/score` | `POST` | scores one item (`{"features": [...]}`) or a batch (`{"items": [...]}`); enforces `--max-body-bytes` (default `1048576`, returns `413` when exceeded); supports `?format=json|md|jsonl` |
| `/reload` | `POST` | optional `{"bundle_path": "...", "operating_profile": "..."}`; when `--reload-token` (or `HC_ARTIFACTD_RELOAD_TOKEN`) is set, requires matching `x-reload-token` header (`401` missing, `403` wrong) |

### webhook mode

Pass `--webhook-url` to enable non-blocking background webhook delivery:

- **signing:** `--webhook-secret` (or `HC_ARTIFACTD_WEBHOOK_SECRET`) signs each POST body
  with HMAC-SHA256 in the `X-HC-Signature: sha256=<hex>` header.
- **filtering:** `--webhook-events` defaults to `reject,gray` (subset of `accept,reject,gray`).
- **redaction:** raw input payload is redacted by default (`--webhook-redact-input`); events
  carry decision, scores, margins, band, `bundle_id`, `lineage`, `timestamp`, and
  `input_sha256`. Pass `--no-webhook-redact-input` to include raw input explicitly.
- **bounded backpressure:** `--webhook-max-queue` (default `256`) bounds memory; when full,
  the newest event is dropped with a counter increment (`dropped` in `/info`) so `/score`
  never blocks. `--webhook-timeout-s` defaults to `2.0`.

## keyring rotation and revocation

Each pinned keyring entry accepts optional lifecycle fields next to `key_id`, `alg`, and `pubkey_b64`:

```json
{"keys": [
  {"key_id": "creator-2026", "alg": "ed25519", "pubkey_b64": "...", "status": "active"},
  {"key_id": "creator-2025", "alg": "ed25519", "pubkey_b64": "...", "status": "deprecated"},
  {"key_id": "creator-2024", "alg": "ed25519", "pubkey_b64": "...", "status": "revoked",
   "revocation_reason": "private key exposed"},
  {"key_id": "creator-2023", "alg": "ed25519", "pubkey_b64": "...", "not_after": "2026-12-31T00:00:00Z"}
]}
```

- `status` is `active` (default), `deprecated`, or `revoked`. keyrings without `status` behave as `active`.
- `revoked` keys and keys at or past `not_after` (ISO-8601 UTC, `Z` or `+00:00`) fail closed at the
  signatures stage; the error names the key id and the reason. verification exits `1` for
  `hc bundle verify` and `3` for `hc bundle score` and `hc bundle gate`.
- `deprecated` keys still verify while not expired, so operators can rotate without downtime.
  the verification result lists a structured entry in `warnings`
  (`{"code": "deprecated_key", "key_id": ..., "message": ...}`) for each deprecated key used.
- An unknown `status` or malformed `not_after` makes the keyring unusable (fail closed).

## frozen feature schema and text preprocessing

`feature_schema[]` freezes the ordered input contract. Each entry has `name`, `dtype`
(`float`, `int`, `bool`, or `string`; default `float`), `nullable` (default `false`), and optional
`min_value` and `max_value` (numeric dtypes only).

`text_preprocess` freezes text preparation: `unicode_norm` (`NFC`, `NFKC`, `NFD`, `NFKD`, `none`),
`lowercase`, `max_length` (positive integer or null), `truncation` (`end`, `start`, `none`),
`pooling` (`mean`, `cls`, `max`, `none`), and `l2_normalize`.

Both are validated on export (`export_standalone_bundle(..., feature_schema=..., text_preprocess=...)`)
and on every verify or load. both are covered by the manifest signature.

When a bundle has `feature_schema`, scoring extracts features in schema order:

- named input (`{"features": {"b": 2, "a": 1}}`, or a batch item object keyed by feature name)
  is reordered to the schema order;
- positional arrays must have exactly the schema length;
- missing features, extra features, wrong types, nulls in non-nullable features, and values outside
  `min_value`/`max_value` fail closed: exit code `4` from `hc bundle score` and `hc bundle gate`,
  HTTP `400` from `POST /score`.

## minimum runner version

Optional `min_runner_version` is a PEP 440 version such as `0.3.0`. after signature checks,
verification compares it with `hybrid_classifier.__version__` (or the explicit `runner_version`
argument of `verify_bundle`). A runner older than `min_runner_version`, or a malformed
`min_runner_version`, fails closed at stage `runner_version` (exit `3` for score and gate).

## webhook dead-letter log

`--webhook-dead-letter PATH` on `hc-artifactd` or `hc bundle serve` appends one JSON line per
webhook event that was dropped because the bounded queue was full (`reason` `queue_full`) or
failed delivery (`http_error`, `timeout`, `connection_error`, or `delivery_error`). Each record has
`timestamp`, `reason`, `status_code` (HTTP status or null), `attempts`, and `event`. the event
follows `--webhook-redact-input`: raw input is omitted unless `--no-webhook-redact-input` is set.
parent directories are created, and a write failure is counted in `dead_letter_errors` without
blocking `POST /score`.

## telemetry evaluation and OS service wrappers

See [docs/telemetry-and-services.md](telemetry-and-services.md) for deterministic scored-request telemetry evaluation (`hc telemetry eval`), additive shadow-mode telemetry triage, and cross-platform service wrappers (`hc bundle service-template` for systemd, launchd, and Windows).

## Standalone runtime packaging (`hc-runtime`)

See [docs/standalone-runtime-packaging.md](standalone-runtime-packaging.md) for the zero-training `hc-runtime` / `hc-artifactd` package layout (`runtime_pkg/`), `tools/hc_gate.sh`, and the slim offline-pubkey `Dockerfile --target artifactd` image.

## compatibility with 0.3.0

PyPI hybrid-classifier 0.3.0 rejects default bundles written by 0.3.1 and later, including plain hc train exports, because those manifests carry the stat_block fields model_backend and target_perf_range. Consumers of bundles written by 0.3.1 or later must run 0.3.1 or later. A 0.3.1 or later runner still reads a bundle written by 0.3.0.
