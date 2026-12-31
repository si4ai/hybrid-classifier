# standalone bundles, CLI gates, and hc-artifactd

`hc export` writes a trained artifact version as a standalone bundle directory.
A runner can verify, gate, score, or serve the bundle without the hc training stack.

## bundle layout

| file | contents |
|---|---|
| `manifest.json` | `schema_version`, `artifact_type`, `target`, creator `license`, advisory `stat_block`, `files[]` sha256 digests and sizes, `signatures[]`, optional `runtime_hint` and `sibling_bundles` |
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

- `--target cpu` (default) writes one cpu fp32 bundle. `--target gpu` writes one gpu bundle.
- `--target both` replays `parity_fixtures.jsonl` on the cpu and gpu runtimes. It writes one
  `dual` bundle only when both pass within `--eps`; otherwise it writes `<output>-cpu` and
  `<output>-gpu` sibling bundles with separate manifests and `sibling_bundles` references.
- `--signing-key` is an ed25519 private key (32 raw bytes or base64) and needs `--key-id`.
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
but is still checked against consumer policy. Every runtime is loaded only after verification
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
