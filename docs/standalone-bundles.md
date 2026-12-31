# standalone bundles, runtime transposition, and format transposition

`hc export` writes a trained artifact version as a standalone bundle directory.
A runner can verify and score the bundle without the hc training stack.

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
```

- `--target cpu` (default) writes one cpu fp32 bundle. `--target gpu` writes one gpu bundle.
- `--target both` replays `parity_fixtures.jsonl` on the cpu and gpu runtimes. It writes one
  `dual` bundle only when both pass within `--eps`; otherwise it writes `<output>-cpu` and
  `<output>-gpu` sibling bundles with separate manifests and `sibling_bundles` references.
- `--signing-key` is an ed25519 private key (32 raw bytes or base64) and needs `--key-id`.
  Without it the bundle is unsigned, and verification rejects unsigned bundles unless
  `--allow-unsigned` is given.
- `--pubkey-file` is a pinned trust keyring JSON: `{"keys": [{"key_id": ..., "alg": "ed25519", "pubkey_b64": ...}]}`.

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
`runtime_used`, and per-label decisions. `hc bundle score` formats it at the output boundary
as `json`, `md`, or `jsonl` without changing the decision, scores, or margins.

## exit codes

| command | 0 | 1 | 2 |
|---|---|---|---|
| `hc export` | exported | - | usage or export error |
| `hc bundle verify`, `hc bundle parity` | pass | fail | usage or verification error |
| `hc bundle score` | accept | reject | gray, or an error with a JSON error on stderr |

For several scored rows, reject wins over gray, and gray wins over accept.

## telemetry evaluation and OS service wrappers

See [docs/telemetry-and-services.md](telemetry-and-services.md) for deterministic scored-request telemetry evaluation (`hc telemetry eval`), additive shadow-mode telemetry triage, and cross-platform service wrappers (`hc bundle service-template` for systemd, launchd, and Windows).
