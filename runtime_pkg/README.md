# hc-runtime

Standalone zero-training runtime and `hc-artifactd` HTTP daemon for verified
`hybrid-classifier` standalone bundles.

Bugs and requests: https://github.com/si4ai/hybrid-classifier/issues

## Registry and training

- Signed bundles and pinned trust keys: hc-registry, https://si4ai.github.io/hc-registry/ (source: https://github.com/si4ai/hc-registry).
- Training and exporting bundles: `hybrid-classifier`, https://github.com/si4ai/hybrid-classifier. `hc-runtime` only verifies and scores exported bundles.

## Packaging boundary

- `hc-runtime` packages **only the bundle verifier, scorer, CLI gate, and `hc-artifactd` daemon**
  with zero dependency on `hybrid-classifier` or PyTorch.
- Exported `hc` model bundles are signed directories/archives verified against pinned offline
  public keys; model bundles are **never** packaged as pip-installable wheels.

## Install

```bash
pip install hc-runtime             # zero dependencies: no onnxruntime, no cryptography; pure-Python blas_linear scoring
pip install "hc-runtime[signing]"  # adds cryptography for Ed25519 signature verification
pip install "hc-runtime[onnx]"     # adds onnxruntime, tokenizers, and numpy for ONNX scoring
pip install "hc-runtime[all]"      # signing and onnx together
```

For `[onnx]`, `[signing]`, and `[all]`, `pip` detects the machine's OS and CPU at install time and
downloads the matching prebuilt native wheels from PyPI.

## Formats and extras

Bundle artifact types accepted by `verify`, `score`, and `gate`: `linear_classifier` and `onnx_classifier`.

| Scoring runtime (`runtime_used`) | Bundle content | Install |
|---|---|---|
| `blas_linear` | `head_linear.json` linear head, pure stdlib | base package or `hc-runtime[signing]` |
| `onnxruntime-cpu`, `onnxruntime-gpu` | `model.onnx` | `hc-runtime[onnx]` or `hc-runtime[all]` |

- `hc-runtime[signing]`: adds `cryptography` for Ed25519 signature verification.
- `hc-runtime[onnx]`: adds `onnxruntime`, `tokenizers`, `numpy`.
- `hc-runtime[all]`: `signing` and `onnx` together.
- `--runtime` selects a runtime; `--require-provider {cpu,gpu,any}` (default `cpu`) constrains the provider.

Verification fails closed. Bundles are checked against a strict file allowlist; pickle and other
executable or serialized-code files (`.pkl`, `.pickle`, `.joblib`, `.pt`, `.pth`, `.bin`, `.npy`,
`.npz`, scripts, native libraries) are rejected even when the manifest lists them. ONNX models are
inspected before loading, and operators outside the default allowlist or outside the standard ONNX
domains are rejected. A missing or invalid signature, an untrusted key, or a digest mismatch fails
verification unless `--allow-unsigned` is passed.

## Platform support

- `hc-runtime` builds a pure-Python `py3-none-any` wheel and requires Python 3.10 or newer.
- The base package has no dependencies, so `blas_linear` scoring and bundle verification of
  unsigned bundles (`--allow-unsigned`) run anywhere Python 3.10+ runs, including Linux,
  macOS, and Windows on x86_64 and ARM64.
- Ed25519 signature verification needs `hc-runtime[signing]` (`cryptography`), and ONNX scoring
  needs `hc-runtime[onnx]` (`onnxruntime`, `tokenizers`, `numpy`). These extras use the native
  wheels those projects publish on PyPI, which cover standard glibc Linux, macOS, and Windows
  x86_64. Targets such as musl-based Linux or Windows ARM64 may have no `onnxruntime` wheel;
  `blas_linear` bundles still work there with the base package.

## Commands

```bash
hc-runtime verify /var/lib/hc/bundle --keyring /etc/hc/keyring.json
hc-runtime parity /var/lib/hc/bundle --keyring /etc/hc/keyring.json --eps 1e-5
hc-runtime score /var/lib/hc/bundle --keyring /etc/hc/keyring.json --features '{"features": [0.1, 0.2]}'
hc-runtime gate --bundle /var/lib/hc/bundle --keyring /etc/hc/keyring.json --input rows.jsonl
hc-artifactd --bundle /var/lib/hc/bundle --keyring /etc/hc/keyring.json --host 127.0.0.1 --port 8765
```

`score` and `gate` take `--features JSON`, `--input FILE` (JSONL, or `-` for stdin), `--profile`
(default `balanced`), `--label`, and `--format {json,md,jsonl}` (default `json`). `gate` also takes
`--gray-exit-code` (default `2`) and `--fail-on-gray`. `--keyring` has the alias `--pubkey-file`.
Every action takes the bundle as `<bundle>` or `--bundle <dir>`. Without `--runtime`, an
`onnx_classifier` bundle runs on `onnxruntime` and fails with the reason instead of falling back to
`blas_linear`; pass `--runtime blas_linear` to check its linear head. `score` and `gate` return
`gray` for an all-zero feature vector that the head bias alone would accept.
`hc-runtime serve` runs the same daemon as `hc-artifactd`.

## In-process Python API

```python
from hc_runtime._bundles.signing import TrustKeyring
from hc_runtime._bundles.transposition import BundleScorer

keyring = TrustKeyring.from_file("/etc/hc/keyring.json")
scorer = BundleScorer.open("/var/lib/hc/bundle", keyring)
decision = scorer.score({"features": [0.1, 0.2]}, operating_profile="balanced")
print(decision.decision, decision.to_dict())
```

`BundleScorer.open` verifies the bundle before loading it and raises on a verification failure.
`scorer.score_batch(rows)` scores a list of rows. A decision's `to_dict()` has `logits`,
`calibrated_scores`, `decision` (`accept`, `reject`, or `gray`), `margins`, `operating_profile`,
`artifact_digest`, `runtime_used`, `label_decisions`, and `label` when one was requested.

## hc-artifactd HTTP endpoints

| Method | Path | Request | Response |
|---|---|---|---|
| GET | `/health` | none | `status`, `bundle_id`, `classifier`, `artifact_version`, `schema_version`, `artifact_digest`, `loaded_at`, `provider`, `runtime_used`, `generation` |
| GET | `/info` | none | active bundle fields plus `manifest`, `stat_block`, `webhook` |
| POST | `/score` | `{"features": [...]}` or `{"items": [...]}`, optional `profile`, `label`; query `?format=json\|md\|jsonl` | one decision object, or a list for `items` |
| POST | `/reload` | optional `{"bundle_path": "...", "operating_profile": "..."}`; header `x-reload-token` when `--reload-token` is set | `status: reloaded` with `previous_bundle_id`, `bundle_id`, `generation`, and bundle fields |

`/score` errors: 400 invalid or empty body, 413 body over `--max-body-bytes`. `/reload` errors:
401 missing or 403 invalid `x-reload-token`, 413 body too large, 422 when the new bundle fails
verification (the active bundle is kept and the body has `status: rollback`). Unknown paths return 404.

## Exit codes

| Command | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| `verify` | verified | verification failed | missing bundle path or unreadable keyring | | |
| `parity` | parity within `--eps` | parity failed | missing bundle path or unreadable keyring | | |
| `score` | accept | reject | gray | bundle verification or trust error | runtime, input, or usage error |
| `gate` | accept | reject (or gray with `--fail-on-gray`) | gray (or `--gray-exit-code`) | bundle verification or trust error | runtime, input, or usage error |
| `hc-artifactd`, `serve` | clean shutdown | | | bundle verification or trust error | runtime or usage error |

For a batch, `reject` wins over `gray`, and `gray` wins over `accept`.
