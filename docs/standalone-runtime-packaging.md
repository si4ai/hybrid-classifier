# Standalone runtime packaging (`hc-runtime` / `hc-artifactd`)

This document defines the packaging boundary for card `#1701`: consumers can install and run
`hc-artifactd` and `hc-runtime` without installing `hybrid-classifier`, PyTorch, or any
training dependencies.

## Boundary rules

1. **Runner package, never model wheels:** `hc-runtime` (`runtime_pkg/pyproject.toml`) ships
   only the standalone verifier, scorer, CLI gate, and `hc-artifactd` HTTP daemon. Exported
   `hc` model bundles remain signed directories/archives verified against pinned offline public
   keys and are never packaged as pip-installable wheels.
2. **Zero dependency on `hybrid-classifier`:** run `python3 tools/build_runtime_pkg.py` to sync
   the pure-runtime modules into `runtime_pkg/src/hc_runtime/_bundles` before building the
   `hc-runtime` wheel/sdist.
3. **Optional extras:**
   - `hc-runtime[signing]`: `cryptography>=42.0` for Ed25519 manifest verification.
   - `hc-runtime[onnx]`: `onnxruntime`, `tokenizers`, `numpy` for portable CPU / GPU ONNX scoring.
   - `hc-runtime[all]`: both extras combined.
4. **Native/Rust parity contract:** any future native or Rust runner sharing this boundary must
   verify `manifest.json` signatures against the same pinned keyring JSON, pass
   `parity_fixtures.jsonl` within `--eps`, and preserve the exact `0/1/2/3/4` gate exit codes.
5. **Explicitly out of scope for 0.3.1:** TensorRT engines and live ML-DSA post-quantum signing.

## Portable POSIX gate wrapper (`tools/hc_gate.sh`)

```bash
HC_GATE_KEYRING=/etc/hc/keyring.json \
  tools/hc_gate.sh --bundle /var/lib/hc/bundle --input rows.jsonl --profile precision --fail-on-gray
```

## Slim offline-pubkey container (`Dockerfile --target artifactd`)

```bash
docker build --target artifactd -t hc-artifactd:offline .
docker run --rm --read-only \
  -v /etc/hc/keyring.json:/etc/hc/keyring.json:ro \
  -v /var/lib/hc/bundle:/var/lib/hc/bundle:ro \
  -p 127.0.0.1:8765:8765 \
  hc-artifactd:offline
```
