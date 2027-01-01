# hc-runtime

Standalone zero-training runtime and `hc-artifactd` HTTP daemon for verified
`hybrid-classifier` standalone bundles.

Bugs and requests: https://github.com/si4ai/hybrid-classifier/issues

## Packaging boundary

- `hc-runtime` packages **only the bundle verifier, scorer, CLI gate, and `hc-artifactd` daemon**
  with zero dependency on `hybrid-classifier` or PyTorch.
- Exported `hc` model bundles are signed directories/archives verified against pinned offline
  public keys; model bundles are **never** packaged as pip-installable wheels.
- Install with `pip install hc-runtime[signing]` (linear CPU + Ed25519 verification) or
  `pip install hc-runtime[all]` (adds `onnxruntime` + `tokenizers` + `numpy`).

## Commands

```bash
hc-runtime verify /var/lib/hc/bundle --keyring /etc/hc/keyring.json
hc-runtime parity /var/lib/hc/bundle --keyring /etc/hc/keyring.json --eps 1e-5
hc-runtime gate --bundle /var/lib/hc/bundle --keyring /etc/hc/keyring.json --input rows.jsonl
hc-artifactd --bundle /var/lib/hc/bundle --keyring /etc/hc/keyring.json --host 127.0.0.1 --port 8765
```
