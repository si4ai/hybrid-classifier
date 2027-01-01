#!/usr/bin/env sh
# Portable POSIX CI/script gate wrapper for verified hc standalone bundles.
#
# Uses hc-runtime (standalone zero-training package) when installed, otherwise
# falls back to hc bundle gate (or python3 -m hybrid_classifier.cli.main).
#
# Exit codes (non-colliding):
#   0 = accept (pass gate)
#   1 = reject (or gray with --fail-on-gray)
#   2 = gray (or custom --gray-exit-code)
#   3 = bundle verification / signature / trust / schema error
#   4 = runtime / input / CLI usage error
#
# Environment defaults:
#   HC_GATE_BUNDLE   default bundle path when --bundle is omitted
#   HC_GATE_KEYRING  default pinned offline keyring/pubkey path when --keyring is omitted
#   HC_GATE_BIN      explicit runner override (e.g. hc-runtime or hc)

set -eu

if [ "$#" -eq 0 ]; then
  echo '{"error":"usage: hc_gate.sh --bundle <dir> --keyring <file> [--input <file|->] [--features <json>] [--profile <name>] [--fail-on-gray]"}' >&2
  exit 4
fi

has_bundle=0
has_keyring=0
has_unsigned=0
for arg in "$@"; do
  case "$arg" in
    --bundle|--bundle=*) has_bundle=1 ;;
    --keyring|--keyring=*|--pubkey-file|--pubkey-file=*) has_keyring=1 ;;
    --allow-unsigned) has_unsigned=1 ;;
  esac
done

extra_args=""
if [ "$has_bundle" -eq 0 ] && [ -n "${HC_GATE_BUNDLE:-}" ]; then
  set -- --bundle "$HC_GATE_BUNDLE" "$@"
fi
if [ "$has_keyring" -eq 0 ] && [ "$has_unsigned" -eq 0 ] && [ -n "${HC_GATE_KEYRING:-}" ]; then
  set -- --keyring "$HC_GATE_KEYRING" "$@"
fi

if [ -n "${HC_GATE_BIN:-}" ]; then
  case "$HC_GATE_BIN" in
    *hc-runtime*) exec "$HC_GATE_BIN" gate "$@" ;;
    *) exec "$HC_GATE_BIN" bundle gate "$@" ;;
  esac
elif command -v hc-runtime >/dev/null 2>&1; then
  exec hc-runtime gate "$@"
elif command -v hc >/dev/null 2>&1; then
  exec hc bundle gate "$@"
elif command -v python3 >/dev/null 2>&1; then
  exec python3 -m hybrid_classifier.cli.main bundle gate "$@"
else
  echo '{"error":"neither hc-runtime, hc, nor python3 was found on PATH"}' >&2
  exit 4
fi
