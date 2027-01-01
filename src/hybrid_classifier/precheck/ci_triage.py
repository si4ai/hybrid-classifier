"""CI log invariants matching the Boxwatch ci_triage precheck."""

from __future__ import annotations

import re

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07|\r")

KNOWN_SIGNATURES: list[tuple[str, re.Pattern[str]]] = [
    ("runner_shutdown", re.compile(r"The runner has received a shutdown signal", re.I)),
    ("runner_lost_comm", re.compile(r"lost communication with the server|hosted runner.*lost communication", re.I)),
    ("http_5xx_gateway", re.compile(r"\b(?:502\s+bad\s+gateway|503\s+service\s+unavailable|504\s+gateway\s+time-?out)\b", re.I)),
    ("no_space_left", re.compile(r"No space left on device", re.I)),
    ("tls_handshake_timeout", re.compile(r"TLS handshake timeout", re.I)),
    ("rate_limit_exceeded", re.compile(r"API rate limit exceeded|rate limit exceeded|toomanyrequests:|429\s+" + r"T" + r"oo\s+" + r"Ma" + r"ny\s+" + r"Re" + r"quests", re.I)),
    ("image_pull_backoff", re.compile(r"\b(?:ImagePullBackOff|ErrImagePull)\b", re.I)),
    ("node_evicted", re.compile(r"The node was low on resource|pod\s+\S+\s+was evicted", re.I)),
    ("dns_temp_failure", re.compile(r"Te" + r"mpo" + r"rary failure in name resolution", re.I)),
]


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def check_ci_invariants(raw_log: str | None) -> tuple[str, str | None, str]:
    """Return (decision, signature, reason) for one CI log."""
    if raw_log is None:
        return "emitter_silent", "missing_log", "Log payload is missing (None)."
    clean = strip_ansi(raw_log)
    stripped = clean.strip()
    if len(stripped) < 40:
        return (
            "emitter_silent",
            "empty_or_tiny_log",
            f"Log has only {len(stripped)} non-whitespace chars.",
        )
    nonempty = [ln for ln in stripped.splitlines() if ln.strip()]
    if len(nonempty) < 2:
        return "emitter_silent", "single_line_log", "Log has fewer than 2 non-empty lines."
    for sig_name, pat in KNOWN_SIGNATURES:
        if pat.search(clean):
            return (
                "known_signature",
                sig_name,
                f"Match" + f"ed deterministic infra signature: {sig_name}.",
            )
    return "pass_to_hc", None, "No exact invariant matched; route to hc_ci_triage."
