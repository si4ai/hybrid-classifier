"""unified hc ledger package: atomic store, wave driver, eval-suite, and shadow gates."""

from hybrid_classifier.ledger.eval_suite import EvalSuiteError, run_eval_suite
from hybrid_classifier.ledger.runner import (
    EVENT_TYPES,
    check_resource_headroom,
    dispatch_event_hook,
    run_ledger_waves,
)
from hybrid_classifier.ledger.shadow import evaluate_shadow_telemetry
from hybrid_classifier.ledger.store import (
    LEDGER_SCHEMA,
    ROLLOUT_STATES,
    LedgerError,
    build_six_field_stat_block,
    ledger_status,
    load_ledger,
    record_wave,
    render_ledger_markdown,
)

__all__ = [
    "EVENT_TYPES",
    "EvalSuiteError",
    "LEDGER_SCHEMA",
    "LedgerError",
    "ROLLOUT_STATES",
    "build_six_field_stat_block",
    "check_resource_headroom",
    "dispatch_event_hook",
    "evaluate_shadow_telemetry",
    "ledger_status",
    "load_ledger",
    "record_wave",
    "render_ledger_markdown",
    "run_eval_suite",
    "run_ledger_waves",
]
