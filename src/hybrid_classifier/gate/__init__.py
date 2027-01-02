"""built-in OOF-only calibration and one-shot locked-test promotion gate."""

from hybrid_classifier.gate.calibrate import CalibratedSelection, CalibrationError, calibrate_oof, load_oof_table
from hybrid_classifier.gate.metrics import binary_metrics, fit_platt, fit_temperature, fold_recalls, roc_auc_score
from hybrid_classifier.gate.spec import GATE_SPEC_SCHEMA_VERSION, GateSpec, GateSpecError, load_gate_spec, parse_gate_spec
from hybrid_classifier.gate.verify import (
    GateCheck,
    GateVerdict,
    OneShotSentinelError,
    acquire_one_shot_sentinel,
    check_bundle_hygiene,
    check_fresh_process_onnx_parity,
    check_zero_overlap,
    verify_gate,
)

__all__ = [
    "GATE_SPEC_SCHEMA_VERSION",
    "CalibratedSelection",
    "CalibrationError",
    "GateCheck",
    "GateSpec",
    "GateSpecError",
    "GateVerdict",
    "OneShotSentinelError",
    "acquire_one_shot_sentinel",
    "binary_metrics",
    "calibrate_oof",
    "check_bundle_hygiene",
    "check_fresh_process_onnx_parity",
    "check_zero_overlap",
    "fit_platt",
    "fit_temperature",
    "fold_recalls",
    "load_gate_spec",
    "load_oof_table",
    "parse_gate_spec",
    "roc_auc_score",
    "verify_gate",
]
