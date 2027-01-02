"""unified training pipeline for hybrid-classifier (hc train)."""

from hybrid_classifier.training.distillation import (
    DistillationReport,
    fit_distilled_head,
    load_teacher_oof,
    select_distillation,
)
from hybrid_classifier.training.gates import (
    PromotionGateReport,
    TestOnceError,
    acquire_test_once_guard,
    compute_eval_metrics,
    evaluate_promotion_gates,
    evaluate_seen_unseen,
    roc_auc,
)
from hybrid_classifier.training.oof_calibration import (
    OofCalibrationReport,
    fit_grouped_oof_calibration,
)
from hybrid_classifier.training.preflight import (
    PreflightError,
    PreflightReport,
    check_empty_input_guard,
    check_split_overlap,
    run_hygiene_scan,
    run_preflight,
    sha256_file,
    verify_locked_test_hash,
)

__all__ = [
    "DistillationReport",
    "OofCalibrationReport",
    "PreflightError",
    "PreflightReport",
    "PromotionGateReport",
    "TestOnceError",
    "acquire_test_once_guard",
    "check_empty_input_guard",
    "check_split_overlap",
    "compute_eval_metrics",
    "evaluate_promotion_gates",
    "evaluate_seen_unseen",
    "fit_distilled_head",
    "fit_grouped_oof_calibration",
    "load_teacher_oof",
    "roc_auc",
    "run_hygiene_scan",
    "run_preflight",
    "select_distillation",
    "sha256_file",
    "verify_locked_test_hash",
]
