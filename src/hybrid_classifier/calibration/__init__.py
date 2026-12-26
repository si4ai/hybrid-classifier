"""calibration utilities for probabilities and operating threshold bands."""

from hybrid_classifier.calibration.bands import (
    BandCalibrator,
    compute_oof_scores,
    group_kfold_indices,
)
from hybrid_classifier.calibration.protocol import (
    CalibrationMetrics,
    ProbabilityCalibrator,
    compute_brier_score,
    compute_calibration_metrics,
    compute_ece,
)
from hybrid_classifier.calibration.strategies import (
    CALIBRATION_METHODS,
    CalibratorRegistry,
    IsotonicCalibrator,
    NoopCalibrator,
    PlattCalibrator,
    calibrator_from_dict,
    default_calibrator_registry,
    make_calibrator,
)
from hybrid_classifier.calibration.temperature import TemperatureCalibrator

__all__ = [
    "BandCalibrator",
    "CALIBRATION_METHODS",
    "CalibrationMetrics",
    "CalibratorRegistry",
    "IsotonicCalibrator",
    "NoopCalibrator",
    "PlattCalibrator",
    "ProbabilityCalibrator",
    "TemperatureCalibrator",
    "calibrator_from_dict",
    "compute_brier_score",
    "compute_calibration_metrics",
    "compute_ece",
    "compute_oof_scores",
    "default_calibrator_registry",
    "group_kfold_indices",
    "make_calibrator",
]
