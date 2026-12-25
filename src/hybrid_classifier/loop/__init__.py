"""Five-stage self-improvement loop: curate, train, calibrate, evaluate, promote/rollback."""

from hybrid_classifier.loop.calibrate import CalibrateStage, ProfileCalibration
from hybrid_classifier.loop.curate import (
    CuratedSplit,
    CurateStage,
    LabeledRow,
    SplitLeakError,
    assert_disjoint,
    curate_judged_rows,
    load_rows_jsonl,
    mine_gray_items,
    rows_from_records,
)
from hybrid_classifier.loop.evaluate import HeldoutEvaluation, HeldoutEvaluator, ProfileEvaluation
from hybrid_classifier.loop.pipeline import STAGE_ORDER, LoopPipeline, LoopResult, StageTelemetry
from hybrid_classifier.loop.promote import GateCheck, GateDecision, PromotionGate, PromotionStore
from hybrid_classifier.loop.train import (
    LinearLogisticTrainer,
    PrototypeTrainer,
    Trainer,
    make_trainer,
)

__all__ = [
    "STAGE_ORDER",
    "CalibrateStage",
    "CurateStage",
    "CuratedSplit",
    "GateCheck",
    "GateDecision",
    "HeldoutEvaluation",
    "HeldoutEvaluator",
    "LabeledRow",
    "LinearLogisticTrainer",
    "LoopPipeline",
    "LoopResult",
    "ProfileCalibration",
    "ProfileEvaluation",
    "PromotionGate",
    "PromotionStore",
    "PrototypeTrainer",
    "SplitLeakError",
    "StageTelemetry",
    "Trainer",
    "assert_disjoint",
    "curate_judged_rows",
    "load_rows_jsonl",
    "mine_gray_items",
    "make_trainer",
    "rows_from_records",
]
