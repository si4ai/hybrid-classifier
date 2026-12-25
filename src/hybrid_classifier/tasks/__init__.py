"""task strategies and the default TaskRegistry."""

from hybrid_classifier.tasks.anomaly_task import AnomalyTask
from hybrid_classifier.tasks.base import JudgeContract, TaskStrategy
from hybrid_classifier.tasks.binary_task import BinaryTask
from hybrid_classifier.tasks.cascade_task import CascadeTask
from hybrid_classifier.tasks.classifier_task import ClassifierTask
from hybrid_classifier.tasks.estimator_task import EstimatorTask
from hybrid_classifier.tasks.multiclass_task import MulticlassTask
from hybrid_classifier.tasks.pairwise import PairwiseTask
from hybrid_classifier.tasks.ranker_task import RankerTask
from hybrid_classifier.tasks.registry import TaskRegistry, default_registry

default_registry().register(ClassifierTask())
default_registry().register(EstimatorTask())
default_registry().register(BinaryTask())
default_registry().register(MulticlassTask())
default_registry().register(RankerTask())
default_registry().register(CascadeTask())
default_registry().register(AnomalyTask())
default_registry().register(PairwiseTask())


def strategy_for(task: str) -> TaskStrategy:
    """resolve a task name or alias in the default registry."""
    return default_registry().get(task)


__all__ = [
    "AnomalyTask",
    "BinaryTask",
    "CascadeTask",
    "ClassifierTask",
    "EstimatorTask",
    "JudgeContract",
    "MulticlassTask",
    "PairwiseTask",
    "RankerTask",
    "TaskRegistry",
    "TaskStrategy",
    "default_registry",
    "strategy_for",
]
