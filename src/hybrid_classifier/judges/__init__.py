"""built-in outbound judge adapters."""

from hybrid_classifier.judges.base import (
    DispatchResult,
    ManagedJudgeBase,
    PostSendError,
    PreSendError,
)
from hybrid_classifier.judges.cli_stdio import CliStdioJudge
from hybrid_classifier.judges.file_queue import FileQueueJudge
from hybrid_classifier.judges.noop import NoopJudge
from hybrid_classifier.judges.openai_compatible import OpenAICompatibleJudge

__all__ = [
    "CliStdioJudge",
    "DispatchResult",
    "FileQueueJudge",
    "ManagedJudgeBase",
    "NoopJudge",
    "OpenAICompatibleJudge",
    "PostSendError",
    "PreSendError",
]
