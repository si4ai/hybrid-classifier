"""No-op Judge adapter that leaves gray-zone decisions to profile fallbacks."""

from __future__ import annotations

from typing import Sequence

from hybrid_classifier.models import JudgeRequest, JudgeVerdict


class NoopJudge:
    """Returns no verdicts so the scorer applies each profile's configured fallback."""

    judge_id: str = "noop"

    def judge(self, requests: Sequence[JudgeRequest]) -> list[JudgeVerdict]:
        return []
