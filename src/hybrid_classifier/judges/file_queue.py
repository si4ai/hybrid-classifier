"""file-queue judge adapter for asynchronous agents and human review with lease enforcement."""

from __future__ import annotations

import json
from pathlib import Path
import time

from hybrid_classifier.judges.base import DispatchResult, ManagedJudgeBase
from hybrid_classifier.models import JudgeRequest, JudgeVerdict


class FileQueueJudge(ManagedJudgeBase):
    """writes request JSON files to requests/ and reads verdicts from verdicts/."""

    def __init__(
        self,
        queue_dir: str | Path,
        *,
        judge_id: str = "file_queue",
        poll_timeout_s: float = 0.0,
        poll_interval_s: float = 0.05,
    ) -> None:
        self.queue_dir = Path(queue_dir)
        self.requests_dir = self.queue_dir / "requests"
        self.verdicts_dir = self.queue_dir / "verdicts"
        self.judge_id = judge_id
        self.poll_timeout_s = poll_timeout_s
        self.poll_interval_s = poll_interval_s

    def _request_path(self, classifier: str, item_id: str) -> Path:
        safe = f"{classifier}__{item_id}".replace("/", "_")
        return self.requests_dir / f"{safe}.json"

    def _verdict_path(self, classifier: str, item_id: str) -> Path:
        safe = f"{classifier}__{item_id}".replace("/", "_")
        return self.verdicts_dir / f"{safe}.json"

    def _send_one(self, request: JudgeRequest) -> DispatchResult:
        self.requests_dir.mkdir(parents=True, exist_ok=True)
        self.verdicts_dir.mkdir(parents=True, exist_ok=True)

        req_path = self._request_path(request.classifier, request.item_id)
        if not req_path.exists():
            payload = {
                "classifier": request.classifier,
                "item_id": request.item_id,
                "text": request.text,
                "candidate_labels": list(request.candidate_labels),
                "scores": request.scores,
                "profiles": list(request.profiles),
                "metadata": request.metadata,
            }
            req_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

        deadline = time.monotonic() + self.poll_timeout_s
        while True:
            v_path = self._verdict_path(request.classifier, request.item_id)
            if v_path.exists():
                raw = json.loads(v_path.read_text(encoding="utf-8"))
                verdict = JudgeVerdict(
                    item_id=request.item_id,
                    accepted_labels=tuple(str(x) for x in raw.get("accepted_labels", ())),
                    rejected_labels=tuple(str(x) for x in raw.get("rejected_labels", ())),
                    judge_id=str(raw.get("judge_id", self.judge_id)),
                    confidence=float(raw.get("confidence", 1.0)),
                    notes=str(raw.get("notes", "")),
                )
                tokens = raw.get("tokens")
                return DispatchResult(
                    verdicts=(verdict,),
                    actual_tokens=int(tokens) if isinstance(tokens, int) else None,
                    tokens_known=isinstance(tokens, int),
                )
            if time.monotonic() >= deadline:
                break
            time.sleep(self.poll_interval_s)

        return DispatchResult(verdicts=(), actual_tokens=None, tokens_known=False)
