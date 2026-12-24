"""File-queue Judge adapter for asynchronous agents and human review."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Sequence

from hybrid_classifier.models import JudgeRequest, JudgeVerdict


class FileQueueJudge:
    """Writes request JSON files to requests/ and reads verdicts from verdicts/."""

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

    def judge(self, requests: Sequence[JudgeRequest]) -> list[JudgeVerdict]:
        self.requests_dir.mkdir(parents=True, exist_ok=True)
        self.verdicts_dir.mkdir(parents=True, exist_ok=True)

        for req in requests:
            req_path = self._request_path(req.classifier, req.item_id)
            if not req_path.exists():
                payload = {
                    "classifier": req.classifier,
                    "item_id": req.item_id,
                    "text": req.text,
                    "candidate_labels": list(req.candidate_labels),
                    "scores": req.scores,
                    "profiles": list(req.profiles),
                    "metadata": req.metadata,
                }
                req_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

        deadline = time.monotonic() + self.poll_timeout_s
        verdicts: dict[str, JudgeVerdict] = {}
        while True:
            for req in requests:
                if req.item_id in verdicts:
                    continue
                v_path = self._verdict_path(req.classifier, req.item_id)
                if v_path.exists():
                    raw = json.loads(v_path.read_text(encoding="utf-8"))
                    verdicts[req.item_id] = JudgeVerdict(
                        item_id=req.item_id,
                        accepted_labels=tuple(str(x) for x in raw.get("accepted_labels", ())),
                        rejected_labels=tuple(str(x) for x in raw.get("rejected_labels", ())),
                        judge_id=str(raw.get("judge_id", self.judge_id)),
                        confidence=float(raw.get("confidence", 1.0)),
                        notes=str(raw.get("notes", "")),
                    )
            if len(verdicts) == len(requests) or time.monotonic() >= deadline:
                break
            time.sleep(self.poll_interval_s)

        return [verdicts[r.item_id] for r in requests if r.item_id in verdicts]
