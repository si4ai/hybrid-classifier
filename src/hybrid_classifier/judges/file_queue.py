"""file-queue judge adapter for asynchronous agents and human review with lease enforcement."""

from __future__ import annotations

import json
import os
import re
from urllib.parse import quote
from pathlib import Path
import time

from hybrid_classifier.judges.base import DispatchResult, ManagedJudgeBase
from hybrid_classifier.models import JudgeRequest, JudgeVerdict


# Characters that Windows NTFS rejects in file names, plus control characters.
_ILLEGAL_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*%]|[\x00-\x1f]')


def _queue_stem(classifier: str, item_id: str) -> str:
    """Return a file stem safe on Windows and POSIX for a classifier and item id.

    Slash keeps its historical replacement with underscore. Other characters that are
    illegal on Windows (for example the colons in ids like repo:file:path.py) and the
    percent sign are percent-encoded, so distinct ids keep distinct file names and
    ids without such characters keep their previous file names.
    """

    raw = f"{classifier}__{item_id}".replace("/", "_")
    return _ILLEGAL_FILENAME_CHARS.sub(lambda m: quote(m.group(0), safe=""), raw)


def _readable_name(name: str) -> bool:
    """Return False when a legacy file name cannot be opened on this platform."""

    if os.name != "nt":
        return True
    return not re.search(r'[<>:"\\|?*]|[\x00-\x1f]', name)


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
        return self.requests_dir / f"{_queue_stem(classifier, item_id)}.json"

    def _verdict_path(self, classifier: str, item_id: str) -> Path:
        return self.verdicts_dir / f"{_queue_stem(classifier, item_id)}.json"

    def _legacy_verdict_path(self, classifier: str, item_id: str) -> Path:
        return self.verdicts_dir / f"{f'{classifier}__{item_id}'.replace('/', '_')}.json"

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
            if not v_path.exists():
                legacy = self._legacy_verdict_path(request.classifier, request.item_id)
                if legacy != v_path and _readable_name(legacy.name) and legacy.exists():
                    v_path = legacy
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
