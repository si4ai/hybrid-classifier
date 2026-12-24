"""Subprocess JSON-lines Judge adapter over stdin/stdout."""

from __future__ import annotations

import json
import subprocess
from typing import Sequence

from hybrid_classifier.models import JudgeRequest, JudgeVerdict


class CliStdioJudge:
    """Sends JSON-lines JudgeRequests to a local CLI process and reads JSON-lines verdicts."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        judge_id: str = "cli_stdio",
        timeout_s: float = 30.0,
    ) -> None:
        if not command:
            raise ValueError("command must be non-empty")
        self.command = tuple(command)
        self.judge_id = judge_id
        self.timeout_s = timeout_s

    def judge(self, requests: Sequence[JudgeRequest]) -> list[JudgeVerdict]:
        if not requests:
            return []
        lines = []
        for req in requests:
            lines.append(
                json.dumps(
                    {
                        "classifier": req.classifier,
                        "item_id": req.item_id,
                        "text": req.text,
                        "candidate_labels": list(req.candidate_labels),
                        "scores": req.scores,
                        "profiles": list(req.profiles),
                    },
                    sort_keys=True,
                )
            )
        stdin_payload = "\n".join(lines) + "\n"
        proc = subprocess.run(
            self.command,
            input=stdin_payload,
            text=True,
            capture_output=True,
            timeout=self.timeout_s,
            check=True,
        )
        verdicts: list[JudgeVerdict] = []
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            verdicts.append(
                JudgeVerdict(
                    item_id=str(raw["item_id"]),
                    accepted_labels=tuple(str(x) for x in raw.get("accepted_labels", ())),
                    rejected_labels=tuple(str(x) for x in raw.get("rejected_labels", ())),
                    judge_id=str(raw.get("judge_id", self.judge_id)),
                    confidence=float(raw.get("confidence", 1.0)),
                    notes=str(raw.get("notes", "")),
                )
            )
        return verdicts
