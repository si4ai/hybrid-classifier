"""subprocess JSON-lines judge adapter over stdin/stdout with lease enforcement."""

from __future__ import annotations

import json
import subprocess
from typing import Sequence

from hybrid_classifier.judges.base import DispatchResult, ManagedJudgeBase, PostSendError, PreSendError
from hybrid_classifier.models import JudgeRequest, JudgeVerdict


class CliStdioJudge(ManagedJudgeBase):
    """sends JSON-lines JudgeRequests to a local CLI process and reads JSON-lines verdicts."""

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

    def _send_one(self, request: JudgeRequest) -> DispatchResult:
        stdin_payload = (
            json.dumps(
                {
                    "classifier": request.classifier,
                    "item_id": request.item_id,
                    "text": request.text,
                    "candidate_labels": list(request.candidate_labels),
                    "scores": request.scores,
                    "profiles": list(request.profiles),
                },
                sort_keys=True,
            )
            + "\n"
        )
        try:
            proc = subprocess.run(
                self.command,
                input=stdin_payload,
                text=True,
                capture_output=True,
                timeout=self.timeout_s,
                check=True,
            )
        except FileNotFoundError as exc:
            raise PreSendError("connect_error", str(exc)) from exc
        except subprocess.TimeoutExpired as exc:
            raise PostSendError("timeout_post_send", str(exc)) from exc
        except subprocess.CalledProcessError as exc:
            raise PostSendError("http_5xx", str(exc)) from exc

        verdicts: list[JudgeVerdict] = []
        actual_tokens: int | None = None
        tokens_known = False
        for line in proc.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PostSendError("malformed_response", str(exc)) from exc
            if isinstance(raw.get("tokens"), int):
                actual_tokens = int(raw["tokens"])
                tokens_known = True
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
        return DispatchResult(
            verdicts=tuple(verdicts),
            actual_tokens=actual_tokens,
            tokens_known=tokens_known,
        )
