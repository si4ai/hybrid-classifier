"""OpenAI-compatible HTTP chat-completions Judge adapter using Python stdlib."""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Sequence
import urllib.request

from hybrid_classifier.models import JudgeRequest, JudgeVerdict


class OpenAICompatibleJudge:
    """Calls an OpenAI-compatible /v1/chat/completions endpoint for gray-zone verdicts."""

    def __init__(
        self,
        endpoint: str,
        model: str,
        *,
        api_key_env: str = "OPENAI_API_KEY",
        judge_id: str = "openai_compatible",
        timeout_s: float = 30.0,
        transport: Callable[[urllib.request.Request, float], bytes] | None = None,
    ) -> None:
        if not endpoint:
            raise ValueError("endpoint must be non-empty")
        if not model:
            raise ValueError("model must be non-empty")
        self.endpoint = endpoint
        self.model = model
        self.api_key_env = api_key_env
        self.judge_id = judge_id
        self.timeout_s = timeout_s
        self._transport = transport

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self.api_key_env, "")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
        if self._transport is not None:
            raw_bytes = self._transport(req, self.timeout_s)
        else:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw_bytes = resp.read()
        return json.loads(raw_bytes.decode("utf-8"))

    def judge(self, requests: Sequence[JudgeRequest]) -> list[JudgeVerdict]:
        verdicts: list[JudgeVerdict] = []
        for item_req in requests:
            prompt = (
                "Return JSON with keys accepted_labels (list of strings), "
                "rejected_labels (list of strings), confidence (0..1).\n"
                f"Classifier: {item_req.classifier}\n"
                f"Candidate labels: {list(item_req.candidate_labels)}\n"
                f"Local scores: {item_req.scores}\n"
                f"Text:\n{item_req.text}"
            )
            payload = {
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": "You are a strict JSON classification judge."},
                    {"role": "user", "content": prompt},
                ],
            }
            resp = self._post(payload)
            content = resp["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            verdicts.append(
                JudgeVerdict(
                    item_id=item_req.item_id,
                    accepted_labels=tuple(str(x) for x in parsed.get("accepted_labels", ())),
                    rejected_labels=tuple(str(x) for x in parsed.get("rejected_labels", ())),
                    judge_id=self.judge_id,
                    confidence=float(parsed.get("confidence", 1.0)),
                    notes=str(parsed.get("notes", "")),
                )
            )
        return verdicts
