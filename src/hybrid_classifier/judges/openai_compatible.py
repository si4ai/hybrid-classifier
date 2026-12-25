"""OpenAI-compatible HTTP chat-completions judge adapter with lease enforcement."""

from __future__ import annotations

import json
import os
import socket
from typing import Any, Callable
import urllib.error
import urllib.request

from hybrid_classifier.judges.base import (
    DispatchResult,
    ManagedJudgeBase,
    PostSendError,
    PreSendError,
)
from hybrid_classifier.models import JudgeRequest, JudgeVerdict


def build_judge_prompt(
    item_req: JudgeRequest,
    *,
    include_local_scores: bool = False,
    local_scores_top_k: int | None = None,
) -> str:
    """Build a compact JSON-classification prompt for a JudgeRequest.

    Local scores are omitted by default because dumping every label's float score
    inflates prompt tokens on multi-label classifiers (often costing more tokens
    than an LLM-only call). Callers that want score hints can set
    include_local_scores=True and optionally cap them with local_scores_top_k.
    """

    lines = [
        "Return JSON with keys accepted_labels (list of strings), "
        "rejected_labels (list of strings), confidence (0..1).",
        f"Classifier: {item_req.classifier}",
        f"Candidate labels: {list(item_req.candidate_labels)}",
    ]
    if include_local_scores and item_req.scores:
        ranked = sorted(
            item_req.scores.items(),
            key=lambda kv: (-float(kv[1]), kv[0]),
        )
        if local_scores_top_k is not None:
            ranked = ranked[:local_scores_top_k]
        compact_scores = {k: round(float(v), 3) for k, v in ranked}
        lines.append(f"Local scores: {compact_scores}")
    lines.append(f"Text:\n{item_req.text}")
    return "\n".join(lines)


class OpenAICompatibleJudge(ManagedJudgeBase):
    """calls an OpenAI-compatible /v1/chat/completions endpoint for gray-zone verdicts."""

    def __init__(
        self,
        endpoint: str,
        model: str,
        *,
        api_key_env: str = "OPENAI_API_KEY",
        judge_id: str = "openai_compatible",
        timeout_s: float = 30.0,
        max_tokens: int | None = None,
        include_local_scores: bool = False,
        local_scores_top_k: int | None = None,
        transport: Callable[[urllib.request.Request, float], bytes] | None = None,
    ) -> None:
        if not endpoint:
            raise ValueError("endpoint must be non-empty")
        if not model:
            raise ValueError("model must be non-empty")
        if local_scores_top_k is not None and local_scores_top_k <= 0:
            raise ValueError("local_scores_top_k must be positive")
        self.endpoint = endpoint
        self.model = model
        self.api_key_env = api_key_env
        self.judge_id = judge_id
        self.timeout_s = timeout_s
        self.max_tokens = max_tokens
        self.include_local_scores = include_local_scores
        self.local_scores_top_k = local_scores_top_k
        self._transport = transport

    def build_prompt(self, item_req: JudgeRequest) -> str:
        return build_judge_prompt(
            item_req,
            include_local_scores=self.include_local_scores,
            local_scores_top_k=self.local_scores_top_k,
        )

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self.api_key_env, "")
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
        try:
            if self._transport is not None:
                raw_bytes = self._transport(req, self.timeout_s)
            else:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            if 400 <= exc.code < 500:
                raise PostSendError("http_4xx", f"HTTP {exc.code}", actual_tokens=0) from exc
            raise PostSendError("http_5xx", f"HTTP {exc.code}") from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                raise PostSendError("timeout_post_send", str(exc)) from exc
            raise PreSendError("connect_error", str(exc)) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise PostSendError("timeout_post_send", str(exc)) from exc
        except ConnectionError as exc:
            raise PreSendError("connect_error", str(exc)) from exc

        try:
            return json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise PostSendError("malformed_response", f"invalid JSON response: {exc}") from exc

    def _send_one(self, request: JudgeRequest) -> DispatchResult:
        prompt = self.build_prompt(request)
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": "You are a strict JSON classification judge."},
                {"role": "user", "content": prompt},
            ],
        }
        if self.max_tokens is not None:
            payload["max_tokens"] = int(self.max_tokens)

        resp = self._post(payload)
        usage = resp.get("usage")
        actual_tokens: int | None = None
        tokens_known = False
        if isinstance(usage, dict):
            if isinstance(usage.get("total_tokens"), int):
                actual_tokens = int(usage["total_tokens"])
                tokens_known = True
            elif isinstance(usage.get("prompt_tokens"), int) and isinstance(
                usage.get("completion_tokens"), int
            ):
                actual_tokens = int(usage["prompt_tokens"]) + int(usage["completion_tokens"])
                tokens_known = True

        try:
            content = resp["choices"][0]["message"]["content"]
            parsed = json.loads(content)
        except Exception as exc:
            raise PostSendError(
                "malformed_response",
                f"malformed completion payload: {exc}",
                actual_tokens=actual_tokens,
            ) from exc

        verdict = JudgeVerdict(
            item_id=request.item_id,
            accepted_labels=tuple(str(x) for x in parsed.get("accepted_labels", ())),
            rejected_labels=tuple(str(x) for x in parsed.get("rejected_labels", ())),
            judge_id=self.judge_id,
            confidence=float(parsed.get("confidence", 1.0)),
            notes=str(parsed.get("notes", "")),
        )
        return DispatchResult(
            verdicts=(verdict,),
            actual_tokens=actual_tokens,
            tokens_known=tokens_known,
        )
