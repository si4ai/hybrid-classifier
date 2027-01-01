"""tests for NoopJudge, FileQueueJudge, CliStdioJudge, and OpenAICompatibleJudge."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import urllib.request

import pytest

from hybrid_classifier.judge.ledger import DispatchedLease, LeaseToken, SqliteBudgetLedger
from hybrid_classifier.judges import (
    CliStdioJudge,
    FileQueueJudge,
    NoopJudge,
    OpenAICompatibleJudge,
)
from hybrid_classifier.models import JudgeRequest
from hybrid_classifier.telemetry.violations import UnrecordedJudgeCallError


def _sample_request() -> JudgeRequest:
    return JudgeRequest(
        classifier="demo",
        item_id="doc-42",
        text="ambiguous payload",
        candidate_labels=("cat.a", "cat.b"),
        scores={"cat.a": 0.52, "cat.b": 0.48},
        profiles=("recall", "precision"),
    )


def _claim_lease(tmp_path: Path, call_id: str, attempt: int = 1) -> tuple[SqliteBudgetLedger, DispatchedLease]:
    ledger = SqliteBudgetLedger(
        tmp_path / "judge_budget.sqlite3",
        classifier="demo",
        cap_calls=10,
        cap_tokens=10_000,
    )
    tok = ledger.reserve(call_id, attempt, 100)
    assert isinstance(tok, LeaseToken)
    dl = ledger.mark_dispatched(tok.reservation_id)
    assert isinstance(dl, DispatchedLease)
    return ledger, dl


def test_noop_judge() -> None:
    assert NoopJudge().judge([_sample_request()]) == []


def test_file_queue_judge(tmp_path: Path) -> None:
    judge = FileQueueJudge(tmp_path)
    req = _sample_request()

    with pytest.raises(UnrecordedJudgeCallError):
        judge.judge([req])

    ledger, dl1 = _claim_lease(tmp_path, "call-fq-1", attempt=1)
    assert judge.judge([req], leases=[dl1], ledger=ledger) == []
    ledger.settle_success("call-fq-1", 1, None)
    req_file = tmp_path / "requests" / "demo__doc-42.json"
    assert req_file.exists()

    verdict_file = tmp_path / "verdicts" / "demo__doc-42.json"
    verdict_file.write_text(
        json.dumps({"accepted_labels": ["cat.a"], "rejected_labels": ["cat.b"], "confidence": 0.9}),
        encoding="utf-8",
    )
    tok2 = ledger.reserve("call-fq-1", 2, 100)
    assert isinstance(tok2, LeaseToken)
    dl2 = ledger.mark_dispatched(tok2.reservation_id)
    assert isinstance(dl2, DispatchedLease)
    verdicts = judge.judge([req], leases=[dl2], ledger=ledger)
    ledger.settle_success("call-fq-1", 2, None)
    assert len(verdicts) == 1
    assert verdicts[0].accepted_labels == ("cat.a",)
    assert verdicts[0].rejected_labels == ("cat.b",)


def test_cli_stdio_judge(tmp_path: Path) -> None:
    script = (
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    row = json.loads(line)\n"
        "    print(json.dumps({'item_id': row['item_id'], 'accepted_labels': ['cat.a'], 'rejected_labels': ['cat.b']}))\n"
    )
    judge = CliStdioJudge([sys.executable, "-c", script])

    with pytest.raises(UnrecordedJudgeCallError):
        judge.judge([_sample_request()])

    ledger, dl = _claim_lease(tmp_path, "call-cli-1")
    verdicts = judge.judge([_sample_request()], leases=[dl], ledger=ledger)
    ledger.settle_success("call-cli-1", 1, None)
    assert len(verdicts) == 1
    assert verdicts[0].item_id == "doc-42"
    assert verdicts[0].accepted_labels == ("cat.a",)


def test_openai_compatible_judge_with_mock_transport(tmp_path: Path) -> None:
    seen_urls: list[str] = []

    def fake_transport(req: urllib.request.Request, timeout: float) -> bytes:
        seen_urls.append(req.full_url)
        body = {
            "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "accepted_labels": ["cat.b"],
                                "rejected_labels": ["cat.a"],
                                "confidence": 0.88,
                            }
                        )
                    }
                }
            ],
        }
        return json.dumps(body).encode("utf-8")

    judge = OpenAICompatibleJudge(
        "https://example.invalid/v1/chat/completions",
        "judge-model",
        max_tokens=64,
        transport=fake_transport,
    )

    with pytest.raises(UnrecordedJudgeCallError):
        judge.judge([_sample_request()])

    ledger, dl = _claim_lease(tmp_path, "call-oai-1")
    res = judge.send(_sample_request(), lease=dl, ledger=ledger)
    ledger.settle_success("call-oai-1", 1, res.actual_tokens)
    assert seen_urls == ["https://example.invalid/v1/chat/completions"]
    assert res.tokens_known is True
    assert res.actual_tokens == 20
    assert len(res.verdicts) == 1
    assert res.verdicts[0].accepted_labels == ("cat.b",)


def test_send_without_ledger_refuses_non_dispatched_lease(tmp_path: Path) -> None:
    """with no ledger, only the DispatchedLease type check guards the transport."""

    calls: list[int] = []

    def fake_transport(req: urllib.request.Request, timeout: float) -> bytes:
        calls.append(1)
        return b"{}"

    judge = OpenAICompatibleJudge(
        "https://example.invalid/v1/chat/completions",
        "judge-model",
        transport=fake_transport,
    )
    ledger, dispatched = _claim_lease(tmp_path, "call-no-ledger", attempt=1)
    unclaimed = LeaseToken(
        reservation_id=dispatched.reservation_id,
        window_id=dispatched.window_id,
        call_id=dispatched.call_id,
        attempt=dispatched.attempt,
        reserved_tokens=dispatched.reserved_tokens,
        lease_expires_at=dispatched.lease_expires_at,
    )
    lookalike = {
        "reservation_id": dispatched.reservation_id,
        "window_id": dispatched.window_id,
        "call_id": dispatched.call_id,
        "attempt": dispatched.attempt,
    }
    for impostor in (unclaimed, lookalike, "dispatched", None):
        with pytest.raises(UnrecordedJudgeCallError):
            judge.send(_sample_request(), lease=impostor, ledger=None)  # type: ignore[arg-type]
    assert calls == []

    # A real DispatchedLease passes the type check and reaches the transport.
    with pytest.raises(Exception) as reached:
        judge.send(_sample_request(), lease=dispatched, ledger=None)
    assert not isinstance(reached.value, UnrecordedJudgeCallError)
    assert calls == [1]
