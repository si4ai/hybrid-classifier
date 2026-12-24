"""Tests for NoopJudge, FileQueueJudge, CliStdioJudge, and OpenAICompatibleJudge."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import urllib.request

from hybrid_classifier.judges import (
    CliStdioJudge,
    FileQueueJudge,
    NoopJudge,
    OpenAICompatibleJudge,
)
from hybrid_classifier.models import JudgeRequest


def _sample_request() -> JudgeRequest:
    return JudgeRequest(
        classifier="demo",
        item_id="doc-42",
        text="ambiguous payload",
        candidate_labels=("cat.a", "cat.b"),
        scores={"cat.a": 0.52, "cat.b": 0.48},
        profiles=("recall", "precision"),
    )


def test_noop_judge() -> None:
    assert NoopJudge().judge([_sample_request()]) == []


def test_file_queue_judge(tmp_path: Path) -> None:
    judge = FileQueueJudge(tmp_path)
    req = _sample_request()
    assert judge.judge([req]) == []
    req_file = tmp_path / "requests" / "demo__doc-42.json"
    assert req_file.exists()

    verdict_file = tmp_path / "verdicts" / "demo__doc-42.json"
    verdict_file.write_text(
        json.dumps({"accepted_labels": ["cat.a"], "rejected_labels": ["cat.b"], "confidence": 0.9}),
        encoding="utf-8",
    )
    verdicts = judge.judge([req])
    assert len(verdicts) == 1
    assert verdicts[0].accepted_labels == ("cat.a",)
    assert verdicts[0].rejected_labels == ("cat.b",)


def test_cli_stdio_judge() -> None:
    script = (
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    row = json.loads(line)\n"
        "    print(json.dumps({'item_id': row['item_id'], 'accepted_labels': ['cat.a'], 'rejected_labels': ['cat.b']}))\n"
    )
    judge = CliStdioJudge([sys.executable, "-c", script])
    verdicts = judge.judge([_sample_request()])
    assert len(verdicts) == 1
    assert verdicts[0].item_id == "doc-42"
    assert verdicts[0].accepted_labels == ("cat.a",)


def test_openai_compatible_judge_with_mock_transport() -> None:
    seen_urls: list[str] = []

    def fake_transport(req: urllib.request.Request, timeout: float) -> bytes:
        seen_urls.append(req.full_url)
        body = {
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
            ]
        }
        return json.dumps(body).encode("utf-8")

    judge = OpenAICompatibleJudge(
        "https://example.invalid/v1/chat/completions",
        "judge-model",
        transport=fake_transport,
    )
    verdicts = judge.judge([_sample_request()])
    assert seen_urls == ["https://example.invalid/v1/chat/completions"]
    assert len(verdicts) == 1
    assert verdicts[0].accepted_labels == ("cat.b",)
