
"""native deterministic precheck stage (Office card 1704)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from hybrid_classifier.config.loader import load_config
from hybrid_classifier.models import Item
from hybrid_classifier.precheck.ci_triage import check_ci_invariants
from hybrid_classifier.precheck.engine import PrecheckError, run_precheck
from hybrid_classifier.precheck.pr_gating import check_pr_invariants
from hybrid_classifier.runtime.catalog import ClassifierCatalog

PACKS = Path("/workspace/hc-packs")


def _toml(tmp_path: Path, extra: str, labels: str = '["flaky_infra", "real_regression"]') -> Path:
    path = tmp_path / "hybrid-classifier.toml"
    path.write_text(
        f"""
[runtime]
artifact_dir = "{(tmp_path / "artifacts").as_posix()}"
state_dir = "{(tmp_path / "state").as_posix()}"

[classifiers.demo]
labels = {labels}
default_profile = "balanced"
active_profiles = ["balanced"]

[classifiers.demo.profiles.balanced]
preset = "balanced"
low = 0.40
high = 0.65

{extra}
""",
        encoding="utf-8",
    )
    return path


def test_ci_triage_matches_reference_on_synthetic_logs() -> None:
    logs = [
        (None, "emitter_silent", "missing_log"),
        ("", "emitter_silent", "empty_or_tiny_log"),
        ("short", "emitter_silent", "empty_or_tiny_log"),
        ("only one line but long enough to pass the tiny check............", "emitter_silent", "single_line_log"),
        ("line one is here\nThe runner has received a shutdown signal\nline three", "known_signature", "runner_shutdown"),
        ("alpha line\nbeta line\n502 bad gateway from upstream\nmore text here", "known_signature", "http_5xx_gateway"),
        ("alpha line\nbeta line\nnormal test failure assertion\nmore text here", "pass_to_hc", None),
        ("alpha line is long enough\nTLS handshake timeout while pulling\nomega line continues", "known_signature", "tls_handshake_timeout"),
        ("alpha line is long enough\nNo space left on device\nomega line continues", "known_signature", "no_space_left"),
    ]
    for raw, decision, signature in logs:
        got = check_ci_invariants(raw)
        assert got[0] == decision, raw
        assert got[1] == signature, raw
    ref_path = PACKS / "ci_triage" / "precheck.py"
    if ref_path.exists():
        sys.path.insert(0, str(PACKS / "ci_triage"))
        from precheck import check_invariants

        for raw, _decision, _signature in logs:
            ref = check_invariants(raw)
            assert check_ci_invariants(raw) == (ref.decision, ref.signature, ref.reason), raw


def test_pr_gating_matches_reference_decisions_on_mined_flags() -> None:
    cases = [
        ({"n_files": 5.0, "docs_only": 0.0, "tests_only": 0.0, "lock_only": 0.0, "workflow_touch": 0.0, "auth_touch": 0.0}, "pass_to_hc"),
        ({"n_files": 1.0, "docs_only": 0.0, "tests_only": 0.0, "lock_only": 0.0, "workflow_touch": 1.0, "auth_touch": 0.0}, "workflow_or_auth_touch"),
        ({"n_files": 3.0, "docs_only": 1.0, "tests_only": 0.0, "lock_only": 0.0, "workflow_touch": 0.0, "auth_touch": 0.0}, "docs_only"),
        ({"n_files": 1.0, "docs_only": 0.0, "tests_only": 0.0, "lock_only": 1.0, "workflow_touch": 0.0, "auth_touch": 0.0}, "lockfile_only"),
        ({"n_files": 2.0, "docs_only": 0.0, "tests_only": 1.0, "lock_only": 0.0, "workflow_touch": 0.0, "auth_touch": 0.0}, "pass_to_hc"),
        ({"n_files": 0.0, "docs_only": 0.0, "tests_only": 0.0, "lock_only": 0.0, "workflow_touch": 0.0, "auth_touch": 0.0}, "pass_to_hc"),
    ]
    for metadata, expected in cases:
        decision, _sig, _reason = check_pr_invariants("", metadata)
        assert decision == expected, metadata
    mined = PACKS / "pr_gating" / "mined_features.jsonl"
    if mined.exists():
        rows = [json.loads(line) for line in mined.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) == 530
        agree = 0
        for row in rows:
            decision, _sig, _reason = check_pr_invariants(row["text"], row["metadata"])
            if decision == row["metadata"]["precheck_decision"]:
                agree += 1
        assert agree == 530


def test_pr_gating_docs_only_diff() -> None:
    diff = "diff --git a/README.md b/README.md\n--- a/README.md\n+++ b/README.md\n@@\n+hello\n"
    decision, _sig, reason = check_pr_invariants(diff, {})
    assert decision == "docs_only"
    assert "documentation" in reason


def test_config_rejects_unknown_preset(tmp_path: Path) -> None:
    path = _toml(tmp_path, '[classifiers.demo.precheck]\npreset = "not_a_preset"\n')
    with pytest.raises(ValueError, match="unknown precheck.preset"):
        load_config(path)


def test_predict_runs_ci_precheck_before_model(tmp_path: Path) -> None:
    path = _toml(
        tmp_path,
        """
[classifiers.demo.precheck]
preset = "ci_triage"

[classifiers.demo.precheck.labels]
known_signature = "flaky_infra"
emitter_silent = "flaky_infra"
""",
    )
    cfg = load_config(path)
    catalog = ClassifierCatalog(cfg)
    catalog.train(
        "demo",
        [Item(id="t1", text="flaky infra timeout runner"), Item(id="t2", text="assertion failed regression")],
        [["flaky_infra"], ["real_regression"]],
    )
    items = [
        Item(id="silent", text="tiny"),
        Item(id="sig", text="alpha line\nbeta line\n502 bad gateway from upstream\nmore"),
        Item(id="residual", text="alpha line\nbeta line\nnormal assertion failed in unit test\nmore"),
    ]
    preds = catalog.predict("demo", items, allow_judge=False)
    assert [p.item_id for p in preds] == ["silent", "sig", "residual"]
    assert preds[0].precheck["decision"] == "emitter_silent"
    assert preds[0].precheck["caught"] is True
    assert preds[0].by_profile["balanced"].accepted_labels == ("flaky_infra",)
    assert preds[1].precheck["decision"] == "known_signature"
    assert preds[1].precheck["signature"] == "http_5xx_gateway"
    assert preds[2].precheck["decision"] == "pass_to_hc"
    assert preds[2].precheck["caught"] is False


def test_custom_regex_rule_and_hygiene(tmp_path: Path) -> None:
    path = _toml(
        tmp_path,
        """
[classifiers.demo.precheck]
preset = "hygiene"

[classifiers.demo.precheck.labels]
email = "flaky_infra"
secret = "flaky_infra"
private_path = "flaky_infra"

[[classifiers.demo.precheck.rules]]
id = "docs_marker"
kind = "regex"
pattern = "DOCS_ONLY_MARKER"
label = "real_regression"
""",
    )
    cfg = load_config(path)
    catalog = ClassifierCatalog(cfg)
    catalog.train(
        "demo",
        [Item(id="t1", text="flaky infra timeout runner"), Item(id="t2", text="assertion failed regression")],
        [["flaky_infra"], ["real_regression"]],
    )
    preds = catalog.predict(
        "demo",
        [
            Item(id="mail", text="contact person@example.com about this failure please"),
            Item(id="rule", text="this row contains DOCS_ONLY_MARKER and nothing else"),
            Item(id="plain", text="ordinary residual text with no hard rule"),
        ],
        allow_judge=False,
    )
    assert preds[0].precheck["decision"] == "email"
    assert preds[0].by_profile["balanced"].accepted_labels == ("flaky_infra",)
    assert preds[1].precheck["decision"] == "docs_marker"
    assert preds[1].by_profile["balanced"].accepted_labels == ("real_regression",)
    assert preds[2].precheck["caught"] is False


def test_disabled_precheck_leaves_output_unchanged(tmp_path: Path) -> None:
    path = _toml(tmp_path, "")
    cfg = load_config(path)
    assert cfg.classifiers["demo"].precheck.enabled is False
    catalog = ClassifierCatalog(cfg)
    catalog.train(
        "demo",
        [Item(id="t1", text="flaky infra timeout runner"), Item(id="t2", text="assertion failed regression")],
        [["flaky_infra"], ["real_regression"]],
    )
    preds = catalog.predict("demo", [Item(id="a", text="hello world")], allow_judge=False)
    assert preds[0].precheck is None


def test_bad_regex_fails_closed(tmp_path: Path) -> None:
    path = _toml(
        tmp_path,
        """
[classifiers.demo.precheck]

[[classifiers.demo.precheck.rules]]
id = "broken"
kind = "regex"
pattern = "("
""",
    )
    with pytest.raises((ValueError, PrecheckError), match="invalid regex"):
        load_config(path)


def test_eval_reports_combined_precheck_metrics(tmp_path: Path) -> None:
    from hybrid_classifier.cli.main import main

    path = _toml(
        tmp_path,
        """
[classifiers.demo.precheck]
preset = "ci_triage"

[classifiers.demo.precheck.labels]
known_signature = "flaky_infra"
emitter_silent = "flaky_infra"
""",
    )
    cfg = load_config(path)
    catalog = ClassifierCatalog(cfg)
    catalog.train(
        "demo",
        [Item(id="t1", text="flaky infra timeout runner"), Item(id="t2", text="assertion failed regression")],
        [["flaky_infra"], ["real_regression"]],
    )
    data = tmp_path / "eval.jsonl"
    data.write_text(
        "\n".join(
            [
                json.dumps({"id": "silent", "text": "tiny", "labels": ["flaky_infra"]}),
                json.dumps({"id": "residual", "text": "alpha line\nbeta line\nnormal assertion failed in unit test\nmore", "labels": ["real_regression"]}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        code = main(["eval", "--config", str(path), "--classifier", "demo", "--input", str(data), "--json"])
    assert code == 0
    payload = json.loads(buf.getvalue())
    assert payload["precheck"]["caught"] == 1
    assert payload["precheck"]["pass_to_hc"] == 1
    assert "combined" in payload
