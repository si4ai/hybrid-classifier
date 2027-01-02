"""regression test for failing post-export parity checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from hybrid_classifier.bundles import export
from hybrid_classifier.bundles.transposition import ParityResult
from hybrid_classifier.heads.linear_logistic import LinearLogisticHead
from hybrid_classifier.models import OperatingProfile, ThresholdBand
from hybrid_classifier.runtime.artifacts import ArtifactStore


def test_auto_verify_reports_parity_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = ArtifactStore(tmp_path / "artifacts", "demo_clf")
    head = LinearLogisticHead()
    head.fit(
        [[1.0, 0.2, -0.1, 0.5], [-1.0, -0.3, 0.4, -0.6]],
        [["a"], []],
        labels=("a",),
    )
    version = store.save_and_promote(
        head,
        {
            "balanced": OperatingProfile(
                name="balanced",
                preset="balanced",
                default_band=ThresholdBand(low=0.35, high=0.65),
                preferred_error="balanced",
            )
        },
    )

    calls: list[str] = []

    def failing_parity(bundle_dir: Path, runtime: str, *args: object, **kwargs: object) -> ParityResult:
        calls.append(runtime)
        return ParityResult(
            ok=False,
            runtime_used=runtime,
            fixtures=20,
            failures=["fixture 1 logits differ", "fixture 2 scores differ"],
        )

    monkeypatch.setattr(export, "_parity_for", failing_parity)
    out = tmp_path / "bundle"
    with pytest.raises(export.ExportError) as exc:
        export.export_standalone_bundle(
            store.root / version,
            out,
            target="cpu",
            license_id="Apache-2.0",
            export_format="linear",
            verify=True,
        )
    assert calls == ["blas_linear"]
    assert str(exc.value) == (
        "post-export parity check failed: fixture 1 logits differ; fixture 2 scores differ"
    )
    assert not out.exists()
    assert not list(tmp_path.glob(".bundle.staging-*"))
