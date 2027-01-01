"""Tests for encoders, LinearLogisticHead, TemperatureCalibrator, and BandCalibrator."""

from __future__ import annotations

from pathlib import Path
import pytest

from hybrid_classifier.calibration import BandCalibrator, TemperatureCalibrator
from hybrid_classifier.config import BUILTIN_PRESETS
from hybrid_classifier.encoders import HashProjectionEncoder, SentenceTransformerEncoder
from hybrid_classifier.heads import LinearLogisticHead
from hybrid_classifier.models import OperatingProfile


def test_hash_encoder_and_linear_logistic_head_roundtrip(tmp_path: Path) -> None:
    enc = HashProjectionEncoder(dims=64)
    train_texts = [
        "http router endpoint rest api json response",
        "fastapi get post status code controller api",
        "button render dom react component layout ui",
        "css stylesheet widget view modal screen ui",
    ]
    train_labels = [["layer.api"], ["layer.api"], ["layer.ui"], ["layer.ui"]]
    vecs = enc.encode_texts(train_texts)

    head = LinearLogisticHead(learning_rate=0.5, epochs=120, l2=0.005)
    head.fit(vecs, train_labels, ["layer.api", "layer.ui"])

    head.save(tmp_path)
    loaded = LinearLogisticHead.load(tmp_path)

    test_vecs = enc.encode_texts(["rest api http json", "react button modal ui"])
    scores = loaded.predict_scores(test_vecs)
    assert scores[0]["layer.api"] > scores[0]["layer.ui"]
    assert scores[1]["layer.ui"] > scores[1]["layer.api"]


def test_sentence_transformer_lazy_import_only_on_preload() -> None:
    enc = SentenceTransformerEncoder("fake-model-name", dims=384)
    assert enc.dims == 384
    with pytest.raises(RuntimeError, match="sentence-transformers"):
        enc.preload()


def test_temperature_and_band_calibrators() -> None:
    scores = [
        {"a": 0.90, "b": 0.10},
        {"a": 0.70, "b": 0.25},
        {"a": 0.45, "b": 0.55},
        {"a": 0.15, "b": 0.85},
    ]
    gold = [["a"], ["a"], ["b"], ["b"]]

    temp = TemperatureCalibrator()
    fitted_t = temp.fit(scores, gold)
    assert fitted_t > 0.0
    calibrated = temp.transform(scores)
    assert len(calibrated) == len(scores)

    band_cal = BandCalibrator(precision_floor=0.5, recall_floor=0.5)
    recall_prof = OperatingProfile(
        name="recall",
        preset="recall",
        default_band=BUILTIN_PRESETS["recall"].default_band,
    )
    prec_prof = OperatingProfile(
        name="precision",
        preset="precision",
        default_band=BUILTIN_PRESETS["precision"].default_band,
    )
    r_band = band_cal.calibrate_band(scores, gold, recall_prof)
    p_band = band_cal.calibrate_band(scores, gold, prec_prof)
    assert r_band.low <= p_band.high
