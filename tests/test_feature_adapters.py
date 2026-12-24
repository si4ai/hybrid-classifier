"""tests for pluggable FeatureAdapter / SignalProvider seam and TOML config hook."""

from __future__ import annotations

from pathlib import Path

from hybrid_classifier.config.loader import load_config_dict
from hybrid_classifier.features.adapter import (
    DictSignalAdapter,
    FeatureAdapter,
    SignalProvider,
    TextFeatureAdapter,
)
from hybrid_classifier.models import Item
from hybrid_classifier.runtime.catalog import ClassifierCatalog


def test_builtin_adapters_satisfy_protocol() -> None:
    t = TextFeatureAdapter(metadata_fields=("lang", "depth"))
    d = DictSignalAdapter(signal_keys=("ast_nodes", "path_tokens"), include_text=True)
    assert isinstance(t, FeatureAdapter)
    assert isinstance(d, SignalProvider)

    item = Item(
        id="f1",
        text="def handle_request(): pass",
        metadata={"lang": "py", "depth": 3, "ast_nodes": 14, "path_tokens": ["api", "routes"]},
    )
    assert "lang=py" in t.to_text(item)
    assert t.extract_signals([item])[0]["depth"] == 3.0
    rendered = d.to_text(item)
    assert "sig.ast_nodes=14" in rendered
    assert "sig.path_tokens=api,routes" in rendered
    sigs = d.extract_signals([item])[0]
    assert sigs["ast_nodes"] == 14.0
    assert sigs["path_tokens_count"] == 2.0


def test_toml_features_hook_drives_catalog_train_and_predict(tmp_path: Path) -> None:
    cfg = load_config_dict(
        {
            "runtime": {
                "artifact_dir": str(tmp_path / "artifacts"),
                "state_dir": str(tmp_path / "state"),
            },
            "classifiers": {
                "ast_clf": {
                    "labels": ["layer.api", "layer.ui"],
                    "default_profile": "balanced",
                    "active_profiles": ["balanced"],
                    "features": {
                        "type": "dict_signals",
                        "signal_keys": ["path_kind", "imports"],
                        "include_text": False,
                        "signal_prefix": "ast",
                    },
                }
            },
        }
    )
    catalog = ClassifierCatalog(cfg)
    train_items = [
        Item(id=f"a{i}", text="same text", metadata={"path_kind": "http_router", "imports": ["fastapi"]})
        for i in range(6)
    ] + [
        Item(id=f"u{i}", text="same text", metadata={"path_kind": "react_view", "imports": ["jsx"]})
        for i in range(6)
    ]
    gold = [["layer.api"]] * 6 + [["layer.ui"]] * 6
    catalog.train("ast_clf", train_items, gold)

    preds = catalog.predict(
        "ast_clf",
        [
            Item(id="q1", text="same text", metadata={"path_kind": "http_router", "imports": ["fastapi"]}),
            Item(id="q2", text="same text", metadata={"path_kind": "react_view", "imports": ["jsx"]}),
        ],
    )
    assert preds[0].scores["layer.api"] > preds[0].scores["layer.ui"]
    assert preds[1].scores["layer.ui"] > preds[1].scores["layer.api"]
