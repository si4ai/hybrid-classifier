"""tests for reference domain signal packs and TOML catalog integration."""

from __future__ import annotations

from pathlib import Path
import pytest

from hybrid_classifier.config.loader import load_config_dict
from hybrid_classifier.features import (
    DocumentStructureSignalAdapter,
    FeatureAdapter,
    MillEventSignalAdapter,
    RcoGraphSignalAdapter,
    SignalPackRegistry,
    SignalProvider,
    get_signal_pack,
    list_signal_packs,
)
from hybrid_classifier.models import Item
from hybrid_classifier.runtime.catalog import ClassifierCatalog


def test_signal_pack_registry_lists_and_builds_all_packs() -> None:
    names = list_signal_packs()
    assert names == ("document_structure", "mill_event", "rco_graph")

    for name in names:
        pack = get_signal_pack(name)
        assert isinstance(pack, FeatureAdapter)
        assert isinstance(pack, SignalProvider)
        assert pack.adapter_id == name

    with pytest.raises(KeyError):
        get_signal_pack("nonexistent_pack")

    custom_reg = SignalPackRegistry()
    custom_reg.register("custom_rco", RcoGraphSignalAdapter)
    assert custom_reg.has("custom_rco")
    assert isinstance(custom_reg.create("custom_rco"), RcoGraphSignalAdapter)


def test_all_packs_handle_missing_or_malformed_metadata_safely() -> None:
    items = [
        Item(id="empty", text=""),
        Item(
            id="weird",
            text="plain body",
            metadata={
                "symbol_count": None,
                "import_degree": "not_a_number",
                "caller_degree": -5,
                "test_proximity": float("nan"),
                "direct_mention": None,
                "thread_depth": -3,
                "queue_age_s": "bad",
                "heading_count": None,
            },
        ),
    ]
    for pack in (
        RcoGraphSignalAdapter(),
        MillEventSignalAdapter(),
        DocumentStructureSignalAdapter(),
    ):
        rows = pack.extract_signals(items)
        assert len(rows) == 2
        for row in rows:
            assert row
            for val in row.values():
                assert isinstance(val, float)
                assert val >= 0.0
        adapted = pack.adapt_items(items)
        assert len(adapted) == 2
        assert all(isinstance(a, Item) and a.text for a in adapted)


def test_rco_graph_signal_adapter_extracts_graph_and_role_features() -> None:
    adapter = RcoGraphSignalAdapter()
    src_item = Item(
        id="src1",
        text="def route_request(req):\n    return handle(req)\n",
        metadata={
            "path": "src/api/router.py",
            "symbol_count": 12,
            "public_symbol_count": 4,
            "imports": ["fastapi", "pydantic", "models"],
            "callers": ["app.py", "gateway.py"],
            "nearest_test_hops": 0,
            "test_count": 3,
        },
    )
    test_item = Item(
        id="tst1",
        text="def test_router(): assert True",
        metadata={"path": "tests/test_router.py", "symbol_count": 1},
    )
    rows = adapter.extract_signals([src_item, test_item])
    s_row, t_row = rows

    assert s_row["symbol_count"] == 12.0
    assert s_row["import_degree"] == 3.0
    assert s_row["caller_degree"] == 2.0
    assert s_row["test_proximity"] == 1.0
    assert s_row["has_direct_test"] == 1.0
    assert s_row["is_source_file"] == 1.0
    assert s_row["is_test_file"] == 0.0
    assert s_row["token_density"] > 0.0

    assert t_row["is_test_file"] == 1.0
    assert t_row["is_source_file"] == 0.0

    rendered = adapter.to_text(src_item)
    assert "rco.role=source" in rendered
    assert "rco.ext=.py" in rendered
    assert "rco.direct_test=1" in rendered


def test_mill_event_signal_adapter_extracts_wake_and_card_features() -> None:
    adapter = MillEventSignalAdapter()
    urgent_wake = Item(
        id="m1",
        text="please review release branch",
        metadata={
            "direct_mention": True,
            "thread_depth": 4,
            "sender_role": "validator",
            "queue_age_s": 1800,
            "card_state": "claimed",
            "card_urgent": True,
        },
    )
    quiet_note = Item(
        id="m2",
        text="status update",
        metadata={
            "direct_mention": False,
            "thread_depth": 0,
            "sender_role": "system",
            "card_state": "done",
        },
    )
    u_row, q_row = adapter.extract_signals([urgent_wake, quiet_note])

    assert u_row["direct_mention"] == 1.0
    assert u_row["thread_depth"] == 4.0
    assert u_row["sender_is_validator"] == 1.0
    assert u_row["queue_age_norm"] == pytest.approx(0.5)
    assert u_row["card_is_claimed"] == 1.0
    assert u_row["card_urgent"] == 1.0
    assert u_row["has_card"] == 1.0

    assert q_row["direct_mention"] == 0.0
    assert q_row["sender_is_system"] == 1.0
    assert q_row["card_is_done"] == 1.0

    rendered = adapter.to_text(urgent_wake)
    assert "mill.direct_mention=1" in rendered
    assert "mill.sender_role=validator" in rendered
    assert "mill.card_state=claimed" in rendered
    assert "mill.urgent=1" in rendered


def test_document_structure_signal_adapter_extracts_markdown_diff_and_severity() -> None:
    adapter = DocumentStructureSignalAdapter()
    pr_doc = Item(
        id="d1",
        text=(
            "# security fix\n"
            "## summary\n"
            "```python\n"
            "def check():\n"
            "    return True\n"
            "```\n"
            "@@ -10,3 +10,4 @@\n"
            "-old_call()\n"
            "+new_call()\n"
            "CRITICAL: unauthorized access error prevented\n"
        ),
    )
    row = adapter.extract_signals([pr_doc])[0]
    assert row["heading_count"] == 2.0
    assert row["code_block_count"] == 1.0
    assert row["code_block_ratio"] > 0.0
    assert row["diff_hunk_count"] == 1.0
    assert row["diff_added_lines"] == 1.0
    assert row["diff_removed_lines"] == 1.0
    assert row["has_diff"] == 1.0
    assert row["has_critical_token"] == 1.0
    assert row["has_error_token"] == 1.0
    assert row["severity_score"] >= 0.8

    rendered = adapter.to_text(pr_doc)
    assert "doc.critical=1" in rendered
    assert "doc.error=1" in rendered


@pytest.mark.parametrize(
    ("pack_name", "pos_meta", "neg_meta", "pos_text", "neg_text"),
    [
        (
            "rco_graph",
            {"path": "src/core/engine.py", "symbol_count": 30, "caller_degree": 20, "nearest_test_hops": 0},
            {"path": "docs/notes.md", "symbol_count": 0, "caller_degree": 0},
            "same body",
            "same body",
        ),
        (
            "mill_event",
            {"direct_mention": True, "sender_role": "human", "card_state": "blocked", "card_urgent": True},
            {"direct_mention": False, "sender_role": "system", "card_state": "done"},
            "same body",
            "same body",
        ),
        (
            "document_structure",
            {},
            {},
            "# incident\n@@ -1,2 +1,2 @@\n-bad\n+good\nCRITICAL fatal error traceback (most recent call last)",
            "plain short note without headings or errors",
        ),
    ],
)
def test_catalog_end_to_end_with_signal_pack_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pack_name: str,
    pos_meta: dict,
    neg_meta: dict,
    pos_text: str,
    neg_text: str,
) -> None:
    monkeypatch.setenv("HC_STRICT_PROTOCOL", "1")
    cfg = load_config_dict(
        {
            "runtime": {
                "artifact_dir": str(tmp_path / "artifacts"),
                "state_dir": str(tmp_path / "state"),
            },
            "classifiers": {
                "pack_clf": {
                    "labels": ["actionable", "ignore"],
                    "default_profile": "balanced",
                    "active_profiles": ["balanced"],
                    "features": {
                        "type": pack_name,
                        "include_text": pack_name == "document_structure",
                    },
                }
            },
        }
    )
    catalog = ClassifierCatalog(cfg)
    train_items = [
        Item(id=f"p{i}", text=pos_text, metadata=dict(pos_meta)) for i in range(6)
    ] + [
        Item(id=f"n{i}", text=neg_text, metadata=dict(neg_meta)) for i in range(6)
    ]
    gold = [["actionable"]] * 6 + [["ignore"]] * 6
    catalog.train("pack_clf", train_items, gold)

    preds = catalog.predict(
        "pack_clf",
        [
            Item(id="qp", text=pos_text, metadata=dict(pos_meta)),
            Item(id="qn", text=neg_text, metadata=dict(neg_meta)),
        ],
    )
    assert preds[0].scores["actionable"] > preds[0].scores["ignore"]
    assert preds[1].scores["ignore"] > preds[1].scores["actionable"]
