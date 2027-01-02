"""tests for TOML-only flat recipes, folder lookup/conflict rules, all 3 tiers, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from hybrid_classifier.bundles.onnx_builder import build_head_onnx_bytes
from hybrid_classifier.cli.main import main as hc_main
from hybrid_classifier.recipes import (
    BUILTINS_DIR,
    GpuDependencyError,
    RecipeValidationError,
    init_recipe,
    list_recipes,
    load_recipe,
    resolve_recipe_path,
    run_recipe,
)

onnxruntime = pytest.importorskip("onnxruntime")


def _make_train_jsonl(path: Path, n_groups: int = 5, per_group: int = 8) -> Path:
    rows = []
    idx = 0
    for g in range(n_groups):
        for k in range(per_group):
            pos = k % 2 == 0
            text = (
                f"crash panic segfault null pointer exception severe outage repo{g} item{k}"
                if pos
                else f"typo readme formatting minor docs nitpick comment repo{g} item{k}"
            )
            rows.append(
                {
                    "id": f"tr-{idx}",
                    "text": text,
                    "token": "panic" if pos else "typo",
                    "group": f"repo_{g}",
                    "label": 1 if pos else 0,
                    "signals": {"severity_hint": 3.0 if pos else 0.1, "has_trace": pos},
                }
            )
            idx += 1
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_builtins_are_real_toml_files_in_package() -> None:
    expected = {"cpu-fast", "cpu-distill", "gpu-stack", "veto-recall-1"}
    files = {p.stem for p in BUILTINS_DIR.glob("*.toml")}
    assert expected.issubset(files)
    listed = {e.name for e in list_recipes()}
    assert expected.issubset(listed)
    for name in expected:
        spec = load_recipe(name)
        assert spec.source_path is not None and spec.source_path.suffix == ".toml"
        assert len(spec.recipe_sha256) == 64


def test_toml_only_and_strict_line_number_errors(tmp_path: Path) -> None:
    yaml_file = tmp_path / "bad.yaml"
    yaml_file.write_text("name: bad\n", encoding="utf-8")
    with pytest.raises(RecipeValidationError, match=r"TOML|\.toml"):
        load_recipe(yaml_file)

    bad_key = tmp_path / "bad_key.toml"
    bad_key.write_text(
        '[recipe]\nschema_version = "hc.recipe.v1"\nname = "bad"\n\n[train]\nkind = "cpu_linear"\nunknown_flag = 123\n',
        encoding="utf-8",
    )
    with pytest.raises(RecipeValidationError) as exc_info:
        load_recipe(bad_key)
    msg = str(exc_info.value)
    assert "train.unknown_flag" in msg
    assert ":7:" in msg

    nested = tmp_path / "nested.toml"
    nested.write_text(
        '[recipe]\nschema_version = "hc.recipe.v1"\nname = "nest"\n\n[features.sub]\nword_min_df = 2\n',
        encoding="utf-8",
    )
    with pytest.raises(RecipeValidationError, match="nested sub-tables"):
        load_recipe(nested)


def test_exact_lookup_order_and_conflict_rule(tmp_path: Path) -> None:
    # 1. Unnamed without recipe.toml -> cpu-fast, or cpu-distill when has_teacher_oof=True
    assert resolve_recipe_path(None, cwd=tmp_path, has_teacher_oof=False).name == "cpu-fast.toml"
    assert resolve_recipe_path(None, cwd=tmp_path, has_teacher_oof=True).name == "cpu-distill.toml"

    # 2. Unnamed with ./recipe.toml picks ./recipe.toml
    root_rec = tmp_path / "recipe.toml"
    root_rec.write_text('[recipe]\nname = "root-default"\nextends = "cpu-fast"\n', encoding="utf-8")
    assert resolve_recipe_path(None, cwd=tmp_path) == root_rec

    # 3. Conflict rule: ./recipe.toml AND ./recipes/recipe.toml differ -> FAIL fast
    recipes_sub = tmp_path / "recipes"
    recipes_sub.mkdir()
    nested_rec = recipes_sub / "recipe.toml"
    nested_rec.write_text('[recipe]\nname = "nested-default"\nextends = "cpu-distill"\n', encoding="utf-8")
    with pytest.raises(RecipeValidationError, match="conflicting default recipes"):
        resolve_recipe_path(None, cwd=tmp_path)
    nested_rec.unlink()

    # 4. Named lookup order: explicit path -> --recipes-dir -> ./recipes -> built-in
    custom_dir = tmp_path / "custom_dir"
    custom_dir.mkdir()
    local_named = recipes_sub / "cpu-fast.toml"
    local_named.write_text('[recipe]\nname = "local-override"\n', encoding="utf-8")
    dir_named = custom_dir / "cpu-fast.toml"
    dir_named.write_text('[recipe]\nname = "dir-override"\n', encoding="utf-8")
    explicit = tmp_path / "explicit.toml"
    explicit.write_text('[recipe]\nname = "explicit-override"\n', encoding="utf-8")

    assert resolve_recipe_path(explicit, recipes_dir=custom_dir, cwd=tmp_path) == explicit
    assert resolve_recipe_path("cpu-fast", recipes_dir=custom_dir, cwd=tmp_path) == dir_named
    assert resolve_recipe_path("cpu-fast", cwd=tmp_path) == local_named
    local_named.unlink()
    assert resolve_recipe_path("cpu-fast", cwd=tmp_path) == BUILTINS_DIR / "cpu-fast.toml"


def test_tier1_cpu_fast_distill_and_veto_end_to_end(tmp_path: Path) -> None:
    train_path = _make_train_jsonl(tmp_path / "train.jsonl")

    # cpu-fast
    res_fast = run_recipe("cpu-fast", train_path=train_path, output_dir=tmp_path / "out_fast", classifier="demo_bug")
    assert res_fast.bundle_dir is not None and (res_fast.bundle_dir / "model.onnx").is_file()
    assert res_fast.selection_path is not None and res_fast.selection_path.is_file()
    assert res_fast.thr_hr <= res_fast.thr_bal
    assert len(res_fast.recipe_sha256) == 64

    # cpu-distill auto-selected when teacher_oof is provided and unnamed
    res_distill = run_recipe(
        None,
        train_path=train_path,
        output_dir=tmp_path / "out_distill",
        cwd=tmp_path,
        classifier="demo_bug",
        teacher_oof_path=res_fast.oof_path,
        prior_oof_path=res_fast.oof_path,
    )
    assert res_distill.recipe_name == "cpu-distill"
    assert res_distill.bundle_dir is not None and res_distill.thr_hr <= res_distill.thr_bal

    # veto-recall-1 enforces OOF recall == 1.0
    res_veto = run_recipe("veto-recall-1", train_path=train_path, output_dir=tmp_path / "out_veto", classifier="demo_veto")
    sel_veto = json.loads(res_veto.selection_path.read_text(encoding="utf-8"))
    assert sel_veto["oof_metrics"]["high_recall"]["recall"] == 1.0
    assert res_veto.thr_hr <= res_veto.thr_bal


def test_tier1_gpu_stack_missing_extra_and_cpu_hooks(tmp_path: Path) -> None:
    train_path = _make_train_jsonl(tmp_path / "train.jsonl")

    # Without hooks (and no live GPU), fails cleanly with install hint
    with pytest.raises(GpuDependencyError, match=r"hybrid-classifier\[gpu\]"):
        run_recipe("gpu-stack", train_path=train_path, output_dir=tmp_path / "out_gpu_fail")

    # With CPU hooks, verifies split caching, grouped OOF Platt blend, and teacher_oof handoff
    embed_calls = {"count": 0}

    def fake_embed(texts, model_name):
        embed_calls["count"] += 1
        return [[1.0 if "crash" in t else 0.0, float(len(t)) / 100.0] for t in texts]

    def fake_embed_oof(vecs, y, folds, seed):
        return [0.92 if v[0] > 0.5 else 0.08 for v in vecs]

    def fake_deb_oof(texts, y, folds, cfg):
        assert cfg.micro_bs == 4 and cfg.grad_accum == 4 and cfg.dtype == "bfloat16" and cfg.seed == 42
        return [0.95 if "crash" in t else 0.05 for t in texts]

    hooks = {"embed_fn": fake_embed, "embed_oof_fn": fake_embed_oof, "deberta_oof_fn": fake_deb_oof}
    res1 = run_recipe("gpu-stack", train_path=train_path, output_dir=tmp_path / "out_gpu", gpu_hooks=hooks)
    assert res1.oof_path is not None and res1.oof_path.is_file()
    assert embed_calls["count"] == 2  # 2 frozen embedders cached on first run

    # Second run reuses disk cache (0 new embed_fn calls)
    res2 = run_recipe("gpu-stack", train_path=train_path, output_dir=tmp_path / "out_gpu", gpu_hooks=hooks)
    assert embed_calls["count"] == 2
    assert res2.oof_auc >= 0.99


def test_tier2_init_extends_feature_schema_and_tier3_blend_recipe(tmp_path: Path) -> None:
    train_path = _make_train_jsonl(tmp_path / "train.jsonl")
    scaffold = init_recipe(from_builtin="cpu-fast", output_path=tmp_path / "custom.toml", name="custom-pack")
    # Customize signals
    txt = scaffold.read_text(encoding="utf-8").replace(
        "signals = []",
        'signals = ["severity_hint:float", "has_trace:bool"]',
    )
    scaffold.write_text(txt, encoding="utf-8")

    res = run_recipe(scaffold, train_path=train_path, output_dir=tmp_path / "out_t2", classifier="custom_cls")
    manifest = json.loads((res.bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    fschema = manifest["feature_schema"]
    names = [f["name"] for f in fschema]
    assert "sig_severity_hint" in names and "sig_has_trace" in names
    dtypes = {f["name"]: f["dtype"] for f in fschema}
    assert dtypes["sig_severity_hint"] == "float" and dtypes["sig_has_trace"] == "float"

    # Tier-3 blend-onnx TOML recipe
    m0 = tmp_path / "m0.onnx"
    m1 = tmp_path / "m1.onnx"
    m0.write_bytes(build_head_onnx_bytes({"type": "linear_logistic", "dims": 2, "labels": ["demo_b"], "weights": {"demo_b": [1.0, 0.0]}, "biases": {"demo_b": 0.0}}))
    m1.write_bytes(build_head_onnx_bytes({"type": "linear_logistic", "dims": 2, "labels": ["demo_b"], "weights": {"demo_b": [0.0, 1.0]}, "biases": {"demo_b": 0.0}}))
    blend_toml = tmp_path / "blend.toml"
    blend_toml.write_text(
        '[recipe]\nschema_version = "hc.recipe.v1"\nname = "demo-blend"\n\n'
        '[train]\nkind = "blend_onnx"\n\n'
        '[blend]\ncombine = "logit_weighted_sum"\n\n'
        '[[members]]\nonnx = "m0.onnx"\nweight = 0.6\nplatt_a = 1.0\nplatt_b = 0.0\n\n'
        '[[members]]\nonnx = "m1.onnx"\nweight = 0.4\nplatt_a = 1.0\nplatt_b = 0.0\n\n'
        '[export]\nartifact_type = "blend_onnx"\nlicense = "Apache-2.0"\n',
        encoding="utf-8",
    )
    res_b = run_recipe(blend_toml, output_dir=tmp_path / "out_t3", classifier="demo_b")
    assert res_b.bundle_dir is not None and (res_b.bundle_dir / "blend.json").is_file()


def test_cli_recipe_list_show_init_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert hc_main(["recipe", "list", "--json"]) == 0
    items = json.loads(capsys.readouterr().out)
    assert any(x["name"] == "cpu-fast" for x in items)

    assert hc_main(["recipe", "show", "cpu-distill", "--json"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["recipe"]["name"] == "cpu-distill"

    init_out = tmp_path / "my_recipe.toml"
    assert hc_main(["recipe", "init", "--from", "cpu-fast", "--output", str(init_out), "--json"]) == 0
    capsys.readouterr()
    assert init_out.is_file()

    train_path = _make_train_jsonl(tmp_path / "train.jsonl")
    assert hc_main(["recipe", "run", str(init_out), "--train", str(train_path), "--out", str(tmp_path / "cli_out"), "--json"]) == 0
    ran = json.loads(capsys.readouterr().out)
    assert ran["recipe_name"] == "my_recipe"
    assert len(ran["recipe_sha256"]) == 64


def _label_train(tmp_path: Path, encoding: str) -> Path:
    path = _make_train_jsonl(tmp_path / "train.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        pos = bool(row.pop("label"))
        if encoding == "y":
            row["y"] = int(pos)
        elif encoding == "int":
            row["label"] = int(pos)
        elif encoding == "string":
            row["label"] = "high_severity_bug" if pos else "low_severity_bug"
        elif encoding == "array":
            row["labels"] = ["malicious"] if pos else []
        elif encoding == "both":
            row["label"] = "high_severity_bug" if pos else "low_severity_bug"
            row["labels"] = ["high_severity_bug"] if pos else []
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("encoding", "expected"),
    [
        ("y", {"positive": 1, "negative": 0}),
        ("int", {"positive": 1, "negative": 0}),
        ("string", {"positive": "high_severity_bug", "negative": "low_severity_bug"}),
        ("array", {"positive": "malicious", "negative": []}),
        ("both", {"positive": "high_severity_bug", "negative": "low_severity_bug"}),
    ],
)
def test_recipe_reads_binary_label_encodings(
    tmp_path: Path, encoding: str, expected: dict[str, object]
) -> None:
    train = _label_train(tmp_path, encoding)
    result = run_recipe("cpu-fast", train_path=train, output_dir=tmp_path / "out", cwd=tmp_path)
    assert result.oof_path is not None and result.selection_path is not None
    oof = json.loads(result.oof_path.read_text(encoding="utf-8"))
    assert oof["y"] == [1 if i % 2 == 0 else 0 for i in range(40)]
    assert result.oof_auc > 0.95
    assert result.to_dict()["label_mapping"] == expected
    assert oof["label_mapping"] == expected
    selection = json.loads(result.selection_path.read_text(encoding="utf-8"))
    assert selection["label_mapping"] == expected
    assert selection["oof_metrics"]["balanced"]["tp"] > 0


def test_recipe_explicit_pos_label_overrides_inference(tmp_path: Path) -> None:
    train = _label_train(tmp_path, "array")
    row_data = [json.loads(line) for line in train.read_text(encoding="utf-8").splitlines()]
    for row in row_data:
        row.pop("labels")
        row["label"] = "zeta" if row["token"] == "panic" else "alpha"
    train.write_text("".join(json.dumps(row) + "\n" for row in row_data), encoding="utf-8")
    recipe = tmp_path / "explicit.toml"
    recipe.write_text('[recipe]\nname = "explicit"\nextends = "cpu-fast"\n[train]\npos_label = "zeta"\n', encoding="utf-8")
    result = run_recipe(recipe, train_path=train, output_dir=tmp_path / "out", cwd=tmp_path)
    assert result.label_mapping == {"positive": "zeta", "negative": "alpha"}
    assert result.oof_path is not None
    assert json.loads(result.oof_path.read_text(encoding="utf-8"))["y"] == [1 if i % 2 == 0 else 0 for i in range(40)]


@pytest.mark.parametrize(
    "labels",
    [
        [{"y": 0}],
        [{"label": 1}],
        [{"label": "high_severity_bug"}],
        [{"labels": []}],
        [{"labels": ["malicious"]}],
        [{"label": None}],
        [{}],
        [],
    ],
)
def test_recipe_refuses_single_class_or_unlabeled_training(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    labels: list[dict[str, object]],
) -> None:
    monkeypatch.chdir(tmp_path)
    original = _make_train_jsonl(tmp_path / "original.jsonl")
    rows = []
    if labels:
        for i, line in enumerate(original.read_text(encoding="utf-8").splitlines()):
            row = json.loads(line)
            row.pop("label")
            row.update(labels[i % len(labels)])
            rows.append(row)
    train = tmp_path / "bad.jsonl"
    train.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    out = tmp_path / "out"
    rc = hc_main(["recipe", "run", "cpu-fast", "--train", str(train), "--out", str(out), "--json"])
    assert rc != 0
    error = json.loads(capsys.readouterr().out)["error"]
    assert "training" in error
    assert "positive and negative" in error or "unlabeled" in error
    assert not (out / "oof_probs.json").exists()
    assert not (out / "selection.json").exists()


@pytest.mark.parametrize("via_cli", [False, True])
def test_explicit_recipe_path_overrides_default_conflict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    via_cli: bool,
) -> None:
    root = tmp_path / "recipe.toml"
    root.write_text('[recipe]\nname = "root-default"\nextends = "cpu-fast"\n', encoding="utf-8")
    (tmp_path / "recipes").mkdir()
    nested = tmp_path / "recipes" / "recipe.toml"
    nested.write_text('[recipe]\nname = "nested-default"\nextends = "cpu-fast"\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    train = _make_train_jsonl(tmp_path / "train.jsonl")

    for i, (arg, expected) in enumerate(
        [(str(nested), "nested-default"), ("recipe.toml", "root-default"), ("./recipes/recipe.toml", "nested-default")]
    ):
        out = tmp_path / f"out-{i}"
        if via_cli:
            assert hc_main(["recipe", "run", arg, "--train", str(train), "--out", str(out), "--json"]) == 0
            assert json.loads(capsys.readouterr().out)["recipe_name"] == expected
        else:
            result = run_recipe(arg if i else Path(arg), train_path=train, output_dir=out, cwd=tmp_path)
            assert result.recipe_name == expected

    assert load_recipe("cpu-fast", cwd=tmp_path).name == "cpu-fast"
    for default in (None, "recipe"):
        with pytest.raises(RecipeValidationError, match="conflicting default recipes"):
            resolve_recipe_path(default, cwd=tmp_path)
        with pytest.raises(RecipeValidationError, match="conflicting default recipes"):
            run_recipe(default, train_path=train, output_dir=tmp_path / "default-out", cwd=tmp_path)

    assert hc_main(["recipe", "run", "--train", str(train), "--out", str(tmp_path / "unnamed"), "--json"]) != 0
    assert "conflicting default recipes" in capsys.readouterr().out


def test_default_recipe_uses_numeric_metadata_when_text_is_empty(tmp_path: Path) -> None:
    rows = []
    for i in range(30):
        pos = i % 2 == 0
        rows.append(
            {
                "id": f"row-{i}",
                "text": "",
                "labels": ["malicious"] if pos else [],
                "metadata": {"findings": 8 + i % 3 if pos else i % 3, "category": "ignored", "y": int(pos)},
            }
        )
    train = tmp_path / "features.jsonl"
    train.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({"recall_floor": 0.0, "worst_fold_recall_floor": 0.0}), encoding="utf-8")
    result = run_recipe("cpu-fast", train_path=train, output_dir=tmp_path / "out", gate_spec_path=gate, cwd=tmp_path)
    assert result.oof_auc > 0.95
    assert result.bundle_dir is not None
    manifest = json.loads((result.bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert [f["name"] for f in manifest["feature_schema"]] == ["sig_findings"]
