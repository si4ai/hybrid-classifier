"""tests for the optional ONNX Runtime sentence encoder and hc export-onnx."""

from __future__ import annotations

import builtins
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import pytest

from hybrid_classifier.cli.main import main
from hybrid_classifier.config.loader import load_config, load_config_dict
from hybrid_classifier.encoders import onnx_export
from hybrid_classifier.encoders.onnx_sentence import OnnxSentenceEncoder, prepare_tokenizer, wants_onnx
from hybrid_classifier.encoders.sentence_transformer import SentenceTransformerEncoder
from hybrid_classifier.protocols import EncoderAdapter
from hybrid_classifier.runtime.catalog import _build_encoder


class _Enc:
    def __init__(self, ids: list[int], mask: list[int]) -> None:
        self.ids = ids
        self.attention_mask = mask
        self.type_ids = [0] * len(ids)


class _FakeTokenizer:
    def __init__(self) -> None:
        self.truncation: int | None = None
        self.padded = False
        self.batches: list[int] = []

    def enable_truncation(self, max_length: int) -> None:
        self.truncation = max_length

    def enable_padding(self) -> None:
        self.padded = True

    def encode_batch(self, texts: list[str]) -> list[_Enc]:
        self.batches.append(len(texts))
        raw = [[1] + [3 + (ord(c) % 7) for c in t] + [2] for t in texts]
        width = max(len(r) for r in raw)
        return [_Enc(r + [0] * (width - len(r)), [1] * len(r) + [0] * (width - len(r))) for r in raw]


class _Input:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeSession:
    def __init__(self, inputs: tuple[str, ...] = ("input_ids", "attention_mask", "token_type_ids")) -> None:
        self.inputs = inputs
        self.feeds: list[dict[str, Any]] = []

    def get_inputs(self) -> list[_Input]:
        return [_Input(n) for n in self.inputs]

    def run(self, _outputs: Any, feed: dict[str, Any]) -> list[Any]:
        self.feeds.append(feed)
        ids = feed["input_ids"]
        hidden = []
        for b, row in enumerate(ids):
            hidden.append([[float(v), float(v) * 0.5 + j, 3.0 - float(v), 1.0 + (b % 2)] for j, v in enumerate(row)])
        return [hidden]


def _export_dir(tmp_path: Path, *, pooling: str | None = "cls", int8: bool = False) -> Path:
    d = tmp_path / "onnx-model"
    d.mkdir()
    (d / "model.onnx").write_bytes(b"fake")
    if int8:
        (d / "model.int8.onnx").write_bytes(b"fake-int8")
    (d / "tokenizer.json").write_text("{}", encoding="utf-8")
    if pooling is not None:
        (d / "pooling_config.json").write_text(
            json.dumps({"pooling": pooling, "normalize": True, "max_seq_length": 64}),
            encoding="utf-8",
        )
    return d


def _wire(monkeypatch: pytest.MonkeyPatch, enc: OnnxSentenceEncoder, session: _FakeSession) -> _FakeTokenizer:
    """replace model loading with a fake tokenizer and session, keeping file checks and pooling resolution."""
    from hybrid_classifier.encoders.onnx_sentence import read_pooling_config, resolve_model_file

    tok = _FakeTokenizer()

    def fake_preload() -> None:
        if enc._session is not None:
            return
        model_file, directory = resolve_model_file(
            model_path=enc.model_path, onnx_path=enc.onnx_path, quantization=enc.quantization
        )
        if not model_file.is_file():
            raise enc._missing_model_error(model_file)
        cfg = read_pooling_config(directory)
        if enc.pooling == "auto":
            enc._resolved_pooling = str(cfg.get("pooling") or "mean")
        tok.enable_truncation(max_length=int(cfg.get("max_seq_length") or 512))
        tok.enable_padding()
        enc._np = None
        enc._tokenizer = tok
        enc._input_names = {i.name for i in session.get_inputs()}
        enc._session = session

    monkeypatch.setattr(enc, "preload", fake_preload)
    return tok


def _reference(texts: list[str], pooling: str) -> list[list[float]]:
    tok = _FakeTokenizer()
    encs = tok.encode_batch(texts)
    hidden = _FakeSession().run(None, {"input_ids": [e.ids for e in encs]})[0]
    out = []
    for b, tokens in enumerate(hidden):
        if pooling == "cls":
            pooled = list(tokens[0])
        else:
            keep = [tok_vec for j, tok_vec in enumerate(tokens) if encs[b].attention_mask[j]]
            pooled = [sum(v[k] for v in keep) / len(keep) for k in range(len(tokens[0]))]
        norm = math.sqrt(sum(x * x for x in pooled))
        out.append([x / norm for x in pooled])
    return out


def _close(a: list[list[float]], b: list[list[float]]) -> bool:
    return len(a) == len(b) and all(
        len(x) == len(y) and all(abs(p - q) < 1e-6 for p, q in zip(x, y)) for x, y in zip(a, b)
    )


def test_config_parses_onnx_encoder_keys(tmp_path: Path) -> None:
    cfg = load_config_dict(
        {
            "classifiers": {
                "topics": {
                    "labels": ["a", "b"],
                    "encoder": {
                        "type": "onnx_sentence",
                        "encoder_id": "bge-small",
                        "model_path": str(tmp_path),
                        "quantize": "int8",
                        "pooling": "cls",
                        "intra_op_num_threads": 2,
                    },
                },
                "concepts": {
                    "labels": ["a", "b"],
                    "encoder": {
                        "type": "sentence_transformer",
                        "backend": "onnx",
                        "encoder_id": "bge-base",
                        "onnx_path": str(tmp_path / "model.onnx"),
                    },
                },
            }
        }
    )
    topics = cfg.classifiers["topics"].encoder
    assert topics.type == "onnx_sentence"
    assert topics.quantization == "int8"
    assert topics.pooling == "cls"
    assert topics.intra_op_num_threads == 2
    enc = _build_encoder(topics)
    assert isinstance(enc, OnnxSentenceEncoder)
    assert isinstance(enc, EncoderAdapter)
    assert enc.quantization == "int8"
    assert enc.encoder_id == "bge-small"
    assert enc.intra_op_num_threads == 2

    enc2 = _build_encoder(cfg.classifiers["concepts"].encoder)
    assert isinstance(enc2, OnnxSentenceEncoder)
    assert enc2.onnx_path.endswith("model.onnx")
    assert enc2.quantization == "fp32"


def test_plain_sentence_transformer_config_stays_torch() -> None:
    cfg = load_config_dict(
        {"classifiers": {"c": {"labels": ["a"], "encoder": {"type": "sentence_transformer"}}}}
    )
    assert isinstance(_build_encoder(cfg.classifiers["c"].encoder), SentenceTransformerEncoder)
    assert not wants_onnx("sentence_transformer", "")
    assert wants_onnx("sentence_transformer", "onnx")
    assert wants_onnx("onnx_sentence", "")


def test_cls_pooling_and_l2_normalization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = _export_dir(tmp_path, pooling="cls")
    enc = OnnxSentenceEncoder(str(d))
    tok = _wire(monkeypatch, enc, _FakeSession())
    texts = ["fix the parser", "release notes", "x"]
    out = enc.encode_texts(texts)
    assert len(out) == 3 and len(out[0]) == 4
    assert all(abs(math.sqrt(sum(v * v for v in row)) - 1.0) < 1e-6 for row in out)
    assert _close(out, _reference(texts, "cls"))
    assert enc.resolved_pooling == "cls"
    assert enc.dims == 4
    assert tok.truncation == 64 and tok.padded


def test_mean_pooling_ignores_padding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = _export_dir(tmp_path, pooling="mean")
    enc = OnnxSentenceEncoder(str(d))
    _wire(monkeypatch, enc, _FakeSession())
    texts = ["short", "a much longer piece of text for padding"]
    out = enc.encode_texts(texts)
    assert _close(out, _reference(texts, "mean"))
    alone = enc.encode_texts(["short"])
    assert _close(alone, [out[0]])


def test_sentence_transformers_pooling_config_is_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = _export_dir(tmp_path, pooling=None)
    (d / "1_Pooling").mkdir()
    (d / "1_Pooling" / "config.json").write_text(
        json.dumps({"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": False}),
        encoding="utf-8",
    )
    enc = OnnxSentenceEncoder(str(d))
    _wire(monkeypatch, enc, _FakeSession())
    out = enc.encode_texts(["hello", "hello there world"])
    assert enc.resolved_pooling == "cls"
    assert _close(out, _reference(["hello", "hello there world"], "cls"))


def test_batching_and_session_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = _export_dir(tmp_path)
    enc = OnnxSentenceEncoder(str(d), batch_size=2)
    session = _FakeSession(inputs=("input_ids", "attention_mask"))
    tok = _wire(monkeypatch, enc, session)
    out = enc.encode_texts(["a", "bb", "ccc", "dddd", "e"])
    assert len(out) == 5
    assert tok.batches == [2, 2, 1]
    assert all("token_type_ids" not in f for f in session.feeds)
    assert enc.encode_texts([]) == []


def test_token_type_ids_passed_when_model_wants_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = _export_dir(tmp_path)
    enc = OnnxSentenceEncoder(str(d))
    session = _FakeSession()
    _wire(monkeypatch, enc, session)
    enc.encode_texts(["a"])
    assert "token_type_ids" in session.feeds[0]


def test_invalid_quantization_and_pooling_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="quantization"):
        OnnxSentenceEncoder(str(tmp_path), quantization="int4")
    with pytest.raises(ValueError, match="pooling"):
        OnnxSentenceEncoder(str(tmp_path), pooling="max")


def test_missing_model_file_names_export_command(tmp_path: Path) -> None:
    enc = OnnxSentenceEncoder(str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError) as info:
        enc.preload()
    msg = str(info.value)
    assert "hc export-onnx --model" in msg
    assert "model.onnx" in msg

    d = _export_dir(tmp_path)
    enc8 = OnnxSentenceEncoder(str(d), quantization="int8")
    with pytest.raises(FileNotFoundError) as info8:
        enc8.preload()
    assert "--quantize int8" in str(info8.value)
    assert 'quantization = "fp32"' in str(info8.value)


def test_missing_tokenizer_names_export_command(tmp_path: Path) -> None:
    d = _export_dir(tmp_path)
    (d / "tokenizer.json").unlink()
    with pytest.raises(FileNotFoundError, match="hc export-onnx"):
        OnnxSentenceEncoder(str(d)).preload()


def test_no_model_path_names_export_command() -> None:
    with pytest.raises(ValueError, match="hc export-onnx"):
        OnnxSentenceEncoder().preload()


def test_missing_dependency_names_onnx_extra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    d = _export_dir(tmp_path)
    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "onnxruntime":
            raise ImportError("No module named 'onnxruntime'", name="onnxruntime")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ValueError, match=r"pip install 'hybrid-classifier\[onnx\]'"):
        OnnxSentenceEncoder(str(d)).preload()


def test_export_onnx_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        main(["export-onnx", "--help"])
    assert info.value.code == 0
    out = capsys.readouterr().out
    for needle in ("--quantize", "--allow-download", "eager", "cold", "hc serve", "int8", "fp32"):
        assert needle in out


@pytest.mark.parametrize(
    "argv",
    [
        ["export-onnx"],
        ["export-onnx", "--model", "m"],
        ["export-onnx", "--model", "m", "--output", "o", "--quantize", "int4"],
        ["export-onnx", "--model", "m", "--output", "o", "--pooling", "max"],
    ],
)
def test_export_onnx_arg_validation(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as info:
        main(argv)
    assert info.value.code == 2


def test_export_onnx_missing_local_model_is_self_correcting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    rc = main(["export-onnx", "--model", "BAAI/not-cached-model", "--output", str(tmp_path / "out")])
    assert rc == 2
    assert "--allow-download" in capsys.readouterr().err


def test_export_resolves_cached_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub = tmp_path / "hf" / "hub"
    repo = hub / "models--BAAI--bge-small-en-v1.5"
    snap = repo / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("abc123", encoding="utf-8")
    (snap / "1_Pooling").mkdir()
    (snap / "1_Pooling" / "config.json").write_text(
        json.dumps({"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": False, "word_embedding_dimension": 384}),
        encoding="utf-8",
    )
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    assert onnx_export.resolve_source("BAAI/bge-small-en-v1.5", allow_download=False) == str(snap)
    assert onnx_export.detect_pooling(str(snap)) == ("cls", 384)
    assert onnx_export.resolve_source("BAAI/other", allow_download=True) == "BAAI/other"


def test_inference_never_imports_torch(tmp_path: Path) -> None:
    d = _export_dir(tmp_path)
    code = "\n".join(
        [
            "import sys",
            "from hybrid_classifier.encoders.onnx_sentence import OnnxSentenceEncoder",
            "from hybrid_classifier.cli import main as cli_main",
            f"enc = OnnxSentenceEncoder({str(d)!r})",
            "try:",
            "    enc.preload()",
            "except Exception:",
            "    pass",
            "bad = [m for m in ('torch', 'sentence_transformers') if m in sys.modules]",
            "print('bad=' + ','.join(bad))",
        ]
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert proc.stdout.strip() == "bad="


def _real_onnx_dir() -> Path | None:
    root = Path("/tmp/hc-onnx-bench/models/bge-small-en-v1.5")
    if (root / "model_fp32.eager.onnx").is_file() and (root / "tokenizer.json").is_file():
        return root
    return None


@pytest.mark.skipif(_real_onnx_dir() is None, reason="real ONNX export not present")
def test_real_onnx_smoke_normalized() -> None:
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    src = _real_onnx_dir()
    assert src is not None
    enc = OnnxSentenceEncoder(str(src), onnx_path=str(src / "model_fp32.eager.onnx"), pooling="cls")
    out = enc.encode_texts(["def foo(x): return x + 1", "hello world"])
    assert len(out) == 2
    assert len(out[0]) == 384
    assert all(abs(math.sqrt(sum(x * x for x in row)) - 1.0) < 1e-4 for row in out)


# --- tokenizers 0.x and 1.x apis -------------------------------------------------


class _Tok0x:
    """tokenizers 0.x shape: enable_truncation/enable_padding, encodes itself."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def enable_truncation(self, max_length: int) -> None:
        self.calls.append(("enable_truncation", max_length))

    def enable_padding(self) -> None:
        self.calls.append(("enable_padding", None))

    def encode_batch(self, texts: list[str]) -> list[_Enc]:
        return [_Enc([1, 2], [1, 1]) for _ in texts]


class _Truncation1x:
    def __init__(self, max_length: int) -> None:
        self.max_length = max_length


class _Padding1x:
    pass


class _TokenizersModule1x:
    pass


setattr(_TokenizersModule1x, chr(84) + "runcation", _Truncation1x)
setattr(_TokenizersModule1x, chr(80) + "adding", _Padding1x)


class _Compiled1x:
    def __init__(self, owner: "_Tok1x") -> None:
        self.owner = owner

    def encode_batch(self, texts: list[str]) -> list[_Enc]:
        self.owner.encoded_by_compiled = True
        return [_Enc([1, 2], [1, 1]) for _ in texts]


class _Tok1x:
    """tokenizers 1.x shape: no enable_* methods, truncation/padding properties, compile()."""

    def __init__(self) -> None:
        self.truncation: Any = None
        self.padding: Any = None
        self.compiled_with: tuple[Any, Any] | None = None
        self.encoded_by_compiled = False

    def compile(self) -> _Compiled1x:
        self.compiled_with = (self.truncation, self.padding)
        return _Compiled1x(self)


def test_prepare_tokenizer_uses_tokenizers_0x_methods() -> None:
    tok = _Tok0x()
    out = prepare_tokenizer(object(), tok, 64)
    assert out is tok
    assert tok.calls == [("enable_truncation", 64), ("enable_padding", None)]


def test_prepare_tokenizer_uses_tokenizers_1x_properties_and_compile() -> None:
    tok = _Tok1x()
    out = prepare_tokenizer(_TokenizersModule1x, tok, 64)
    assert isinstance(out, _Compiled1x)
    assert isinstance(tok.truncation, _Truncation1x) and tok.truncation.max_length == 64
    assert isinstance(tok.padding, _Padding1x)
    # truncation and padding are set before compile(), which snapshots the settings
    assert tok.compiled_with == (tok.truncation, tok.padding)
    assert len(out.encode_batch(["a"])) == 1 and tok.encoded_by_compiled


def test_prepare_tokenizer_unknown_api_is_a_clear_value_error() -> None:
    class _Odd:
        pass

    with pytest.raises(ValueError, match=r"pip install 'hybrid-classifier\[onnx\]'"):
        prepare_tokenizer(object(), _Odd(), 64)


def _real_export_dir() -> Path | None:
    env = os.environ.get("HC_ONNX_TEST_DIR")
    for cand in ([Path(env)] if env else []) + [Path("/tmp/hc-onnx-bench/models/bge-small-en-v1.5")]:
        if (cand / "tokenizer.json").is_file() and (
            (cand / "model.onnx").is_file() or (cand / "model_fp32.eager.onnx").is_file()
        ):
            return cand
    return None


def _model_kwargs(d: Path) -> dict[str, str]:
    if (d / "model.onnx").is_file():
        return {}
    return {"onnx_path": str(d / "model_fp32.eager.onnx")}


@pytest.mark.skipif(_real_export_dir() is None, reason="real onnx export not present")
def test_real_onnx_installed_tokenizers_encode_identically() -> None:
    """real inference with whichever tokenizers is installed (0.x or 1.x)."""
    pytest.importorskip("onnxruntime")
    tokenizers = pytest.importorskip("tokenizers")
    d = _real_export_dir()
    assert d is not None
    enc = OnnxSentenceEncoder(str(d), pooling="cls", **_model_kwargs(d))
    texts = ["def foo(x): return x + 1", "hello world", "word " * 900]
    out = enc.encode_texts(texts)
    assert len(out) == 3 and len(out[0]) > 0
    assert all(abs(math.sqrt(sum(x * x for x in row)) - 1.0) < 1e-4 for row in out)
    major = int(str(tokenizers.__version__).split(".")[0])
    assert hasattr(enc._tokenizer, "encode_batch")
    if major >= 1:
        assert not hasattr(enc._tokenizer, "enable_truncation")
    # truncation is applied: the long text is capped at max_seq_length tokens
    ids = enc._tokenizer.encode_batch([texts[2]])[0].ids
    assert len(ids) <= 512


def _toml_path(path: Path) -> str:
    """quote a path as a toml basic string (json escapes match toml for backslash and quote).

    windows paths contain backslashes, which an unescaped toml basic string reads
    as escapes (a backslash followed by u is an invalid hex value).
    """
    return json.dumps(str(path))


def _cli_config(tmp_path: Path, model_dir: Path) -> Path:
    cfg = tmp_path / "onnx.toml"
    cfg.write_text(
        "\n".join(
            [
                "[runtime]",
                f"artifact_dir = {_toml_path(tmp_path / 'artifacts')}",
                f"state_dir = {_toml_path(tmp_path / 'state')}",
                "",
                "[classifiers.st]",
                'labels = ["a", "b"]',
                "",
                "[classifiers.st.encoder]",
                'type = "onnx_sentence"',
                f"model_path = {_toml_path(model_dir)}",
                "",
                "[classifiers.st.head]",
                'type = "linear_logistic"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    return cfg


def _run_cli(args: list[str]) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    env.pop("HC_META_SHADOW_LOG", None)
    return subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from hybrid_classifier.cli.main import main; sys.exit(main())",
            *args,
        ],
        capture_output=True,
        text=True,
        env=env,
    )


def test_cli_predict_encoder_load_failure_exits_2_json(tmp_path: Path) -> None:
    """an unexpected exception while loading the encoder is exit 2 json, not a traceback."""
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    d = _export_dir(tmp_path)
    real = _real_export_dir()
    if real is None:
        pytest.skip("real onnx export not present (a valid tokenizer.json is needed)")
    shutil.copyfile(real / "tokenizer.json", d / "tokenizer.json")
    # a truncated model file makes onnxruntime raise InvalidProtobuf while loading
    src_model = real / "model.onnx" if (real / "model.onnx").is_file() else real / "model_fp32.eager.onnx"
    (d / "model.onnx").write_bytes(src_model.read_bytes()[:2000])
    cfg = _cli_config(tmp_path, d)
    proc = _run_cli(["predict", "--config", str(cfg), "--classifier", "st", "--text", "hello"])
    assert proc.returncode == 2, (proc.returncode, proc.stdout, proc.stderr)
    assert chr(84) + "raceback" not in proc.stderr
    payload = json.loads(proc.stderr.strip().splitlines()[-1])
    assert "encoder load failed" in payload["error"]


def test_cli_config_keeps_windows_backslash_paths_valid_toml(tmp_path: Path) -> None:
    """a windows-style path with backslashes must round-trip through the cli config toml.

    on linux a backslash is an ordinary filename character, so a model dir named
    with backslashes reproduces the windows failure (invalid hex value) here.
    """
    model_dir = tmp_path / "win\\Users\\runneradmin\\missing"
    cfg = _cli_config(tmp_path, model_dir)
    loaded = load_config(cfg).classifiers["st"].encoder.model_path
    assert loaded == str(model_dir)
    assert "\\" in loaded


def test_cli_predict_missing_model_keeps_exit_2_json(tmp_path: Path) -> None:
    cfg = _cli_config(tmp_path, tmp_path / "missing")
    proc = _run_cli(["predict", "--config", str(cfg), "--classifier", "st", "--text", "hello"])
    assert proc.returncode == 2, (proc.returncode, proc.stdout, proc.stderr)
    assert chr(84) + "raceback" not in proc.stderr
    payload = json.loads(proc.stderr.strip().splitlines()[-1])
    assert "hc export-onnx" in payload["error"]


def test_cli_predict_encoder_attribute_error_exits_2_json(tmp_path: Path) -> None:
    """the reported crash shape (AttributeError inside encoder preload) is exit 2 json."""
    d = _export_dir(tmp_path)
    cfg = _cli_config(tmp_path, d)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    env.pop("HC_META_SHADOW_LOG", None)
    code = "\n".join(
        [
            "import sys",
            "from hybrid_classifier.encoders.onnx_sentence import OnnxSentenceEncoder",
            "def boom(self):",
            "    raise AttributeError('tokenizers.Token' + 'izer object has no attribute enable_truncation')",
            "OnnxSentenceEncoder.preload = boom",
            "from hybrid_classifier.cli.main import main",
            "sys.exit(main(sys.argv[1:]))",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, "predict", "--config", str(cfg), "--classifier", "st", "--text", "hello"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 2, (proc.returncode, proc.stdout, proc.stderr)
    assert chr(84) + "raceback" not in proc.stderr
    payload = json.loads(proc.stderr.strip().splitlines()[-1])
    assert payload["error"].startswith("encoder load failed (AttributeError)")
    assert "enable_truncation" in payload["error"]


def test_encoder_cache_keeps_existing_error_types() -> None:
    from hybrid_classifier.runtime.encoder_cache import EncoderCache, EncoderLoadError

    class _Enc:
        def __init__(self, exc: Exception) -> None:
            self.exc = exc

        def preload(self) -> None:
            raise self.exc

    for exc in (ValueError("v"), FileNotFoundError("f"), KeyError("unknown classifier 'x'")):
        with pytest.raises(type(exc)):
            EncoderCache().acquire(("a", "b", "c", "d"), lambda exc=exc: _Enc(exc))
    with pytest.raises(EncoderLoadError, match=r"encoder load failed \(OSError\): disk"):
        EncoderCache().acquire(("a", "b", "c", "d"), lambda: _Enc(OSError("disk")))
