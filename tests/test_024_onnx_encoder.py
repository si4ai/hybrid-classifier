"""tests for the optional ONNX Runtime sentence encoder and hc export-onnx."""

from __future__ import annotations

import builtins
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from hybrid_classifier.cli.main import main
from hybrid_classifier.config.loader import load_config_dict
from hybrid_classifier.encoders import onnx_export
from hybrid_classifier.encoders.onnx_sentence import OnnxSentenceEncoder, wants_onnx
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
