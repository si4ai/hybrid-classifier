"""hc export-onnx: export a locally cached encoder to an ONNX directory for OnnxSentenceEncoder.

Export needs torch + transformers (extra `sentence-transformers`) and, for `--quantize int8`,
onnxruntime (extra `onnx`). Inference with the exported directory needs only the `onnx` extra
and never imports torch.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
from typing import Any

from hybrid_classifier.encoders.onnx_sentence import (
    FP32_MODEL_FILE,
    INT8_MODEL_FILE,
    POOLING_CONFIG_FILE,
    TOKENIZER_FILE,
)

EXPORT_EXTRA_HINT = "pip install 'hybrid-classifier[sentence-transformers]'"
QUANTIZE_EXTRA_HINT = "pip install 'hybrid-classifier[onnx]' onnx"
OPSET = 17

DESCRIPTION = (
    "Export a locally cached huggingface or sentence-transformers encoder to an ONNX directory "
    "(model.onnx in fp32, tokenizer.json, pooling_config.json) for the optional ONNX Runtime "
    "inference backend (encoder type = \"onnx_sentence\", or backend = \"onnx\" on a "
    "sentence_transformer encoder). The export forces attn_implementation=\"eager\": the default "
    "transformers SDPA export spends about half its runtime in Where/IsNaN mask ops and runs "
    "1.5-4x slower, with the same math. "
    "tradeoff: ONNX Runtime cuts cold one-shot CLI inference about 4-15x (no torch import or "
    "warm-up), so use it for cold one-shot calls such as hc predict; keep PyTorch or GPU for a "
    "warm hc serve and bulk batches, where torch is as fast or faster and uses less memory. "
    "fp32 is the default and matched PyTorch decisions exactly in the ONNX benchmark; "
    "--quantize int8 also writes model.int8.onnx (about 4x smaller on disk, faster cold load) "
    "but changed about 1-8% of decisions, so int8 is opt-in. "
    "By default the model is read from the local huggingface cache only; pass --allow-download "
    "to permit a download."
)


def _hub_snapshot(model: str) -> Path | None:
    """find a cached huggingface hub snapshot for a repo id such as BAAI/bge-small-en-v1.5."""
    home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE") or (home / "hub"))
    repo = hub / ("models--" + model.replace("/", "--"))
    snaps = repo / "snapshots"
    if not snaps.is_dir():
        return None
    ref = repo / "refs" / "main"
    if ref.is_file():
        cand = snaps / ref.read_text(encoding="utf-8").strip()
        if cand.is_dir():
            return cand
    dirs = sorted((p for p in snaps.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
    return dirs[-1] if dirs else None


def resolve_source(model: str, *, allow_download: bool) -> str:
    local = Path(model)
    if local.is_dir():
        return str(local)
    snap = _hub_snapshot(model)
    if snap is not None:
        return str(snap)
    if allow_download:
        return model
    raise FileNotFoundError(
        f"model {model!r} is not a local directory and is not in the local huggingface cache; "
        "pass a local model directory, or pass --allow-download to fetch it"
    )


def detect_pooling(source: str) -> tuple[str, int | None]:
    src = Path(source)
    pooling = "mean"
    dims: int | None = None
    cfg = src / "1_Pooling" / "config.json"
    if cfg.is_file():
        data = json.loads(cfg.read_text(encoding="utf-8"))
        if data.get("pooling_mode_cls_token"):
            pooling = "cls"
        elif data.get("pooling_mode_mean_tokens"):
            pooling = "mean"
        if "word_embedding_dimension" in data:
            dims = int(data["word_embedding_dimension"])
    return pooling, dims


def detect_max_seq_length(source: str) -> int:
    cfg = Path(source) / "sentence_bert_config.json"
    if cfg.is_file():
        data = json.loads(cfg.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("max_seq_length"):
            return int(data["max_seq_length"])
    return 512


def export_onnx(
    model: str,
    output: str | Path,
    *,
    quantize: str = "fp32",
    allow_download: bool = False,
    pooling: str = "auto",
    max_seq_length: int | None = None,
) -> dict[str, Any]:
    quantize = str(quantize or "fp32").lower()
    if quantize not in ("fp32", "int8"):
        raise ValueError(f"--quantize {quantize!r} is not supported; use fp32 or int8")
    pooling = str(pooling or "auto").lower()
    if pooling not in ("auto", "cls", "mean"):
        raise ValueError(f"--pooling {pooling!r} is not supported; use auto, cls, or mean")
    source = resolve_source(model, allow_download=allow_download)
    try:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModel, AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ValueError(
            "hc export-onnx needs torch and transformers to export "
            f"(missing {getattr(exc, 'name', None) or 'dependency'}): {EXPORT_EXTRA_HINT}"
        ) from exc

    local_only = not allow_download
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=local_only)
    hf_model = AutoModel.from_pretrained(
        source, local_files_only=local_only, attn_implementation="eager"
    ).eval()

    class _Hidden(torch.nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, input_ids: Any, attention_mask: Any, token_type_ids: Any) -> Any:
            out = self.inner(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
            return out.last_hidden_state

    sample = tokenizer(["export sample", "second sample text"], padding=True, return_tensors="pt")
    token_types = sample.get("token_type_ids", torch.zeros_like(sample["input_ids"]))
    args = (sample["input_ids"], sample["attention_mask"], token_types)
    input_names = ["input_ids", "attention_mask", "token_type_ids"]
    dyn = {0: "batch", 1: "seq"}

    out_dir = Path(output)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_file = out_dir / FP32_MODEL_FILE
    try:
        import onnx  # type: ignore[import-not-found]  # noqa: F401  (torch's exporter needs it)
    except ImportError as exc:
        raise ValueError(
            "hc export-onnx needs the onnx package for torch's ONNX exporter "
            f"(missing {getattr(exc, 'name', None) or 'onnx'}): pip install onnx"
        ) from exc
    with torch.no_grad():
        torch.onnx.export(
            _Hidden(hf_model),
            args,
            str(fp32_file),
            input_names=input_names,
            output_names=["last_hidden_state"],
            dynamic_axes={name: dyn for name in [*input_names, "last_hidden_state"]},
            opset_version=OPSET,
            dynamo=False,
            do_constant_folding=True,
        )

    tokenizer.save_pretrained(str(out_dir))
    if not (out_dir / TOKENIZER_FILE).is_file():
        src_tok = Path(source) / TOKENIZER_FILE
        if src_tok.is_file():
            shutil.copy(src_tok, out_dir / TOKENIZER_FILE)
        else:
            raise FileNotFoundError(f"could not write {TOKENIZER_FILE} for {model!r}")

    detected, dims = detect_pooling(source) if Path(source).is_dir() else ("mean", None)
    chosen = detected if pooling == "auto" else pooling
    max_len = int(max_seq_length or (detect_max_seq_length(source) if Path(source).is_dir() else 512))
    pooling_cfg: dict[str, Any] = {
        "pooling": chosen,
        "normalize": True,
        "max_seq_length": max_len,
        "source_model": model,
        "attn_implementation": "eager",
    }
    if dims:
        pooling_cfg["dims"] = dims
    (out_dir / POOLING_CONFIG_FILE).write_text(
        json.dumps(pooling_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    files = [FP32_MODEL_FILE, TOKENIZER_FILE, POOLING_CONFIG_FILE]
    if quantize == "int8":
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ValueError(
                "--quantize int8 needs onnxruntime and onnx "
                f"(missing {getattr(exc, 'name', None) or 'dependency'}): {QUANTIZE_EXTRA_HINT}"
            ) from exc
        quantize_dynamic(
            str(fp32_file), str(out_dir / INT8_MODEL_FILE), weight_type=QuantType.QUInt8
        )
        files.append(INT8_MODEL_FILE)

    return {
        "model": model,
        "output": str(out_dir),
        "quantization": quantize,
        "pooling": chosen,
        "max_seq_length": max_len,
        "attn_implementation": "eager",
        "files": files,
        "next": (
            f"set [classifiers.<name>.encoder] type = \"onnx_sentence\" and "
            f"model_path = \"{out_dir}\""
            + (" (quantization = \"int8\" to load model.int8.onnx)" if quantize == "int8" else "")
        ),
    }


def _cmd_export_onnx(args: argparse.Namespace) -> int:
    from hybrid_classifier.cli import output as cli_output

    result = export_onnx(
        args.model,
        args.output,
        quantize=args.quantize,
        allow_download=bool(args.allow_download),
        pooling=args.pooling,
        max_seq_length=args.max_seq_length,
    )
    cli_output.emit(result, args)
    return 0


def register_export_onnx_subcommand(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "export-onnx",
        help="Export a locally cached encoder to an ONNX directory for cold one-shot CPU inference.",
        description=DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--model",
        required=True,
        help="Local model directory or huggingface model id already in the local cache (for example BAAI/bge-small-en-v1.5).",
    )
    p.add_argument("--output", required=True, help="Output ONNX directory (created if missing).")
    p.add_argument(
        "--quantize",
        choices=["fp32", "int8"],
        default="fp32",
        help="fp32 (default, matches PyTorch) or int8 (also writes model.int8.onnx; smaller, opt-in drift).",
    )
    p.add_argument(
        "--pooling",
        choices=["auto", "cls", "mean"],
        default="auto",
        help="pooling recorded in pooling_config.json (default auto: read the sentence-transformers 1_Pooling config, else mean).",
    )
    p.add_argument(
        "--max-seq-length",
        type=int,
        default=None,
        help="truncation length recorded in pooling_config.json (default: sentence_bert_config.json or 512).",
    )
    p.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow downloading the model when it is not in the local cache (default: local files only).",
    )
    p.set_defaults(func=_cmd_export_onnx)
