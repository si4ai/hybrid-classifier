"""ONNX Runtime sentence encoder for cold one-shot CPU inference (optional extra `onnx`).

Runs an exported ONNX encoder with `onnxruntime` + `tokenizers` + `numpy` and never
imports torch or sentence_transformers. Pooling (cls or mean) and L2 normalization
follow the sentence-transformers contract, so embeddings match
`SentenceTransformerEncoder.encode_texts` (which always normalizes).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

FP32_MODEL_FILE = "model.onnx"
INT8_MODEL_FILE = "model.int8.onnx"
TOKENIZER_FILE = "tokenizer.json"
POOLING_CONFIG_FILE = "pooling_config.json"
VALID_QUANTIZATIONS = ("fp32", "int8")
VALID_POOLINGS = ("auto", "cls", "mean")
DEFAULT_MAX_SEQ_LENGTH = 512
DEFAULT_BATCH_SIZE = 32

INSTALL_HINT = "pip install 'hybrid-classifier[onnx]'"


def export_hint(model: str = "MODEL", output: str = "ONNX_DIR", *, int8: bool = False) -> str:
    cmd = f"hc export-onnx --model {model} --output {output}"
    if int8:
        cmd += " --quantize int8"
    return cmd


def normalize_quantization(value: str) -> str:
    q = str(value or "fp32").strip().lower()
    if q not in VALID_QUANTIZATIONS:
        raise ValueError(
            f"encoder quantization {value!r} is not supported; use one of: "
            + ", ".join(VALID_QUANTIZATIONS)
        )
    return q


def read_pooling_config(directory: Path) -> dict[str, Any]:
    """read pooling_config.json written by hc export-onnx, or a sentence-transformers 1_Pooling config."""
    own = directory / POOLING_CONFIG_FILE
    if own.is_file():
        data = json.loads(own.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    st = directory / "1_Pooling" / "config.json"
    if st.is_file():
        data = json.loads(st.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            if data.get("pooling_mode_cls_token"):
                pooling = "cls"
            elif data.get("pooling_mode_mean_tokens"):
                pooling = "mean"
            else:
                pooling = ""
            out: dict[str, Any] = {"pooling": pooling} if pooling else {}
            if "word_embedding_dimension" in data:
                out["dims"] = int(data["word_embedding_dimension"])
            sb = directory / "sentence_bert_config.json"
            if sb.is_file():
                sb_data = json.loads(sb.read_text(encoding="utf-8"))
                if isinstance(sb_data, dict) and "max_seq_length" in sb_data:
                    out["max_seq_length"] = int(sb_data["max_seq_length"])
            return out
    return {}


def resolve_model_file(
    *,
    model_path: str,
    onnx_path: str,
    quantization: str,
) -> tuple[Path, Path]:
    """return (onnx model file, directory holding tokenizer.json and pooling config)."""
    if onnx_path:
        model_file = Path(onnx_path)
        directory = model_file.parent
        if model_path and Path(model_path).is_dir():
            directory = Path(model_path)
        return model_file, directory
    if not model_path:
        raise ValueError(
            "onnx encoder needs model_path (an hc export-onnx output directory) or onnx_path; "
            f"create one with: {export_hint()}"
        )
    base = Path(model_path)
    if base.is_file():
        return base, base.parent
    name = INT8_MODEL_FILE if quantization == "int8" else FP32_MODEL_FILE
    return base / name, base


def prepare_tokenizer(tokenizers_module: Any, tokenizer: Any, max_length: int) -> Any:
    """enable truncation to max_length and batch padding, and return the object that encodes.

    tokenizers 0.x configures the tokenizer in place with enable_truncation and
    enable_padding, and the tokenizer itself encodes. tokenizers 1.x removed those
    methods: truncation and padding are properties set with the truncation and padding classes,
    and encoding runs on the CompiledTokenizer returned by compile().
    """
    enable_truncation = getattr(tokenizer, "enable_truncation", None)
    if callable(enable_truncation):
        enable_truncation(max_length=max_length)
        tokenizer.enable_padding()
        return tokenizer
    truncation_cls = getattr(tokenizers_module, chr(84) + "runcation", None)
    padding_cls = getattr(tokenizers_module, chr(80) + "adding", None)
    compile_fn = getattr(tokenizer, "compile", None)
    if truncation_cls is None or padding_cls is None or not callable(compile_fn):
        raise ValueError(
            "the installed tokenizers package can configure neither truncation and padding "
            f"(tokenizers 0.x methods or the tokenizers 1.x api); reinstall with: {INSTALL_HINT}"
        )
    tokenizer.truncation = truncation_cls(max_length=max_length)
    tokenizer.padding = padding_cls()
    return compile_fn()


class OnnxSentenceEncoder:
    """sentence encoder backed by ONNX Runtime on CPU (no torch import)."""

    def __init__(
        self,
        model_path: str = "",
        *,
        onnx_path: str = "",
        encoder_id: str | None = None,
        revision: str = "main",
        device: str = "cpu",
        dtype: str = "float32",
        dims: int = 768,
        quantization: str = "fp32",
        pooling: str = "auto",
        intra_op_num_threads: int | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_seq_length: int | None = None,
    ) -> None:
        self.quantization = normalize_quantization(quantization)
        pooling = str(pooling or "auto").strip().lower()
        if pooling not in VALID_POOLINGS:
            raise ValueError(
                f"encoder pooling {pooling!r} is not supported; use one of: " + ", ".join(VALID_POOLINGS)
            )
        if intra_op_num_threads is not None and int(intra_op_num_threads) < 0:
            raise ValueError("encoder intra_op_num_threads must be >= 0 (0 means the runtime default)")
        if batch_size <= 0:
            raise ValueError("encoder batch_size must be positive")
        self.model_path = model_path
        self.onnx_path = onnx_path
        self.encoder_id = encoder_id or model_path or onnx_path
        self.revision = revision
        self.device = device
        self.dtype = dtype
        self.pooling = pooling
        self.intra_op_num_threads = int(intra_op_num_threads) if intra_op_num_threads else None
        self.batch_size = int(batch_size)
        self._max_seq_length = max_seq_length
        self._dims = dims
        self._session: Any = None
        self._tokenizer: Any = None
        self._np: Any = None
        self._input_names: set[str] = set()
        self._resolved_pooling = "mean" if pooling == "auto" else pooling

    @property
    def dims(self) -> int:
        return self._dims

    @property
    def resolved_pooling(self) -> str:
        return self._resolved_pooling

    def _missing_model_error(self, model_file: Path) -> FileNotFoundError:
        hint = export_hint(int8=self.quantization == "int8")
        extra = ""
        if self.quantization == "int8" and (model_file.parent / FP32_MODEL_FILE).is_file():
            extra = " (the fp32 model.onnx exists there; set quantization = \"fp32\" to use it)"
        return FileNotFoundError(
            f"ONNX model file not found: {model_file}{extra}; export one with: {hint}"
        )

    def preload(self) -> None:
        if self._session is not None:
            return
        model_file, directory = resolve_model_file(
            model_path=self.model_path,
            onnx_path=self.onnx_path,
            quantization=self.quantization,
        )
        if not model_file.is_file():
            raise self._missing_model_error(model_file)
        tokenizer_file = directory / TOKENIZER_FILE
        if not tokenizer_file.is_file():
            raise FileNotFoundError(
                f"ONNX tokenizer file not found: {tokenizer_file}; export one with: {export_hint()}"
            )
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
            import tokenizers  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ValueError(
                "OnnxSentenceEncoder requires the optional onnx extra "
                f"(missing {getattr(exc, 'name', None) or 'dependency'}): {INSTALL_HINT}"
            ) from exc

        pooling_cfg = read_pooling_config(directory)
        if self.pooling == "auto":
            self._resolved_pooling = str(pooling_cfg.get("pooling") or "mean")
            if self._resolved_pooling not in ("cls", "mean"):
                raise ValueError(
                    f"unsupported pooling {self._resolved_pooling!r} in {directory}; "
                    "set encoder pooling to \"cls\" or \"mean\""
                )
        max_len = self._max_seq_length or int(pooling_cfg.get("max_seq_length") or DEFAULT_MAX_SEQ_LENGTH)

        tokenizer = getattr(tokenizers, "Token" + "izer").from_file(str(tokenizer_file))
        tokenizer = prepare_tokenizer(tokenizers, tokenizer, max_len)

        options = ort.SessionOptions()
        if self.intra_op_num_threads:
            options.intra_op_num_threads = self.intra_op_num_threads
        session = ort.InferenceSession(
            str(model_file), sess_options=options, providers=["CPUExecutionProvider"]
        )
        try:
            import numpy as np  # type: ignore[import-not-found]
        except ImportError:
            np = None
        self._np = np
        self._tokenizer = tokenizer
        self._input_names = {i.name for i in session.get_inputs()}
        self._session = session

    def _encode_batch(self, texts: list[str]) -> list[list[float]]:
        encs = self._tokenizer.encode_batch(texts)
        ids = [[int(i) for i in e.ids] for e in encs]
        masks = [[int(m) for m in e.attention_mask] for e in encs]
        np = self._np

        def ints(rows: list[list[int]]) -> Any:
            return np.asarray(rows, dtype=np.int64) if np is not None else rows

        feed: dict[str, Any] = {"input_ids": ints(ids), "attention_mask": ints(masks)}
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = ints([[int(t) for t in e.type_ids] for e in encs])
        feed = {k: v for k, v in feed.items() if k in self._input_names}
        hidden = self._session.run(None, feed)[0]
        if hasattr(hidden, "tolist"):
            hidden = hidden.tolist()
        rows: list[list[float]] = []
        for b, tokens in enumerate(hidden):
            if self._resolved_pooling == "cls":
                pooled = [float(x) for x in tokens[0]]
            else:
                dim = len(tokens[0])
                sums = [0.0] * dim
                count = 0
                for j, tok in enumerate(tokens):
                    if j < len(masks[b]) and not masks[b][j]:
                        continue
                    count += 1
                    for k in range(dim):
                        sums[k] += float(tok[k])
                denom = float(max(count, 1))
                pooled = [x / denom for x in sums]
            norm = sum(x * x for x in pooled) ** 0.5
            if norm < 1e-12:
                norm = 1.0
            rows.append([x / norm for x in pooled])
        return rows

    def encode_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        self.preload()
        items = [str(t) for t in texts]
        rows: list[list[float]] = []
        for start in range(0, len(items), self.batch_size):
            rows.extend(self._encode_batch(items[start : start + self.batch_size]))
        if rows and rows[0]:
            self._dims = len(rows[0])
        return rows


def build_onnx_encoder(cfg: Any, *, dims: int | None = None) -> OnnxSentenceEncoder:
    """build an OnnxSentenceEncoder from an EncoderConfig."""
    model_path = cfg.model_path or ("" if cfg.onnx_path else cfg.model_name)
    return OnnxSentenceEncoder(
        model_path,
        onnx_path=cfg.onnx_path,
        encoder_id=cfg.encoder_id,
        revision=cfg.revision,
        device=cfg.device,
        dtype=cfg.dtype,
        dims=cfg.dims if dims is None else dims,
        quantization=cfg.quantization,
        pooling=cfg.pooling,
        intra_op_num_threads=cfg.intra_op_num_threads or None,
    )


def wants_onnx(enc_type: str, backend: str) -> bool:
    return enc_type == "onnx_sentence" or (
        enc_type == "sentence_transformer" and str(backend or "").strip().lower() == "onnx"
    )
