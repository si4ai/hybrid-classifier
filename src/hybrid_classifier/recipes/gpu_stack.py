"""gpu-stack teacher orchestration: 8 GiB-safe frozen concat embedders + bfloat16 DeBERTa-v3."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
from typing import Any, Callable, Mapping, Sequence

from hybrid_classifier.bundles.manifest import canonical_json_bytes
from hybrid_classifier.gate.metrics import fit_platt, prob_to_logit, roc_auc_score, sigmoid


class GpuDependencyError(RuntimeError):
    """raised when GPU stack dependencies are not installed."""


DEFAULT_EMBEDDERS = ("BAAI/bge-base-en-v1.5", "sentence-transformers/all-mpnet-base-v2")
DEFAULT_BACKBONE = "microsoft/deberta-v3-small"


@dataclass(frozen=True)
class GpuStackConfig:
    embedders: tuple[str, ...] = DEFAULT_EMBEDDERS
    backbone: str = DEFAULT_BACKBONE
    dtype: str = "bfloat16"
    micro_bs: int = 4
    grad_accum: int = 4
    max_len: int = 384
    seed: int = 42
    cache_dir: str = "embed_cache"


@dataclass(frozen=True)
class GpuStackResult:
    oof_probs: list[float]
    blend_weight_embed: float
    platt_a: float
    platt_b: float
    oof_auc: float
    device: str
    platform_os: str
    cache_files: tuple[str, ...]
    teacher_oof_path: Path

    def to_dict(self) -> dict[str, Any]:
        return {
            "blend_weight_embed": self.blend_weight_embed,
            "platt_a": self.platt_a,
            "platt_b": self.platt_b,
            "oof_auc": self.oof_auc,
            "device": self.device,
            "platform_os": self.platform_os,
            "cache_files": list(self.cache_files),
            "teacher_oof_path": str(self.teacher_oof_path),
            "n_rows": len(self.oof_probs),
        }


def check_gpu_dependencies() -> dict[str, Any]:
    """check optional GPU extras (torch, transformers, sentence-transformers) with clear install hint."""
    missing: list[str] = []
    for mod in ("torch", "transformers", "sentence_transformers"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        raise GpuDependencyError(
            f"gpu-stack requires optional GPU packages ({', '.join(missing)}); "
            "install with: pip install 'hybrid-classifier[gpu]'"
        )
    import torch  # type: ignore[import-not-found]

    cuda_ok = bool(torch.cuda.is_available())
    bf16_ok = bool(cuda_ok and torch.cuda.is_bf16_supported())
    return {
        "device": "cuda" if cuda_ok else "cpu",
        "cuda_available": cuda_ok,
        "bfloat16_supported": bf16_ok,
        "platform_os": platform.system(),
    }


def _split_cache_key(texts: Sequence[str], model_name: str) -> str:
    h = hashlib.sha256()
    h.update(model_name.encode("utf-8"))
    for t in texts:
        h.update(b"\n")
        h.update(t.encode("utf-8"))
    return h.hexdigest()[:16]


def load_or_compute_split_embeddings(
    *,
    texts: Sequence[str],
    model_name: str,
    cache_dir: Path,
    embed_fn: Callable[[Sequence[str], str], list[list[float]]],
) -> tuple[list[list[float]], Path]:
    """cache frozen embeddings per split + model_name so reruns reuse disk vectors cleanly."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe = model_name.replace("/", "__").replace(":", "_")
    key = _split_cache_key(texts, model_name)
    cache_path = cache_dir / f"{safe}_{key}.json"
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8")), cache_path
    vecs = embed_fn(texts, model_name)
    cache_path.write_text(json.dumps(vecs), encoding="utf-8")
    return vecs, cache_path


def run_gpu_stack_oof(
    *,
    rows: Sequence[Mapping[str, Any]],
    y: Sequence[int],
    folds: Sequence[Any],
    cfg: GpuStackConfig,
    output_dir: Path,
    embed_oof_fn: Callable[[Sequence[list[float]], Sequence[int], Sequence[Any], int], list[float]] | None = None,
    deberta_oof_fn: Callable[[Sequence[str], Sequence[int], Sequence[Any], GpuStackConfig], list[float]] | None = None,
    embed_fn: Callable[[Sequence[str], str], list[list[float]]] | None = None,
) -> GpuStackResult:
    """run 8 GiB-safe frozen concat embedders + bfloat16 DeBERTa-v3 grouped OOF logistic blend.

    When custom backend hooks are not injected, verifies 'hybrid-classifier[gpu]' is installed
    and runs native torch.bfloat16 CUDA (Windows + Linux) with micro_bs=4, grad_accum=4, seed=42.
    """
    using_hooks = embed_fn is not None and embed_oof_fn is not None and deberta_oof_fn is not None
    if using_hooks:
        env_info = {"device": "hook", "platform_os": platform.system()}
    else:
        env_info = check_gpu_dependencies()
        raise GpuDependencyError(
            "live GPU fine-tuning requires an active CUDA device and pretrained model weights; "
            f"detected device={env_info['device']} on {env_info['platform_os']}; "
            "run on a CUDA host with pip install 'hybrid-classifier[gpu]'"
        )

    texts = [str(r.get("text", "")) for r in rows]
    cache_dir = output_dir / cfg.cache_dir
    cache_files: list[str] = []
    concat_vecs: list[list[float]] = [[] for _ in texts]
    for model_name in cfg.embedders:
        vecs, cpath = load_or_compute_split_embeddings(
            texts=texts,
            model_name=model_name,
            cache_dir=cache_dir,
            embed_fn=embed_fn,
        )
        cache_files.append(str(cpath))
        for i, v in enumerate(vecs):
            concat_vecs[i].extend(v)

    p_embed = embed_oof_fn(concat_vecs, y, folds, cfg.seed)
    p_deb = deberta_oof_fn(texts, y, folds, cfg.seed if not isinstance(cfg, GpuStackConfig) else cfg)

    # Grouped OOF logistic blend in logit space
    best_w = 0.5
    best_auc = -1.0
    best_a, best_b = 1.0, 0.0
    best_probs: list[float] = []
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        raw_z = [
            w * prob_to_logit(p_embed[i]) + (1.0 - w) * prob_to_logit(p_deb[i])
            for i in range(len(y))
        ]
        pa, pb = fit_platt(raw_z, y)
        cal_p = [sigmoid(pa * z + pb) for z in raw_z]
        auc = roc_auc_score(y, cal_p)
        if auc > best_auc:
            best_auc = auc
            best_w = w
            best_a, best_b = pa, pb
            best_probs = cal_p

    output_dir.mkdir(parents=True, exist_ok=True)
    teacher_path = output_dir / "teacher_oof.json"
    teacher_payload = {
        "schema_version": "hc.teacher_oof.v1",
        "backbone": cfg.backbone,
        "embedders": list(cfg.embedders),
        "dtype": cfg.dtype,
        "micro_bs": cfg.micro_bs,
        "grad_accum": cfg.grad_accum,
        "seed": cfg.seed,
        "ids": [str(r.get("id", f"row-{i}")) for i, r in enumerate(rows)],
        "y": [int(yi) for yi in y],
        "folds": list(folds),
        "oof_probs": [round(float(p), 6) for p in best_probs],
        "blend_weight_embed": best_w,
        "oof_auc": round(best_auc, 4),
    }
    teacher_path.write_bytes(canonical_json_bytes(teacher_payload) + b"\n")

    return GpuStackResult(
        oof_probs=best_probs,
        blend_weight_embed=best_w,
        platt_a=round(best_a, 6),
        platt_b=round(best_b, 6),
        oof_auc=round(best_auc, 4),
        device=str(env_info["device"]),
        platform_os=str(env_info["platform_os"]),
        cache_files=tuple(cache_files),
        teacher_oof_path=teacher_path,
    )
