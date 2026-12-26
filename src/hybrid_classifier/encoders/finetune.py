"""encoder fine-tuning strategies and adapter (projection_finetune, contrastive, lora).

provides a Strategy/Adapter hierarchy implementing EncoderAdapter:
- projection_finetune: pure-python supervised metric-learning projection with zero
  extra dependencies, fast on CPU and in CI.
- contrastive: SetFit-style few-shot contrastive fine-tuning for sentence-transformers
  and huggingface encoders (including code-aware encoders).
- lora: parameter-efficient LoRA adapter fine-tuning via peft + transformers + torch.

all heavy ML packages (torch, transformers, sentence-transformers, peft) are imported
lazily so the base package remains pure python. selecting an optional strategy without
its extra raises a self-correcting RuntimeError naming the exact pip install command.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Protocol, Sequence, runtime_checkable

from hybrid_classifier.encoders.hash_projection import HashProjectionEncoder
from hybrid_classifier.encoders.sentence_transformer import SentenceTransformerEncoder
from hybrid_classifier.protocols import EncoderAdapter

VALID_FINETUNE_STRATEGIES: tuple[str, ...] = (
    "projection_finetune",
    "contrastive",
    "lora",
)

RECOMMENDED_CODE_ENCODERS: tuple[str, ...] = (
    "jinaai/jina-embeddings-v2-base-code",
    "microsoft/codebert-base",
    "BAAI/bge-small-en-v1.5",
    "sentence-transformers/all-MiniLM-L6-v2",
)


@dataclass(frozen=True)
class FineTuneConfig:
    """configuration for fine-tuning an encoder adapter."""

    strategy: str = "projection_finetune"
    base_encoder: str = "hash_projection"
    model_name: str = ""
    encoder_id: str = "finetuned-v1"
    revision: str = "1"
    device: str = "cpu"
    dtype: str = "float32"
    dims: int = 128
    input_dims: int = 256
    epochs: int = 15
    learning_rate: float = 0.05
    l2: float = 0.001
    margin: float = 0.25
    pairs_per_example: int = 4
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = ("query", "value")
    batch_size: int = 16
    seed: int = 0
    checkpoint_dir: str = ""

    def validate(self) -> None:
        if self.strategy not in VALID_FINETUNE_STRATEGIES:
            raise ValueError(
                f"unknown finetune strategy {self.strategy!r}; "
                f"valid options: {list(VALID_FINETUNE_STRATEGIES)}"
            )
        if self.dims <= 0:
            raise ValueError("dims must be positive")
        if self.input_dims <= 0:
            raise ValueError("input_dims must be positive")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.l2 < 0.0:
            raise ValueError("l2 must be non-negative")
        if self.margin < 0.0:
            raise ValueError("margin must be non-negative")
        if self.pairs_per_example <= 0:
            raise ValueError("pairs_per_example must be positive")
        if self.lora_r <= 0:
            raise ValueError("lora_r must be positive")
        if self.lora_alpha <= 0:
            raise ValueError("lora_alpha must be positive")
        if not (0.0 <= self.lora_dropout < 1.0):
            raise ValueError("lora_dropout must be in [0, 1)")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")

    def resolved_model_name(self) -> str:
        if self.model_name:
            return self.model_name
        if self.base_encoder and self.base_encoder != "hash_projection":
            return self.base_encoder
        return "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class ContrastivePair:
    """one labeled text pair for contrastive or LoRA metric learning."""

    text_a: str
    text_b: str
    similarity: float


@dataclass(frozen=True)
class FineTuneReport:
    """structured summary emitted after fine-tuning an encoder."""

    strategy: str
    base_model: str
    examples: int
    pairs_generated: int
    epochs: int
    initial_loss: float
    final_loss: float
    dims: int
    duration_s: float


def build_contrastive_pairs(
    texts: Sequence[str],
    label_sets: Sequence[Sequence[str]],
    *,
    pairs_per_example: int = 4,
    seed: int = 0,
) -> list[ContrastivePair]:
    """build balanced positive and negative pairs from labeled training examples.

    two examples form a positive pair (similarity 1.0) when they share at least one
    label (or both have empty label sets), and a negative pair (similarity 0.0) when
    their label sets are disjoint. deterministic for a given seed.
    """

    if len(texts) != len(label_sets):
        raise ValueError("texts and label_sets must have the same length")
    n = len(texts)
    if n < 2:
        return []

    rng = random.Random(seed)
    normalized = [frozenset(str(lbl) for lbl in lbls) for lbls in label_sets]
    pairs: list[ContrastivePair] = []
    half = max(1, pairs_per_example // 2)

    for i in range(n):
        li = normalized[i]
        pos_idx: list[int] = []
        neg_idx: list[int] = []
        for j in range(n):
            if j == i:
                continue
            lj = normalized[j]
            same = (not li and not lj) or bool(li & lj)
            if same:
                pos_idx.append(j)
            else:
                neg_idx.append(j)
        if pos_idx:
            rng.shuffle(pos_idx)
            for j in pos_idx[:half]:
                pairs.append(ContrastivePair(texts[i], texts[j], 1.0))
        if neg_idx:
            rng.shuffle(neg_idx)
            for j in neg_idx[:half]:
                pairs.append(ContrastivePair(texts[i], texts[j], 0.0))

    return pairs


def _build_index_pairs(
    label_sets: Sequence[Sequence[str]],
    *,
    pairs_per_example: int = 4,
    seed: int = 0,
) -> list[tuple[int, int, float]]:
    n = len(label_sets)
    if n < 2:
        return []
    rng = random.Random(seed)
    normalized = [frozenset(str(lbl) for lbl in lbls) for lbls in label_sets]
    pairs: list[tuple[int, int, float]] = []
    half = max(1, pairs_per_example // 2)
    for i in range(n):
        li = normalized[i]
        pos_idx: list[int] = []
        neg_idx: list[int] = []
        for j in range(n):
            if j == i:
                continue
            lj = normalized[j]
            same = (not li and not lj) or bool(li & lj)
            if same:
                pos_idx.append(j)
            else:
                neg_idx.append(j)
        if pos_idx:
            rng.shuffle(pos_idx)
            for j in pos_idx[:half]:
                pairs.append((i, j, 1.0))
        if neg_idx:
            rng.shuffle(neg_idx)
            for j in neg_idx[:half]:
                pairs.append((i, j, 0.0))
    return pairs


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _l2_normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    inv = 1.0 / norm
    return [v * inv for v in vec]


def _matvec(matrix: Sequence[Sequence[float]], vec: Sequence[float]) -> list[float]:
    return [sum(w * x for w, x in zip(row, vec)) for row in matrix]


@runtime_checkable
class FineTuneStrategy(Protocol):
    """strategy interface for supervised encoder adaptation."""

    name: str

    @property
    def dims(self) -> int: ...

    def preload(self, config: FineTuneConfig) -> None: ...

    def fit(
        self,
        texts: Sequence[str],
        label_sets: Sequence[Sequence[str]],
        labels: Sequence[str],
        config: FineTuneConfig,
    ) -> FineTuneReport: ...

    def encode_texts(self, texts: Sequence[str], config: FineTuneConfig) -> list[list[float]]: ...

    def save(self, directory: Path, config: FineTuneConfig) -> None: ...

    def load(self, directory: Path, config: FineTuneConfig) -> None: ...


class ProjectionFineTuneStrategy:
    """pure-python supervised metric-learning projection with zero extra dependencies.

    wraps a deterministic base encoder (hash_projection by default, or an optional
    sentence_transformer) and learns a linear projection matrix W using contrastive
    cosine-margin gradient descent so same-class pairs cluster and disjoint-class
    pairs separate.
    """

    name = "projection_finetune"

    def __init__(self, config: FineTuneConfig | None = None) -> None:
        cfg = config or FineTuneConfig(strategy="projection_finetune")
        self._out_dims = cfg.dims
        self._in_dims = cfg.input_dims
        self._base: EncoderAdapter | None = None
        self._weights: list[list[float]] = []
        self._fitted = False

    @property
    def dims(self) -> int:
        return self._out_dims

    def _ensure_base(self, config: FineTuneConfig) -> EncoderAdapter:
        if self._base is not None:
            return self._base
        if config.base_encoder == "sentence_transformer":
            self._base = SentenceTransformerEncoder(
                config.resolved_model_name(),
                encoder_id=f"{config.encoder_id}:base",
                revision=config.revision,
                device=config.device,
                dtype=config.dtype,
                dims=config.input_dims,
            )
            self._base.preload()
            self._in_dims = self._base.dims
        else:
            self._base = HashProjectionEncoder(
                encoder_id=f"{config.encoder_id}:base",
                revision=config.revision,
                device=config.device,
                dtype=config.dtype,
                dims=config.input_dims,
            )
            self._base.preload()
            self._in_dims = self._base.dims
        return self._base

    def _init_weights(self, in_dims: int, out_dims: int, seed: int) -> list[list[float]]:
        rng = random.Random(seed)
        scale = 1.0 / math.sqrt(max(1, in_dims))
        matrix: list[list[float]] = []
        for r in range(out_dims):
            row = [rng.gauss(0.0, scale * 0.25) for _ in range(in_dims)]
            # add an identity-like skip component so initial projections preserve base geometry.
            row[r % in_dims] += 1.0
            matrix.append(row)
        return matrix

    def preload(self, config: FineTuneConfig) -> None:
        self._out_dims = config.dims
        self._ensure_base(config)
        if config.checkpoint_dir:
            ckpt = Path(config.checkpoint_dir) / "projection_finetune.json"
            if ckpt.exists():
                self.load(Path(config.checkpoint_dir), config)
                return
        if not self._weights:
            self._weights = self._init_weights(self._in_dims, self._out_dims, config.seed)

    def _pair_loss(
        self,
        projected: Sequence[list[float]],
        pairs: Sequence[tuple[int, int, float]],
        margin: float,
    ) -> float:
        if not pairs:
            return 0.0
        total = 0.0
        for i, j, target in pairs:
            sim = _dot(projected[i], projected[j])
            if target > 0.5:
                diff = 1.0 - sim
                total += diff * diff
            else:
                excess = max(0.0, sim - margin)
                total += excess * excess
        return total / float(len(pairs))

    def fit(
        self,
        texts: Sequence[str],
        label_sets: Sequence[Sequence[str]],
        labels: Sequence[str],
        config: FineTuneConfig,
    ) -> FineTuneReport:
        del labels
        config.validate()
        t0 = time.perf_counter()
        self._out_dims = config.dims
        base = self._ensure_base(config)
        raw_vecs = base.encode_texts(texts)
        if not raw_vecs:
            self._weights = self._init_weights(self._in_dims, self._out_dims, config.seed)
            self._fitted = True
            return FineTuneReport(
                strategy=self.name,
                base_model=config.base_encoder,
                examples=0,
                pairs_generated=0,
                epochs=0,
                initial_loss=0.0,
                final_loss=0.0,
                dims=self._out_dims,
                duration_s=round(time.perf_counter() - t0, 4),
            )

        self._in_dims = len(raw_vecs[0])
        self._weights = self._init_weights(self._in_dims, self._out_dims, config.seed)
        pairs = _build_index_pairs(
            label_sets,
            pairs_per_example=config.pairs_per_example,
            seed=config.seed,
        )
        if not pairs:
            self._fitted = True
            return FineTuneReport(
                strategy=self.name,
                base_model=config.base_encoder,
                examples=len(texts),
                pairs_generated=0,
                epochs=0,
                initial_loss=0.0,
                final_loss=0.0,
                dims=self._out_dims,
                duration_s=round(time.perf_counter() - t0, 4),
            )

        def project_all() -> tuple[list[list[float]], list[float]]:
            normed: list[list[float]] = []
            norms: list[float] = []
            for x in raw_vecs:
                z = _matvec(self._weights, x)
                nrm = math.sqrt(sum(v * v for v in z))
                if nrm <= 1e-12:
                    normed.append([0.0] * self._out_dims)
                    norms.append(1.0)
                else:
                    inv = 1.0 / nrm
                    normed.append([v * inv for v in z])
                    norms.append(nrm)
            return normed, norms

        projected, norms = project_all()
        initial_loss = self._pair_loss(projected, pairs, config.margin)

        lr = config.learning_rate
        l2 = config.l2
        inv_pairs = 1.0 / float(len(pairs))
        out_dims = self._out_dims
        in_dims = self._in_dims

        for _ in range(config.epochs):
            # accumulate per-example output-space gradients, then apply once to W.
            grad_z = [[0.0] * out_dims for _ in range(len(raw_vecs))]
            for i, j, target in pairs:
                ui = projected[i]
                uj = projected[j]
                sim = _dot(ui, uj)
                if target > 0.5:
                    # minimize (1 - sim)^2 => dL/dsim = -2 * (1 - sim)
                    coeff = -2.0 * (1.0 - sim) * inv_pairs
                else:
                    excess = sim - config.margin
                    if excess <= 0.0:
                        continue
                    # minimize max(0, sim - margin)^2 => dL/dsim = 2 * excess
                    coeff = 2.0 * excess * inv_pairs

                inv_ni = 1.0 / norms[i]
                inv_nj = 1.0 / norms[j]
                gi = grad_z[i]
                gj = grad_z[j]
                for d in range(out_dims):
                    gi[d] += coeff * (uj[d] - sim * ui[d]) * inv_ni
                    gj[d] += coeff * (ui[d] - sim * uj[d]) * inv_nj

            for r in range(out_dims):
                w_row = self._weights[r]
                for c in range(in_dims):
                    g = l2 * w_row[c]
                    for idx, x in enumerate(raw_vecs):
                        gz = grad_z[idx][r]
                        if gz != 0.0 and x[c] != 0.0:
                            g += gz * x[c]
                    w_row[c] -= lr * g

            projected, norms = project_all()

        final_loss = self._pair_loss(projected, pairs, config.margin)
        self._fitted = True
        if config.checkpoint_dir:
            self.save(Path(config.checkpoint_dir), config)
        return FineTuneReport(
            strategy=self.name,
            base_model=config.base_encoder,
            examples=len(texts),
            pairs_generated=len(pairs),
            epochs=config.epochs,
            initial_loss=round(initial_loss, 6),
            final_loss=round(final_loss, 6),
            dims=self._out_dims,
            duration_s=round(time.perf_counter() - t0, 4),
        )

    def encode_texts(self, texts: Sequence[str], config: FineTuneConfig) -> list[list[float]]:
        if not texts:
            return []
        if not self._weights:
            self.preload(config)
        base = self._ensure_base(config)
        raw_vecs = base.encode_texts(texts)
        return [_l2_normalize(_matvec(self._weights, x)) for x in raw_vecs]

    def save(self, directory: Path, config: FineTuneConfig) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "strategy": self.name,
            "base_encoder": config.base_encoder,
            "in_dims": self._in_dims,
            "out_dims": self._out_dims,
            "fitted": self._fitted,
            "weights": self._weights,
        }
        (directory / "projection_finetune.json").write_text(
            json.dumps(payload, separators=(",", ":")),
            encoding="utf-8",
        )

    def load(self, directory: Path, config: FineTuneConfig) -> None:
        del config
        data = json.loads((directory / "projection_finetune.json").read_text(encoding="utf-8"))
        self._in_dims = int(data["in_dims"])
        self._out_dims = int(data["out_dims"])
        self._fitted = bool(data.get("fitted", True))
        self._weights = [[float(v) for v in row] for row in data["weights"]]


def _require_optional(package: str, extra: str, strategy_name: str) -> Any:
    try:
        return __import__(package)
    except ImportError as exc:
        raise RuntimeError(
            f"{strategy_name} requires optional extra {extra!r} (missing package {package!r}): "
            f"pip install 'hybrid-classifier[{extra}]'"
        ) from exc


class ContrastiveSetFitStrategy:
    """few-shot contrastive fine-tuning for sentence-transformers and code encoders."""

    name = "contrastive"

    def __init__(self, config: FineTuneConfig | None = None) -> None:
        cfg = config or FineTuneConfig(strategy="contrastive")
        self._dims = cfg.dims
        self._model: Any = None

    @property
    def dims(self) -> int:
        return self._dims

    def preload(self, config: FineTuneConfig) -> None:
        if self._model is not None:
            return
        _require_optional("torch", "finetune", "ContrastiveSetFitStrategy")
        st = _require_optional("sentence_transformers", "finetune", "ContrastiveSetFitStrategy")
        source = config.checkpoint_dir if (
            config.checkpoint_dir and Path(config.checkpoint_dir).exists()
        ) else config.resolved_model_name()
        self._model = st.SentenceTransformer(
            source,
            device=config.device,
            revision=config.revision if source == config.resolved_model_name() else None,
        )
        dim = self._model.get_sentence_embedding_dimension()
        if isinstance(dim, int) and dim > 0:
            self._dims = dim

    def fit(
        self,
        texts: Sequence[str],
        label_sets: Sequence[Sequence[str]],
        labels: Sequence[str],
        config: FineTuneConfig,
    ) -> FineTuneReport:
        del labels
        config.validate()
        t0 = time.perf_counter()
        torch = _require_optional("torch", "finetune", "ContrastiveSetFitStrategy")
        st = _require_optional("sentence_transformers", "finetune", "ContrastiveSetFitStrategy")
        from sentence_transformers import InputExample, losses  # type: ignore[import-not-found]

        self.preload(config)
        pairs = build_contrastive_pairs(
            texts,
            label_sets,
            pairs_per_example=config.pairs_per_example,
            seed=config.seed,
        )
        if not pairs:
            return FineTuneReport(
                strategy=self.name,
                base_model=config.resolved_model_name(),
                examples=len(texts),
                pairs_generated=0,
                epochs=0,
                initial_loss=0.0,
                final_loss=0.0,
                dims=self._dims,
                duration_s=round(time.perf_counter() - t0, 4),
            )

        torch.manual_seed(config.seed)
        examples = [InputExample(texts=[p.text_a, p.text_b], label=float(p.similarity)) for p in pairs]
        loader = torch.utils.data.DataLoader(examples, shuffle=True, batch_size=config.batch_size)
        train_loss = losses.CosineSimilarityLoss(self._model)
        self._model.fit(
            train_objectives=[(loader, train_loss)],
            epochs=config.epochs,
            optimizer_params={"lr": config.learning_rate},
            show_progress_bar=False,
        )
        if config.checkpoint_dir:
            self.save(Path(config.checkpoint_dir), config)
        return FineTuneReport(
            strategy=self.name,
            base_model=config.resolved_model_name(),
            examples=len(texts),
            pairs_generated=len(pairs),
            epochs=config.epochs,
            initial_loss=0.0,
            final_loss=0.0,
            dims=self._dims,
            duration_s=round(time.perf_counter() - t0, 4),
        )

    def encode_texts(self, texts: Sequence[str], config: FineTuneConfig) -> list[list[float]]:
        if not texts:
            return []
        self.preload(config)
        raw = self._model.encode(list(texts), normalize_embeddings=True)
        return [[float(x) for x in row] for row in raw]

    def save(self, directory: Path, config: FineTuneConfig) -> None:
        del config
        if self._model is None:
            raise RuntimeError("contrastive model is not loaded")
        directory.mkdir(parents=True, exist_ok=True)
        self._model.save(str(directory))

    def load(self, directory: Path, config: FineTuneConfig) -> None:
        _require_optional("torch", "finetune", "ContrastiveSetFitStrategy")
        st = _require_optional("sentence_transformers", "finetune", "ContrastiveSetFitStrategy")
        self._model = st.SentenceTransformer(str(directory), device=config.device)
        dim = self._model.get_sentence_embedding_dimension()
        if isinstance(dim, int) and dim > 0:
            self._dims = dim


class LoraFineTuneStrategy:
    """parameter-efficient LoRA encoder fine-tuning via peft + transformers + torch."""

    name = "lora"

    def __init__(self, config: FineTuneConfig | None = None) -> None:
        cfg = config or FineTuneConfig(strategy="lora")
        self._dims = cfg.dims
        self._tokenizer: Any = None
        self._model: Any = None

    @property
    def dims(self) -> int:
        return self._dims

    def preload(self, config: FineTuneConfig) -> None:
        if self._model is not None:
            return
        _require_optional("torch", "lora", "LoraFineTuneStrategy")
        transformers = _require_optional("transformers", "lora", "LoraFineTuneStrategy")
        peft = _require_optional("peft", "lora", "LoraFineTuneStrategy")

        model_name = config.resolved_model_name()
        self._tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
        base_model = transformers.AutoModel.from_pretrained(model_name)
        ckpt = Path(config.checkpoint_dir) if config.checkpoint_dir else None
        if ckpt is not None and (ckpt / "adapter_config.json").exists():
            self._model = peft.PeftModel.from_pretrained(base_model, str(ckpt))
        else:
            lora_cfg = peft.LoraConfig(
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                target_modules=list(config.lora_target_modules),
                bias="none",
            )
            self._model = peft.get_peft_model(base_model, lora_cfg)
        self._model.to(config.device)
        hidden = getattr(base_model.config, "hidden_size", None)
        if isinstance(hidden, int) and hidden > 0:
            self._dims = hidden

    def _mean_pool(self, torch: Any, token_embeddings: Any, attention_mask: Any) -> Any:
        mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        summed = torch.sum(token_embeddings * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return torch.nn.functional.normalize(summed / counts, p=2, dim=1)

    def fit(
        self,
        texts: Sequence[str],
        label_sets: Sequence[Sequence[str]],
        labels: Sequence[str],
        config: FineTuneConfig,
    ) -> FineTuneReport:
        del labels
        config.validate()
        t0 = time.perf_counter()
        torch = _require_optional("torch", "lora", "LoraFineTuneStrategy")
        _require_optional("transformers", "lora", "LoraFineTuneStrategy")
        _require_optional("peft", "lora", "LoraFineTuneStrategy")

        self.preload(config)
        pairs = build_contrastive_pairs(
            texts,
            label_sets,
            pairs_per_example=config.pairs_per_example,
            seed=config.seed,
        )
        if not pairs:
            return FineTuneReport(
                strategy=self.name,
                base_model=config.resolved_model_name(),
                examples=len(texts),
                pairs_generated=0,
                epochs=0,
                initial_loss=0.0,
                final_loss=0.0,
                dims=self._dims,
                duration_s=round(time.perf_counter() - t0, 4),
            )

        torch.manual_seed(config.seed)
        self._model.train()
        optimizer = torch.optim.AdamW(
            [p for p in self._model.parameters() if p.requires_grad],
            lr=config.learning_rate,
            weight_decay=config.l2,
        )
        loss_fn = torch.nn.MSELoss()
        initial_loss: float | None = None
        final_loss = 0.0

        for _ in range(config.epochs):
            epoch_loss = 0.0
            steps = 0
            for start in range(0, len(pairs), config.batch_size):
                batch = pairs[start : start + config.batch_size]
                tok_a = self._tokenizer(
                    [p.text_a for p in batch],
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                ).to(config.device)
                tok_b = self._tokenizer(
                    [p.text_b for p in batch],
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                ).to(config.device)
                targets = torch.tensor(
                    [p.similarity for p in batch],
                    dtype=torch.float32,
                    device=config.device,
                )
                out_a = self._model(**tok_a)
                out_b = self._model(**tok_b)
                emb_a = self._mean_pool(torch, out_a.last_hidden_state, tok_a["attention_mask"])
                emb_b = self._mean_pool(torch, out_b.last_hidden_state, tok_b["attention_mask"])
                sims = torch.sum(emb_a * emb_b, dim=1)
                loss = loss_fn(sims, targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
                steps += 1
            avg = epoch_loss / max(1, steps)
            if initial_loss is None:
                initial_loss = avg
            final_loss = avg

        self._model.eval()
        if config.checkpoint_dir:
            self.save(Path(config.checkpoint_dir), config)
        return FineTuneReport(
            strategy=self.name,
            base_model=config.resolved_model_name(),
            examples=len(texts),
            pairs_generated=len(pairs),
            epochs=config.epochs,
            initial_loss=round(initial_loss or 0.0, 6),
            final_loss=round(final_loss, 6),
            dims=self._dims,
            duration_s=round(time.perf_counter() - t0, 4),
        )

    def encode_texts(self, texts: Sequence[str], config: FineTuneConfig) -> list[list[float]]:
        if not texts:
            return []
        torch = _require_optional("torch", "lora", "LoraFineTuneStrategy")
        self.preload(config)
        self._model.eval()
        out_vecs: list[list[float]] = []
        with torch.no_grad():
            for start in range(0, len(texts), config.batch_size):
                batch = list(texts[start : start + config.batch_size])
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                ).to(config.device)
                outputs = self._model(**encoded)
                pooled = self._mean_pool(torch, outputs.last_hidden_state, encoded["attention_mask"])
                for row in pooled.detach().cpu().tolist():
                    out_vecs.append([float(x) for x in row])
        return out_vecs

    def save(self, directory: Path, config: FineTuneConfig) -> None:
        del config
        if self._model is None:
            raise RuntimeError("lora model is not loaded")
        directory.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(str(directory))
        if self._tokenizer is not None:
            self._tokenizer.save_pretrained(str(directory))

    def load(self, directory: Path, config: FineTuneConfig) -> None:
        self._model = None
        loaded_cfg = FineTuneConfig(
            strategy=config.strategy,
            base_encoder=config.base_encoder,
            model_name=config.model_name,
            encoder_id=config.encoder_id,
            revision=config.revision,
            device=config.device,
            dtype=config.dtype,
            dims=config.dims,
            checkpoint_dir=str(directory),
        )
        self.preload(loaded_cfg)


_STRATEGY_REGISTRY: dict[str, type[Any]] = {
    "projection_finetune": ProjectionFineTuneStrategy,
    "contrastive": ContrastiveSetFitStrategy,
    "lora": LoraFineTuneStrategy,
}


def valid_finetune_strategies() -> tuple[str, ...]:
    """return the sorted tuple of registered fine-tuning strategy names."""

    return VALID_FINETUNE_STRATEGIES


def get_finetune_strategy(name: str, config: FineTuneConfig | None = None) -> FineTuneStrategy:
    """instantiate a registered fine-tuning strategy by name."""

    cls = _STRATEGY_REGISTRY.get(name)
    if cls is None:
        raise ValueError(
            f"unknown finetune strategy {name!r}; "
            f"valid options: {list(VALID_FINETUNE_STRATEGIES)}"
        )
    return cls(config)


class FineTunedEncoder:
    """encoder adapter backed by a pluggable FineTuneStrategy."""

    def __init__(self, config: FineTuneConfig) -> None:
        config.validate()
        self.config = config
        self.encoder_id = config.encoder_id
        self.revision = config.revision
        self.device = config.device
        self.dtype = config.dtype
        self._strategy: FineTuneStrategy = get_finetune_strategy(config.strategy, config)
        self._last_report: FineTuneReport | None = None
        self._fitted = False

    @property
    def strategy(self) -> FineTuneStrategy:
        return self._strategy

    @property
    def dims(self) -> int:
        return self._strategy.dims

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def last_report(self) -> FineTuneReport | None:
        return self._last_report

    def preload(self) -> None:
        self._strategy.preload(self.config)

    def fit(
        self,
        texts: Sequence[str],
        label_sets: Sequence[Sequence[str]],
        labels: Sequence[str],
    ) -> FineTuneReport:
        report = self._strategy.fit(texts, label_sets, labels, self.config)
        self._last_report = report
        self._fitted = True
        return report

    def encode_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return self._strategy.encode_texts(texts, self.config)

    def save(self, directory: Path) -> None:
        self._strategy.save(directory, self.config)

    def load(self, directory: Path) -> None:
        self._strategy.load(directory, self.config)
        self._fitted = True
