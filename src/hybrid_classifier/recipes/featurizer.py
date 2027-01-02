"""deterministic pure-Python/NumPy featurizer and linear/distillation trainers for hc recipes."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from hybrid_classifier.bundles.manifest import FeatureSpec
from hybrid_classifier.gate.metrics import prob_to_logit, sigmoid

FEATURIZER_SCHEMA_VERSION = "hc.recipe_featurizer.v1"

_WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)


def _mask_view_text(text: str, token: str) -> str:
    if not token:
        return text
    esc = re.escape(token)
    out = re.sub(r"\[TOK\] .*? \[/TOK\]", "[TOK] candmask [/TOK]", text, count=1)
    out = re.sub(r"(?iu)\b" + esc + r"(?:'s)?\b", "candmask", out)
    return out


def _extract_view_text(row: Mapping[str, Any], view: Mapping[str, Any]) -> str:
    field = str(view.get("field", "text"))
    raw = str(row.get(field, ""))
    mask_field = view.get("mask_token_field")
    if mask_field:
        tok = str(row.get(mask_field, "") or (row.get("signals") or {}).get(mask_field, ""))
        return _mask_view_text(raw, tok)
    return raw


def _word_ngrams(text: str, lo: int, hi: int) -> list[str]:
    toks = _WORD_RE.findall(text.lower())
    out: list[str] = []
    n_tok = len(toks)
    for k in range(lo, hi + 1):
        for i in range(n_tok - k + 1):
            out.append(" ".join(toks[i : i + k]))
    return out


def _char_wb_ngrams(text: str, lo: int, hi: int) -> list[str]:
    out: list[str] = []
    for tok in _WORD_RE.findall(text.lower()):
        padded = f" {tok} "
        n_ch = len(padded)
        for k in range(lo, hi + 1):
            for i in range(n_ch - k + 1):
                out.append(padded[i : i + k])
    return out


def _parse_signal_specs(signals: Sequence[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for entry in signals:
        if ":" in entry:
            name, stype = entry.split(":", 1)
            out.append((name.strip(), stype.strip() or "float"))
        else:
            out.append((entry.strip(), "float"))
    return out


@dataclass
class RecipeFeaturizer:
    """fitted deterministic TF-IDF + standardized signal featurizer producing fixed-width float vectors."""

    views: tuple[dict[str, Any], ...]
    word_range: tuple[int, int]
    word_max_features: int
    word_min_df: int
    char_range: tuple[int, int]
    char_max_features: int
    char_min_df: int
    sublinear_tf: bool
    signal_specs: tuple[tuple[str, str], ...]
    signal_weight: float
    vocab: list[str]
    idf: list[float]
    sig_mean: list[float]
    sig_std: list[float]

    @property
    def dims(self) -> int:
        return len(self.vocab) + len(self.signal_specs)

    def feature_schema(self) -> tuple[FeatureSpec, ...]:
        """manifest feature_schema contract matching the exact positional vector width."""
        specs: list[FeatureSpec] = []
        for idx in range(len(self.vocab)):
            specs.append(FeatureSpec(name=f"tfidf_{idx}", dtype="float"))
        for name, stype in self.signal_specs:
            specs.append(FeatureSpec(name=f"sig_{name}", dtype="float"))
        return tuple(specs)

    @classmethod
    def fit(
        cls,
        rows: Sequence[Mapping[str, Any]],
        *,
        features_cfg: Mapping[str, Any],
        views: Sequence[Mapping[str, Any]],
    ) -> "RecipeFeaturizer":
        w_rng = tuple(int(x) for x in features_cfg.get("word_ngram_range", [1, 2]))
        w_max = int(features_cfg.get("word_max_features", 512))
        w_min = int(features_cfg.get("word_min_df", 1))
        c_rng = tuple(int(x) for x in features_cfg.get("char_ngram_range", [3, 5]))
        c_max = int(features_cfg.get("char_max_features", 512))
        c_min = int(features_cfg.get("char_min_df", 1))
        sublinear = bool(features_cfg.get("sublinear_tf", True))
        sig_specs = tuple(_parse_signal_specs(features_cfg.get("signals", ())))
        sig_w = float(features_cfg.get("signal_weight", 0.3))
        norm_views = tuple(dict(v) for v in views)

        n_docs = max(1, len(rows))
        word_df: Counter[str] = Counter()
        char_df: Counter[str] = Counter()
        for row in rows:
            for vw in norm_views:
                vname = vw["name"]
                txt = _extract_view_text(row, vw)
                for tok in set(_word_ngrams(txt, w_rng[0], w_rng[1])):
                    word_df[f"w:{vname}:{tok}"] += 1
                for tok in set(_char_wb_ngrams(txt, c_rng[0], c_rng[1])):
                    char_df[f"c:{vname}:{tok}"] += 1

        w_terms = [t for t, df in sorted(word_df.items(), key=lambda kv: (-kv[1], kv[0])) if df >= w_min][:w_max]
        c_terms = [t for t, df in sorted(char_df.items(), key=lambda kv: (-kv[1], kv[0])) if df >= c_min][:c_max]
        vocab = w_terms + c_terms
        all_df = {**word_df, **char_df}
        idf = [math.log((1.0 + n_docs) / (1.0 + all_df[t])) + 1.0 for t in vocab]

        # feature-only packs carry no text; use their numeric signals/metadata when none are configured.
        if not vocab and not sig_specs:
            inferred: set[str] = set()
            excluded = {"id", "y", "label", "labels", "gold", "gold_labels", "target", "group", "fold", "split"}
            for row in rows:
                for source in ("signals", "metadata"):
                    values = row.get(source)
                    if isinstance(values, Mapping):
                        for name, value in values.items():
                            if (
                                isinstance(name, str)
                                and name not in excluded
                                and isinstance(value, (int, float))
                                and math.isfinite(float(value))
                            ):
                                inferred.add(name)
            sig_specs = tuple((name, "float") for name in sorted(inferred))

        sig_mean: list[float] = []
        sig_std: list[float] = []
        for sname, stype in sig_specs:
            vals = [_read_signal(r, sname, stype) for r in rows]
            mu = sum(vals) / len(vals) if vals else 0.0
            var = sum((v - mu) ** 2 for v in vals) / len(vals) if vals else 1.0
            sd = math.sqrt(var)
            sig_mean.append(mu)
            sig_std.append(sd if sd >= 1e-8 else 1.0)

        return cls(
            views=norm_views,
            word_range=(w_rng[0], w_rng[1]),
            word_max_features=w_max,
            word_min_df=w_min,
            char_range=(c_rng[0], c_rng[1]),
            char_max_features=c_max,
            char_min_df=c_min,
            sublinear_tf=sublinear,
            signal_specs=sig_specs,
            signal_weight=sig_w,
            vocab=vocab,
            idf=idf,
            sig_mean=sig_mean,
            sig_std=sig_std,
        )


    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable fitted state (no pickle)."""

        return {
            "schema_version": FEATURIZER_SCHEMA_VERSION,
            "views": [dict(v) for v in self.views],
            "word_range": [int(self.word_range[0]), int(self.word_range[1])],
            "word_max_features": int(self.word_max_features),
            "word_min_df": int(self.word_min_df),
            "char_range": [int(self.char_range[0]), int(self.char_range[1])],
            "char_max_features": int(self.char_max_features),
            "char_min_df": int(self.char_min_df),
            "sublinear_tf": bool(self.sublinear_tf),
            "signal_specs": [[name, stype] for name, stype in self.signal_specs],
            "signal_weight": float(self.signal_weight),
            "vocab": list(self.vocab),
            "idf": [float(v) for v in self.idf],
            "sig_mean": [float(v) for v in self.sig_mean],
            "sig_std": [float(v) for v in self.sig_std],
        }

    def save_json(self, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(self.to_dict(), sort_keys=True) + "\n", encoding="utf-8")
        return dest

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RecipeFeaturizer":
        if not isinstance(payload, Mapping):
            raise ValueError("featurizer JSON must be an object")
        version = payload.get("schema_version")
        if version != FEATURIZER_SCHEMA_VERSION:
            raise ValueError(f"unsupported featurizer schema_version {version!r}")
        try:
            return cls(
                views=tuple(dict(v) for v in payload["views"]),
                word_range=(int(payload["word_range"][0]), int(payload["word_range"][1])),
                word_max_features=int(payload["word_max_features"]),
                word_min_df=int(payload["word_min_df"]),
                char_range=(int(payload["char_range"][0]), int(payload["char_range"][1])),
                char_max_features=int(payload["char_max_features"]),
                char_min_df=int(payload["char_min_df"]),
                sublinear_tf=bool(payload["sublinear_tf"]),
                signal_specs=tuple((str(n), str(s)) for n, s in payload["signal_specs"]),
                signal_weight=float(payload["signal_weight"]),
                vocab=[str(v) for v in payload["vocab"]],
                idf=[float(v) for v in payload["idf"]],
                sig_mean=[float(v) for v in payload["sig_mean"]],
                sig_std=[float(v) for v in payload["sig_std"]],
            )
        except (KeyError, TypeError, IndexError, ValueError) as exc:
            raise ValueError(f"invalid featurizer JSON: {exc}") from exc

    @classmethod
    def load_json(cls, path: str | Path) -> "RecipeFeaturizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def transform_row(self, row: Mapping[str, Any]) -> list[float]:
        idx_map = {t: i for i, t in enumerate(self.vocab)}
        counts: Counter[int] = Counter()
        for vw in self.views:
            vname = vw["name"]
            txt = _extract_view_text(row, vw)
            for tok in _word_ngrams(txt, self.word_range[0], self.word_range[1]):
                idx = idx_map.get(f"w:{vname}:{tok}")
                if idx is not None:
                    counts[idx] += 1
            for tok in _char_wb_ngrams(txt, self.char_range[0], self.char_range[1]):
                idx = idx_map.get(f"c:{vname}:{tok}")
                if idx is not None:
                    counts[idx] += 1

        vec = [0.0] * self.dims
        norm_sq = 0.0
        for idx, cnt in counts.items():
            tf = (1.0 + math.log(cnt)) if self.sublinear_tf else float(cnt)
            val = tf * self.idf[idx]
            vec[idx] = val
            norm_sq += val * val
        if norm_sq > 0.0:
            inv = 1.0 / math.sqrt(norm_sq)
            for idx in counts:
                vec[idx] *= inv

        base = len(self.vocab)
        for j, (sname, stype) in enumerate(self.signal_specs):
            raw = _read_signal(row, sname, stype)
            z = max(-5.0, min(5.0, (raw - self.sig_mean[j]) / self.sig_std[j]))
            vec[base + j] = z * self.signal_weight
        return vec

    def transform(self, rows: Sequence[Mapping[str, Any]]) -> list[list[float]]:
        return [self.transform_row(r) for r in rows]


def _read_signal(row: Mapping[str, Any], name: str, stype: str) -> float:
    sigs = row.get("signals")
    raw = None
    if isinstance(sigs, Mapping) and name in sigs:
        raw = sigs[name]
    elif name in row:
        raw = row[name]
    elif isinstance(row.get("metadata"), Mapping):
        raw = row["metadata"].get(name)
    if raw is None:
        return 0.0
    if stype == "bool":
        return 1.0 if bool(raw) else 0.0
    try:
        fv = float(raw)
        return fv if math.isfinite(fv) else 0.0
    except (TypeError, ValueError):
        return 0.0


@dataclass(frozen=True)
class LinearBinaryModel:
    kind: str
    weights: list[float]
    bias: float

    def margin(self, x: Sequence[float]) -> float:
        return sum(w * xi for w, xi in zip(self.weights, x)) + self.bias

    def margins(self, xs: Sequence[Sequence[float]]) -> list[float]:
        return [self.margin(x) for x in xs]


def fit_linear_student(
    kind: str,
    xs: Sequence[Sequence[float]],
    y: Sequence[int],
    *,
    c_reg: float = 1.0,
    pos_weight: float = 1.0,
    teacher_probs: Sequence[float] | None = None,
    alpha: float = 0.0,
    epochs: int = 120,
) -> LinearBinaryModel:
    """deterministic L2-regularized linear trainer (lr, svc, ridge_logit) with NumPy acceleration."""
    n = len(xs)
    dims = len(xs[0]) if n > 0 else 0
    if n == 0 or dims == 0:
        return LinearBinaryModel(kind=kind, weights=[0.0] * dims, bias=0.0)

    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError:
        np = None

    if np is not None:
        X = np.asarray(xs, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        sw = np.where(y_arr == 1.0, float(pos_weight), 1.0)
        if kind == "ridge_logit":
            hard = (2.0 * y_arr - 1.0) * 3.0
            if teacher_probs is not None and alpha > 0.0:
                tp = np.clip(np.asarray(teacher_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
                tgt = (1.0 - alpha) * hard + alpha * np.log(tp / (1.0 - tp))
            else:
                tgt = hard
        else:
            if teacher_probs is not None and alpha > 0.0:
                tp = np.asarray(teacher_probs, dtype=np.float64)
                tgt = (1.0 - alpha) * y_arr + alpha * tp
            else:
                tgt = y_arr
        w_vec = np.zeros(dims, dtype=np.float64)
        b_val = 0.0
        lam = 1.0 / max(1e-6, float(c_reg) * n)
        lr = 0.5
        for ep in range(epochs):
            step = lr / (1.0 + 0.02 * ep)
            z = X @ w_vec + b_val
            if kind == "lr":
                p = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
                err = sw * (p - tgt) / n
            elif kind == "svc":
                ys = 2.0 * tgt - 1.0
                margin_v = 1.0 - ys * z
                err = np.where(margin_v > 0.0, -2.0 * sw * ys * margin_v / n, 0.0)
            else:
                err = 2.0 * sw * (z - tgt) / n
            gw = (X.T @ err) + lam * w_vec
            gb = float(np.sum(err))
            w_vec -= step * gw
            b_val -= step * gb
        return LinearBinaryModel(kind=kind, weights=w_vec.tolist(), bias=float(b_val))

    w = [0.0] * dims
    b = 0.0
    lam = 1.0 / max(1e-6, float(c_reg) * n)

    targets: list[float] = []
    if kind == "ridge_logit":
        for i, yi in enumerate(y):
            hard = (2.0 * yi - 1.0) * 3.0
            if teacher_probs is not None and alpha > 0.0:
                targets.append((1.0 - alpha) * hard + alpha * prob_to_logit(teacher_probs[i]))
            else:
                targets.append(hard)
    else:
        for i, yi in enumerate(y):
            if teacher_probs is not None and alpha > 0.0:
                targets.append((1.0 - alpha) * float(yi) + alpha * float(teacher_probs[i]))
            else:
                targets.append(float(yi))

    lr = 0.5
    for ep in range(epochs):
        step = lr / (1.0 + 0.02 * ep)
        gw = [lam * wi for wi in w]
        gb = 0.0
        for i in range(n):
            x = xs[i]
            z = sum(wj * xj for wj, xj in zip(w, x)) + b
            sw = pos_weight if y[i] == 1 else 1.0
            if kind == "lr":
                p = sigmoid(z)
                err = sw * (p - targets[i]) / n
            elif kind == "svc":
                # L2 squared-hinge loss on signed target
                ys = 2.0 * targets[i] - 1.0
                margin_v = 1.0 - ys * z
                err = (-2.0 * sw * ys * margin_v / n) if margin_v > 0.0 else 0.0
            else:  # ridge_logit
                err = 2.0 * sw * (z - targets[i]) / n
            if err != 0.0:
                gb += err
                for j in range(dims):
                    if x[j] != 0.0:
                        gw[j] += err * x[j]
        for j in range(dims):
            w[j] -= step * gw[j]
        b -= step * gb

    return LinearBinaryModel(kind=kind, weights=w, bias=b)
