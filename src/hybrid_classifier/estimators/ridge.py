"""pure-python ridge regression and bootstrap ridge ensemble for estimator mode.

No third-party numeric dependency: the normal equations are solved with gaussian
elimination and partial pivoting. The ensemble fits one ridge model per bootstrap
resample so that member disagreement gives a per-item uncertainty estimate.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any, Sequence

ESTIMATOR_HEAD_TYPES = ("ridge", "ridge_ensemble")


def _solve(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """solve matrix @ x = rhs by gaussian elimination with partial pivoting."""

    n = len(rhs)
    aug = [list(matrix[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            # ridge keeps the system positive definite; nudge a degenerate pivot.
            aug[col][col] += 1e-9
            pivot = col
        aug[col], aug[pivot] = aug[pivot], aug[col]
        pivot_val = aug[col][col]
        for r in range(col + 1, n):
            factor = aug[r][col] / pivot_val
            if factor == 0.0:
                continue
            for c in range(col, n + 1):
                aug[r][c] -= factor * aug[col][c]
    out = [0.0] * n
    for r in range(n - 1, -1, -1):
        total = aug[r][n] - sum(aug[r][c] * out[c] for c in range(r + 1, n))
        out[r] = total / aug[r][r]
    return out


def _ridge_press_residual_std(
    model: RidgeRegressor,
    features: Sequence[Sequence[float]],
    residuals: Sequence[float],
) -> float:
    """leave-one-out (press) residual std of a single ridge fit.

    In-sample residuals of ridge on wide feature spaces (dims near or above the
    row count) are optimistically small, so a single ridge model would report a
    near-constant, tiny relative width and width-based escalation would never
    fire. The leave-one-out residual e_i / (1 - h_ii), with h_ii the ridge hat
    diagonal on the standardized design (unpenalized bias column), estimates the
    out-of-sample error instead.
    """

    n = len(features)
    dims = len(model.weights)
    z = [
        [(row[j] - model.mean[j]) / model.scale[j] for j in range(dims)] + [1.0]
        for row in features
    ]
    size = dims + 1
    gram = [[0.0] * size for _ in range(size)]
    for row in z:
        for a in range(size):
            for b in range(a, size):
                gram[a][b] += row[a] * row[b]
    for a in range(size):
        for b in range(a):
            gram[a][b] = gram[b][a]
    for a in range(dims):
        gram[a][a] += model.l2
    # columns of the inverse, one solve per basis vector.
    inverse = [_solve(gram, [1.0 if i == c else 0.0 for i in range(size)]) for c in range(size)]
    total = 0.0
    for row, err in zip(z, residuals):
        lev = sum(row[a] * inverse[b][a] * row[b] for a in range(size) for b in range(size))
        denom = max(1.0 - lev, 1e-6)
        loo = err / denom
        total += loo * loo
    return math.sqrt(total / n)


class RidgeRegressor:
    """L2-regularized linear regression on standardized features (bias unpenalized)."""

    name: str = "ridge"

    def __init__(self, *, l2: float = 1.0) -> None:
        if l2 < 0.0:
            raise ValueError("l2 must be >= 0")
        self.l2 = float(l2)
        self.mean: list[float] = []
        self.scale: list[float] = []
        self.weights: list[float] = []
        self.bias: float = 0.0
        self.fitted = False

    def fit(self, features: Sequence[Sequence[float]], targets: Sequence[float]) -> None:
        if len(features) != len(targets):
            raise ValueError("features and targets must have equal length")
        if not features:
            raise ValueError("features must be non-empty")
        dims = len(features[0])
        if dims == 0:
            raise ValueError("feature vectors must be non-empty")
        n = len(features)
        self.mean = [sum(row[j] for row in features) / n for j in range(dims)]
        self.scale = []
        for j in range(dims):
            var = sum((row[j] - self.mean[j]) ** 2 for row in features) / n
            self.scale.append(math.sqrt(var) if var > 1e-18 else 1.0)
        z = [[(row[j] - self.mean[j]) / self.scale[j] for j in range(dims)] for row in features]
        y_mean = sum(targets) / n
        # normal equations with an unpenalized bias column.
        size = dims + 1
        gram = [[0.0] * size for _ in range(size)]
        rhs = [0.0] * size
        for row, y in zip(z, targets):
            ext = list(row) + [1.0]
            yc = y - y_mean
            for a in range(size):
                rhs[a] += ext[a] * yc
                for b in range(a, size):
                    gram[a][b] += ext[a] * ext[b]
        for a in range(size):
            for b in range(a):
                gram[a][b] = gram[b][a]
        for a in range(dims):
            gram[a][a] += self.l2
        coef = _solve(gram, rhs)
        self.weights = coef[:dims]
        self.bias = coef[dims] + y_mean
        self.fitted = True

    def predict_one(self, row: Sequence[float]) -> float:
        if not self.fitted:
            raise RuntimeError("RidgeRegressor must be fitted or loaded before predict")
        if len(row) != len(self.weights):
            raise ValueError(f"expected feature dim {len(self.weights)}, got {len(row)}")
        return self.bias + sum(
            w * (x - m) / s for w, x, m, s in zip(self.weights, row, self.mean, self.scale)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "l2": self.l2,
            "mean": self.mean,
            "scale": self.scale,
            "weights": self.weights,
            "bias": self.bias,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RidgeRegressor":
        model = cls(l2=float(payload["l2"]))
        model.mean = [float(v) for v in payload["mean"]]
        model.scale = [float(v) for v in payload["scale"]]
        model.weights = [float(v) for v in payload["weights"]]
        model.bias = float(payload["bias"])
        model.fitted = True
        return model


class RidgeEnsemble:
    """bootstrap ensemble of ridge regressors; disagreement measures uncertainty.

    members = 1 degenerates to a single ridge model whose only uncertainty
    source is the leave-one-out residual spread (in-sample residuals are
    optimistically small on wide feature spaces).
    """

    def __init__(
        self,
        *,
        kind: str = "ridge_ensemble",
        l2: float = 1.0,
        members: int = 5,
        seed: int = 0,
    ) -> None:
        if kind not in ESTIMATOR_HEAD_TYPES:
            raise ValueError(
                f"unsupported estimator type {kind!r}; choose one of {list(ESTIMATOR_HEAD_TYPES)}"
            )
        if members <= 0:
            raise ValueError("members must be positive")
        self.name = kind
        self.l2 = float(l2)
        self.members = 1 if kind == "ridge" else int(members)
        self.seed = int(seed)
        self.models: list[RidgeRegressor] = []
        self.labels: tuple[str, ...] = ("estimate",)
        self.target_name = "target"
        self.residual_std = 0.0
        self.target_mean = 0.0
        self.target_std = 1.0
        self.target_min = 0.0
        self.target_max = 0.0

    def fit(
        self,
        features: Sequence[Sequence[float]],
        targets: Sequence[float],
        *,
        target_name: str = "target",
    ) -> None:
        if len(features) != len(targets):
            raise ValueError("features and targets must have equal length")
        if len(features) < 2:
            raise ValueError("estimator training needs at least two rows")
        n = len(features)
        self.target_name = target_name
        self.labels = (target_name,)
        self.models = []
        for m in range(self.members):
            if self.members == 1:
                idx = list(range(n))
            else:
                rng = random.Random(f"{self.seed}:{m}")
                idx = [rng.randrange(n) for _ in range(n)]
            model = RidgeRegressor(l2=self.l2)
            model.fit([features[i] for i in idx], [targets[i] for i in idx])
            self.models.append(model)
        preds = [self.predict_one(row)[0] for row in features]
        residuals = [y - p for y, p in zip(targets, preds)]
        self.residual_std = math.sqrt(sum(r * r for r in residuals) / n)
        if self.members == 1:
            # single ridge: in-sample residuals understate error; use leave-one-out.
            self.residual_std = _ridge_press_residual_std(
                self.models[0], features, residuals
            )
        self.target_mean = sum(targets) / n
        var = sum((y - self.target_mean) ** 2 for y in targets) / n
        self.target_std = math.sqrt(var) if var > 1e-18 else 1.0
        self.target_min = min(targets)
        self.target_max = max(targets)

    def member_predictions(self, row: Sequence[float]) -> list[float]:
        if not self.models:
            raise RuntimeError("estimator must be fitted or loaded before predict")
        return [m.predict_one(row) for m in self.models]

    def predict_one(self, row: Sequence[float]) -> tuple[float, float]:
        """return (ensemble mean, member disagreement std) for one feature row."""

        preds = self.member_predictions(row)
        mean = sum(preds) / len(preds)
        var = sum((p - mean) ** 2 for p in preds) / len(preds)
        return mean, math.sqrt(var)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": self.name,
            "task": "estimator",
            "l2": self.l2,
            "members": self.members,
            "seed": self.seed,
            "labels": list(self.labels),
            "target_name": self.target_name,
            "residual_std": self.residual_std,
            "target_mean": self.target_mean,
            "target_std": self.target_std,
            "target_min": self.target_min,
            "target_max": self.target_max,
            "models": [m.to_dict() for m in self.models],
        }
        (directory / "head.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> "RidgeEnsemble":
        payload = json.loads((directory / "head.json").read_text(encoding="utf-8"))
        kind = str(payload.get("type", ""))
        if kind not in ESTIMATOR_HEAD_TYPES:
            raise ValueError(f"artifact head type {kind!r} is not an estimator")
        model = cls(
            kind=kind,
            l2=float(payload["l2"]),
            members=int(payload["members"]),
            seed=int(payload.get("seed", 0)),
        )
        model.labels = tuple(str(x) for x in payload.get("labels", ["estimate"]))
        model.target_name = str(payload.get("target_name", "target"))
        model.residual_std = float(payload["residual_std"])
        model.target_mean = float(payload["target_mean"])
        model.target_std = float(payload["target_std"])
        model.target_min = float(payload["target_min"])
        model.target_max = float(payload["target_max"])
        model.models = [RidgeRegressor.from_dict(m) for m in payload["models"]]
        return model
