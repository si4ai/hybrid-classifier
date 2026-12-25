"""Deterministic one-vs-rest linear logistic head with converged L-BFGS training."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

try:
    import numpy as _np
except ImportError:  # pragma: no cover - stdlib-only environment
    _np = None  # type: ignore[assignment]

try:
    from scipy.optimize import minimize as _scipy_minimize
except ImportError:  # pragma: no cover - optional acceleration
    _scipy_minimize = None


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def _softplus(z: float) -> float:
    if z > 30.0:
        return z
    if z < -30.0:
        return math.exp(z)
    return math.log1p(math.exp(z))


def _fit_label_numpy_scipy(
    X: Any,
    y: Any,
    sw: Any,
    l2: float,
    max_iter: int,
    tol: float,
) -> tuple[list[float], float]:
    n, dims = X.shape
    inv_n = 1.0 / float(n)
    sw_n = sw * inv_n
    sw_y_n = sw_n * y

    def loss_and_grad(theta: Any) -> tuple[float, Any]:
        w = theta[:dims]
        b = float(theta[dims])
        z = X @ w + b
        # Stable softplus: max(z, 0) + log1p(exp(-abs(z)))
        loss_vec = _np.maximum(z, 0.0) + _np.log1p(_np.exp(-_np.abs(z)))
        loss = float(_np.dot(sw_n, loss_vec) - _np.dot(sw_y_n, z) + 0.5 * l2 * _np.dot(w, w))
        z_clip = _np.clip(z, -60.0, 60.0)
        p = 1.0 / (1.0 + _np.exp(-z_clip))
        diff = sw_n * (p - y)
        grad = _np.empty(dims + 1, dtype=_np.float64)
        grad[:dims] = X.T @ diff + l2 * w
        grad[dims] = float(_np.sum(diff))
        return loss, grad

    theta0 = _np.zeros(dims + 1, dtype=_np.float64)
    res = _scipy_minimize(
        loss_and_grad,
        theta0,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iter, "ftol": tol, "gtol": tol},
    )
    theta = res.x
    return [float(v) for v in theta[:dims]], float(theta[dims])


def _fit_label_numpy_lbfgs(
    X: Any,
    y: Any,
    sw: Any,
    l2: float,
    max_iter: int,
    tol: float,
    history: int = 10,
) -> tuple[list[float], float]:
    n, dims = X.shape
    inv_n = 1.0 / float(n)
    sw_n = sw * inv_n
    sw_y_n = sw_n * y

    def loss_and_grad(theta: Any) -> tuple[float, Any]:
        w = theta[:dims]
        b = float(theta[dims])
        z = X @ w + b
        loss_vec = _np.maximum(z, 0.0) + _np.log1p(_np.exp(-_np.abs(z)))
        loss = float(_np.dot(sw_n, loss_vec) - _np.dot(sw_y_n, z) + 0.5 * l2 * _np.dot(w, w))
        z_clip = _np.clip(z, -60.0, 60.0)
        p = 1.0 / (1.0 + _np.exp(-z_clip))
        diff = sw_n * (p - y)
        grad = _np.empty(dims + 1, dtype=_np.float64)
        grad[:dims] = X.T @ diff + l2 * w
        grad[dims] = float(_np.sum(diff))
        return loss, grad

    theta = _np.zeros(dims + 1, dtype=_np.float64)
    loss, g = loss_and_grad(theta)
    s_list: list[Any] = []
    y_list: list[Any] = []
    rho_list: list[float] = []

    for _ in range(max_iter):
        g_norm = float(_np.linalg.norm(g))
        if g_norm <= tol:
            break

        # Two-loop L-BFGS direction.
        q = g.copy()
        alphas: list[float] = []
        for s_k, y_k, rho_k in zip(reversed(s_list), reversed(y_list), reversed(rho_list)):
            a = rho_k * float(_np.dot(s_k, q))
            alphas.append(a)
            q = q - a * y_k
        if s_list:
            s_last = s_list[-1]
            y_last = y_list[-1]
            yy = float(_np.dot(y_last, y_last))
            gamma = float(_np.dot(s_last, y_last)) / yy if yy > 1e-18 else 1.0
        else:
            gamma = 1.0 / max(1.0, g_norm)
        r = gamma * q
        for s_k, y_k, rho_k, a in zip(s_list, y_list, rho_list, reversed(alphas)):
            beta = rho_k * float(_np.dot(y_k, r))
            r = r + s_k * (a - beta)
        d = -r
        dg = float(_np.dot(d, g))
        if dg >= 0.0:
            d = -g
            dg = -float(_np.dot(g, g))

        # Backtracking line search (sufficient decrease condition).
        step = 1.0
        accepted = False
        new_theta = theta
        new_loss = loss
        new_g = g
        for _ in range(25):
            cand = theta + step * d
            cand_loss, cand_g = loss_and_grad(cand)
            if cand_loss <= loss + 1e-4 * step * dg:
                new_theta, new_loss, new_g = cand, cand_loss, cand_g
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

        s_k = new_theta - theta
        y_k = new_g - g
        sy = float(_np.dot(s_k, y_k))
        if sy > 1e-12:
            if len(s_list) >= history:
                s_list.pop(0)
                y_list.pop(0)
                rho_list.pop(0)
            s_list.append(s_k)
            y_list.append(y_k)
            rho_list.append(1.0 / sy)

        if abs(loss - new_loss) <= tol * max(1.0, abs(loss)):
            theta = new_theta
            break
        theta, loss, g = new_theta, new_loss, new_g

    return [float(v) for v in theta[:dims]], float(theta[dims])


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(ai * bi for ai, bi in zip(a, b))


def _fit_label_python_lbfgs(
    features: Sequence[Sequence[float]],
    targets: Sequence[float],
    w_pos: float,
    w_neg: float,
    l2: float,
    max_iter: int,
    tol: float,
    history: int = 7,
) -> tuple[list[float], float]:
    n = len(features)
    dims = len(features[0])
    inv_n = 1.0 / float(n)
    sw_n = [(w_pos if y > 0.5 else w_neg) * inv_n for y in targets]

    def loss_and_grad(theta: list[float]) -> tuple[float, list[float]]:
        b = theta[dims]
        loss = 0.5 * l2 * sum(theta[j] * theta[j] for j in range(dims))
        grad = [l2 * theta[j] for j in range(dims)] + [0.0]
        for x, y, s_i in zip(features, targets, sw_n):
            z = b + sum(theta[j] * x[j] for j in range(dims))
            loss += s_i * (_softplus(z) - y * z)
            diff = s_i * (_sigmoid(z) - y)
            grad[dims] += diff
            for j in range(dims):
                grad[j] += diff * x[j]
        return loss, grad

    theta = [0.0] * (dims + 1)
    loss, g = loss_and_grad(theta)
    s_list: list[list[float]] = []
    y_list: list[list[float]] = []
    rho_list: list[float] = []

    for _ in range(max_iter):
        g_norm = math.sqrt(_dot(g, g))
        if g_norm <= tol:
            break

        q = list(g)
        alphas: list[float] = []
        for s_k, y_k, rho_k in zip(reversed(s_list), reversed(y_list), reversed(rho_list)):
            a = rho_k * _dot(s_k, q)
            alphas.append(a)
            q = [qi - a * yi for qi, yi in zip(q, y_k)]
        if s_list:
            yy = _dot(y_list[-1], y_list[-1])
            gamma = _dot(s_list[-1], y_list[-1]) / yy if yy > 1e-18 else 1.0
        else:
            gamma = 1.0 / max(1.0, g_norm)
        r = [gamma * qi for qi in q]
        for s_k, y_k, rho_k, a in zip(s_list, y_list, rho_list, reversed(alphas)):
            beta = rho_k * _dot(y_k, r)
            scale = a - beta
            r = [ri + scale * si for ri, si in zip(r, s_k)]
        d = [-ri for ri in r]
        dg = _dot(d, g)
        if dg >= 0.0:
            d = [-gi for gi in g]
            dg = -_dot(g, g)

        step = 1.0
        accepted = False
        new_theta = theta
        new_loss = loss
        new_g = g
        for _ in range(25):
            cand = [ti + step * di for ti, di in zip(theta, d)]
            cand_loss, cand_g = loss_and_grad(cand)
            if cand_loss <= loss + 1e-4 * step * dg:
                new_theta, new_loss, new_g = cand, cand_loss, cand_g
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

        s_k = [nt - ot for nt, ot in zip(new_theta, theta)]
        y_k = [ng - og for ng, og in zip(new_g, g)]
        sy = _dot(s_k, y_k)
        if sy > 1e-12:
            if len(s_list) >= history:
                s_list.pop(0)
                y_list.pop(0)
                rho_list.pop(0)
            s_list.append(s_k)
            y_list.append(y_k)
            rho_list.append(1.0 / sy)

        if abs(loss - new_loss) <= tol * max(1.0, abs(loss)):
            theta = new_theta
            break
        theta, loss, g = new_theta, new_loss, new_g

    return theta[:dims], theta[dims]


class LinearLogisticHead:
    """One-vs-rest L2-regularized logistic regression with balanced class weights."""

    name: str = "linear_logistic"

    def __init__(
        self,
        *,
        learning_rate: float = 0.2,
        epochs: int = 80,
        l2: float = 0.01,
        solver: str = "lbfgs",
        tol: float = 1e-5,
        max_iter: int | None = None,
    ) -> None:
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if epochs <= 0:
            raise ValueError("epochs must be positive")
        if l2 < 0.0:
            raise ValueError("l2 must be >= 0")
        if solver not in ("lbfgs", "gd"):
            raise ValueError(f"Unsupported solver {solver!r}; choose 'lbfgs' or 'gd'")
        if tol <= 0.0:
            raise ValueError("tol must be positive")
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.solver = solver
        self.tol = tol
        self.max_iter = max_iter
        self.labels: tuple[str, ...] = ()
        self._dims: int = 0
        self._weights: dict[str, list[float]] = {}
        self._biases: dict[str, float] = {}

    def fit(
        self,
        features: Sequence[Sequence[float]],
        label_sets: Sequence[Sequence[str]],
        labels: Sequence[str],
    ) -> None:
        if len(features) != len(label_sets):
            raise ValueError("features and label_sets must have equal length")
        if not features:
            raise ValueError("features must be non-empty")
        if not labels:
            raise ValueError("labels must be non-empty")

        dims = len(features[0])
        if dims == 0:
            raise ValueError("feature vectors must be non-empty")
        for row in features:
            if len(row) != dims:
                raise ValueError("all feature vectors must share the same dimension")

        self.labels = tuple(labels)
        self._dims = dims
        self._weights = {}
        self._biases = {}
        n = len(features)
        label_sets_as_sets = [set(ls) for ls in label_sets]
        effective_max_iter = self.max_iter if self.max_iter is not None else max(self.epochs, 200)

        if self.solver == "lbfgs":
            if _np is not None:
                X = _np.asarray(features, dtype=_np.float64)
                for label in self.labels:
                    y = _np.fromiter(
                        (1.0 if label in s else 0.0 for s in label_sets_as_sets),
                        dtype=_np.float64,
                        count=n,
                    )
                    pos = int(_np.sum(y > 0.5))
                    neg = n - pos
                    if pos == 0:
                        self._weights[label] = [0.0] * dims
                        self._biases[label] = -20.0
                        continue
                    if neg == 0:
                        self._weights[label] = [0.0] * dims
                        self._biases[label] = 20.0
                        continue
                    w_pos = n / (2.0 * pos)
                    w_neg = n / (2.0 * neg)
                    sw = _np.where(y > 0.5, w_pos, w_neg)
                    if _scipy_minimize is not None:
                        w, b = _fit_label_numpy_scipy(
                            X, y, sw, self.l2, effective_max_iter, self.tol
                        )
                    else:
                        w, b = _fit_label_numpy_lbfgs(
                            X, y, sw, self.l2, effective_max_iter, self.tol
                        )
                    self._weights[label] = w
                    self._biases[label] = b
                return

            for label in self.labels:
                targets = [1.0 if label in s else 0.0 for s in label_sets_as_sets]
                pos = sum(1 for y in targets if y > 0.5)
                neg = n - pos
                if pos == 0:
                    self._weights[label] = [0.0] * dims
                    self._biases[label] = -20.0
                    continue
                if neg == 0:
                    self._weights[label] = [0.0] * dims
                    self._biases[label] = 20.0
                    continue
                w_pos = n / (2.0 * pos)
                w_neg = n / (2.0 * neg)
                w, b = _fit_label_python_lbfgs(
                    features, targets, w_pos, w_neg, self.l2, effective_max_iter, self.tol
                )
                self._weights[label] = w
                self._biases[label] = b
            return

        # Legacy gradient-descent path when solver="gd" is explicitly requested.
        for label in self.labels:
            targets = [1.0 if label in s else 0.0 for s in label_sets_as_sets]
            pos = sum(1 for y in targets if y > 0.5)
            neg = n - pos
            w_pos = (n / (2.0 * pos)) if pos > 0 else 1.0
            w_neg = (n / (2.0 * neg)) if neg > 0 else 1.0

            w = [0.0] * dims
            b = 0.0
            for _ in range(self.epochs):
                grad_w = [0.0] * dims
                grad_b = 0.0
                for x, y in zip(features, targets):
                    z = b + sum(wi * xi for wi, xi in zip(w, x))
                    p = _sigmoid(z)
                    sample_w = w_pos if y > 0.5 else w_neg
                    err = (p - y) * sample_w
                    grad_b += err
                    for j in range(dims):
                        grad_w[j] += err * x[j]
                inv_n = 1.0 / n
                b -= self.learning_rate * grad_b * inv_n
                for j in range(dims):
                    w[j] -= self.learning_rate * (grad_w[j] * inv_n + self.l2 * w[j])

            self._weights[label] = w
            self._biases[label] = b

    def predict_scores(self, features: Sequence[Sequence[float]]) -> list[dict[str, float]]:
        if not self.labels:
            raise RuntimeError("LinearLogisticHead must be fitted or loaded before predict_scores")
        if not features:
            return []
        for x in features:
            if len(x) != self._dims:
                raise ValueError(f"Expected feature dim {self._dims}, got {len(x)}")

        if _np is not None:
            X = _np.asarray(features, dtype=_np.float64)
            W = _np.asarray([self._weights[lbl] for lbl in self.labels], dtype=_np.float64)
            B = _np.asarray([self._biases[lbl] for lbl in self.labels], dtype=_np.float64)
            Z = _np.clip(X @ W.T + B, -60.0, 60.0)
            P = 1.0 / (1.0 + _np.exp(-Z))
            labels = self.labels
            return [
                {lbl: float(prob) for lbl, prob in zip(labels, row)}
                for row in P.tolist()
            ]

        out: list[dict[str, float]] = []
        for x in features:
            row_scores: dict[str, float] = {}
            for label in self.labels:
                w = self._weights[label]
                b = self._biases[label]
                z = b + sum(wi * xi for wi, xi in zip(w, x))
                row_scores[label] = _sigmoid(z)
            out.append(row_scores)
        return out

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": self.name,
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "l2": self.l2,
            "dims": self._dims,
            "labels": list(self.labels),
            "weights": self._weights,
            "biases": self._biases,
        }
        (directory / "head.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> "LinearLogisticHead":
        payload = json.loads((directory / "head.json").read_text(encoding="utf-8"))
        head = cls(
            learning_rate=float(payload["learning_rate"]),
            epochs=int(payload["epochs"]),
            l2=float(payload["l2"]),
        )
        head.labels = tuple(payload["labels"])
        head._dims = int(payload["dims"])
        head._weights = {k: [float(v) for v in vec] for k, vec in payload["weights"].items()}
        head._biases = {k: float(v) for k, v in payload["biases"].items()}
        return head
