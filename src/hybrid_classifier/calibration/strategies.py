"""concrete probability calibration strategies and registry (pure python, zero extra deps)."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from hybrid_classifier.calibration.protocol import ProbabilityCalibrator
from hybrid_classifier.calibration.temperature import (
    TemperatureCalibrator,
    _clamp_prob,
    _logit,
    _sigmoid,
)

CALIBRATION_METHODS: tuple[str, ...] = ("none", "temperature", "platt", "isotonic")


class NoopCalibrator:
    """identity calibrator that passes predicted probabilities through unchanged."""

    name = "none"

    def fit(
        self,
        scores: Sequence[dict[str, float]],
        gold_labels: Sequence[Sequence[str]],
    ) -> "NoopCalibrator":
        if len(scores) != len(gold_labels):
            raise ValueError("scores and gold_labels must have equal length")
        return self

    def transform_row(self, row_scores: dict[str, float]) -> dict[str, float]:
        return {label: float(prob) for label, prob in row_scores.items()}

    def transform(self, scores: Sequence[dict[str, float]]) -> list[dict[str, float]]:
        return [self.transform_row(row) for row in scores]

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.name}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "NoopCalibrator":
        return cls()


class PlattCalibrator:
    """logistic sigmoid calibration: p_cal = sigmoid(a * logit(p) + b) fitted via newton steps."""

    name = "platt"

    def __init__(
        self,
        *,
        slope: float = 1.0,
        intercept: float = 0.0,
        l2: float = 1e-3,
        max_iter: int = 50,
    ) -> None:
        self.slope = float(slope)
        self.intercept = float(intercept)
        self.l2 = max(0.0, float(l2))
        self.max_iter = max(1, int(max_iter))

    def fit(
        self,
        scores: Sequence[dict[str, float]],
        gold_labels: Sequence[Sequence[str]],
    ) -> "PlattCalibrator":
        if len(scores) != len(gold_labels):
            raise ValueError("scores and gold_labels must have equal length")
        pairs: list[tuple[float, float]] = []
        for row_scores, gold in zip(scores, gold_labels):
            gold_set = set(gold)
            for label, prob in row_scores.items():
                pairs.append((_logit(float(prob)), 1.0 if label in gold_set else 0.0))
        if not pairs:
            return self
        positives = sum(1 for _, y in pairs if y >= 0.5)
        if positives == 0 or positives == len(pairs):
            # degenerate single-class validation slice: keep safe identity transform.
            self.slope = 1.0
            self.intercept = 0.0
            return self

        a = 1.0
        b = 0.0
        n = float(len(pairs))
        reg = self.l2

        def loss_fn(ca: float, cb: float) -> float:
            total = 0.0
            for z, y in pairs:
                p = _clamp_prob(_sigmoid(ca * z + cb))
                total -= y * math.log(p) + (1.0 - y) * math.log(1.0 - p)
            return (total / n) + 0.5 * reg * ((ca - 1.0) ** 2 + cb ** 2)

        cur_loss = loss_fn(a, b)
        for _ in range(self.max_iter):
            ga = 0.0
            gb = 0.0
            haa = 0.0
            hab = 0.0
            hbb = 0.0
            for z, y in pairs:
                p = _sigmoid(a * z + b)
                diff = p - y
                w = max(p * (1.0 - p), 1e-9)
                ga += diff * z
                gb += diff
                haa += w * z * z
                hab += w * z
                hbb += w
            ga = (ga / n) + reg * (a - 1.0)
            gb = (gb / n) + reg * b
            haa = (haa / n) + reg + 1e-6
            hab = hab / n
            hbb = (hbb / n) + reg + 1e-6

            det = haa * hbb - hab * hab
            if abs(det) < 1e-12:
                break
            da = (hbb * ga - hab * gb) / det
            db = (-hab * ga + haa * gb) / det

            step = 1.0
            improved = False
            while step >= 1e-4:
                na = a - step * da
                nb = b - step * db
                # keep slope non-negative so calibrated probabilities stay monotonic.
                if na < 0.05:
                    na = 0.05
                cand_loss = loss_fn(na, nb)
                if cand_loss < cur_loss - 1e-9:
                    a, b, cur_loss = na, nb, cand_loss
                    improved = True
                    break
                step *= 0.5
            if not improved or (abs(step * da) < 1e-6 and abs(step * db) < 1e-6):
                break

        self.slope = a
        self.intercept = b
        return self

    def transform_row(self, row_scores: dict[str, float]) -> dict[str, float]:
        a = self.slope
        b = self.intercept
        return {label: _sigmoid(a * _logit(float(prob)) + b) for label, prob in row_scores.items()}

    def transform(self, scores: Sequence[dict[str, float]]) -> list[dict[str, float]]:
        return [self.transform_row(row) for row in scores]

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.name,
            "slope": round(float(self.slope), 6),
            "intercept": round(float(self.intercept), 6),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "PlattCalibrator":
        return cls(
            slope=float(raw.get("slope", 1.0)),
            intercept=float(raw.get("intercept", 0.0)),
        )


class IsotonicCalibrator:
    """monotonic pool-adjacent-violators (PAVA) isotonic regression calibrator."""

    name = "isotonic"

    def __init__(self, *, knots: Sequence[tuple[float, float]] = ()) -> None:
        self.knots: list[tuple[float, float]] = [(float(x), float(y)) for x, y in knots]

    def fit(
        self,
        scores: Sequence[dict[str, float]],
        gold_labels: Sequence[Sequence[str]],
    ) -> "IsotonicCalibrator":
        if len(scores) != len(gold_labels):
            raise ValueError("scores and gold_labels must have equal length")
        pairs: list[tuple[float, float]] = []
        for row_scores, gold in zip(scores, gold_labels):
            gold_set = set(gold)
            for label, prob in row_scores.items():
                p = min(max(float(prob), 0.0), 1.0)
                pairs.append((p, 1.0 if label in gold_set else 0.0))
        if not pairs:
            self.knots = []
            return self

        pairs.sort(key=lambda item: item[0])
        # aggregate ties at identical x values before running PAVA.
        grouped: list[list[float]] = []  # [x_min, x_max, y_sum, weight]
        for x, y in pairs:
            if grouped and abs(grouped[-1][1] - x) <= 1e-12:
                grouped[-1][2] += y
                grouped[-1][3] += 1.0
            else:
                grouped.append([x, x, y, 1.0])

        # pool adjacent violators to enforce non-decreasing block means.
        blocks: list[list[float]] = []
        for blk in grouped:
            blocks.append(blk)
            while len(blocks) >= 2:
                prev = blocks[-2]
                curr = blocks[-1]
                if (prev[2] / prev[3]) <= (curr[2] / curr[3]):
                    break
                prev[1] = curr[1]
                prev[2] += curr[2]
                prev[3] += curr[3]
                blocks.pop()

        knots: list[tuple[float, float]] = []
        for x_min, x_max, y_sum, weight in blocks:
            val = min(max(y_sum / weight, 0.0), 1.0)
            x_mid = 0.5 * (x_min + x_max)
            knots.append((x_mid, val))
        self.knots = knots
        return self

    def _interp(self, prob: float) -> float:
        p = min(max(float(prob), 0.0), 1.0)
        if not self.knots:
            return p
        if p <= self.knots[0][0]:
            return self.knots[0][1]
        if p >= self.knots[-1][0]:
            return self.knots[-1][1]
        # binary search for bracketing knots.
        lo = 0
        hi = len(self.knots) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.knots[mid][0] <= p:
                lo = mid
            else:
                hi = mid
        x0, y0 = self.knots[lo]
        x1, y1 = self.knots[hi]
        if x1 <= x0:
            return y0
        t = (p - x0) / (x1 - x0)
        return min(max(y0 + t * (y1 - y0), 0.0), 1.0)

    def transform_row(self, row_scores: dict[str, float]) -> dict[str, float]:
        return {label: self._interp(prob) for label, prob in row_scores.items()}

    def transform(self, scores: Sequence[dict[str, float]]) -> list[dict[str, float]]:
        return [self.transform_row(row) for row in scores]

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.name,
            "knots": [[round(x, 6), round(y, 6)] for x, y in self.knots],
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "IsotonicCalibrator":
        raw_knots = raw.get("knots", ())
        knots = [(float(pair[0]), float(pair[1])) for pair in raw_knots]
        return cls(knots=knots)


class CalibratorRegistry:
    """registry mapping calibration method names to concrete ProbabilityCalibrator factories."""

    def __init__(self) -> None:
        self._factories: dict[str, type] = {}

    def register(self, name: str, cls: type) -> None:
        self._factories[name] = cls

    def names(self) -> tuple[str, ...]:
        return tuple(self._factories.keys())

    def has(self, name: str) -> bool:
        return name in self._factories

    def create(self, name: str, **kwargs: Any) -> ProbabilityCalibrator:
        if name not in self._factories:
            raise ValueError(
                f"unknown calibration method {name!r}; choose one of {list(self._factories.keys())}"
            )
        return self._factories[name](**kwargs)

    def from_dict(self, raw: Mapping[str, Any]) -> ProbabilityCalibrator:
        method = str(raw.get("method", "none"))
        if method not in self._factories:
            raise ValueError(
                f"unknown calibration method {method!r}; choose one of {list(self._factories.keys())}"
            )
        return self._factories[method].from_dict(raw)


_DEFAULT_REGISTRY: CalibratorRegistry | None = None


def default_calibrator_registry() -> CalibratorRegistry:
    """return the built-in probability calibrator registry."""

    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        reg = CalibratorRegistry()
        reg.register("none", NoopCalibrator)
        reg.register("temperature", TemperatureCalibrator)
        reg.register("platt", PlattCalibrator)
        reg.register("isotonic", IsotonicCalibrator)
        _DEFAULT_REGISTRY = reg
    return _DEFAULT_REGISTRY


def make_calibrator(method: str = "none", **kwargs: Any) -> ProbabilityCalibrator:
    """instantiate a probability calibrator strategy by name."""

    return default_calibrator_registry().create(method, **kwargs)


def calibrator_from_dict(raw: Mapping[str, Any]) -> ProbabilityCalibrator:
    """deserialize a probability calibrator from its dict representation."""

    return default_calibrator_registry().from_dict(raw)
