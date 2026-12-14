from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, log_softmax, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def _clip(p):
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


class Calibrator:
    name = "base"

    def fit(self, conf, correct, weights=None) -> Calibrator:  # pragma: no cover
        raise NotImplementedError

    def predict(self, conf) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def params(self) -> dict:  # pragma: no cover
        raise NotImplementedError

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"method": self.name, "params": self.params()}))


class PlattScaling(Calibrator):
    name = "platt"

    def fit(self, conf, correct, weights=None):
        x = logit(_clip(conf)).reshape(-1, 1)
        lr = LogisticRegression(C=1e6).fit(x, np.asarray(correct), sample_weight=weights)
        self.a, self.b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def predict(self, conf):
        return expit(self.a * logit(_clip(conf)) + self.b)

    def params(self):
        return {"a": self.a, "b": self.b}


class BetaCalibration(Calibrator):
    """p' = 1 / (1 + 1 / (e^c * p^a / (1-p)^b))  (Kull, Silva Filho & Flach, 2017)."""

    name = "beta"

    def fit(self, conf, correct, weights=None):
        p = _clip(conf)
        x = np.column_stack([np.log(p), -np.log(1 - p)])
        lr = LogisticRegression(C=1e6).fit(x, np.asarray(correct), sample_weight=weights)
        self.a, self.b = (float(v) for v in lr.coef_[0])
        self.c = float(lr.intercept_[0])
        return self

    def predict(self, conf):
        p = _clip(conf)
        return expit(self.a * np.log(p) - self.b * np.log(1 - p) + self.c)

    def params(self):
        return {"a": self.a, "b": self.b, "c": self.c}


class IsotonicCalibrator(Calibrator):
    name = "isotonic"

    def fit(self, conf, correct, weights=None):
        self.iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
        self.iso.fit(np.asarray(conf, dtype=float), np.asarray(correct), sample_weight=weights)
        return self

    def predict(self, conf):
        return self.iso.predict(np.asarray(conf, dtype=float))

    def params(self):
        return {"x": self.iso.X_thresholds_.tolist(), "y": self.iso.y_thresholds_.tolist()}

    @classmethod
    def from_params(cls, x, y):
        obj = cls()
        obj.iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(x, y)
        return obj


class HistogramBinning(Calibrator):
    name = "histogram"

    def __init__(self, n_bins: int = 15):
        self.n_bins = n_bins

    def fit(self, conf, correct, weights=None):
        conf, correct = np.asarray(conf, dtype=float), np.asarray(correct, dtype=float)
        w = np.ones_like(conf) if weights is None else np.asarray(weights, dtype=float)
        self.edges = np.linspace(0, 1, self.n_bins + 1)
        idx = np.clip(np.digitize(conf, self.edges[1:-1]), 0, self.n_bins - 1)
        centers = (self.edges[:-1] + self.edges[1:]) / 2
        self.values = np.array(
            [
                np.average(correct[idx == b], weights=w[idx == b])
                if w[idx == b].sum() > 0
                else centers[b]
                for b in range(self.n_bins)
            ]
        )
        return self

    def predict(self, conf):
        idx = np.clip(
            np.digitize(np.asarray(conf, dtype=float), self.edges[1:-1]), 0, self.n_bins - 1
        )
        return self.values[idx]

    def params(self):
        return {"edges": self.edges.tolist(), "values": self.values.tolist()}


class TemperatureScaling:
    """Multiclass calibration on logits: softmax(z / T). Fit T by minimising NLL."""

    def fit(self, logits, labels):
        logits, labels = np.asarray(logits, dtype=float), np.asarray(labels, dtype=int)

        def nll(log_t):
            lp = log_softmax(logits / np.exp(log_t), axis=1)
            return -lp[np.arange(len(labels)), labels].mean()

        self.temperature = float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))
        return self

    def predict_proba(self, logits):
        return np.exp(log_softmax(np.asarray(logits, dtype=float) / self.temperature, axis=1))


_REGISTRY = {
    c.name: c for c in (PlattScaling, BetaCalibration, IsotonicCalibrator, HistogramBinning)
}


def make_calibrator(method: str) -> Calibrator:
    return _REGISTRY[method]()


def load_calibrator(path: str | Path) -> Calibrator:
    data = json.loads(Path(path).read_text())
    method, params = data["method"], data["params"]
    if method == "isotonic":
        return IsotonicCalibrator.from_params(params["x"], params["y"])
    obj = _REGISTRY[method]()
    if method == "histogram":
        obj.edges, obj.values = np.array(params["edges"]), np.array(params["values"])
        obj.n_bins = len(obj.values)
    else:
        for k, v in params.items():
            setattr(obj, k, v)
    return obj
