from __future__ import annotations

import numpy as np
import pandas as pd


def _as_arrays(conf, correct, weights=None):
    conf = np.clip(np.asarray(conf, dtype=float), 0.0, 1.0)
    correct = np.asarray(correct, dtype=float)
    w = np.ones_like(conf) if weights is None else np.asarray(weights, dtype=float)
    return conf, correct, w


def reliability_table(conf, correct, weights=None, n_bins: int = 15) -> pd.DataFrame:
    """Per-bin mean confidence, accuracy and weight (equal-width bins)."""
    conf, correct, w = _as_arrays(conf, correct, weights)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        wb = w[m].sum()
        rows.append(
            {
                "bin_low": edges[b],
                "bin_high": edges[b + 1],
                "weight": wb,
                "confidence": np.average(conf[m], weights=w[m]) if wb > 0 else np.nan,
                "accuracy": np.average(correct[m], weights=w[m]) if wb > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(conf, correct, weights=None, n_bins: int = 15) -> float:
    t = reliability_table(conf, correct, weights, n_bins).dropna()
    return float((t.weight * (t.confidence - t.accuracy).abs()).sum() / t.weight.sum())


def max_calibration_error(conf, correct, weights=None, n_bins: int = 15) -> float:
    t = reliability_table(conf, correct, weights, n_bins).dropna()
    return float((t.confidence - t.accuracy).abs().max())


def brier_score(conf, correct, weights=None) -> float:
    conf, correct, w = _as_arrays(conf, correct, weights)
    return float(np.average((conf - correct) ** 2, weights=w))


def negative_log_likelihood(conf, correct, weights=None, eps: float = 1e-7) -> float:
    conf, correct, w = _as_arrays(conf, correct, weights)
    conf = np.clip(conf, eps, 1 - eps)
    ll = correct * np.log(conf) + (1 - correct) * np.log(1 - conf)
    return float(-np.average(ll, weights=w))
