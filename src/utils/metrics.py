"""Forecast metrics: MAE, pinball loss, interval coverage, skill."""
from __future__ import annotations

import numpy as np


def mae(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.mean(np.abs(y - yhat)))


def rmse(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def pinball(y, qhat, q: float) -> float:
    """Mean pinball (quantile) loss for quantile level q."""
    y, qhat = np.asarray(y, float), np.asarray(qhat, float)
    d = y - qhat
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def coverage(y, lo, hi) -> float:
    """Share of observations inside [lo, hi]."""
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi)))


def skill(score_model: float, score_ref: float) -> float:
    """Relative improvement vs a reference (positive = better, lower-is-better scores)."""
    return float(1.0 - score_model / score_ref) if score_ref else float("nan")


def evaluate_quantiles(y, preds: dict[float, np.ndarray], lo_q=0.1, hi_q=0.9) -> dict:
    """preds: {quantile: array}. Uses the median for MAE."""
    out = {"MAE": mae(y, preds[0.5]), "RMSE": rmse(y, preds[0.5])}
    for q, p in sorted(preds.items()):
        out[f"pinball_q{int(q*100):02d}"] = pinball(y, p, q)
    out["pinball_mean"] = float(np.mean([pinball(y, p, q) for q, p in preds.items()]))
    out["coverage_10_90"] = coverage(y, preds[lo_q], preds[hi_q])
    return out
