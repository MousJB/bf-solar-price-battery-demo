"""Generic walk-forward quantile training with LightGBM (expanding window, monthly refit)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import lightgbm as lgb
import numpy as np
import polars as pl


@dataclass
class Fold:
    test_start: date
    test_end: date      # inclusive
    train_end: date     # inclusive: last delivery day whose target may be used for training


def month_starts(first: date, last: date) -> list[date]:
    out, y, m = [], first.year, first.month
    while date(y, m, 1) <= last:
        out.append(date(y, m, 1))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def make_folds(first_day: date, last_day: date, initial_months: int, every_months: int,
               gap_days: int) -> list[Fold]:
    """Monthly test blocks. Training stops `gap_days` before the test block starts.

    gap_days encodes what is known at D-1 10:00 for the first test day D:
    - solar: TEPCO actuals up to D-2 -> gap_days = 2
    - price: JEPX prices up to D-1   -> gap_days = 1
    """
    starts = month_starts(first_day, last_day)[initial_months::every_months]
    folds = []
    for i, s in enumerate(starts):
        nxt = starts[i + 1] if i + 1 < len(starts) else last_day + timedelta(days=1)
        folds.append(Fold(test_start=s, test_end=nxt - timedelta(days=1),
                          train_end=s - timedelta(days=gap_days)))
    return folds


def fit_quantile_models(X: np.ndarray, y: np.ndarray, quantiles, params: dict, seed: int):
    models = {}
    for q in quantiles:
        m = lgb.LGBMRegressor(objective="quantile", alpha=q, random_state=seed,
                              deterministic=True, force_row_wise=True, n_jobs=4, **params)
        m.fit(X, y)
        models[q] = m
    return models


def predict_sorted(models: dict, X: np.ndarray) -> dict[float, np.ndarray]:
    """Predict every quantile and sort per row to remove quantile crossing."""
    qs = sorted(models)
    P = np.column_stack([models[q].predict(X) for q in qs])
    P.sort(axis=1)
    return {q: P[:, i] for i, q in enumerate(qs)}


def walk_forward(df: pl.DataFrame, features: list[str], target: str, folds: list[Fold],
                 quantiles, params: dict, seed: int, keep_importance: bool = False):
    """Return (predictions DataFrame [ts, date, fold, q..], feature importance or None)."""
    preds, imps = [], []
    for k, f in enumerate(folds):
        train = df.filter((pl.col("date") <= f.train_end)).drop_nulls(features + [target])
        test = df.filter(pl.col("date").is_between(f.test_start, f.test_end)).drop_nulls(features)
        if test.height == 0:
            continue
        models = fit_quantile_models(train.select(features).to_numpy(), train[target].to_numpy(),
                                     quantiles, params, seed)
        p = predict_sorted(models, test.select(features).to_numpy())
        preds.append(test.select("ts", "date").with_columns(
            pl.lit(k).alias("fold"), pl.lit(f.train_end).alias("train_end"),
            *[pl.Series(f"q{int(q*100):02d}", p[q]) for q in quantiles]))
        if keep_importance:
            imps.append(models[0.5].booster_.feature_importance("gain"))
    imp = None
    if keep_importance and imps:
        g = np.mean(imps, axis=0)
        imp = pl.DataFrame({"feature": features, "gain": g / g.sum()}).sort("gain", descending=True)
    return pl.concat(preds), imp
