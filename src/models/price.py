"""Step 3 — day-ahead quantile forecast of JEPX Tokyo area price (30 min, JPY/kWh)."""
from __future__ import annotations

import json

import polars as pl

from src.features.build import (PRICE_BASE_FEATURES, PRICE_SOLAR_FEATURES, add_solar_forecast,
                                assert_no_leakage)
from src.models.walkforward import make_folds, walk_forward
from src.utils.config import load_config, set_seeds
from src.utils.metrics import evaluate_quantiles, skill

QCOLS = ["q10", "q50", "q90"]
QS = [0.1, 0.5, 0.9]
FEATURES = PRICE_BASE_FEATURES + PRICE_SOLAR_FEATURES


def lag_baseline(df: pl.DataFrame, folds, lag_col: str) -> pl.DataFrame:
    """Point = price at D-k, quantiles = point + slot-specific residual quantiles (train only)."""
    out = []
    for f in folds:
        train = df.filter(pl.col("date") <= f.train_end).drop_nulls([lag_col])
        test = df.filter(pl.col("date").is_between(f.test_start, f.test_end)).drop_nulls([lag_col])
        res = train.with_columns((pl.col("price") - pl.col(lag_col)).alias("r")).group_by("slot").agg(
            [pl.col("r").quantile(q).alias(f"r{c}") for q, c in zip(QS, QCOLS)])
        out.append(test.join(res, on="slot", how="left").select(
            "ts", "date", *[(pl.col(lag_col) + pl.col(f"r{c}")).clip(lower_bound=0).alias(c) for c in QCOLS]))
    return pl.concat(out)


def score(pred: pl.DataFrame, truth: pl.DataFrame) -> dict:
    d = pred.select("ts", *QCOLS).join(truth.select("ts", "price"), on="ts", how="inner")
    return evaluate_quantiles(d["price"].to_numpy(), {q: d[c].to_numpy() for q, c in zip(QS, QCOLS)}) | {"n": d.height}


def run(cfg: dict) -> dict:
    set_seeds(cfg["seed"])
    proc, rep = cfg["paths"]["processed"], cfg["paths"]["reports"]
    pc = cfg["price"]
    assert_no_leakage(FEATURES)
    base = pl.read_parquet(proc / "features_price_base.parquet")
    solar_pred = pl.read_parquet(proc / "pred_solar.parquet")  # out-of-sample only
    df = add_solar_forecast(base, solar_pred).filter(pl.col("solar_fc_q50").is_not_null())
    first, last = df["date"].min(), df["date"].max()
    # JEPX prices of D-1 are known at D-1 10:00 -> 1-day gap
    folds = make_folds(first, last, pc["initial_train_months"], pc["refit_every_months"], gap_days=1)
    pred, imp = walk_forward(df, FEATURES, "price", folds, pc["quantiles"], pc["lgbm"], cfg["seed"],
                             keep_importance=True)
    pred = pred.with_columns([pl.col(c).clip(lower_bound=0) for c in QCOLS])
    pred.join(df.select("ts", "price"), on="ts").write_parquet(proc / "pred_price.parquet")
    imp.write_csv(rep / "price_feature_importance.csv")

    # ablation: no solar forecast features -> value of step 2 for step 3
    pred_ns, _ = walk_forward(df, PRICE_BASE_FEATURES, "price", folds, pc["quantiles"], pc["lgbm"], cfg["seed"])

    test_ts = pred.select("ts")
    results = {}
    for name, p in [("LightGBM quantile", pred),
                    ("ablation: LightGBM without solar forecast", pred_ns),
                    ("baseline D-7 (same slot)", lag_baseline(df, folds, "price_lag7d")),
                    ("baseline D-1 (same slot)", lag_baseline(df, folds, "price_lag1d"))]:
        results[name] = score(p.join(test_ts, on="ts", how="semi"), df)
    m = results["LightGBM quantile"]
    for b in ("baseline D-7 (same slot)", "baseline D-1 (same slot)"):
        results["LightGBM quantile"][f"skill_vs_{b}"] = {
            "MAE": skill(m["MAE"], results[b]["MAE"]),
            "pinball_mean": skill(m["pinball_mean"], results[b]["pinball_mean"])}
    results["_meta"] = {"test_start": str(folds[0].test_start), "test_end": str(last), "n_folds": len(folds),
                        "mean_price": float(df.join(test_ts, on="ts", how="semi")["price"].mean())}
    (rep / "metrics_price.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main():
    res = run(load_config())
    for k, v in res.items():
        if k.startswith("_"):
            print(k, v)
            continue
        print(f"{k:45s} MAE={v['MAE']:.3f} pin={v['pinball_mean']:.3f} cov={v['coverage_10_90']:.3f}")


if __name__ == "__main__":
    main()
