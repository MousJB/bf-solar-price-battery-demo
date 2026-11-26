"""Step 2 — day-ahead quantile forecast of TEPCO-area solar generation (hourly, MW)."""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import polars as pl

from src.features.build import SOLAR_FEATURES, assert_no_leakage
from src.models.walkforward import Fold, make_folds, walk_forward
from src.utils.config import load_config, set_seeds
from src.utils.metrics import evaluate_quantiles, skill

QCOLS = ["q10", "q50", "q90"]
QS = [0.1, 0.5, 0.9]


def _postprocess(pred: pl.DataFrame, feats: pl.DataFrame) -> pl.DataFrame:
    """De-normalise by the capacity proxy, clip at 0, force 0 when the sun is down."""
    p = pred.join(feats.select("ts", "cap_proxy", "cs_ghi", "solar_mw"), on="ts", how="left")
    return p.with_columns([
        pl.when(pl.col("cs_ghi") <= 0).then(0.0)
          .otherwise((pl.col(c) * pl.col("cap_proxy")).clip(lower_bound=0)).alias(c)
        for c in QCOLS
    ])


def baselines(df: pl.DataFrame, folds: list[Fold]) -> dict[str, pl.DataFrame]:
    """Persistence (D-2, the latest full day known at D-1 10:00) and climatology.

    Quantiles of both baselines are fitted on the training window of each fold only.
    """
    out = {"persistence": [], "climatology": []}
    for f in folds:
        train = df.filter(pl.col("date") <= f.train_end).drop_nulls(["solar_lag2d", "solar_norm"])
        test = df.filter(pl.col("date").is_between(f.test_start, f.test_end)).drop_nulls(["solar_lag2d", "cap_proxy"])
        # persistence + hour-specific empirical residual quantiles
        res = train.with_columns((pl.col("solar_mw") - pl.col("solar_lag2d")).alias("r")).group_by("hour").agg(
            [pl.col("r").quantile(q).alias(f"r{c}") for q, c in zip(QS, QCOLS)])
        t = test.join(res, on="hour", how="left").select(
            "ts", "date", "cs_ghi", *[(pl.col("solar_lag2d") + pl.col(f"r{c}")).alias(c) for c in QCOLS])
        out["persistence"].append(t)
        # climatology: quantiles of normalised output by (month, hour) x current capacity proxy
        clim = train.group_by("month", "hour").agg(
            [pl.col("solar_norm").quantile(q).alias(f"c{c}") for q, c in zip(QS, QCOLS)])
        t = test.join(clim, on=["month", "hour"], how="left").select(
            "ts", "date", "cs_ghi", *[(pl.col(f"c{c}") * pl.col("cap_proxy")).alias(c) for c in QCOLS])
        out["climatology"].append(t)
    res = {}
    for k, v in out.items():
        d = pl.concat(v)
        res[k] = d.with_columns([pl.when(pl.col("cs_ghi") <= 0).then(0.0)
                                   .otherwise(pl.col(c).clip(lower_bound=0)).alias(c) for c in QCOLS])
    return res


def score(pred: pl.DataFrame, truth: pl.DataFrame, daylight_only: bool = False) -> dict:
    d = pred.select("ts", *QCOLS).join(truth.select("ts", "solar_mw", "cs_ghi"), on="ts", how="inner")
    if daylight_only:
        d = d.filter(pl.col("cs_ghi") > 0)
    y = d["solar_mw"].to_numpy()
    return evaluate_quantiles(y, {q: d[c].to_numpy() for q, c in zip(QS, QCOLS)}) | {"n": d.height}


def run(cfg: dict) -> dict:
    set_seeds(cfg["seed"])
    proc, rep = cfg["paths"]["processed"], cfg["paths"]["reports"]
    sc = cfg["solar"]
    assert_no_leakage(SOLAR_FEATURES)
    df = pl.read_parquet(proc / "features_solar.parquet")
    first, last = df["date"].min(), df["date"].max()
    folds = make_folds(first, last, sc["initial_train_months"], sc["refit_every_months"], gap_days=2)

    raw, imp = walk_forward(df, SOLAR_FEATURES, "solar_norm", folds, sc["quantiles"], sc["lgbm"],
                            cfg["seed"], keep_importance=True)
    model = _postprocess(raw, df)
    model.write_parquet(proc / "pred_solar.parquet")
    imp.write_csv(rep / "solar_feature_importance.csv")

    # ablation: same model with OBSERVED weather (not available at D-1) -> how much is weather-forecast error
    dfo = pl.read_parquet(proc / "features_solar_obsweather.parquet")
    rawo, _ = walk_forward(dfo, SOLAR_FEATURES, "solar_norm", folds, sc["quantiles"], sc["lgbm"], cfg["seed"])
    oracle_w = _postprocess(rawo, dfo)

    base = baselines(df, folds)
    test_ts = model.select("ts")
    results = {}
    for name, p in [("LightGBM quantile", model), ("persistence (D-2)", base["persistence"]),
                    ("climatology", base["climatology"]),
                    ("ablation: LightGBM + observed weather (leak, upper bound)", oracle_w)]:
        p = p.join(test_ts, on="ts", how="semi")
        results[name] = {"all_hours": score(p, df), "daylight": score(p, df, daylight_only=True)}
    m = results["LightGBM quantile"]["daylight"]
    for b in ("persistence (D-2)", "climatology"):
        r = results[b]["daylight"]
        results["LightGBM quantile"][f"skill_vs_{b}"] = {
            "MAE": skill(m["MAE"], r["MAE"]), "pinball_mean": skill(m["pinball_mean"], r["pinball_mean"])}
    results["_meta"] = {"test_start": str(folds[0].test_start), "test_end": str(last),
                        "n_folds": len(folds), "mean_daylight_solar_mw": float(
                            df.join(test_ts, on="ts", how="semi").filter(pl.col("cs_ghi") > 0)["solar_mw"].mean())}
    (rep / "metrics_solar.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main():
    res = run(load_config())
    for k, v in res.items():
        if k.startswith("_"):
            print(k, v)
            continue
        d = v["daylight"]
        print(f"{k:60s} MAE={d['MAE']:.0f} pin={d['pinball_mean']:.1f} cov={d['coverage_10_90']:.3f}")


if __name__ == "__main__":
    main()
