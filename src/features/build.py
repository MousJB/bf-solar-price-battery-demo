"""Feature engineering for the day-ahead (D-1 10:00 JST) forecasting problems.

Leakage policy
--------------
Every feature is registered in AVAILABILITY with the *latest wall-clock time of the
information it uses*, expressed in hours relative to 00:00 of the delivery day D.
`assert_no_leakage()` checks that every offset is <= gate closure (D-1 10:00 = -14 h).
tests/test_leakage.py additionally perturbs all data after the cut-off and checks
that the features of day D do not change.
"""
from __future__ import annotations

from datetime import timedelta

import holidays
import numpy as np
import pandas as pd
import polars as pl
import pvlib

from src.utils.config import load_config

GATE_OFFSET_H = -14  # D-1 10:00 relative to D 00:00
SITE = dict(latitude=35.9, longitude=139.8, altitude=50)  # centre of the Kanto PV fleet

WEATHER_COLS = [
    "w_shortwave_radiation", "w_direct_radiation", "w_diffuse_radiation", "w_cloud_cover",
    "w_temperature_2m", "w_tokyo_shortwave_radiation", "w_tokyo_temperature_2m", "w_ghi_spread",
]

# feature -> latest information time, hours relative to D 00:00 (must be <= GATE_OFFSET_H)
AVAILABILITY: dict[str, float] = {
    # deterministic (calendar / astronomy)
    **{c: -np.inf for c in ["hour", "slot", "doy_sin", "doy_cos", "month", "dow", "is_holiday",
                            "is_offday", "solar_zenith", "solar_elevation", "cs_ghi"]},
    # weather forecast issued 48 h before valid time: valid <= D 23:00 -> issued <= D-2 23:00
    **{c: -25.0 for c in WEATHER_COLS + ["w_csi", "hdd", "cdd"]},
    # TEPCO actuals of day D-2 (complete at D-1 00:00)
    **{c: -24.0 for c in ["solar_lag2d", "solar_lag2d_daysum", "solar_lag3d", "solar_lag7d",
                          "cap_proxy", "demand_lag2d", "demand_lag7d", "demand_lag2d_daymean"]},
    # JEPX results for day D-1: auction closed D-2 10:00, published shortly after
    **{c: -38.0 for c in ["price_lag1d", "price_lag1d_mean", "price_lag1d_max",
                          "price_lag1d_min", "price_lag7d", "price_lag7d_mean", "sysprice_lag1d"]},
    # out-of-sample solar forecast, built only from the features above
    **{c: -24.0 for c in ["solar_fc_q10", "solar_fc_q50", "solar_fc_q90", "solar_fc_daysum",
                          "solar_fc_share"]},
}


def assert_no_leakage(features: list[str]) -> None:
    missing = [f for f in features if f not in AVAILABILITY]
    if missing:
        raise ValueError(f"features without availability metadata: {missing}")
    late = [f for f in features if AVAILABILITY[f] > GATE_OFFSET_H]
    if late:
        raise ValueError(f"features not known at D-1 10:00: {late}")


# ---------------------------------------------------------------- helpers
def _jp_holidays(years) -> list:
    days = set(holidays.Japan(years=list(years)).keys())
    # Obon + year-end business holidays strongly affect power demand
    for y in years:
        days |= {pd.Timestamp(y, 8, d).date() for d in range(13, 17)}
        days |= {pd.Timestamp(y, 1, d).date() for d in (1, 2, 3)}
        days |= {pd.Timestamp(y, 12, d).date() for d in (29, 30, 31)}
    return sorted(days)


def calendar_features(df: pl.DataFrame) -> pl.DataFrame:
    years = range(df["date"].min().year - 1, df["date"].max().year + 2)
    hol = _jp_holidays(years)
    doy = pl.col("date").dt.ordinal_day().cast(pl.Float64)
    return df.with_columns(
        (2 * np.pi * doy / 365.25).sin().alias("doy_sin"),
        (2 * np.pi * doy / 365.25).cos().alias("doy_cos"),
        pl.col("date").dt.month().alias("month"),
        pl.col("date").dt.weekday().alias("dow"),  # 1 = Monday
        pl.col("date").is_in(hol).cast(pl.Int8).alias("is_holiday"),
    ).with_columns(
        ((pl.col("dow") >= 6) | (pl.col("is_holiday") == 1)).cast(pl.Int8).alias("is_offday")
    )


def solar_geometry(ts: pl.Series) -> pl.DataFrame:
    """Sun position + clear-sky GHI at mid-hour (rows are hour averages)."""
    idx = pd.DatetimeIndex(ts.to_pandas()).tz_localize("Asia/Tokyo") + pd.Timedelta(minutes=30)
    loc = pvlib.location.Location(**SITE, tz="Asia/Tokyo")
    sp = loc.get_solarposition(idx)
    cs = loc.get_clearsky(idx, model="haurwitz")
    return pl.DataFrame({
        "ts": ts,
        "solar_zenith": sp["apparent_zenith"].to_numpy(),
        "solar_elevation": sp["apparent_elevation"].to_numpy(),
        "cs_ghi": cs["ghi"].to_numpy(),
    })


def _lag_by_days(base: pl.DataFrame, src: pl.DataFrame, cols: dict[str, str], days: int,
                 on: str = "hour") -> pl.DataFrame:
    """Attach src value observed at (date - days, same hour/slot)."""
    s = src.select((pl.col("date") + timedelta(days=days)).alias("date"), on,
                   *[pl.col(k).alias(v) for k, v in cols.items()])
    return base.join(s, on=["date", on], how="left")


def _daily_lag(base: pl.DataFrame, daily: pl.DataFrame, cols: dict[str, str], days: int) -> pl.DataFrame:
    d = daily.select((pl.col("date") + timedelta(days=days)).alias("date"),
                     *[pl.col(k).alias(v) for k, v in cols.items()])
    return base.join(d, on="date", how="left")


# ---------------------------------------------------------------- solar
SOLAR_FEATURES = [
    "hour", "doy_sin", "doy_cos", "solar_zenith", "solar_elevation", "cs_ghi",
    *WEATHER_COLS, "w_csi",
    "solar_lag2d", "solar_lag2d_daysum", "solar_lag3d", "solar_lag7d", "cap_proxy",
]


def build_solar_features(solar: pl.DataFrame, weather: pl.DataFrame) -> pl.DataFrame:
    """One row per delivery hour. Target solar_mw; model target solar_norm = solar_mw / cap_proxy."""
    df = solar.with_columns(pl.col("ts").dt.date().alias("date"), pl.col("ts").dt.hour().alias("hour"))
    src = df.select("date", "hour", "solar_mw")
    df = df.join(weather, on="ts", how="left")
    df = df.join(solar_geometry(df["ts"]), on="ts", how="left")
    df = calendar_features(df)
    df = _lag_by_days(df, src, {"solar_mw": "solar_lag2d"}, 2)
    df = _lag_by_days(df, src, {"solar_mw": "solar_lag3d"}, 3)
    df = _lag_by_days(df, src, {"solar_mw": "solar_lag7d"}, 7)
    daily = (src.group_by("date").agg(pl.col("solar_mw").sum().alias("daysum"),
                                      pl.col("solar_mw").max().alias("daymax")).sort("date"))
    # capacity proxy: max hourly output over the 90 days ending at the lagged day (PV fleet keeps growing)
    daily = daily.with_columns(pl.col("daymax").rolling_max(window_size=90, min_samples=7).alias("cap"))
    df = _daily_lag(df, daily, {"daysum": "solar_lag2d_daysum", "cap": "cap_proxy"}, 2)
    df = df.with_columns(
        pl.when(pl.col("cs_ghi") > 10).then(pl.col("w_shortwave_radiation") / pl.col("cs_ghi"))
          .otherwise(0.0).clip(0, 1.5).alias("w_csi"),
        (pl.col("solar_mw") / pl.col("cap_proxy")).alias("solar_norm"),
    )
    return df.sort("ts")


# ---------------------------------------------------------------- price
PRICE_BASE_FEATURES = [
    "slot", "hour", "doy_sin", "doy_cos", "month", "dow", "is_holiday", "is_offday",
    "w_temperature_2m", "w_tokyo_temperature_2m", "hdd", "cdd", "w_shortwave_radiation", "w_cloud_cover",
    "price_lag1d", "price_lag1d_mean", "price_lag1d_max", "price_lag1d_min",
    "price_lag7d", "price_lag7d_mean", "sysprice_lag1d",
    "demand_lag2d", "demand_lag7d", "demand_lag2d_daymean",
]
PRICE_SOLAR_FEATURES = ["solar_fc_q10", "solar_fc_q50", "solar_fc_q90", "solar_fc_daysum", "solar_fc_share"]


def build_price_base_features(price: pl.DataFrame, solar: pl.DataFrame, weather: pl.DataFrame) -> pl.DataFrame:
    """One row per 30-min delivery slot (solar forecast is attached after step 2)."""
    df = price.with_columns(pl.col("ts").dt.hour().alias("hour"),
                            pl.col("ts").dt.truncate("1h").alias("ts_h"))
    df = calendar_features(df)
    w = weather.select(pl.col("ts").alias("ts_h"), "w_temperature_2m", "w_tokyo_temperature_2m",
                       "w_shortwave_radiation", "w_cloud_cover")
    df = df.join(w, on="ts_h", how="left")
    df = df.with_columns(
        (18 - pl.col("w_tokyo_temperature_2m")).clip(lower_bound=0).alias("hdd"),
        (pl.col("w_tokyo_temperature_2m") - 22).clip(lower_bound=0).alias("cdd"),
    )
    p = df.select("date", "slot", "price", "system_price")
    df = _lag_by_days(df, p, {"price": "price_lag1d", "system_price": "sysprice_lag1d"}, 1, on="slot")
    df = _lag_by_days(df, p, {"price": "price_lag7d"}, 7, on="slot")
    pdaily = p.group_by("date").agg(pl.col("price").mean().alias("m"), pl.col("price").max().alias("mx"),
                                    pl.col("price").min().alias("mn"))
    df = _daily_lag(df, pdaily, {"m": "price_lag1d_mean", "mx": "price_lag1d_max", "mn": "price_lag1d_min"}, 1)
    df = _daily_lag(df, pdaily, {"m": "price_lag7d_mean"}, 7)
    dem = solar.select(pl.col("ts").dt.date().alias("date"), pl.col("ts").dt.hour().alias("hour"), "demand_mw")
    df = _lag_by_days(df, dem, {"demand_mw": "demand_lag2d"}, 2)
    df = _lag_by_days(df, dem, {"demand_mw": "demand_lag7d"}, 7)
    ddaily = dem.group_by("date").agg(pl.col("demand_mw").mean().alias("dm"))
    df = _daily_lag(df, ddaily, {"dm": "demand_lag2d_daymean"}, 2)
    return df.sort("ts")


def add_solar_forecast(price_df: pl.DataFrame, solar_pred: pl.DataFrame) -> pl.DataFrame:
    """solar_pred: hourly out-of-sample predictions with columns ts, q10, q50, q90."""
    sp = solar_pred.select(pl.col("ts").alias("ts_h"), pl.col("q10").alias("solar_fc_q10"),
                           pl.col("q50").alias("solar_fc_q50"), pl.col("q90").alias("solar_fc_q90"))
    sday = sp.group_by(pl.col("ts_h").dt.date().alias("date")).agg(
        pl.col("solar_fc_q50").sum().alias("solar_fc_daysum"))
    df = price_df.join(sp, on="ts_h", how="left").join(sday, on="date", how="left")
    # forecast solar relative to recent demand level = residual-load proxy
    return df.with_columns((pl.col("solar_fc_q50") / pl.col("demand_lag2d_daymean")).alias("solar_fc_share"))


def main():
    cfg = load_config()
    proc = cfg["paths"]["processed"]
    assert_no_leakage(SOLAR_FEATURES)
    assert_no_leakage(PRICE_BASE_FEATURES + PRICE_SOLAR_FEATURES)
    solar = pl.read_parquet(proc / "solar_hourly.parquet")
    wfc = pl.read_parquet(proc / "weather_forecast.parquet")
    wobs = pl.read_parquet(proc / "weather_observed.parquet")
    price = pl.read_parquet(proc / "price_30min.parquet")
    build_solar_features(solar, wfc).write_parquet(proc / "features_solar.parquet")
    # ABLATION ONLY: observed weather is NOT known at D-1 -> upper bound, never used downstream
    build_solar_features(solar, wobs).write_parquet(proc / "features_solar_obsweather.parquet")
    build_price_base_features(price, solar, wfc).write_parquet(proc / "features_price_base.parquet")
    print("features done")


if __name__ == "__main__":
    main()
