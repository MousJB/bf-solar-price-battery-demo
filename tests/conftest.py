"""Synthetic fixtures (TEST ONLY — never used by the pipeline, which runs on real public data)."""
from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
import pytest


@pytest.fixture
def synth():
    rng = np.random.default_rng(0)
    n_days = 30
    hours = [datetime(2025, 1, 1) + timedelta(hours=h) for h in range(24 * n_days)]
    hr = np.array([t.hour for t in hours])
    sun = np.clip(np.sin((hr - 6) / 12 * np.pi), 0, None)
    solar = pl.DataFrame({"ts": hours, "solar_mw": 10000 * sun * rng.uniform(0.3, 1, len(hours)),
                          "demand_mw": 30000 + 5000 * rng.random(len(hours))})
    weather = pl.DataFrame({"ts": hours, **{c: 500 * sun * rng.random(len(hours)) for c in [
        "w_shortwave_radiation", "w_direct_radiation", "w_diffuse_radiation", "w_tokyo_shortwave_radiation"]},
        "w_cloud_cover": 100 * rng.random(len(hours)), "w_temperature_2m": 10 + rng.random(len(hours)),
        "w_tokyo_temperature_2m": 10 + rng.random(len(hours)), "w_ghi_spread": rng.random(len(hours))})
    rows = []
    for d in range(n_days):
        day = date(2025, 1, 1) + timedelta(days=d)
        for s in range(1, 49):
            rows.append((day, s, float(10 + 5 * np.sin(s / 48 * 2 * np.pi) + rng.random()), 12.0))
    price = pl.DataFrame(rows, schema=["date", "slot", "price", "system_price"], orient="row").with_columns(
        (pl.col("date").cast(pl.Datetime) + pl.duration(minutes=(pl.col("slot") - 1) * 30)).alias("ts"))
    return solar, weather, price
