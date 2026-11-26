from datetime import date, datetime

import polars as pl

from src.features.build import (PRICE_BASE_FEATURES, SOLAR_FEATURES, build_price_base_features,
                                build_solar_features, calendar_features)


def test_solar_features_shape_and_lags(synth):
    solar, weather, _ = synth
    f = build_solar_features(solar, weather)
    assert f.height == solar.height
    assert set(SOLAR_FEATURES) <= set(f.columns)
    # solar_lag2d at D 12:00 == actual at D-2 12:00
    a = f.filter(pl.col("ts") == datetime(2025, 1, 10, 12))["solar_lag2d"][0]
    b = solar.filter(pl.col("ts") == datetime(2025, 1, 8, 12))["solar_mw"][0]
    assert a == b
    # after the warm-up week, no missing feature
    assert f.filter(pl.col("date") >= date(2025, 1, 9)).select(SOLAR_FEATURES).null_count().sum_horizontal()[0] == 0


def test_clear_sky_zero_at_night(synth):
    solar, weather, _ = synth
    f = build_solar_features(solar, weather)
    night = f.filter(pl.col("hour").is_in([0, 1, 2, 22, 23]))
    assert night["cs_ghi"].max() == 0
    noon = f.filter(pl.col("hour") == 11)
    assert noon["cs_ghi"].min() > 200


def test_calendar_holidays():
    df = pl.DataFrame({"date": [date(2025, 1, 1), date(2025, 1, 6), date(2025, 1, 13), date(2025, 1, 11)]})
    c = calendar_features(df)
    # New Year (holiday), ordinary Monday, Coming-of-age day (holiday), Saturday
    assert c["is_holiday"].to_list() == [1, 0, 1, 0]
    assert c["is_offday"].to_list() == [1, 0, 1, 1]


def test_price_features(synth):
    solar, weather, price = synth
    f = build_price_base_features(price, solar, weather)
    assert set(PRICE_BASE_FEATURES) <= set(f.columns)
    a = f.filter((pl.col("date") == date(2025, 1, 10)) & (pl.col("slot") == 20))["price_lag7d"][0]
    b = price.filter((pl.col("date") == date(2025, 1, 3)) & (pl.col("slot") == 20))["price"][0]
    assert a == b
