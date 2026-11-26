"""Leakage tests: every feature of delivery day D must be known at D-1 10:00 JST."""
from datetime import date, datetime, timedelta

import polars as pl
import pytest

from src.features.build import (AVAILABILITY, GATE_OFFSET_H, PRICE_BASE_FEATURES, PRICE_SOLAR_FEATURES,
                                SOLAR_FEATURES, assert_no_leakage, build_price_base_features,
                                build_solar_features)
from src.models.walkforward import make_folds

D = date(2025, 1, 20)
CUTOFF = datetime(2025, 1, 19, 10)  # D-1 10:00


def test_registry_all_features_before_gate():
    assert_no_leakage(SOLAR_FEATURES)
    assert_no_leakage(PRICE_BASE_FEATURES + PRICE_SOLAR_FEATURES)
    assert all(AVAILABILITY[f] <= GATE_OFFSET_H for f in SOLAR_FEATURES + PRICE_BASE_FEATURES)


def test_registry_rejects_late_or_unknown_feature():
    AVAILABILITY["_fake_same_day"] = 0.0
    try:
        with pytest.raises(ValueError):
            assert_no_leakage(["_fake_same_day"])
    finally:
        del AVAILABILITY["_fake_same_day"]
    with pytest.raises(ValueError):
        assert_no_leakage(["not_registered"])


def test_solar_features_invariant_to_post_cutoff_actuals(synth):
    """Scramble every TEPCO actual observed after D-1 10:00 -> features of day D unchanged."""
    solar, weather, _ = synth
    f1 = build_solar_features(solar, weather).filter(pl.col("date") == D).select("ts", *SOLAR_FEATURES)
    pert = solar.with_columns(
        pl.when(pl.col("ts") >= CUTOFF).then(pl.col("solar_mw") * 7 + 123).otherwise(pl.col("solar_mw")),
        pl.when(pl.col("ts") >= CUTOFF).then(pl.col("demand_mw") * 3).otherwise(pl.col("demand_mw")))
    f2 = build_solar_features(pert, weather).filter(pl.col("date") == D).select("ts", *SOLAR_FEATURES)
    assert f1.equals(f2)


def test_price_features_invariant_to_unknown_prices(synth):
    """Prices of D and later (auction not cleared at D-1 10:00) and TEPCO actuals after cut-off are scrambled."""
    solar, weather, price = synth
    f1 = build_price_base_features(price, solar, weather).filter(pl.col("date") == D).select("ts", *PRICE_BASE_FEATURES)
    pp = price.with_columns(pl.when(pl.col("date") >= D).then(pl.col("price") * 9 + 50).otherwise(pl.col("price")),
                            pl.when(pl.col("date") >= D).then(pl.col("system_price") + 99).otherwise(pl.col("system_price")))
    ps = solar.with_columns(pl.when(pl.col("ts") >= CUTOFF).then(pl.col("demand_mw") * 3).otherwise(pl.col("demand_mw")))
    f2 = build_price_base_features(pp, ps, weather).filter(pl.col("date") == D).select("ts", *PRICE_BASE_FEATURES)
    assert f1.equals(f2)


def test_target_not_in_features():
    assert "solar_mw" not in SOLAR_FEATURES and "solar_norm" not in SOLAR_FEATURES
    assert "price" not in PRICE_BASE_FEATURES + PRICE_SOLAR_FEATURES


@pytest.mark.parametrize("gap", [1, 2])
def test_walkforward_folds_strictly_temporal(gap):
    folds = make_folds(date(2023, 4, 1), date(2025, 3, 31), initial_months=6, every_months=1, gap_days=gap)
    assert folds[0].test_start == date(2023, 10, 1)
    for f in folds:
        assert f.train_end == f.test_start - timedelta(days=gap)
        assert f.test_end >= f.test_start
    for a, b in zip(folds, folds[1:]):
        assert b.test_start == a.test_end + timedelta(days=1)  # contiguous, non-overlapping
