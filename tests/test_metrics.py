import numpy as np
import pytest

from src.utils.metrics import coverage, evaluate_quantiles, mae, pinball, skill


def test_mae():
    assert mae([1, 2, 3], [1, 2, 5]) == pytest.approx(2 / 3)


def test_pinball_known_values():
    # y=10, q=0.9: under-forecast by 2 costs 0.9*2, over-forecast by 2 costs 0.1*2
    assert pinball([10], [8], 0.9) == pytest.approx(1.8)
    assert pinball([10], [12], 0.9) == pytest.approx(0.2)
    # median pinball = MAE / 2
    y, p = np.array([1.0, 4.0, 2.0]), np.array([2.0, 2.0, 2.0])
    assert pinball(y, p, 0.5) == pytest.approx(mae(y, p) / 2)


def test_pinball_minimised_by_true_quantile():
    rng = np.random.default_rng(1)
    y = rng.normal(size=20000)
    q90 = np.quantile(y, 0.9)
    assert pinball(y, np.full_like(y, q90), 0.9) < pinball(y, np.full_like(y, q90 + 0.3), 0.9)
    assert pinball(y, np.full_like(y, q90), 0.9) < pinball(y, np.full_like(y, q90 - 0.3), 0.9)


def test_coverage_and_skill():
    assert coverage([1, 2, 3, 4], [0, 0, 0, 5], [1.5, 2.5, 2.5, 6]) == 0.5
    assert skill(80, 100) == pytest.approx(0.2)


def test_evaluate_quantiles_keys():
    y = np.arange(10.0)
    out = evaluate_quantiles(y, {0.1: y - 1, 0.5: y, 0.9: y + 1})
    assert out["MAE"] == 0 and out["coverage_10_90"] == 1.0
    assert {"pinball_q10", "pinball_q50", "pinball_q90", "pinball_mean"} <= out.keys()
