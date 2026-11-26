import numpy as np
import pytest

from src.battery.optimize import Battery, optimize_day, revenue, rule_day

B = Battery()
TOL = 1e-6


def _check(c, d, soc, b=B):
    assert np.all(c >= -TOL) and np.all(d >= -TOL)
    assert np.all(c <= b.power_mw + TOL) and np.all(d <= b.power_mw + TOL)
    assert soc.min() >= b.soc_min * b.energy_mwh - 1e-5
    assert soc.max() <= b.soc_max * b.energy_mwh + 1e-5
    assert soc[-1] >= b.soc_start * b.energy_mwh - 1e-5


@pytest.mark.parametrize("seed", range(5))
def test_lp_respects_constraints(seed):
    p = np.random.default_rng(seed).uniform(5, 40, 48)
    c, d, soc = optimize_day(p, B)
    _check(c, d, soc)


def test_lp_energy_balance_with_losses():
    p = np.r_[np.full(24, 5.0), np.full(24, 30.0)]
    c, d, soc = optimize_day(p, B)
    stored_in = (c * B.eta).sum() * B.dt_hours
    out = (d / B.eta).sum() * B.dt_hours
    assert stored_in - out == pytest.approx(soc[-1] - B.soc_start * B.energy_mwh, abs=1e-6)
    # usable 1.6 MWh -> delivers 1.6 * eta to the grid
    assert d.sum() * B.dt_hours == pytest.approx(1.6 * B.eta, rel=1e-4)


def test_flat_prices_no_trading():
    c, d, _ = optimize_day(np.full(48, 12.0), B)
    assert c.sum() < 1e-6 and d.sum() < 1e-6


def test_spread_below_losses_not_traded():
    # 5 % spread < 10 % round-trip loss -> unprofitable
    c, d, _ = optimize_day(np.r_[np.full(24, 10.0), np.full(24, 10.5)], B)
    assert d.sum() < 1e-6


@pytest.mark.parametrize("seed", range(5))
def test_oracle_dominates_rule(seed):
    p = np.random.default_rng(seed).uniform(5, 40, 48)
    c, d, _ = optimize_day(p, B)
    rc, rd, rsoc = rule_day(48, B, 20, 34)
    _check(rc, rd, rsoc)
    assert revenue(p, c, d, B) >= revenue(p, rc, rd, B) - 1e-6
    assert revenue(p, c, d, B) >= -1e-6
