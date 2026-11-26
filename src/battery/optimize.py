"""Step 4 — battery arbitrage: daily LP schedule + settlement at realised prices."""
from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np


@dataclass
class Battery:
    power_mw: float = 1.0
    energy_mwh: float = 2.0
    roundtrip_efficiency: float = 0.90
    soc_min: float = 0.10
    soc_max: float = 0.90
    soc_start: float = 0.10
    dt_hours: float = 0.5

    @property
    def eta(self) -> float:  # one-way efficiency, symmetric split of the round-trip efficiency
        return float(np.sqrt(self.roundtrip_efficiency))

    @classmethod
    def from_config(cls, c: dict) -> "Battery":
        return cls(**{k: c[k] for k in ("power_mw", "energy_mwh", "roundtrip_efficiency",
                                         "soc_min", "soc_max", "soc_start", "dt_hours")})


def optimize_day(prices: np.ndarray, b: Battery) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Maximise sum_t price_t * (discharge_t - charge_t) * dt (JPY/kWh * MWh * 1000).

    Returns (charge MW, discharge MW, SoC MWh at end of each slot). Day starts at soc_start
    and must end at >= soc_start (no free energy carried over between days).
    """
    T = len(prices)
    ch, dis = cp.Variable(T, nonneg=True), cp.Variable(T, nonneg=True)
    e0 = b.soc_start * b.energy_mwh
    soc = e0 + cp.cumsum(b.eta * ch * b.dt_hours - dis / b.eta * b.dt_hours)
    cons = [ch <= b.power_mw, dis <= b.power_mw,
            soc >= b.soc_min * b.energy_mwh, soc <= b.soc_max * b.energy_mwh, soc[-1] >= e0]
    obj = cp.Maximize(prices @ (dis - ch) * b.dt_hours * 1000 - 1e-6 * cp.sum(ch + dis))
    cp.Problem(obj, cons).solve(solver=cp.HIGHS)
    c, d = np.clip(ch.value, 0, None), np.clip(dis.value, 0, None)
    return c, d, e0 + np.cumsum(b.eta * c * b.dt_hours - d / b.eta * b.dt_hours)


def rule_day(n_slots: int, b: Battery, charge_from: int, discharge_from: int):
    """Simple rule: full-power charge from slot `charge_from` until full, discharge from `discharge_from` until empty."""
    e = b.soc_start * b.energy_mwh
    c, d, soc = np.zeros(n_slots), np.zeros(n_slots), np.zeros(n_slots)
    emax, emin = b.soc_max * b.energy_mwh, b.soc_min * b.energy_mwh
    for t in range(n_slots):
        if charge_from <= t < discharge_from and e < emax:
            c[t] = min(b.power_mw, (emax - e) / (b.eta * b.dt_hours))
        elif t >= discharge_from and e > max(emin, b.soc_start * b.energy_mwh):
            d[t] = min(b.power_mw, (e - max(emin, b.soc_start * b.energy_mwh)) * b.eta / b.dt_hours)
        e += b.eta * c[t] * b.dt_hours - d[t] / b.eta * b.dt_hours
        soc[t] = e
    return c, d, soc


def revenue(prices: np.ndarray, ch: np.ndarray, dis: np.ndarray, b: Battery) -> float:
    """Settlement in JPY at the given (realised) prices."""
    return float(np.sum(prices * (dis - ch)) * b.dt_hours * 1000)
