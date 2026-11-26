"""3-month backtest: forecast-driven LP vs oracle LP vs simple rule, all settled at real prices."""
from __future__ import annotations

import json
from datetime import timedelta

import numpy as np
import polars as pl

from src.battery.optimize import Battery, optimize_day, revenue, rule_day
from src.models.walkforward import month_starts
from src.utils.config import load_config


def _slot(hhmm: str) -> int:
    h, m = map(int, hhmm.split(":"))
    return h * 2 + m // 30


def run(cfg: dict) -> dict:
    proc, rep = cfg["paths"]["processed"], cfg["paths"]["reports"]
    bc = cfg["battery"]
    b = Battery.from_config(bc)
    pred = pl.read_parquet(proc / "pred_price.parquet").sort("ts")
    last = pred["date"].max()
    start = month_starts(pred["date"].min(), last)[-bc["backtest_months"]]
    pred = pred.filter(pl.col("date") >= start)
    cf, df_ = _slot(bc["rule"]["charge_from"]), _slot(bc["rule"]["discharge_from"])

    rows, sched = [], []
    for (d,), g in pred.group_by("date", maintain_order=True):
        if g.height != 48:
            continue
        real, fc = g["price"].to_numpy(), g["q50"].to_numpy()
        plans = {"forecast (q50) LP": optimize_day(fc, b)[:2], "oracle LP (perfect foresight)": optimize_day(real, b)[:2],
                 "rule: charge 10:00 / discharge 17:00": rule_day(48, b, cf, df_)[:2]}
        r = {"date": d}
        for k, (c, dis) in plans.items():
            r[k] = revenue(real, c, dis, b)
            r[k + " | throughput_mwh"] = float(np.sum(dis) * b.dt_hours)
        rows.append(r)
        c, dis, soc = optimize_day(fc, b)
        sched.append(g.select("ts", "date", "price", "q10", "q50", "q90").with_columns(
            pl.Series("charge_mw", c), pl.Series("discharge_mw", dis), pl.Series("soc_mwh", soc)))
    daily = pl.DataFrame(rows)
    daily.write_parquet(proc / "battery_daily.parquet")
    pl.concat(sched).write_parquet(proc / "battery_schedule.parquet")

    strategies = ["oracle LP (perfect foresight)", "forecast (q50) LP", "rule: charge 10:00 / discharge 17:00"]
    oracle = daily[strategies[0]].sum()
    res = {"_meta": {"start": str(start), "end": str(last), "days": daily.height,
                     "battery": f"{b.power_mw} MW / {b.energy_mwh} MWh, RTE {b.roundtrip_efficiency:.0%}, "
                                f"SoC {b.soc_min:.0%}-{b.soc_max:.0%}"}}
    for s in strategies:
        tot = float(daily[s].sum())
        res[s] = {"revenue_jpy": tot, "revenue_jpy_per_day": tot / daily.height,
                  "pct_of_oracle": tot / oracle, "gap_to_oracle_pct": 1 - tot / oracle,
                  "discharged_mwh": float(daily[s + " | throughput_mwh"].sum())}
    (rep / "metrics_battery.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main():
    res = run(load_config())
    for k, v in res.items():
        print(k, v)


if __name__ == "__main__":
    main()
