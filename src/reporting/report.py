"""Step 6 — reports/results.md built from the metric JSON files (no hand-typed numbers)."""
from __future__ import annotations

import json

from src.utils.config import load_config


def _row(name, m, unit_fmt):
    return (f"| {name} | {unit_fmt.format(m['MAE'])} | {unit_fmt.format(m['pinball_q10'])} | "
            f"{unit_fmt.format(m['pinball_q50'])} | {unit_fmt.format(m['pinball_q90'])} | "
            f"{unit_fmt.format(m['pinball_mean'])} | {m['coverage_10_90']:.1%} |")


HEAD = ("| model | MAE | pinball q10 | pinball q50 | pinball q90 | pinball mean | coverage 10–90 % (target 80 %) |\n"
        "|---|---|---|---|---|---|---|")


def build(rep) -> str:
    s = json.loads((rep / "metrics_solar.json").read_text(encoding="utf-8"))
    p = json.loads((rep / "metrics_price.json").read_text(encoding="utf-8"))
    b = json.loads((rep / "metrics_battery.json").read_text(encoding="utf-8"))
    L = ["# Results", "",
         "All numbers are produced by `make all` (walk-forward, strictly out-of-sample, features known at D-1 10:00 JST).", "",
         "## 1. Day-ahead solar forecast — TEPCO area (hourly, MW)", "",
         f"Test period {s['_meta']['test_start']} → {s['_meta']['test_end']} ({s['_meta']['n_folds']} monthly refits, expanding window). "
         f"Daylight hours only (night = 0 by construction). Mean daylight output: {s['_meta']['mean_daylight_solar_mw']:,.0f} MW.", "",
         HEAD]
    for k, v in s.items():
        if not k.startswith("_"):
            L.append(_row(k, v["daylight"], "{:,.0f}"))
    sk = s["LightGBM quantile"]
    L += ["", "Skill of LightGBM (1 − score/score_ref, daylight):", ""]
    for kk, vv in sk.items():
        if kk.startswith("skill_vs_"):
            L.append(f"- vs {kk[9:]}: MAE **{vv['MAE']:+.1%}**, mean pinball **{vv['pinball_mean']:+.1%}**")
    L += ["", "## 2. Day-ahead JEPX Tokyo area price (30 min, JPY/kWh)", "",
          f"Test period {p['_meta']['test_start']} → {p['_meta']['test_end']} ({p['_meta']['n_folds']} monthly refits). "
          f"Mean price: {p['_meta']['mean_price']:.2f} JPY/kWh.", "", HEAD]
    for k, v in p.items():
        if not k.startswith("_"):
            L.append(_row(k, v, "{:.3f}"))
    L += ["", "Skill of LightGBM:", ""]
    for kk, vv in p["LightGBM quantile"].items():
        if kk.startswith("skill_vs_"):
            L.append(f"- vs {kk[9:]}: MAE **{vv['MAE']:+.1%}**, mean pinball **{vv['pinball_mean']:+.1%}**")
    L += ["", "## 3. Battery arbitrage backtest", "",
          f"{b['_meta']['battery']}; {b['_meta']['start']} → {b['_meta']['end']} ({b['_meta']['days']} days), "
          "daily LP (HiGHS via cvxpy), every strategy settled at **real** prices.", "",
          "| strategy | revenue (JPY) | JPY / day | % of oracle | gap to oracle | energy discharged (MWh) |",
          "|---|---|---|---|---|---|"]
    for k, v in b.items():
        if not k.startswith("_"):
            L.append(f"| {k} | {v['revenue_jpy']:,.0f} | {v['revenue_jpy_per_day']:,.0f} | {v['pct_of_oracle']:.1%} | "
                     f"{v['gap_to_oracle_pct']:.1%} | {v['discharged_mwh']:.0f} |")
    L += ["", "Figures: `reports/figures/`."]
    return "\n".join(L) + "\n"


def main():
    rep = load_config()["paths"]["reports"]
    (rep / "results.md").write_text(build(rep), encoding="utf-8")
    print("report done")


if __name__ == "__main__":
    main()
