"""Step 5 — figures (PNG in reports/figures, also reused by notebooks/demo.ipynb)."""
from __future__ import annotations

from datetime import date, timedelta

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

from src.utils.config import load_config

C_MODEL, C_TRUTH, C_BAND = "#2a6fdb", "#222222", "#9dbcf0"
STRAT_COLORS = {"oracle LP (perfect foresight)": "#222222", "forecast (q50) LP": "#2a6fdb",
                "rule: charge 10:00 / discharge 17:00": "#e07b39"}


def _style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)


def fig_solar_bands(proc, days=7, end=None):
    p = pl.read_parquet(proc / "pred_solar.parquet").sort("ts")
    end = end or p["date"].max() - timedelta(days=60)
    p = p.filter(pl.col("date").is_between(end - timedelta(days=days - 1), end))
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.fill_between(p["ts"], p["q10"], p["q90"], color=C_BAND, alpha=0.6, label="q10–q90")
    ax.plot(p["ts"], p["q50"], color=C_MODEL, lw=1.5, label="q50 forecast (D-1)")
    ax.plot(p["ts"], p["solar_mw"], color=C_TRUTH, lw=1.2, ls="--", label="actual")
    _style(ax, "TEPCO-area solar: day-ahead quantile forecast vs actual", "MW")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    return fig


def fig_price(proc, days=7):
    p = pl.read_parquet(proc / "pred_price.parquet").sort("ts")
    end = p["date"].max()
    p = p.filter(pl.col("date") > end - timedelta(days=days))
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.fill_between(p["ts"], p["q10"], p["q90"], color=C_BAND, alpha=0.6, label="q10–q90")
    ax.plot(p["ts"], p["q50"], color=C_MODEL, lw=1.5, label="q50 forecast (D-1)")
    ax.plot(p["ts"], p["price"], color=C_TRUTH, lw=1.2, ls="--", label="actual")
    _style(ax, "JEPX Tokyo area price: forecast vs actual (last week)", "JPY/kWh")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    return fig


def fig_schedule(proc, days=3):
    s = pl.read_parquet(proc / "battery_schedule.parquet").sort("ts")
    end = s["date"].max()
    s = s.filter(pl.col("date") > end - timedelta(days=days))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    a1.plot(s["ts"], s["price"], color=C_TRUTH, ls="--", lw=1.2, label="actual price")
    a1.plot(s["ts"], s["q50"], color=C_MODEL, lw=1.5, label="forecast q50")
    _style(a1, "Battery plan from the forecast (1 MW / 2 MWh)", "JPY/kWh")
    a1.legend(frameon=False)
    net = (s["discharge_mw"] - s["charge_mw"]).to_numpy()
    a2.bar(s["ts"], net, width=1 / 48 * 0.9, color=["#2e9e5b" if v > 0 else "#d1495b" for v in net])
    a2b = a2.twinx()
    a2b.plot(s["ts"], s["soc_mwh"], color="#555", lw=1.2)
    a2b.set_ylabel("SoC (MWh)")
    _style(a2, "net power: + discharge / − charge", "MW")
    fig.tight_layout()
    return fig


def fig_cumrev(proc):
    d = pl.read_parquet(proc / "battery_daily.parquet").sort("date")
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for k, c in STRAT_COLORS.items():
        ax.plot(d["date"], d[k].cum_sum() / 1e6, color=c, lw=2, label=k)
    _style(ax, "Cumulative arbitrage revenue at real JEPX Tokyo prices (3-month backtest)", "million JPY")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def main():
    cfg = load_config()
    proc, figdir = cfg["paths"]["processed"], cfg["paths"]["figures"]
    for name, f in [("solar_quantile_bands", fig_solar_bands), ("price_forecast", fig_price),
                    ("battery_schedule", fig_schedule), ("cumulative_revenue", fig_cumrev)]:
        fig = f(proc)
        fig.savefig(figdir / f"{name}.png", dpi=130)
        plt.close(fig)
    print("figures done")


if __name__ == "__main__":
    main()
