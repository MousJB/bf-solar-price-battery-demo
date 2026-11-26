# Results

All numbers are produced by `make all` (walk-forward, strictly out-of-sample, features known at D-1 10:00 JST).

## 1. Day-ahead solar forecast — TEPCO area (hourly, MW)

Test period 2024-04-01 → 2026-10-31 (31 monthly refits, expanding window). Daylight hours only (night = 0 by construction). Mean daylight output: 5,676 MW.

| model | MAE | pinball q10 | pinball q50 | pinball q90 | pinball mean | coverage 10–90 % (target 80 %) |
|---|---|---|---|---|---|---|
| LightGBM quantile | 1,183 | 307 | 592 | 255 | 385 | 62.9% |
| persistence (D-2) | 2,515 | 566 | 1,258 | 612 | 812 | 76.7% |
| climatology | 2,115 | 479 | 1,058 | 314 | 617 | 74.5% |
| ablation: LightGBM + observed weather (leak, upper bound) | 678 | 167 | 339 | 164 | 223 | 64.5% |

Skill of LightGBM (1 − score/score_ref, daylight):

- vs persistence (D-2): MAE **+53.0%**, mean pinball **+52.6%**
- vs climatology: MAE **+44.1%**, mean pinball **+37.7%**

## 2. Day-ahead JEPX Tokyo area price (30 min, JPY/kWh)

Test period 2024-10-01 → 2026-10-31 (25 monthly refits). Mean price: 15.33 JPY/kWh.

| model | MAE | pinball q10 | pinball q50 | pinball q90 | pinball mean | coverage 10–90 % (target 80 %) |
|---|---|---|---|---|---|---|
| LightGBM quantile | 2.134 | 0.478 | 1.067 | 0.679 | 0.741 | 58.6% |
| ablation: LightGBM without solar forecast | 2.153 | 0.485 | 1.077 | 0.675 | 0.746 | 58.7% |
| baseline D-7 (same slot) | 3.136 | 0.842 | 1.568 | 0.893 | 1.101 | 75.6% |
| baseline D-1 (same slot) | 2.572 | 0.743 | 1.286 | 0.772 | 0.933 | 75.4% |

Skill of LightGBM:

- vs baseline D-7 (same slot): MAE **+31.9%**, mean pinball **+32.7%**
- vs baseline D-1 (same slot): MAE **+17.0%**, mean pinball **+20.6%**

## 3. Battery arbitrage backtest

1.0 MW / 2.0 MWh, RTE 90%, SoC 10%-90%; 2026-08-01 → 2026-10-31 (92 days), daily LP (HiGHS via cvxpy), every strategy settled at **real** prices.

| strategy | revenue (JPY) | JPY / day | % of oracle | gap to oracle | energy discharged (MWh) |
|---|---|---|---|---|---|
| oracle LP (perfect foresight) | 2,324,567 | 25,267 | 100.0% | 0.0% | 239 |
| forecast (q50) LP | 1,554,370 | 16,895 | 66.9% | 33.1% | 178 |
| rule: charge 10:00 / discharge 17:00 | 1,094,574 | 11,898 | 47.1% | 52.9% | 140 |

Figures: `reports/figures/`.
