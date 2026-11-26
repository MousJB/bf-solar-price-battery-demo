# Design decisions

Choices made autonomously while building the demo, with the reason for each.

## Data
| # | Decision | Why |
|---|---|---|
| D1 | Period **2023-04-01 → 2026-10-31** | Open-Meteo "previous runs" forecasts (D-2 lead) exist from 2023-04; 2026-10 = last complete month. 3.5 years ≥ the 2 years requested. |
| D2 | TEPCO: yearly file `area-2023.csv` (hourly, 万kWh → ×10 = MW) up to 2024-01, then monthly `eria_jukyu_YYYYMM_03.csv` (30 min, MW) | The yearly FY2023 file stops on 2024-01-31; monthly files exist from 2024-02. Checked continuity at the boundary (no gap, same order of magnitude). |
| D3 | TEPCO files are decoded as UTF-8 **or** cp932 (auto-detection) | Encoding changes between months. |
| D4 | Solar target = `太陽光発電実績` (after curtailment), aggregated to **hourly** | FY2023 is hourly only; hourly is enough for a day-ahead product. |
| D5 | JEPX via `POST /_download.php` (`dir=spot_summary`), column `エリアプライス東京` | Official public CSV, fiscal-year files. |
| D6 | Weather = **mean of 5 Kanto points** (Tokyo, Chiba, Mito, Utsunomiya, Maebashi) + the Tokyo point + inter-point irradiance spread | The TEPCO PV fleet is spread over the whole Kanto area (lots in Ibaraki/Tochigi/Gunma/Chiba), not only Tokyo city. |
| D7 | Weather forecast = Open-Meteo **Previous Runs API, `_previous_day2`** (value forecast 48 h before valid time) instead of the Historical Forecast API | The Historical Forecast API concatenates the *shortest* lead times (≈ same-day forecasts) → optimistic. `previous_day2` for a valid time on day D was issued on D-2, i.e. strictly before D-1 10:00 for every hour of D. Conservative choice: a real operator could use a slightly fresher run (D-1 00Z). |
| D8 | ERA5 archive is downloaded but used **only for an ablation** ("observed weather" = leak, upper bound) | Quantifies how much error comes from the weather forecast itself. Never fed to downstream steps. |
| D9 | No synthetic data in the pipeline. Synthetic data exists only in `tests/conftest.py` | Requirement: never generate fake data without saying so. |

## Leakage / timing
| # | Decision | Why |
|---|---|---|
| L1 | Decision time = **D-1 10:00 JST** (JEPX spot gate closure) | Every feature registered in `AVAILABILITY` with its latest information time; `assert_no_leakage` runs at feature build and in tests. |
| L2 | TEPCO actuals usable up to **D-2** (full day) | Conservative: D-1 morning actuals are partially published in real time but we do not rely on it. |
| L3 | JEPX prices usable up to **D-1** | D-1 prices were cleared at D-2 10:00 and published the same day. |
| L4 | Walk-forward training ends `gap_days` before the test block (2 for solar, 1 for price) | Same availability rule applied to *targets* used for training. |
| L5 | Perturbation tests: scramble every value observed after the cut-off and assert day-D features are bit-identical. Mutation-checked: switching `solar_lag2d` to a 1-day lag makes the test fail. | Registry alone could be wrong; this test checks the actual code. |
| L6 | Price model uses **out-of-sample** solar forecasts only (walk-forward predictions) | Using in-sample solar predictions would leak the solar target into the price model. |

## Models
| # | Decision | Why |
|---|---|---|
| M1 | Solar model predicts `solar / cap_proxy`, `cap_proxy` = max hourly output over the 90 days ending at D-2 | Installed PV keeps growing; trees cannot extrapolate a trend. Quantiles are preserved under positive scaling. |
| M2 | Night hours forced to 0 (clear-sky GHI = 0, pvlib Haurwitz); metrics reported on **daylight hours** | Night zeros would flatter every metric. |
| M3 | LightGBM quantile (α = 0.1/0.5/0.9), one model per quantile, rows sorted to remove crossing | Standard, fast, strong on tabular data. |
| M4 | Expanding window, monthly refit; solar: 12 initial months (test 2024-04 →), price: 6 initial months after the first OOS solar forecast (test 2024-10 →) | Strictly temporal, uses all past data. |
| M5 | Baseline quantiles = point baseline + empirical residual quantiles per hour/slot from the training window; climatology = quantiles of normalised output by (month, hour) | Gives baselines a fair probabilistic version so pinball loss is comparable. |
| M6 | Extra price baseline **D-1** in addition to the requested D-7 | D-1 is the stronger naive benchmark (known at gate closure). |
| M7 | Price LightGBM: 500 trees (solar: 600), lr 0.03, no tuning | Time budget; no hyper-parameter search to avoid test-set overfitting. |
| M8 | Seeds fixed (`seed: 42`), `deterministic=True` in LightGBM | Reproducibility. |

## Battery
| # | Decision | Why |
|---|---|---|
| B1 | "Efficiency 90 %" interpreted as **round-trip**, split √0.9 ≈ 94.9 % on charge and discharge | Usual convention for Li-ion specs. |
| B2 | Daily LP, 48 × 30 min, starts at SoC 10 % and must end ≥ 10 % | Day-ahead bids are per delivery day; no free energy carried across days. |
| B3 | Forecast strategy optimises on q50, every strategy settled at **real** prices | Fair comparison; q10/q90 are kept for the stochastic extension. |
| B4 | Rule: charge at 1 MW from 10:00 until full, discharge from 17:00 until empty | "Charge at noon / discharge in the evening" made concrete. |
| B5 | Backtest = last 3 months (2026-08 → 2026-10), all out-of-sample | As requested. |
| B6 | No degradation cost, no imbalance settlement, price-taker | Out of scope for a demo; listed in README limitations. |

## Tooling
| # | Decision | Why |
|---|---|---|
| T1 | `make all` + `python run_all.py` (same steps) | The dev machine is Windows without `make`; CI (Ubuntu) uses `make`. |
| T2 | CI runs unit tests only (synthetic fixtures), not the downloads | GitHub runners outside Japan may be throttled by TEPCO/JEPX; a red CI because of a remote server would say nothing about the code. |
| T3 | `data/` is git-ignored; results, figures and the executed notebook are committed | Raw data belongs to TEPCO/JEPX/Open-Meteo and is re-downloadable in ~1 min. |
