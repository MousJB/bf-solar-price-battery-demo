# bf-solar-price-battery-demo

![CI](https://github.com/MousJB/bf-solar-price-battery-demo/actions/workflows/ci.yml/badge.svg)

**[日本語](#日本語) | [English](#english)**

---

## 日本語

### 目的
東京エリア（TEPCO）を対象に、**前日（D-1 10:00、JEPXスポット入札締切）時点で入手可能な情報だけ**を使って、以下の一連の流れを再現する小さなリサーチ・パイプラインです。

1. 太陽光発電量の**分位点予測**（q10 / q50 / q90）
2. JEPX **エリアプライス東京**の分位点予測（30分値）
3. 予測価格を用いた**蓄電池（1 MW / 2 MWh）の裁定取引最適化**と3か月バックテスト

### データ（すべて公開データ）
| データ | ソース | 期間 |
|---|---|---|
| 太陽光発電実績・エリア需要 | 東京電力パワーグリッド「エリア需給実績」 | 2023-04 〜 2026-10（時間値） |
| スポット価格（エリアプライス東京） | JEPX スポット市場 CSV | 同上（30分値） |
| 気象予報（日射・直達・散乱・雲量・気温） | Open-Meteo Previous Runs API（**48時間前に発表された予報値**）、関東5地点平均 | 同上 |
| 気象実況（アブレーション専用） | Open-Meteo Archive（ERA5） | 同上 |

`python -m src.data.download` ですべて自動取得します。取得に失敗した場合は、エラーメッセージに手動ダウンロード先（`data/raw/` 配下の配置先）が表示されます。

### 手法
- **リーク防止**：全特徴量に「情報の最終時刻」を登録し、D-1 10:00 以前であることを自動検証。さらに、締切後のデータを書き換えても D 日の特徴量が変わらないことをテストで確認（ラグを1日にずらすと失敗することも確認済み）。
- **太陽光**：LightGBM 分位点回帰。特徴量は予報日射・雲量・気温、太陽位置と晴天日射（pvlib）、D-2 以前のラグ。設備容量の増加に対応するため、直近90日最大出力で正規化。
- **価格**：LightGBM 分位点回帰。特徴量はカレンダー（祝日・お盆・年末年始）、D-1/D-7 価格、D-2 需要、予報気温、**ステップ1のアウトオブサンプル太陽光予測**。
- **検証**：ウォークフォワード（拡張ウィンドウ・毎月再学習）。
- **蓄電池**：日次線形計画（cvxpy + HiGHS）、往復効率90%、SoC 10–90%。全戦略を**実績価格**で精算。

### 結果（実データ・アウトオブサンプル）
**太陽光（日中時間帯、2024-04〜2026-10、平均出力 5,676 MW）**

| モデル | MAE (MW) | 平均ピンボール損失 | 10–90% カバー率 |
|---|---|---|---|
| LightGBM 分位点 | **1,183** | **385** | 62.9% |
| パーシステンス (D-2) | 2,515 | 812 | 76.7% |
| 気候値 | 2,115 | 617 | 74.5% |
| 参考：実況気象を使用（リーク、上限値） | 678 | 223 | 64.5% |

→ 気候値比で MAE **−44%**、ピンボール損失 **−38%**。

**JEPX 東京エリアプライス（2024-10〜2026-10、平均 15.33 円/kWh）**

| モデル | MAE (円/kWh) | 平均ピンボール損失 | 10–90% カバー率 |
|---|---|---|---|
| LightGBM 分位点 | **2.13** | **0.741** | 58.6% |
| D-1 同時刻 | 2.57 | 0.933 | 75.4% |
| D-7 同時刻 | 3.14 | 1.101 | 75.6% |

→ D-7 比で MAE **−32%**、D-1 比で **−17%**。

**蓄電池バックテスト（2026-08〜2026-10、92日）**

| 戦略 | 収益（円） | オラクル比 |
|---|---|---|
| オラクル（完全予見） | 2,324,567 | 100% |
| **予測価格（q50）で最適化** | **1,554,370** | **66.9%**（差 33.1%） |
| ルール（10時充電・17時放電） | 1,094,574 | 47.1% |

詳細：[reports/results.md](reports/results.md)、図：[reports/figures/](reports/figures/)、ノートブック：[notebooks/demo.ipynb](notebooks/demo.ipynb)

### 限界
- **分位点が狭すぎる**：10–90% 区間のカバー率は目標80%に対し、太陽光 63%、価格 59%。コンフォーマル補正などによる再較正が必要。
- 価格モデルへの太陽光予測の寄与はわずか（MAE 2.153 → 2.134）。燃料価格・連系線制約・需要予測などが不足している。
- 気象予報は保守的に48時間前の値を使用。実運用では D-1 00Z 初期値が使えるため、さらに改善の余地がある。
- 蓄電池は価格受容者を仮定し、劣化コスト・インバランス・約定リスクは考慮していない。
- 気象は関東5地点平均。PV設置分布で重み付けすべき。

### 今後の展開
- **分位点を用いた確率的最適化**（シナリオ／CVaR制約付きLP）と、分位点の再較正
- **需給調整市場**（一次〜三次調整力）とスポットの同時最適化
- データ基盤を **BigQuery** に移行（生データ → dbt/SQL 特徴量 → 予測テーブル）し、予測を日次でスケジュール実行
- エリア別 PV 容量データ、需要予測、燃料価格の追加

### Claude Code の活用
本リポジトリは **Claude Code（AIエージェント）に自律的に構築させた**ものです。役割分担は以下の通りです。

| エージェントに委任 | 人間（筆者）が担当・確認 |
|---|---|
| データソースの調査・取得スクリプト（URL形式・文字コードの違い・欠損月の発見と対処） | 課題設定（D-1 10:00 締切、評価指標、ベースライン、蓄電池仕様）の決定 |
| 特徴量・ウォークフォワード・LP・図表・レポートの実装 | リーク防止ルールの妥当性確認（各データの公表タイミング） |
| pytest（リーク摂動テスト・制約テスト）と CI の作成 | 結果の妥当性チェック（「良すぎる結果」はまずリークを疑う） |
| 設計判断の記録（[DECISIONS.md](DECISIONS.md)） | 限界の整理と今後の方向性の判断 |

### 再現方法
```bash
pip install -r requirements.txt
make all          # download → features → train → backtest → figures → report → notebook
make test         # Windows: python run_all.py / python -m pytest
```
所要時間：ノートPCで約10分。

---

## English

### Goal
A small, end-to-end research pipeline for the Tokyo (TEPCO) area that uses **only information available at D-1 10:00 JST** (JEPX day-ahead gate closure):

1. Day-ahead **quantile forecast** of area solar generation (q10 / q50 / q90)
2. Quantile forecast of the **JEPX Tokyo area price** (30 min)
3. **Battery arbitrage** (1 MW / 2 MWh) optimised on forecast prices, with a 3-month backtest

### Data (all public)
| Data | Source | Period |
|---|---|---|
| Solar actuals (`太陽光発電実績`), area demand | TEPCO Power Grid area supply/demand actuals | 2023-04 → 2026-10 (hourly) |
| Spot price (`エリアプライス東京`) | JEPX spot market CSV | same (30 min) |
| Weather forecast (GHI, DNI, DHI, cloud cover, temperature) | Open-Meteo Previous Runs API (**value forecast 48 h ahead**), mean of 5 Kanto points | same |
| Observed weather (ablation only) | Open-Meteo Archive (ERA5) | same |

`python -m src.data.download` fetches everything; on failure it prints where to download the file manually and where to put it in `data/raw/`.

### Method
- **Leakage control**: every feature is registered with the latest time of the information it uses and checked against D-1 10:00. Perturbation tests scramble all data observed after the cut-off and assert that day-D features are identical. Mutation-checked: a 1-day solar lag makes the test fail.
- **Solar**: LightGBM quantile regression on forecast irradiance, cloud cover and temperature, sun position and clear-sky GHI (pvlib), and lags up to D-2. The target is normalised by the max output of the last 90 days, because installed PV keeps growing.
- **Price**: LightGBM quantile regression on calendar features (JP holidays, Obon, New Year), D-1/D-7 prices, D-2 demand, forecast temperature, and **out-of-sample solar forecasts from step 1**.
- **Validation**: walk-forward, expanding window, monthly refit.
- **Battery**: daily LP (cvxpy + HiGHS), 90 % round-trip efficiency, SoC 10–90 %. All strategies are settled at **real** prices.

### Results (real data, out-of-sample)
**Solar (daylight hours, 2024-04 → 2026-10, mean output 5,676 MW)**

| model | MAE (MW) | mean pinball | 10–90 % coverage |
|---|---|---|---|
| LightGBM quantile | **1,183** | **385** | 62.9 % |
| persistence (D-2) | 2,515 | 812 | 76.7 % |
| climatology | 2,115 | 617 | 74.5 % |
| ablation: observed weather (leak, upper bound) | 678 | 223 | 64.5 % |

→ vs climatology: MAE **−44 %**, pinball **−38 %**.

**JEPX Tokyo area price (2024-10 → 2026-10, mean 15.33 JPY/kWh)**

| model | MAE (JPY/kWh) | mean pinball | 10–90 % coverage |
|---|---|---|---|
| LightGBM quantile | **2.13** | **0.741** | 58.6 % |
| D-1 same slot | 2.57 | 0.933 | 75.4 % |
| D-7 same slot | 3.14 | 1.101 | 75.6 % |

→ vs D-7: MAE **−32 %**; vs D-1: **−17 %**.

**Battery backtest (2026-08 → 2026-10, 92 days)**

| strategy | revenue (JPY) | % of oracle |
|---|---|---|
| oracle (perfect foresight) | 2,324,567 | 100 % |
| **LP on forecast prices (q50)** | **1,554,370** | **66.9 %** (gap 33.1 %) |
| rule (charge 10:00 / discharge 17:00) | 1,094,574 | 47.1 % |

Full tables: [reports/results.md](reports/results.md) · figures: [reports/figures/](reports/figures/) · notebook: [notebooks/demo.ipynb](notebooks/demo.ipynb)

### Limitations
- **Quantile bands are too narrow**: 10–90 % coverage is 63 % (solar) and 59 % (price) against an 80 % target. They need recalibration, e.g. conformal.
- The solar forecast adds little to the price model (MAE 2.153 → 2.134). The price model lacks fuel prices, interconnector constraints and a demand forecast.
- The weather forecast is a conservative 48 h-ahead value; an operator could use the D-1 00Z run.
- The battery is a price-taker, with no degradation cost, imbalance or clearing risk.
- Weather is an unweighted mean of 5 points; it should be weighted by installed PV.

### Next steps
- **Stochastic optimisation on the quantiles** (scenario / CVaR LP) and quantile recalibration
- Co-optimisation with the **balancing market** (需給調整市場)
- Move the data layer to **BigQuery** (raw → SQL features → forecast tables) with daily scheduled runs
- Add regional PV capacity, a demand forecast and fuel prices

### How Claude Code was used
This repository was **built autonomously by Claude Code (AI agent)**:

| Delegated to the agent | Owned / checked by me |
|---|---|
| Source discovery and download scripts (URL formats, mixed encodings, missing months) | Problem framing: D-1 10:00 gate, metrics, baselines, battery spec |
| Features, walk-forward, LP, figures, report | Leakage rules: when each dataset is actually published |
| pytest (perturbation leak tests, constraint tests) and CI | Sanity checks on results ("too good" → look for a leak first) |
| Decision log ([DECISIONS.md](DECISIONS.md)) | Limitations and research direction |

### Reproduce
```bash
pip install -r requirements.txt
make all          # download → features → train → backtest → figures → report → notebook
make test         # on Windows: python run_all.py / python -m pytest
```
Runtime: about 10 minutes on a laptop.
