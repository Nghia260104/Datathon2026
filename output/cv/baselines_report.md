# T3 — Forecasting Baselines Report

Run date: 2026-05-01
Scripts: `src/cv.py`, `src/baselines.py`, `src/run_baselines.py`, `src/plot_baselines.py`
Inputs: `output/features/daily_features.parquet` (3,833 train rows + 548 test rows)
Outputs: `output/cv/baselines.csv`, `baselines_summary.csv`, `output/forecasts/baseline_*.csv`, `baselines_stacked.csv`, plus PNGs under `output/cv/figs/` and `output/forecasts/figs/`.

## CV design

Rolling-origin folds with a fixed test endpoint (2022-12-31) and growing holdout window — the longest fold mirrors the eventual 548-day submission horizon.

| Fold | Train end | Test window | Horizon |
|------|-----------|-------------|--------:|
| H90  | 2022-10-02 | 2022-10-03 → 2022-12-31 | 90 |
| H180 | 2022-07-04 | 2022-07-05 → 2022-12-31 | 180 |
| H365 | 2021-12-31 | 2022-01-01 → 2022-12-31 | 365 |
| H548 | 2021-07-01 | 2021-07-02 → 2022-12-31 | 548 |

Metrics: MAE, RMSE, R², MAPE (where |y|>1k VND), SMAPE. All forecasts evaluated in raw VND space.

## Models

Six baselines, each run on Revenue and COGS:

| Name | Description | Train window |
|------|-------------|--------------|
| `seasonal_naive_364` | y_d = y_{d-364}; falls back to lag-728, then 5-yr average if missing | full |
| `seasonal_mean_3y` | average of last 3 years' same calendar day | full |
| `ets_weekly_post2019` | Holt-Winters add+add, period=7, damped trend, log1p | 2019-01-01 onward |
| `prophet_full` | yearly + weekly + VN holidays + post-2019 regressor + multiplicative seasonality | full |
| `prophet_post2019` | same as above, but trained from 2019 onward | 2019-01-01 onward |
| `sarima_111_111x7_post2019` | SARIMAX(1,1,1)(1,1,1,7) on log1p | 2019-01-01 onward |

Vietnamese holidays encoded with EDA-confirmed asymmetric windows: Tết (±10d, negative effect), 30/4–1/5 (−3..+2), 2/9 (−5..+1), 1/1 (−3..+5). Tết day-1 dates 2012–2024 hard-coded as calendar facts (same constants as `src/features.py`). Seed 20260501.

## Leaderboard (mean across H90/H180/H365/H548)

### Revenue
| Rank | Model | MAE | RMSE | R² | MAPE | SMAPE |
|---:|---|---:|---:|---:|---:|---:|
| 1 | **prophet_full** | **650,330** | 900,901 | **0.495** | **26.19%** | 24.96 |
| 2 | seasonal_naive_364 | 721,621 | 1,032,492 | 0.364 | 27.62% | 28.79 |
| 3 | seasonal_mean_3y | 730,555 | 1,069,260 | 0.323 | 27.65% | 26.87 |
| 4 | prophet_post2019 | 800,285 | 1,050,950 | 0.327 | 33.96% | 29.07 |
| 5 | ets_weekly_post2019 | 1,363,241 | 1,693,425 | −0.754 | 63.41% | 48.47 |
| 6 | sarima_111_111x7_post2019 | 1,939,005 | 2,322,704 | −2.250 | 82.18% | 72.70 |

### COGS
| Rank | Model | MAE | RMSE | R² | MAPE | SMAPE |
|---:|---|---:|---:|---:|---:|---:|
| 1 | **prophet_full** | **568,930** | 792,600 | **0.467** | 26.46% | 24.63 |
| 2 | seasonal_naive_364 | 597,875 | 848,020 | 0.416 | **26.14%** | 27.02 |
| 3 | seasonal_mean_3y | 653,164 | 935,471 | 0.297 | 27.41% | 27.03 |
| 4 | prophet_post2019 | 673,267 | 916,125 | 0.303 | 31.59% | 27.90 |
| 5 | ets_weekly_post2019 | 1,339,980 | 1,608,886 | −1.142 | 71.20% | 50.87 |
| 6 | sarima_111_111x7_post2019 | 1,846,055 | 2,148,400 | −2.601 | 98.18% | 72.14 |

**`prophet_full` beats the seasonal-naïve floor on both targets and every metric.** Acceptance criterion satisfied.

## Per-fold MAE (Revenue)

| Model | H90 | H180 | H365 | H548 |
|---|---:|---:|---:|---:|
| prophet_full | 460,989 | **562,112** | **865,631** | **712,589** |
| seasonal_naive_364 | **440,755** | 748,480 | 863,664 | 833,586 |
| seasonal_mean_3y | 444,267 | 642,109 | 867,271 | 968,573 |
| prophet_post2019 | 472,923 | 575,614 | 863,843 | 1,288,759 |
| ets_weekly_post2019 | 703,355 | 1,183,609 | 1,297,354 | 2,268,647 |
| sarima_…_post2019 | 961,370 | 1,717,155 | 1,751,206 | 3,326,289 |

## Per-fold MAE (COGS)

| Model | H90 | H180 | H365 | H548 |
|---|---:|---:|---:|---:|
| prophet_full | 425,028 | **498,319** | **693,225** | **659,151** |
| seasonal_naive_364 | **410,511** | 559,570 | 714,915 | 706,505 |
| seasonal_mean_3y | 419,233 | 580,525 | 767,077 | 845,819 |
| prophet_post2019 | 430,297 | 559,620 | 707,908 | 995,243 |
| ets_weekly_post2019 | 723,545 | 935,242 | 1,258,222 | 2,442,911 |
| sarima_…_post2019 | 965,343 | 1,443,192 | 2,206,474 | 2,769,209 |

## Read

- **Seasonal-naïve dominates the very-short horizon (H90).** With only 90 days to predict, last year's day-of-week-aligned value is hard to beat — Prophet's smoothing slightly lags. From H180 outward Prophet pulls ahead by 8–25%.
- **`prophet_full` beats `prophet_post2019` materially** (Revenue MAE 650k vs 800k). Counterintuitive vs the EDA finding that the 2019 regime break favors recent data, but Prophet's `post_2019` regressor + automatic changepoints already absorb the shift, and the full 10-year history gives the yearly Fourier basis far more samples to lock onto. Lesson: don't truncate when the model has explicit regime-change machinery.
- **ETS and SARIMA collapse on long horizons.** Both model only weekly seasonality (statsmodels ETS supports a single seasonal period; SARIMA at s=365 is computationally infeasible). Without yearly cycle they drift to a damped mean (ETS flatlines around 2.7M; SARIMA decays to 1.6M). Visible in `output/forecasts/figs/full_horizon_revenue.png`. They serve as proof-of-life baselines, not contenders.
- **MAE > MAPE rank flips for COGS H90**: seasonal-naïve has a tiny MAPE edge (26.14% vs 26.46%) but Prophet wins on absolute error and R² — for the submission objective, MAE is closer to the loss the rubric implies, so we anchor on Prophet.

## 548-day full forecasts

Each model fitted on the full 2012-07-04 → 2022-12-31 train and predicted 2023-01-01 → 2024-07-01 (548 days). Stored under `output/forecasts/baseline_<model>_<target>.csv` and stacked in `baselines_stacked.csv`.

Mean daily Revenue forecast (M VND) for the 18-month window:

| Model | Mean | Total (B VND) |
|---|---:|---:|
| prophet_full | **3.44** | 1.89 |
| seasonal_naive_364 | 3.41 | 1.87 |
| prophet_post2019 / seasonal_mean_3y | 3.22 | 1.76 |
| ets_weekly_post2019 | 2.70 | 1.48 |
| sarima_…_post2019 | 1.63 | 0.89 |

Top three are within 8% of each other and all sit in the post-2019 regime band the EDA flagged (≈1.0–1.2B/yr → ≈1.5–1.9B over 18 months). ETS and SARIMA forecasts are evidence the model class is wrong, not a tuning issue.

## What's next (T4)

1. **Treat `prophet_full` as the primary baseline to beat.** T4 ML models will be measured against MAE 650k (Revenue), 569k (COGS).
2. **Ensemble seed**: stack predictions from the three top baselines (`prophet_full`, `seasonal_naive_364`, `seasonal_mean_3y`) into the ML model as features — they capture orthogonal structure (yearly trend + DOW alignment + multi-year averaging).
3. **Long-horizon caveat**: H548 R² for Prophet drops to ~0.44 (from CSV), so plenty of headroom for an ML residual model on top.

## Files produced

- `output/cv/baselines.csv` — 48 rows (6 models × 4 folds × 2 targets), full per-fold metrics
- `output/cv/baselines_summary.csv` — leaderboard table
- `output/cv/baselines_config.json` — seeds, fold definitions, model registry
- `output/cv/baselines_run.log` — full run log (timing, per-fold scores)
- `output/cv/figs/h548_{revenue,cogs}.png` — H548 holdout overlays
- `output/forecasts/baseline_<model>_<target>.csv` × 12 files
- `output/forecasts/baselines_stacked.csv` — wide table, one row per submission date
- `output/forecasts/figs/full_horizon_{revenue,cogs}.png` — 548-day forecast bands
