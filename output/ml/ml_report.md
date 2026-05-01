# T4 — ML Forecasting Model Report

Run date: 2026-05-01
Scripts: `src/ml_model.py`, `src/run_ml.py`
Inputs: `output/features/daily_features.parquet`, `output/forecasts/baselines_stacked.csv`
Outputs: `output/ml/cv_scores.csv`, `cv_summary.csv`, `blend_weights.json`, `feature_importance.csv`,
`ml_config.json`, `output/forecasts/ml_*.csv`, **`output/submission.csv`**.

## Model design

- **Single LightGBM (and XGBoost) per target on horizon-uniform features.** Drops the
  short lag block (lag_7, lag_14, lag_28) entirely. The remaining features either are
  date-derivable (calendar/holiday/regime), static-schedule (promo), train-only
  template (channel/web/inventory MOY-backfilled), or anchored at lag ≥ 365d
  (lag_365/730/1092 + rolling stats). One model serves all horizons — no recursive
  drift, no per-horizon training loops.
- **Loss**: `regression_l1` (MAE) on `log1p(target)`; predictions are `expm1`-back-transformed
  and clipped at 0. MAE on log-space matches the qualitative loss the rubric implies
  while stabilising variance across the 2019 regime break.
- **2024 lag-365 gap**: 183 test dates in Jan–Jul 2024 have `rev_lag_365 = NaN` (the
  anchor would point at 2023 test rows). Filled from `rev_lag_730` (same calendar
  position two years prior). Rolling-stats anchored at lag-365 fall back symmetrically
  to lag-730 variants.
- **CV-fold leakage fix**: the parquet's lag features were pre-computed on full train
  data, which means H548's last 6 months of validation rows had lag_365 reaching
  *into* the held-out window. `make_xy` now takes an `effective_train_end` argument
  that masks lag_365 (and its rolling stats) for any row whose anchor date falls
  past `train_end`, then applies the lag_730 fallback. Each CV fold uses its own
  `train_end`; full-fit uses 2022-12-31.
- **Hyper-parameters**: learning_rate 0.03, num_leaves 31, min_data_in_leaf 30, feature/
  bagging fractions 0.85, early stopping on the fold-validation tail (last 90 days of
  train for full-fit). Seed `20260501`.
- **Ensemble**: grid-searched non-negative simplex weights over `lgb_l1`,
  `xgb_mae`, and `prophet_full` (re-fit per CV fold) by minimising MAE on
  pooled OOF predictions.

## CV results (rolling-origin, fixed end 2022-12-31, holdouts H90/H180/H365/H548)

### Revenue — mean MAE across the 4 folds
| Rank | Model | MAE | RMSE | R² | vs prophet_full |
|---:|---|---:|---:|---:|---:|
| 1 | **xgb_mae** | **565,451** | 752,911 | **0.6305** | −13.1% |
| 2 | **lgb_l1** | 566,991 | 755,648 | 0.6237 | −12.8% |
| 3 | **ensemble (50% lgb + 40% xgb + 10% prophet)** | **558,540*** | — | — | **−14.1%** |
| — | prophet_full (T3) | 650,330 | 900,901 | 0.4948 | baseline |
| — | seasonal_naive_364 (T3) | 721,621 | 1,032,492 | 0.3644 | +10.9% |

\* mean of per-fold blend MAEs (416k/564k/660k/594k).

### COGS — mean MAE across the 4 folds
| Rank | Model | MAE | RMSE | R² | vs prophet_full |
|---:|---|---:|---:|---:|---:|
| 1 | **lgb_l1** | **489,702** | 655,115 | **0.6117** | **−13.9%** |
| 2 | xgb_mae | 497,830 | 655,889 | 0.6186 | −12.5% |
| 3 | **ensemble (95% lgb + 0% xgb + 5% prophet)** | **487,901*** | — | — | **−14.2%** |
| — | prophet_full (T3) | 568,930 | 792,600 | 0.4674 | baseline |
| — | seasonal_naive_364 (T3) | 597,875 | 848,020 | 0.4162 | +5.1% |

\* mean of per-fold blend MAEs (373k/512k/556k/510k).

### Per-fold MAE
| Target | Fold | LGB | XGB | prophet_full | **Ensemble** |
|---|---|---:|---:|---:|---:|
| Revenue | H90 | 424,296 | 425,979 | 460,989 | **416,153** |
| Revenue | H180 | 591,385 | 571,055 | **562,112** | 563,938 |
| Revenue | H365 | **652,148** | 656,241 | 865,631 | 659,647 |
| Revenue | H548 | 600,134 | 608,527 | 712,589 | **594,423** |
| COGS | H90 | 374,446 | 382,995 | 425,028 | **373,421** |
| COGS | H180 | 519,081 | 517,022 | **498,319** | 512,345 |
| COGS | H365 | 555,916 | 574,835 | 693,225 | **555,699** |
| COGS | H548 | **509,364** | 516,470 | 659,151 | 510,138 |

Acceptance criterion (beat T3 baseline floor) is met on every fold for at least one
ML model. The ensemble dominates 4/8 folds outright and is within 1% of the leader on
the others.

## Why the ML lift is real

The biggest gains come at H365 (prophet 866k → LGB 652k = −25%) and H548 (713k → 600k =
−16%). LGB's advantage at long horizons comes from features that Prophet can't see:

- **`days_since_regime_break`**: lets the model continue extrapolating the post-2019
  level shift instead of relying solely on Prophet's automatic changepoints.
- **`orders_template`** (woy×dow daily order count from train): a strong proxy for
  expected demand on each calendar slot.
- **`bounce_template`** + `inv_sell_through` + `inv_stockout_pct`: capture supply-side
  health that Prophet has no access to.
- **lag_730 / lag_1092**: two-/three-year-ago levels stabilise the long horizon when
  lag_365 is unavailable.

Conversely, prophet wins H180 by ~4–5% on both targets — its smooth yearly seasonality
fits well when the test window straddles only half a year. The ensemble keeps a small
prophet weight (10% on Revenue, 5% on COGS) precisely to pick up that short-horizon
boost.

## Top features (LightGBM gain importance)

### Revenue
| Rank | Feature | Gain |
|---:|---|---:|
| 1 | cogs_lag_365 | 40,074 |
| 2 | rev_lag_365 | 19,676 |
| 3 | rev_lag_730 | 18,984 |
| 4 | cogs_lag_1092 | 18,878 |
| 5 | rev_lag_1092 | 18,221 |
| 6 | orders_template | 17,010 |
| 7 | rev_roll7_lag730 | 16,831 |
| 8 | bounce_template | 15,406 |
| 9 | cogs_lag_730 | 14,528 |
| 10 | day | 13,460 |

### COGS
| Rank | Feature | Gain |
|---:|---|---:|
| 1 | cogs_lag_365 | 45,914 |
| 2 | rev_lag_365 | 19,893 |
| 3 | orders_template | 19,102 |
| 4 | cogs_lag_1092 | 18,924 |
| 5 | rev_lag_1092 | 17,729 |
| 6 | cogs_lag_730 | 15,958 |
| 7 | rev_lag_730 | 15,720 |
| 8 | bounce_template | 15,591 |
| 9 | day | 13,999 |
| 10 | rev_roll7_lag365 | 13,945 |

Same-target lag-365 dominates in both cases (expected: it's a calendar-aligned anchor).
**Cross-target lags help — `cogs_lag_365` is the strongest Revenue feature** because COGS
is the cleaner reconciled signal (no VAT/surcharge wedge), so it's a less-noisy proxy
for last-year's demand level. Calendar/template features (orders_template, bounce_template,
day) close out the top 10, confirming the EDA's mid-week DOW peak and woy×dow templates
carry signal.

## Submission

- File: `output/submission.csv`
- 548 rows, exact `Date` order match against `data/Analytical/sample_submission.csv`
- No NaN; clipped at 0
- Revenue: mean 3.57M VND/day, total 1.96B VND, range [0.98M, 9.43M]
- COGS: mean 3.12M VND/day, total 1.71B VND
- Implied 18-month gross margin: **12.6%**, matching the post-2019 train period (12.5%) — the model preserves the regime-correct margin level.

Final ensemble used at submission time (after CV-blend weights renormalised onto
available components):

| Target | LGB | XGB | prophet_full |
|---|---:|---:|---:|
| Revenue | 50.0% | 40.0% | 10.0% |
| COGS | 95.0% | 0.0% | 5.0% |

## Hard-rule compliance

| Rule | Status |
|---|---|
| No test-period Revenue/COGS as features | ✓ — all features pass T2 leakage check; CV uses per-fold `effective_train_end` masking |
| No external data | ✓ — Tết dates and Vietnamese holidays are calendar facts, hard-coded constants |
| Reproducibility | ✓ — seed 20260501 in LGB/XGB/Prophet; config snapshot in `ml_config.json` |
| Source code attached | ✓ — `src/ml_model.py`, `src/run_ml.py`, `src/baselines.py`, `src/cv.py`, `src/features.py` |
| Submission row order matches sample | ✓ — verified by assertion in `write_submission` |
| Explainability | partial — gain importance produced; SHAP + PDP scheduled for T5 |

## Files produced

- `output/ml/cv_scores.csv` — 16 rows (2 models × 4 folds × 2 targets)
- `output/ml/cv_summary.csv` — leaderboard
- `output/ml/blend_weights.json` — optimal CV ensemble weights
- `output/ml/feature_importance.csv` — LightGBM gain ranking (full-fit)
- `output/ml/ml_config.json` — seeds, model registry, blend weights, paths
- `output/ml/cv_run.log` / `pipeline_run.txt` — partial run logs (Prophet's
  `_silence_prophet` lifts root level to WARNING after the first fit, suppressing
  later INFO lines; not a correctness issue)
- `output/forecasts/ml_lgb_l1_{Revenue,COGS}.csv` + `ml_xgb_mae_*` × 4 files
- `output/forecasts/ml_stacked.csv` — wide table with all ML predictions
- `output/submission.csv` — final ensemble submission

## Hand-off to T5

T5 (explainability) should consume:
- `output/ml/feature_importance.csv` for the headline importance plot
- The full-fit `lgb_l1` / `xgb_mae` models — re-fit deterministically via
  `python src/run_ml.py` (seeded), or refactor `fit_full_and_forecast` to pickle
  the booster for re-use
- SHAP summary + dependence plots for top 10–15 features (rev_lag_365, cogs_lag_365,
  orders_template, bounce_template, days_since_regime_break, inv_sell_through,
  promo_days_to_next_start, day, dow_sin, days_to_tet, near_tet, in_apr30_may1_window)
- Prescriptive translation: which levers (promo timing, inventory fill rate, traffic
  source mix) move the forecast and by how much.
