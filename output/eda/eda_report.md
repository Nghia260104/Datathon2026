# T1 EDA — Sales Daily Series

Run date: 2026-04-30
Script: `src/eda_sales.py`
Charts: `output/eda/01_overview.png` … `09_holiday_effect.png`
Tables: `yoy_growth.csv`, `monthly_revenue_pivot.csv`, `stationarity_tests.csv`, `exogenous_correlations.csv`, `holiday_window_means.csv`

## Series at a glance
- **Span**: 2012-07-04 → 2022-12-31, 3833 daily rows, **zero missing dates**.
- **Revenue**: mean 4.29M, median 3.65M, max 20.9M, min 0.28M. Heavy right tail.
- **COGS**: mean 3.70M, std 2.22M.
- **Gross margin %**: mean 13%, median 18%, but min −57% — **margin can go negative on heavy promo days**. Worth investigating in Task 2.

## Trend regimes (CRITICAL for forecasting)

Yearly revenue:

| Year | Revenue (B VND) | YoY % |
|------|-----------------|-------|
| 2012 (Jul–Dec) | 0.741 | — |
| 2013 | 1.657 | +123% |
| 2014 | 1.872 | +13% |
| 2015 | 1.890 | +1% |
| 2016 | 2.105 | +11% |
| 2017 | 1.911 | −9% |
| 2018 | 1.850 | −3% |
| **2019** | **1.137** | **−38.6%** |
| 2020 | 1.055 | −7% (COVID) |
| 2021 | 1.043 | −1% |
| 2022 | 1.170 | +12% |

**Two distinct regimes**: high (2013–2018, ≈1.7–2.1B) and low (2019–2022, ≈1.0–1.2B). The break is in 2019, **before** COVID — a structural shift, not a pandemic effect. **Forecasts for 2023–2024 must be anchored in the post-2019 regime, not the historical mean.** Models trained on the full series without regime weighting will overshoot.

## Stationarity

| Test | Stat | p | Verdict |
|------|-----:|--:|---------|
| ADF Revenue | −2.53 | 0.109 | non-stationary |
| KPSS Revenue (ct) | 0.376 | <0.01 | non-stationary |
| ADF week-diff | −13.67 | <1e-24 | stationary |
| ADF year-diff | −5.58 | 1.4e-6 | stationary |

Series is non-stationary in level but stationary after weekly OR yearly differencing — confirms strong weekly + yearly seasonality.

## Day-of-week pattern

Mean Revenue by DOW (millions VND):

| Mon | Tue | Wed | Thu | Fri | Sat | Sun |
|----:|----:|----:|----:|----:|----:|----:|
| 4.31 | 4.47 | **4.68** | 4.52 | 4.05 | **3.91** | 4.07 |

- **Mid-week peak (Wed), weekend trough (Sat).** Counter to typical retail; characteristic of mature e-commerce where workday browsing converts and weekends are leisure/offline.
- Wed/Sat ratio ≈ 1.20 — must be in the model.

## Holiday windows (Revenue / overall mean)

| Day-from-holiday | Tết | New Year (1/1) | 30/4 (Reunification) | 1/5 (Labour) | 2/9 (National) |
|-----------------:|----:|----:|----:|----:|----:|
| −7 | 0.68 | 0.58 | 1.59 | 1.55 | 0.86 |
| −3 | 0.76 | 1.37 | **1.93** | 2.19 | 1.91 |
| −1 | 0.68 | 1.07 | **2.93** | 2.50 | 1.68 |
| 0 | 0.77 | 0.89 | 2.50 | 2.34 | 0.69 |
| +1 | 0.86 | 0.44 | 2.34 | 1.95 | 0.58 |
| +3 | 0.78 | 0.37 | 1.62 | 0.74 | 0.66 |
| +7 | 0.76 | 0.46 | 1.06 | 1.06 | 0.77 |

Key takeaways:
- **30/4 + 1/5 combined window is the year's biggest spike**: ~3× normal Revenue around April 28–May 1. Five-day combined holiday in Vietnam.
- **2/9 (National Day) lead**: spike at −5 to −3 days (~1.9×), drops sharply day-of and after.
- **New Year (1/1)**: small lead spike (~1.37×), then the deepest post-holiday slump in the data (0.34× at +2).
- **Tết (Lunar New Year)**: **negative effect** — Revenue runs 60–85% of mean across the entire ±2-week window. Vietnamese consumers travel and shop offline during Tết; e-commerce dips. Recovers around +10 days.

These five holidays must enter the feature set as named regressors with lead/lag flags, not generic flags.

## Cross-correlations with exogenous series (raw, not lagged)

| Feature | Correlation with Revenue |
|--------|------------------------:|
| Daily order count | **0.936** |
| Web sessions | 0.321 |
| Web unique visitors | 0.319 |
| Web page views | 0.302 |
| Inventory sell-through (monthly) | 0.472 |
| Inventory fill rate (monthly) | −0.312 |
| Inventory stockout % (monthly) | 0.142 |
| Active promotions count | −0.095 |

- **Order count is essentially co-determined** with Revenue (0.94). Not usable as a real feature for the test window since orders only run through 2022, but it tells us Revenue ≈ AOV × order_count and AOV is relatively stable.
- **Web traffic** correlates positively but weakly — useful as a leading indicator within the train window, but not available for test dates.
- **Sell-through rate** correlates positively (more inventory turns → more revenue); fill rate negatively (overstock periods coincide with weak sales).
- **Active promotions count is essentially uncorrelated.** Surprising — but with only 49 promos over a decade, the count signal is sparse. Promo *type* and *category coverage* may matter more than count.

## Implications for T2 (feature engineering)

1. **Regime-aware features**: include `is_post_2019` flag; consider weighted training that emphasizes post-2019 data, OR train two-stage residual model on top of a regime-aware baseline.
2. **Day-of-week is mandatory** with mid-week peak captured.
3. **Five named holidays as separate regressors**, with lead window of 7 days (longer for 30/4–1/5) and lag window of 7 days (longer for Tết).
4. **Tết flag must be negative-effect**, not a generic spike.
5. **Inventory sell-through and fill rate** are useful monthly aggregates, but only train-period — for test, use seasonal-by-month averages from train.
6. **Promotions**: don't rely on raw count. Build features like `max_discount_today`, `has_percentage_promo_in_category_X`, `promo_active_days_into`.
7. **Differencing**: model in log1p space or forecast residuals after seasonal-naïve, given non-stationarity.
8. **Web traffic** is unavailable for test — useful only for train-period diagnostics, not as a forecast feature.

## Charts produced

| File | Content |
|------|---------|
| 01_overview.png | Daily Revenue / COGS / Margin% |
| 02_resampled.png | Weekly + Monthly + Yearly aggregates |
| 03_decomposition_yearly.png | STL with 365-day seasonality |
| 04_weekly_pattern.png | Boxplots by day-of-week |
| 05_monthly_heatmap.png | Year × Month revenue heatmap |
| 06_woy_avg.png | Week-of-year average with Tết / Black-Friday windows highlighted |
| 07_acf_pacf.png | ACF / PACF up to 60 lags |
| 08_yoy_overlay.png | Year-on-year overlay with 7-day MA |
| 09_holiday_effect.png | Normalized revenue around five named holidays |
