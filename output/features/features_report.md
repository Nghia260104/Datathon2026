# T2 Feature Engineering — Report

Run date: 2026-04-30
Script: `src/features.py`
Output: `output/features/daily_features.parquet`, `feature_dictionary.csv`

## Shape

- **4,381 rows** spanning 2012-07-04 → 2024-07-01 (full forecast horizon)
- **86 columns** (84 features + 2 targets `Revenue`, `COGS`)
- 3,833 train rows (Revenue/COGS available), 548 test rows (targets NaN)

## Feature groups

### Calendar (date-derivable, all dates)
year, month, day, dow, doy, woy, quarter, is_weekend, is_month_start/end, is_quarter_start/end, sin/cos encodings for dow/month/doy.

### Vietnamese holidays (date-derivable, all dates)
- New Year (1/1) + lead/lag windows
- Reunification (30/4) + lead window
- Labour Day (1/5) + lag window
- Combined `in_apr30_may1_window` (the year's biggest spike, EDA confirmed)
- National Day (2/9) + lead window
- Tết: `days_to_tet`, pre/post window flags, `is_tet_day1`, `near_tet`. Tết day-1 dates 2012–2024 hard-coded as a static map (not external data — well-known calendar facts).

### Regime
`is_post_2019` (1 for ≥2019, captures the structural drop), `days_since_regime_break`.

### Lag features (from sales.csv)
- `rev_lag_{7,14,28,365,730,1092}` and corresponding COGS
- Rolling stats anchored at lag-365: `rev_roll{7,28,90,365}_lag365`, `rev_std28_lag365`
- Same rolling stats anchored at lag-730 as long-horizon fallback: `rev_roll{7,28,90}_lag730`

### Promotions (static schedule, all dates)
- Counts: `promo_n_active`, `promo_n_percentage`, `promo_n_fixed`, `promo_n_stackable`
- Magnitudes: `promo_max_pct_discount`, `promo_sum_fixed_discount`
- Indicators: `promo_any_active`
- Distance: `promo_days_to_next_start`, `promo_days_since_last_start`
- Note: promo schedule ends 2022-12-31, so test rows have `promo_n_active = 0`. This is intentional — model treats absence of promo as a real signal, no leakage.

### Inventory (monthly aggregates, train projection for test)
`inv_fill_rate`, `inv_stockout_pct`, `inv_sell_through`, `inv_overstock_pct` — joined by (year, month) for train; for test months, filled from train month-of-year means.

### Channel & traffic templates (train templates, applied to all dates)
- Device-type and order-source share by week-of-year (`share_device_*`, `share_src_*`)
- Daily order count template by (woy, dow): `orders_template`
- Web traffic template by (woy, dow): `sessions_template`, `uv_template`, `bounce_template`

## Leakage verification (passed)

| Check | Value | Verdict |
|------|------:|---------|
| Test Revenue non-null count | 0 | ✓ |
| Test COGS non-null count | 0 | ✓ |
| Test `promo_n_active` max | 0 | ✓ (schedule ends 2022) |
| Test inventory nulls (any column) | 0 | ✓ (MOY backfill) |
| Test `rev_lag_730` nulls | 0 | ✓ |
| Test 2023 `rev_lag_365` nulls | 0 | ✓ |
| Test 2024 `rev_lag_365` nulls | **183** | known — see below |

## Known-NaN region: 2024 lag-365

For test dates 2024-01-01 → 2024-07-01 (183 days), `rev_lag_365` would point at 2023-01-01 → 2023-07-01 — which we don't have. **Resolution**: forecasting models will either
1. use `rev_lag_730` (always available) as the primary anchor, or
2. iteratively fill 2023 predictions back into the lag-365 column for 2024 rows after a first pass, or
3. use seasonal-naïve fill (`rev_lag_730` × `rev_roll7_lag365 / rev_roll7_lag730` ratio) as a soft forward-projection.

Choice will be made per-model in T3/T4. The downstream pipeline must explicitly handle this — confirmed by the leakage check.

## Train-period NaN tail (expected)

Lag features have NaNs at the start of the train period — `rev_lag_1092` has 1,092 NaN rows, etc. Training rows will start from the first complete row (~2015-07 if using lag_1092, ~2014-07 if using lag_730). Model code will mask early rows.

## Next

Hand off to T3 — baseline forecasting models — using `output/features/daily_features.parquet` as the canonical feature table.
