# T0 Sanity Audit — Findings

Run date: 2026-04-30
Script: `src/audit.py`
Outputs in this folder: `date_ranges.csv`, `null_summary.csv`, `pk_check.csv`, `fk_check.csv`, `constraint_checks.csv`, `cardinality_check.csv`, `order_status_distribution.csv`, `sales_reconcile.csv`, `test_window_classification.csv`.

## Headline

- **Every data table is fully within the train window (≤ 2022-12-31).** Only `sample_submission.csv` covers the test window. No table can leak future Revenue/COGS into features — but conversely, no transactional/operational table provides contemporaneous test-period exogenous signal.
- **All PKs unique. All FKs intact (zero orphans).** All stated constraints hold.
- **Sales reconciliation reveals a known markup structure.** `sales.COGS` matches order_items exactly; `sales.Revenue` exceeds `sum(qty * unit_price - discount)` by a quantized 0% / ~10% / ~20% per day from 2013 onward — consistent with category-level VAT or surcharge applied at the order level. Not relevant for direct Revenue forecasting (we forecast Revenue as-is).

## Test-window leakage classification

| Table | Max date | Classification |
|-------|----------|----------------|
| sales | 2022-12-31 | train-only |
| customers | 2022-12-31 | train-only |
| promotions | end_date 2022-12-31 | train-only |
| inventory | 2022-12-31 | train-only |
| web_traffic | 2022-12-31 | train-only |
| orders | 2022-12-31 | train-only |
| shipments | 2022-12-31 | train-only |
| returns | 2022-12-31 | train-only |
| reviews | 2022-12-31 | train-only |

**Implication for Task 3 features**: Every exogenous feature for test rows must be either (a) derivable from the date itself (calendar, holiday flags, static promotion schedule), or (b) a projection/aggregate computed solely from train-window data (e.g. seasonal indices, weekday averages, lag features). No 2023+ exogenous data exists.

## PK uniqueness

All clean.

| Table | PK | Duplicates |
|-------|----|------------|
| orders | order_id | 0 |
| customers | customer_id | 0 |
| geography | zip | 0 |
| products | product_id | 0 |
| promotions | promo_id | 0 |
| returns | return_id | 0 |
| reviews | review_id | 0 |
| payments | order_id | 0 |
| shipments | order_id | 0 |
| inventory | (snapshot_date, product_id) | 0 |
| sales | Date | 0 |

## FK validity

Zero orphans across every checked relationship — full referential integrity.

## Constraint checks

| Check | Violations | Rows | OK |
|-------|------------|------|-----|
| `products.cogs < price` | 0 | 2,412 | ✅ |
| shipments only for shipped/delivered/returned | 0 | 566,067 | ✅ |
| promo discount formula (single-promo items) | 0 | 276,110 | ✅ |

## Cardinality

| Relation | Expected | with 0 | with 1 | with many |
|----------|----------|--------|--------|-----------|
| orders↔payments | 1:1 | 0 | 646,945 | 0 ✅ |
| orders↔shipments | 1:0 or 1:1 (shipped/delivered/returned) | 80,878 | 566,067 | 0 ✅ |
| orders↔returns | 1:0 or 1:many (returned) | 610,883 | 32,261 | 3,801 ✅ |
| orders↔reviews | 1:0 or 1:many (delivered, ~20%) | 535,576 | 109,190 | 2,179 ✅ |

Reviews coverage ≈ (109190+2179)/516716 = **21.6% of delivered orders**, consistent with the spec.

## Order status distribution

| Status | Count |
|--------|------:|
| delivered | 516,716 |
| cancelled | 59,462 |
| returned | 36,142 |
| shipped | 13,773 |
| paid | 13,577 |
| created | 7,275 |

Note: 564 orders have a status implying shipment (shipped/delivered/returned) but no shipments row. Forward constraint still holds (every shipment row maps to a valid status); reverse is not asserted.

## Nulls (high-null columns only)

| Table | Column | Null % | Note |
|-------|--------|------:|------|
| order_items | promo_id_2 | 99.97% | Expected — secondary promo is rare |
| promotions | applicable_category | 80.00% | Expected — null = applies to all categories |
| order_items | promo_id | 61.34% | Expected — most line items have no promo |

All other columns are 0% null.

## Sales reconciliation

Aggregated `order_items` to daily Revenue and COGS using `orders.order_date` and `products.cogs`, compared to `sales.csv`.

- **COGS**: matches to floating-point precision (max 1e-6% error). Daily COGS is exactly `sum(quantity × products.cogs)`.
- **Revenue**: 50%+ of days match exactly; remainder cluster near +10% or +20%. Distribution after adding shipping_fee:

| Bucket of % error | Days |
|-------------------|------|
| 0% (≤0.5%) | 2,156 |
| 0.5–5% | 390 |
| 5–10% | 376 |
| 10–15% | 271 |
| 15–20% | 640 |

2012 (partial year) is 0% always; markup begins in 2013 and behaves consistently at ~5.5% mean across all subsequent years. Pattern is too clean to be noise — most likely a category-level VAT or service charge applied above the line-item discount calculation.

**Forecasting decision**: Revenue is the target column; forecast it directly. Do NOT attempt to reconstruct Revenue from order_items aggregation — there is a structural gap we cannot recreate at test time.

## Decisions feeding T1+

1. Use `sales.csv` Revenue/COGS as ground truth — forecast Revenue/COGS directly.
2. All exogenous features for test dates must derive from train-window data only (seasonal projections, static schedules, calendar).
3. `promotions.csv` schedule is fully static; safe to use start/end dates as exogenous regressors at any horizon.
4. Inventory monthly aggregates exist only through 2022-12-31 — for test dates, project via seasonal-by-month historical means.
5. Web traffic likewise train-only — for test dates, project via day-of-week × week-of-year template.
6. Customer/order/review data is train-only — usable to construct stable channel-mix templates by week-of-year.
7. Reviews coverage ~20% of delivered orders matches spec; no need to special-case missingness.
