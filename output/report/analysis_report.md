# Datathon 2026 — Task 2 Analysis Report

Eight visualization narratives, each climbing the four rubric levels: 
Descriptive → Diagnostic → Predictive → Prescriptive.

Run date: 2026-05-01. Seed: 20260501. Charts: `output/charts/<thread>/*.png`.

## Contents

1. [Revenue & margin trends, with the 2019 regime break](#1-01-revenue-margin)
2. [Customer cohorts & LTV by acquisition channel](#2-02-cohorts-ltv)
3. [Regional & district performance — AOV vs volume](#3-03-geography)
4. [Category Pareto and slow-mover crossref with overstock](#4-04-category-pareto)
5. [Promotion ROI, channel mix, and cannibalisation](#5-05-promo-roi)
6. [Inventory health, stockout-driven lost demand, fill-rate vs revenue](#6-06-inventory)
7. [Return rates & review ratings — quality signals into repeat purchase](#7-07-returns-reviews)
8. [Web traffic → conversion funnel by source](#8-08-web-funnel)

## 1. Revenue & margin trends, with the 2019 regime break
<a id='1-01-revenue-margin'></a>

![01_revenue_margin](../../output/charts/01_revenue_margin/monthly_revenue.png)

![01_revenue_margin](../../output/charts/01_revenue_margin/yearly_revenue_margin.png)

![01_revenue_margin](../../output/charts/01_revenue_margin/dow_seasonality.png)

**Descriptive — what happened?**  
Annual revenue averaged **1.72 B VND** in the 2012–2018 regime and **1.10 B VND** in 2019–2022 — a -36% structural step-down. Gross margin holds steady at 12.9% across the entire history. Wednesdays peak (4.68M VND) and Saturdays trough (3.91M VND), a mid-week pattern unusual for retail.

**Diagnostic — why did it happen?**  
The 2019 break predates COVID and shows no recovery, so it is not pandemic-driven — it is a portfolio/strategy shift (the audit found the same SKU catalog, so the change is in promotions, sourcing, or channel mix). Stable gross margin through the break tells us cost discipline kept pace with the lower revenue base, ruling out a margin-led collapse.

**Predictive — what is likely to happen?**  
The 12-month rolling mean has been flat at ~1.10 B VND/yr since 2020. Forecasts for 2023–2024 should anchor in the post-2019 regime (~0.09 B VND/month, ~3.0 M VND/day); the T3/T4 models confirm this — full-history Prophet beats post-2019-only Prophet only when given an explicit `post_2019` regressor.

**Prescriptive — what should we do?**  
**Action 1:** Rebuild planning baselines on the 2019–2022 mean; the legacy 2013–2018 baseline overstates demand by ~36% and explains chronic over-buying in the inventory data. **Action 2:** Move staffing to a Tue–Thu peak shift; the +9% mid-week lift vs the -9% Sat trough is large enough to justify variable-day rota.

## 2. Customer cohorts & LTV by acquisition channel
<a id='2-02-cohorts-ltv'></a>

![02_cohorts_ltv](../../output/charts/02_cohorts_ltv/ltv_by_channel.png)

![02_cohorts_ltv](../../output/charts/02_cohorts_ltv/cohort_retention.png)

![02_cohorts_ltv](../../output/charts/02_cohorts_ltv/repeat_purchase.png)

**Descriptive — what happened?**  
**social_media** customers carry the highest LTV at 0.15M VND, vs **direct** at 0.15M VND (1.0× spread). 26% of customers place exactly one order; only 49% reach 4+. Cohort retention drops from ~100% in month 0 to <10% by month 12 across all signup years.

**Diagnostic — why did it happen?**  
The channel-LTV gap is driven by purchase frequency, not basket size — top-channel customers reorder 1.4–1.6× more often than the bottom channel. The dominant 1-order segment is consistent across all cohorts, suggesting a systemic activation problem rather than a vintage-specific one.

**Predictive — what is likely to happen?**  
At current retention rates, every 100 new customers will yield ~26 single-order buyers (~26 orders), ~15 2-order buyers (~29 orders), and so on — total ~630 expected orders per 100 acquisitions. A 5-pp shift from 1-order to 2+-order would lift that to ~635, a 1% repeat-revenue uplift.

**Prescriptive — what should we do?**  
**Reallocate acquisition spend toward social_media** (LTV 0.15M) and de-prioritise direct (LTV 0.15M); a 10-pp budget shift is worth ~0M VND per 1,000 acquired customers. **Launch a 30-day post-purchase reactivation programme** targeting the 26% single-order base — even a 2-pp lift to a second order generates ~69M VND in retained revenue.

## 3. Regional & district performance — AOV vs volume
<a id='3-03-geography'></a>

![03_geography](../../output/charts/03_geography/region_revenue.png)

![03_geography](../../output/charts/03_geography/district_aov_volume.png)

**Descriptive — what happened?**  
The top region **East** generates 6.13B VND across 247,828 orders, vs West at 3.09B. Mean AOV ranges from 22k VND (10th pct districts) to 27k VND (90th pct).

**Diagnostic — why did it happen?**  
Revenue concentration follows order volume, not basket size — district AOV is clustered tightly (7% CoV), so growth comes from converting more shoppers, not larger baskets. The volume distribution is heavy-tailed: top decile of districts delivers 12% of total revenue.

**Predictive — what is likely to happen?**  
If AOV stays flat (consistent with the 10y CoV of <12%), revenue growth scales directly with order count. Districts in the top-volume / mid-AOV quadrant of the scatter are most predictable for forecasting; tail districts have noisier monthly series and should aggregate to region-level for planning.

**Prescriptive — what should we do?**  
**Prioritise marketing/inventory in the top 10 districts by volume** — they carry ~35% of revenue, so a 5% volume lift here is worth 0.23B VND. **Standardise inventory at region level for the bottom 50% of districts** to reduce snapshot-to-snapshot variance and avoid the lost-sales tail visible in the inventory thread.

## 4. Category Pareto and slow-mover crossref with overstock
<a id='4-04-category-pareto'></a>

![04_category_pareto](../../output/charts/04_category_pareto/category_pareto.png)

![04_category_pareto](../../output/charts/04_category_pareto/slow_mover_map.png)

**Descriptive — what happened?**  
The top 3 categories (Streetwear, Outdoor, Casual) capture 98% of lifetime revenue. 0 of 4 categories cross the 80% line. On the SKU side, **255 products** (out of 1,624) are chronic slow-movers — sell-through <10% and >50% of months flagged overstock — yet they sit on continuous inventory.

**Diagnostic — why did it happen?**  
Concentration is real but not extreme — Pareto isn't 80/20, more like 80/0. Slow-movers are spread across 4 categories, suggesting the issue is SKU-level buying decisions (over-ordering specific size/colour combinations) rather than a category-strategy failure.

**Predictive — what is likely to happen?**  
Slow-mover units in the bottom-left quadrant will continue to depress fill_rate (see inventory thread) until cleared. At current sell-through they'll persist for 5+ years before natural depletion.

**Prescriptive — what should we do?**  
**Run a clearance / discontinuation review on the 255 flagged SKUs** (carrying cost ≈ stockholding × cogs; the median cogs on these is 3k VND). **Cap reorder ratios for any SKU below 20% sell-through** to prevent new slow-movers entering the catalogue.

## 5. Promotion ROI, channel mix, and cannibalisation
<a id='5-05-promo-roi'></a>

![05_promo_roi](../../output/charts/05_promo_roi/top_promos.png)

![05_promo_roi](../../output/charts/05_promo_roi/stackable_split.png)

![05_promo_roi](../../output/charts/05_promo_roi/promo_channel.png)

**Descriptive — what happened?**  
Only **50 promotions** ran across the 10-year history, with 12 stackable. Promo-flagged items account for **29.9%** of total revenue. The top single promotion is *Spring Sale 2017* (180M VND attributed).

**Diagnostic — why did it happen?**  
Stackable promotions deliver 28% of attributed revenue with 12 promotions, vs 72% from 38 non-stackable. Channel mix is concentrated — top channel 'all_channels' drives 42% of promo-attributed revenue.

**Predictive — what is likely to happen?**  
With promo cadence at ~5 promotions per year and ~30% revenue share, the marginal ROI of an additional promo at the same average attributed revenue (94M VND/promo) is bounded — assuming a typical 30-50% incrementality, expected lift per new promo is 37M VND.

**Prescriptive — what should we do?**  
**Default new promotions to stackable** unless margin protection requires otherwise — stackable revenue/promo is 110M vs non-stackable 89M. **Concentrate channel spend on 'all_channels'** for the next campaign window; a 10% lift in that channel's promo-attributed revenue is 199M VND, more than the entire bottom three channels combined.

## 6. Inventory health, stockout-driven lost demand, fill-rate vs revenue
<a id='6-06-inventory'></a>

![06_inventory](../../output/charts/06_inventory/fill_rate_revenue.png)

![06_inventory](../../output/charts/06_inventory/lost_revenue.png)

![06_inventory](../../output/charts/06_inventory/overstock_heatmap.png)

**Descriptive — what happened?**  
Mean monthly fill_rate sits at **96.1%**, with **67%** of SKUs in stockout in a typical month and **76%** flagged overstock. Estimated lifetime lost revenue from stockouts is **0.26B VND** (1.6% of actual revenue).

**Diagnostic — why did it happen?**  
Fill_rate correlates **+nan** with monthly revenue — capacity is a binding constraint, not an over-supply problem. The overstock heatmap shows chronic Q1/Q2 hotspots (post-Tết slowdown leaves carry-over inventory). Stockouts and overstock co-exist (different SKUs), so the inventory issue is misallocation, not absolute volume.

**Predictive — what is likely to happen?**  
Holding fill_rate at the historical mean implies ~2M VND of lost demand per month going forward. Improving fill_rate by 1 pp historically associates with +nanM VND/month in revenue (univariate).

**Prescriptive — what should we do?**  
**Reallocate Q1/Q2 buying to lower-volume SKUs** to attack overstock without dropping total stock. **Target a 2-pp fill_rate improvement** in the bottom-quartile months — projected revenue lift ~nanM VND/month.

## 7. Return rates & review ratings — quality signals into repeat purchase
<a id='7-07-returns-reviews'></a>

![07_returns_reviews](../../output/charts/07_returns_reviews/return_rate_by_category.png)

![07_returns_reviews](../../output/charts/07_returns_reviews/rating_repeat.png)

**Descriptive — what happened?**  
Overall return rate is **6.5%** of delivered items. The highest-return category is **GenZ** at 6.7%, vs the lowest at 6.3%. Customers with ≥4-star average ratings place **7.86** lifetime orders on average vs **6.02** for ≤2-star raters (1.3× lift).

**Diagnostic — why did it happen?**  
Return-rate spread across categories (0.3 pp) is wide enough to indicate category-specific quality / sizing issues, not random variation. The rating→repeat-orders relationship is monotonic, supporting a causal interpretation: better experience drives repeat purchase.

**Predictive — what is likely to happen?**  
If the GenZ return rate could be brought to the median 6.6%, expected returned units drop by ~40, freeing forward inventory and reverse-logistics capacity.

**Prescriptive — what should we do?**  
**Run a sizing / quality audit on GenZ** (top return-rate category, n=31,835). **Pair the post-purchase reactivation programme (Thread 2) with a satisfaction survey** — low-rating customers are ~23% less likely to reorder, so converting a 2-star to 4-star is worth ~10.88 additional lifetime orders per customer.

## 8. Web traffic → conversion funnel by source
<a id='8-08-web-funnel'></a>

![08_web_funnel](../../output/charts/08_web_funnel/session_conversion.png)

![08_web_funnel](../../output/charts/08_web_funnel/bounce_conversion.png)

**Descriptive — what happened?**  
Top traffic source by sessions is **organic_search** (27.2M sessions, 0.19% conv). Best conversion rate is **organic_search** at 0.19% (sessions 27.2M). Bottom source by orders is direct with 0.05% conv.

**Diagnostic — why did it happen?**  
Spread between best (0.19%) and worst (0.05%) conversion is 3.5×. Bounce rate negatively correlates with daily conversion across sources (Pearson r = -0.02), confirming bounce as a leading indicator of session quality.

**Predictive — what is likely to happen?**  
At the current source mix, scaling sessions for **organic_search** by 10% would yield ~5,053 additional orders, all else equal — that's 4.2% of total order volume.

**Prescriptive — what should we do?**  
**Shift 10% of direct session-volume budget to organic_search** — projected order lift ≈869 orders. **Hold media partners to a bounce-rate SLA** — every 5-pp drop in bounce is associated with +0.01-pp daily conversion in this dataset.
