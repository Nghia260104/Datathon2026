"""T2 — Feature engineering for Revenue / COGS forecasting.

Builds a daily feature table over 2012-07-04 → 2024-07-01 with:
  - calendar features (dow, month, week, is_weekend, etc.)
  - Vietnamese holiday features (Tết, 30/4, 1/5, 2/9, 1/1) with named lead/lag windows
  - lag features from sales.csv (lag_365, lag_730, lag_1092)
  - rolling stats anchored at lag-365 (so available for all test dates in 2023)
  - active-promotion features from promotions.csv (static schedule)
  - inventory monthly aggregates joined by year+month (train-only; for test months,
    seasonal projections by month-of-year)
  - regime flags (post-2019)

Leakage rules:
  - No exogenous data after 2022-12-31 enters test rows except via:
      * date-derivable info (calendar, holidays)
      * static promotion schedule (from promotions.csv)
      * lag features anchored in sales.csv at offsets >= 365 days
      * train-period seasonal averages for inventory metrics.
  - Verified by leakage_check() at the end.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "output" / "features"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_END = pd.Timestamp("2022-12-31")
TEST_START = pd.Timestamp("2023-01-01")
TEST_END = pd.Timestamp("2024-07-01")
INDEX_START = pd.Timestamp("2012-07-04")

# Lunar New Year (Tết) day-1 dates 2012–2024 — fixed calendar facts, not external data.
TET_DAY1 = {
    2012: "2012-01-23", 2013: "2013-02-10", 2014: "2014-01-31", 2015: "2015-02-19",
    2016: "2016-02-08", 2017: "2017-01-28", 2018: "2018-02-16", 2019: "2019-02-05",
    2020: "2020-01-25", 2021: "2021-02-12", 2022: "2022-02-01", 2023: "2023-01-22",
    2024: "2024-02-10",
}


def build_index() -> pd.DataFrame:
    idx = pd.date_range(INDEX_START, TEST_END, freq="D")
    return pd.DataFrame({"Date": idx})


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    d = df["Date"]
    df["year"] = d.dt.year
    df["month"] = d.dt.month
    df["day"] = d.dt.day
    df["dow"] = d.dt.dayofweek  # Mon=0
    df["doy"] = d.dt.dayofyear
    df["woy"] = d.dt.isocalendar().week.astype(int)
    df["quarter"] = d.dt.quarter
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["is_month_start"] = d.dt.is_month_start.astype(int)
    df["is_month_end"] = d.dt.is_month_end.astype(int)
    df["is_quarter_start"] = d.dt.is_quarter_start.astype(int)
    df["is_quarter_end"] = d.dt.is_quarter_end.astype(int)
    # Cyclical encodings
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["doy_sin"] = np.sin(2 * np.pi * df["doy"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["doy"] / 365.25)
    return df


def add_holidays(df: pd.DataFrame) -> pd.DataFrame:
    d = df["Date"]
    # New Year (1/1)
    df["is_new_year"] = ((d.dt.month == 1) & (d.dt.day == 1)).astype(int)
    df["near_new_year_lead"] = ((d.dt.month == 12) & (d.dt.day >= 28)).astype(int)
    df["near_new_year_lag"] = ((d.dt.month == 1) & (d.dt.day <= 5)).astype(int)
    # Reunification 30/4
    df["is_reunification"] = ((d.dt.month == 4) & (d.dt.day == 30)).astype(int)
    df["near_reunification_lead"] = ((d.dt.month == 4) & (d.dt.day >= 23)).astype(int)
    # Labour 1/5
    df["is_labour"] = ((d.dt.month == 5) & (d.dt.day == 1)).astype(int)
    df["near_labour_lag"] = ((d.dt.month == 5) & (d.dt.day <= 7)).astype(int)
    # Combined 30/4–1/5 spike window (the year's biggest)
    is_in = (((d.dt.month == 4) & (d.dt.day >= 26)) |
             ((d.dt.month == 5) & (d.dt.day <= 3)))
    df["in_apr30_may1_window"] = is_in.astype(int)
    # National 2/9
    df["is_national"] = ((d.dt.month == 9) & (d.dt.day == 2)).astype(int)
    df["near_national_lead"] = ((d.dt.month == 8) & (d.dt.day >= 26)).astype(int) | \
                               ((d.dt.month == 9) & (d.dt.day <= 2)).astype(int)
    # Tết — variable date per year
    tet_dates = {y: pd.Timestamp(s) for y, s in TET_DAY1.items()}
    days_to_tet = []
    for dt in d:
        y = dt.year
        anchor = tet_dates.get(y)
        if anchor is None:
            days_to_tet.append(np.nan)
            continue
        diff = (dt - anchor).days
        # Use the anchor for the *current* Tết year window. If we're past mid-year,
        # the next Tết is more relevant for lead window.
        if diff > 200 and (y + 1) in tet_dates:
            diff = (dt - tet_dates[y + 1]).days
        days_to_tet.append(diff)
    df["days_to_tet"] = pd.Series(days_to_tet, index=df.index).astype("float32")
    df["in_tet_window_pre"] = ((df["days_to_tet"] >= -14) & (df["days_to_tet"] <= -1)).astype(int)
    df["in_tet_window_post"] = ((df["days_to_tet"] >= 0) & (df["days_to_tet"] <= 7)).astype(int)
    df["is_tet_day1"] = (df["days_to_tet"] == 0).astype(int)
    df["near_tet"] = ((df["days_to_tet"] >= -14) & (df["days_to_tet"] <= 14)).astype(int)
    return df


def add_regime(df: pd.DataFrame) -> pd.DataFrame:
    df["is_post_2019"] = (df["Date"].dt.year >= 2019).astype(int)
    # Days since 2019-01-01 (negative for pre-regime)
    df["days_since_regime_break"] = (df["Date"] - pd.Timestamp("2019-01-01")).dt.days
    return df


def add_lag_features(df: pd.DataFrame, sales: pd.DataFrame) -> pd.DataFrame:
    """Lag features anchored in sales.csv. For dates beyond train end, lag_365
    will be NaN once we run out of train values; lag_730 covers most of test."""
    s = sales.set_index("Date")["Revenue"].astype(float)
    c = sales.set_index("Date")["COGS"].astype(float)

    def lag(series: pd.Series, days: int) -> pd.Series:
        return df["Date"].map(lambda d: series.get(d - pd.Timedelta(days=days), np.nan))

    for k in (7, 14, 28, 365, 730, 1092):
        df[f"rev_lag_{k}"] = lag(s, k)
        df[f"cogs_lag_{k}"] = lag(c, k)

    # Rolling stats anchored at lag 365 (so available for all 2023 test dates;
    # for 2024 they'll be NaN in part of the test window, which we'll handle
    # downstream by falling back to lag-730 or seasonal mean).
    s_idx = s.copy()
    rolling7 = s_idx.rolling(7, min_periods=1).mean()
    rolling28 = s_idx.rolling(28, min_periods=1).mean()
    rolling90 = s_idx.rolling(90, min_periods=1).mean()
    rolling365 = s_idx.rolling(365, min_periods=1).mean()
    std28 = s_idx.rolling(28, min_periods=2).std()

    df["rev_roll7_lag365"] = df["Date"].map(
        lambda d: rolling7.get(d - pd.Timedelta(days=365), np.nan))
    df["rev_roll28_lag365"] = df["Date"].map(
        lambda d: rolling28.get(d - pd.Timedelta(days=365), np.nan))
    df["rev_roll90_lag365"] = df["Date"].map(
        lambda d: rolling90.get(d - pd.Timedelta(days=365), np.nan))
    df["rev_roll365_lag365"] = df["Date"].map(
        lambda d: rolling365.get(d - pd.Timedelta(days=365), np.nan))
    df["rev_std28_lag365"] = df["Date"].map(
        lambda d: std28.get(d - pd.Timedelta(days=365), np.nan))

    # Same approach at lag-730 (always available for test rows).
    df["rev_roll7_lag730"] = df["Date"].map(
        lambda d: rolling7.get(d - pd.Timedelta(days=730), np.nan))
    df["rev_roll28_lag730"] = df["Date"].map(
        lambda d: rolling28.get(d - pd.Timedelta(days=730), np.nan))
    df["rev_roll90_lag730"] = df["Date"].map(
        lambda d: rolling90.get(d - pd.Timedelta(days=730), np.nan))
    return df


def add_promo_features(df: pd.DataFrame) -> pd.DataFrame:
    """Static promotion schedule from promotions.csv. Note: schedule ends 2022-12-31,
    so for test dates these features will be 0 (no scheduled promos in test window).
    That's intentional — no leakage, and the model learns absence as a signal."""
    promos = pd.read_csv(DATA / "Master" / "promotions.csv")
    promos["start_date"] = pd.to_datetime(promos["start_date"])
    promos["end_date"] = pd.to_datetime(promos["end_date"])
    pct = promos["promo_type"] == "percentage"
    fixed = promos["promo_type"] == "fixed"

    def active_for(date: pd.Timestamp, mask: pd.Series | None = None) -> pd.DataFrame:
        sel = (promos["start_date"] <= date) & (promos["end_date"] >= date)
        if mask is not None:
            sel = sel & mask
        return promos[sel]

    n_active = []
    n_pct = []
    n_fixed = []
    max_disc_pct = []
    sum_disc_fixed = []
    n_stack = []
    for d in df["Date"]:
        active = active_for(d)
        n_active.append(len(active))
        a_pct = active[active["promo_type"] == "percentage"]
        a_fix = active[active["promo_type"] == "fixed"]
        n_pct.append(len(a_pct))
        n_fixed.append(len(a_fix))
        max_disc_pct.append(a_pct["discount_value"].max() if len(a_pct) else 0.0)
        sum_disc_fixed.append(a_fix["discount_value"].sum() if len(a_fix) else 0.0)
        n_stack.append(int(active["stackable_flag"].sum()) if len(active) else 0)
    df["promo_n_active"] = n_active
    df["promo_n_percentage"] = n_pct
    df["promo_n_fixed"] = n_fixed
    df["promo_max_pct_discount"] = max_disc_pct
    df["promo_sum_fixed_discount"] = sum_disc_fixed
    df["promo_n_stackable"] = n_stack
    df["promo_any_active"] = (df["promo_n_active"] > 0).astype(int)

    # Lead/lag flags relative to next/prev promo start — useful even if test has none.
    starts = sorted(promos["start_date"].tolist())
    days_to_next = []
    days_since_last = []
    for d in df["Date"]:
        nxt = next((s for s in starts if s >= d), None)
        prv = next((s for s in reversed(starts) if s <= d), None)
        days_to_next.append((nxt - d).days if nxt is not None else np.nan)
        days_since_last.append((d - prv).days if prv is not None else np.nan)
    df["promo_days_to_next_start"] = days_to_next
    df["promo_days_since_last_start"] = days_since_last
    return df


def add_inventory_features(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly aggregates from inventory.csv. Train period only; for test months,
    use month-of-year averages from train."""
    inv = pd.read_csv(DATA / "Operational" / "inventory.csv",
                      usecols=["snapshot_date", "fill_rate", "stockout_flag",
                               "sell_through_rate", "overstock_flag"])
    inv["snapshot_date"] = pd.to_datetime(inv["snapshot_date"])
    inv["year"] = inv["snapshot_date"].dt.year
    inv["month"] = inv["snapshot_date"].dt.month
    monthly = inv.groupby(["year", "month"]).agg(
        inv_fill_rate=("fill_rate", "mean"),
        inv_stockout_pct=("stockout_flag", "mean"),
        inv_sell_through=("sell_through_rate", "mean"),
        inv_overstock_pct=("overstock_flag", "mean"),
    ).reset_index()

    df = df.merge(monthly, on=["year", "month"], how="left")

    # For test months (no monthly row), backfill with month-of-year mean from train data.
    # Train horizon is everything in inv (which is ≤ 2022-12-31).
    moy_means = inv.groupby("month").agg(
        inv_fill_rate=("fill_rate", "mean"),
        inv_stockout_pct=("stockout_flag", "mean"),
        inv_sell_through=("sell_through_rate", "mean"),
        inv_overstock_pct=("overstock_flag", "mean"),
    ).reset_index().rename(columns={
        "inv_fill_rate": "_inv_fill_rate_moy",
        "inv_stockout_pct": "_inv_stockout_pct_moy",
        "inv_sell_through": "_inv_sell_through_moy",
        "inv_overstock_pct": "_inv_overstock_pct_moy",
    })
    df = df.merge(moy_means, on="month", how="left")
    for col in ["inv_fill_rate", "inv_stockout_pct", "inv_sell_through", "inv_overstock_pct"]:
        moy_col = f"_{col}_moy"
        df[col] = df[col].fillna(df[moy_col])
        df = df.drop(columns=[moy_col])
    return df


def add_channel_template(df: pd.DataFrame) -> pd.DataFrame:
    """Build a (year, week-of-year) → channel-mix template from train orders,
    and look up by week-of-year for both train and test dates. Avoids leakage:
    test dates always use the train-period historical mix for that week."""
    orders = pd.read_csv(DATA / "Transaction" / "orders.csv",
                         usecols=["order_date", "order_source", "device_type"])
    orders["order_date"] = pd.to_datetime(orders["order_date"])
    orders["woy"] = orders["order_date"].dt.isocalendar().week.astype(int)

    # device share by woy (train mean)
    dev = orders.groupby("woy")["device_type"].value_counts(normalize=True).unstack(fill_value=0.0)
    dev.columns = [f"share_device_{c}" for c in dev.columns]
    src = orders.groupby("woy")["order_source"].value_counts(normalize=True).unstack(fill_value=0.0)
    src.columns = [f"share_src_{c}" for c in src.columns]

    df = df.merge(dev, on="woy", how="left")
    df = df.merge(src, on="woy", how="left")

    # daily order count: use a (woy, dow) average from train as a soft proxy.
    daily_n = orders.groupby("order_date").size().rename("orders_count").reset_index()
    daily_n["woy"] = daily_n["order_date"].dt.isocalendar().week.astype(int)
    daily_n["dow"] = daily_n["order_date"].dt.dayofweek
    template = daily_n.groupby(["woy", "dow"])["orders_count"].mean().rename("orders_template").reset_index()
    df = df.merge(template, on=["woy", "dow"], how="left")
    return df


def add_web_traffic_template(df: pd.DataFrame) -> pd.DataFrame:
    """Web traffic seasonal template by (woy, dow). Train period only."""
    wt = pd.read_csv(DATA / "Operational" / "web_traffic.csv")
    wt["date"] = pd.to_datetime(wt["date"])
    daily = wt.groupby("date").agg(sessions=("sessions", "sum"),
                                   uv=("unique_visitors", "sum"),
                                   bounce=("bounce_rate", "mean")).reset_index()
    daily["woy"] = daily["date"].dt.isocalendar().week.astype(int)
    daily["dow"] = daily["date"].dt.dayofweek
    template = daily.groupby(["woy", "dow"]).agg(
        sessions_template=("sessions", "mean"),
        uv_template=("uv", "mean"),
        bounce_template=("bounce", "mean"),
    ).reset_index()
    df = df.merge(template, on=["woy", "dow"], how="left")
    return df


def attach_targets(df: pd.DataFrame, sales: pd.DataFrame) -> pd.DataFrame:
    df = df.merge(sales[["Date", "Revenue", "COGS"]], on="Date", how="left")
    df["is_train"] = (df["Date"] <= TRAIN_END).astype(int)
    df["is_test"] = (df["Date"] >= TEST_START).astype(int)
    return df


def leakage_check(df: pd.DataFrame) -> dict:
    test = df[df["is_test"] == 1]
    issues = {}
    # Targets must be NaN in test
    issues["test_revenue_nonnull"] = int(test["Revenue"].notna().sum())
    issues["test_cogs_nonnull"] = int(test["COGS"].notna().sum())
    # Promo-active features should be 0 across test (schedule ends 2022)
    issues["test_promo_n_active_max"] = int(test["promo_n_active"].max())
    # Inventory features should be filled from MOY means (no nulls)
    for c in ["inv_fill_rate", "inv_stockout_pct", "inv_sell_through", "inv_overstock_pct"]:
        issues[f"test_{c}_nulls"] = int(test[c].isna().sum())
    # Lag-730 should be available for the entire test window
    issues["test_rev_lag_730_nulls"] = int(test["rev_lag_730"].isna().sum())
    # Lag-365 should be available for 2023 only (2024 dates will have NaN since 2023 isn't in sales)
    test_2023 = test[test["Date"].dt.year == 2023]
    test_2024 = test[test["Date"].dt.year == 2024]
    issues["test_2023_rev_lag_365_nulls"] = int(test_2023["rev_lag_365"].isna().sum())
    issues["test_2024_rev_lag_365_nulls"] = int(test_2024["rev_lag_365"].isna().sum())
    return issues


def main() -> None:
    print("Building daily index...")
    df = build_index()
    print(f"  rows: {len(df)} ({df['Date'].min().date()} → {df['Date'].max().date()})")

    print("Loading sales...")
    sales = pd.read_csv(DATA / "Analytical" / "sales.csv")
    sales["Date"] = pd.to_datetime(sales["Date"])

    print("Adding calendar...")
    df = add_calendar(df)
    print("Adding holidays...")
    df = add_holidays(df)
    print("Adding regime flags...")
    df = add_regime(df)
    print("Adding lag features...")
    df = add_lag_features(df, sales)
    print("Adding promo features...")
    df = add_promo_features(df)
    print("Adding inventory features...")
    df = add_inventory_features(df)
    print("Adding channel template...")
    df = add_channel_template(df)
    print("Adding web traffic template...")
    df = add_web_traffic_template(df)
    print("Attaching targets...")
    df = attach_targets(df, sales)

    print(f"\nFeature table shape: {df.shape}")
    print(f"Columns: {len(df.columns)}")

    print("\nLeakage check:")
    issues = leakage_check(df)
    for k, v in issues.items():
        print(f"  {k}: {v}")
    assert issues["test_revenue_nonnull"] == 0
    assert issues["test_cogs_nonnull"] == 0

    out_pq = OUT / "daily_features.parquet"
    df.to_parquet(out_pq, index=False)
    print(f"\nWrote {out_pq}")

    # Feature dictionary
    fd_rows = []
    for c in df.columns:
        fd_rows.append({"column": c, "dtype": str(df[c].dtype),
                        "non_null": int(df[c].notna().sum()),
                        "null_pct": round(100 * df[c].isna().mean(), 2)})
    fd = pd.DataFrame(fd_rows)
    fd.to_csv(OUT / "feature_dictionary.csv", index=False)
    print(f"Wrote {OUT / 'feature_dictionary.csv'}")

    # Summary numbers
    print(f"\nTrain rows (target available): {(df['is_train'] == 1).sum()}")
    print(f"Test rows: {(df['is_test'] == 1).sum()}")
    print(f"\nNull counts in train rows for top-level features (should be ~0 for calendar/holiday/promo):")
    feature_cols = [c for c in df.columns if c not in ("Date", "Revenue", "COGS",
                                                       "is_train", "is_test")]
    train_nulls = df[df["is_train"] == 1][feature_cols].isna().sum()
    train_nulls = train_nulls[train_nulls > 0].sort_values(ascending=False)
    print(train_nulls.to_string() if len(train_nulls) else "  (none)")


if __name__ == "__main__":
    main()
