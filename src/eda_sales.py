"""T1 — EDA on the daily sales series.

Outputs charts + summary stats to output/eda/.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "output" / "eda"
OUT.mkdir(parents=True, exist_ok=True)

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)
plt.rcParams["axes.titlesize"] = 12


def load_sales() -> pd.DataFrame:
    df = pd.read_csv(DATA / "Analytical" / "sales.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    full = pd.date_range(df["Date"].min(), df["Date"].max(), freq="D")
    miss = full.difference(df["Date"])
    print(f"Date span: {df['Date'].min().date()} → {df['Date'].max().date()} "
          f"({len(df)} rows, {len(miss)} missing dates)")
    df["GrossMargin"] = df["Revenue"] - df["COGS"]
    df["GrossMarginPct"] = df["GrossMargin"] / df["Revenue"]
    return df


def section(label: str) -> None:
    print(f"\n=== {label} ===")


def plot_overview(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    axes[0].plot(df["Date"], df["Revenue"], lw=0.6)
    axes[0].set_title("Daily Revenue (2012-07 → 2022-12)")
    axes[0].set_ylabel("Revenue (VND)")
    axes[1].plot(df["Date"], df["COGS"], lw=0.6, color="tab:orange")
    axes[1].set_title("Daily COGS")
    axes[1].set_ylabel("COGS (VND)")
    axes[2].plot(df["Date"], df["GrossMarginPct"], lw=0.6, color="tab:green")
    axes[2].set_title("Daily Gross Margin %")
    axes[2].set_ylabel("Margin %")
    axes[2].set_xlabel("Date")
    fig.tight_layout()
    fig.savefig(OUT / "01_overview.png", dpi=130)
    plt.close(fig)


def plot_resampled(df: pd.DataFrame) -> None:
    s = df.set_index("Date")
    weekly = s["Revenue"].resample("W").sum()
    monthly = s["Revenue"].resample("MS").sum()
    yearly = s["Revenue"].resample("YS").sum()
    fig, axes = plt.subplots(3, 1, figsize=(13, 9))
    axes[0].plot(weekly.index, weekly.values, lw=0.8)
    axes[0].set_title("Weekly Revenue")
    axes[0].set_ylabel("VND")
    axes[1].plot(monthly.index, monthly.values, marker="o", ms=3)
    axes[1].set_title("Monthly Revenue")
    axes[1].set_ylabel("VND")
    axes[2].bar(yearly.index.year, yearly.values, color="tab:purple")
    axes[2].set_title("Yearly Revenue")
    axes[2].set_xlabel("Year")
    axes[2].set_ylabel("VND")
    fig.tight_layout()
    fig.savefig(OUT / "02_resampled.png", dpi=130)
    plt.close(fig)


def yoy_table(df: pd.DataFrame) -> pd.DataFrame:
    s = df.set_index("Date")["Revenue"]
    y = s.resample("YS").sum()
    yoy = y.pct_change() * 100
    out = pd.DataFrame({"year": y.index.year, "revenue": y.values, "yoy_pct": yoy.values})
    return out


def plot_decomposition(df: pd.DataFrame) -> None:
    s = df.set_index("Date")["Revenue"].asfreq("D")
    s = s.interpolate(limit=3)
    stl = STL(s, period=365, robust=True).fit()
    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    axes[0].plot(s.index, s.values, lw=0.6)
    axes[0].set_title("Observed Revenue")
    axes[1].plot(s.index, stl.trend, lw=1.2, color="tab:red")
    axes[1].set_title("STL Trend")
    axes[2].plot(s.index, stl.seasonal, lw=0.6, color="tab:green")
    axes[2].set_title("STL Yearly Seasonal")
    axes[3].plot(s.index, stl.resid, lw=0.4, color="tab:gray")
    axes[3].set_title("STL Residual")
    fig.tight_layout()
    fig.savefig(OUT / "03_decomposition_yearly.png", dpi=130)
    plt.close(fig)
    return stl


def plot_weekly_pattern(df: pd.DataFrame) -> None:
    d = df.copy()
    d["dow"] = d["Date"].dt.day_name()
    d["dow_idx"] = d["Date"].dt.dayofweek
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.boxplot(data=d, x="dow", y="Revenue", order=order, ax=ax,
                showfliers=False)
    ax.set_title("Revenue by Day of Week")
    ax.set_ylabel("Revenue (VND)")
    ax.set_xlabel("Day of week")
    fig.tight_layout()
    fig.savefig(OUT / "04_weekly_pattern.png", dpi=130)
    plt.close(fig)
    return d.groupby("dow_idx")["Revenue"].mean().rename(
        index={i: order[i] for i in range(7)})


def plot_monthly_heatmap(df: pd.DataFrame) -> None:
    d = df.copy()
    d["year"] = d["Date"].dt.year
    d["month"] = d["Date"].dt.month
    pivot = d.groupby(["year", "month"])["Revenue"].sum().unstack("month")
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(pivot / 1e6, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax,
                cbar_kws={"label": "Revenue (VND, millions)"})
    ax.set_title("Monthly Revenue Heatmap (millions VND)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Year")
    fig.tight_layout()
    fig.savefig(OUT / "05_monthly_heatmap.png", dpi=130)
    plt.close(fig)
    return pivot


def plot_woy_avg(df: pd.DataFrame) -> None:
    d = df.copy()
    d["woy"] = d["Date"].dt.isocalendar().week.astype(int)
    avg = d.groupby("woy")["Revenue"].mean()
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(avg.index, avg.values, marker="o", ms=3)
    ax.set_title("Average Revenue by Week-of-Year (across all years)")
    ax.set_xlabel("ISO week")
    ax.set_ylabel("Mean Revenue (VND)")
    ax.axvspan(5, 8, color="red", alpha=0.10, label="Tết window (~weeks 5–8)")
    ax.axvspan(47, 52, color="orange", alpha=0.10, label="Year-end / Black Fri")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "06_woy_avg.png", dpi=130)
    plt.close(fig)
    return avg


def stationarity(df: pd.DataFrame) -> pd.DataFrame:
    s = df["Revenue"].astype(float)
    rows = []
    adf_stat, adf_p, *_ = adfuller(s, autolag="AIC")
    rows.append({"test": "ADF (Revenue)", "stat": adf_stat, "pvalue": adf_p,
                 "interpretation": "stationary" if adf_p < 0.05 else "non-stationary"})
    kpss_stat, kpss_p, *_ = kpss(s, regression="ct", nlags="auto")
    rows.append({"test": "KPSS (Revenue, ct)", "stat": kpss_stat, "pvalue": kpss_p,
                 "interpretation": "non-stationary" if kpss_p < 0.05 else "stationary"})
    s7 = s.diff(7).dropna()
    adf_stat2, adf_p2, *_ = adfuller(s7, autolag="AIC")
    rows.append({"test": "ADF (Revenue, week-diff)", "stat": adf_stat2, "pvalue": adf_p2,
                 "interpretation": "stationary" if adf_p2 < 0.05 else "non-stationary"})
    s365 = s.diff(365).dropna()
    adf_stat3, adf_p3, *_ = adfuller(s365, autolag="AIC")
    rows.append({"test": "ADF (Revenue, year-diff)", "stat": adf_stat3, "pvalue": adf_p3,
                 "interpretation": "stationary" if adf_p3 < 0.05 else "non-stationary"})
    return pd.DataFrame(rows)


def plot_acf_pacf(df: pd.DataFrame) -> None:
    s = df["Revenue"].values
    nlags = 60
    a = acf(s, nlags=nlags, fft=True)
    p = pacf(s, nlags=nlags)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    axes[0].stem(range(len(a)), a)
    axes[0].set_title(f"ACF (lags 0–{nlags})")
    axes[1].stem(range(len(p)), p)
    axes[1].set_title(f"PACF (lags 0–{nlags})")
    for ax in axes:
        ax.axhline(0, color="black", lw=0.5)
    fig.tight_layout()
    fig.savefig(OUT / "07_acf_pacf.png", dpi=130)
    plt.close(fig)


def plot_yoy_overlay(df: pd.DataFrame) -> None:
    d = df.copy()
    d["year"] = d["Date"].dt.year
    d["doy"] = d["Date"].dt.dayofyear
    fig, ax = plt.subplots(figsize=(13, 6))
    palette = sns.color_palette("viridis", n_colors=d["year"].nunique())
    for color, (yr, sub) in zip(palette, d.groupby("year")):
        ax.plot(sub["doy"], sub["Revenue"].rolling(7, min_periods=1).mean(),
                lw=1, color=color, label=str(yr), alpha=0.85)
    ax.set_title("Yearly Revenue Overlay (7-day MA)")
    ax.set_xlabel("Day of year")
    ax.set_ylabel("Revenue (7-day MA)")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "08_yoy_overlay.png", dpi=130)
    plt.close(fig)


# Lunar New Year (Tết) day-1 dates 2012–2024 (rule-based — no external data lookup at runtime,
# these are well-known calendar facts encoded as a static map).
TET_DAY1 = {
    2012: "2012-01-23", 2013: "2013-02-10", 2014: "2014-01-31", 2015: "2015-02-19",
    2016: "2016-02-08", 2017: "2017-01-28", 2018: "2018-02-16", 2019: "2019-02-05",
    2020: "2020-01-25", 2021: "2021-02-12", 2022: "2022-02-01", 2023: "2023-01-22",
    2024: "2024-02-10",
}
PUBLIC_HOLIDAYS_FIXED = [
    ("New Year", "01-01"),
    ("Reunification", "04-30"),
    ("Labour Day", "05-01"),
    ("National Day", "09-02"),
]


def holiday_effect(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    rows = []
    for yr, day1 in TET_DAY1.items():
        if yr < d["Date"].dt.year.min() or yr > d["Date"].dt.year.max():
            continue
        d1 = pd.Timestamp(day1)
        win = d[(d["Date"] >= d1 - pd.Timedelta(days=14)) &
                (d["Date"] <= d1 + pd.Timedelta(days=14))].copy()
        win["offset"] = (win["Date"] - d1).dt.days
        win["holiday"] = "Tet"
        win["year"] = yr
        rows.append(win)
    for name, mmdd in PUBLIC_HOLIDAYS_FIXED:
        for yr in range(d["Date"].dt.year.min(), d["Date"].dt.year.max() + 1):
            d1 = pd.Timestamp(f"{yr}-{mmdd}")
            win = d[(d["Date"] >= d1 - pd.Timedelta(days=7)) &
                    (d["Date"] <= d1 + pd.Timedelta(days=7))].copy()
            win["offset"] = (win["Date"] - d1).dt.days
            win["holiday"] = name
            win["year"] = yr
            rows.append(win)
    if not rows:
        return pd.DataFrame()
    big = pd.concat(rows, ignore_index=True)
    summary = big.groupby(["holiday", "offset"])["Revenue"].mean().unstack("holiday")
    return summary


def plot_holiday_effect(summary: pd.DataFrame, baseline: float) -> None:
    norm = summary / baseline
    fig, ax = plt.subplots(figsize=(12, 5))
    for col in norm.columns:
        ax.plot(norm.index, norm[col], marker="o", ms=3, label=col)
    ax.axhline(1.0, color="black", lw=0.5)
    ax.set_title("Average Revenue Around Holidays (normalized to overall mean)")
    ax.set_xlabel("Days from holiday")
    ax.set_ylabel("Revenue / overall mean")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "09_holiday_effect.png", dpi=130)
    plt.close(fig)


def cross_correlations(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # web traffic
    wt = pd.read_csv(DATA / "Operational" / "web_traffic.csv")
    wt["date"] = pd.to_datetime(wt["date"])
    daily_wt = wt.groupby("date").agg(sessions=("sessions", "sum"),
                                      page_views=("page_views", "sum"),
                                      uv=("unique_visitors", "sum")).reset_index()
    m = df[["Date", "Revenue"]].merge(daily_wt, left_on="Date", right_on="date", how="inner")
    for col in ["sessions", "page_views", "uv"]:
        rows.append({"feature": col, "n": len(m),
                     "corr": m["Revenue"].corr(m[col])})
    # marketing channel daily order count
    orders = pd.read_csv(DATA / "Transaction" / "orders.csv",
                         usecols=["order_id", "order_date", "order_source", "device_type"])
    orders["order_date"] = pd.to_datetime(orders["order_date"])
    daily_orders = orders.groupby("order_date").size().rename("n_orders").reset_index()
    m2 = df[["Date", "Revenue"]].merge(daily_orders, left_on="Date", right_on="order_date",
                                       how="inner")
    rows.append({"feature": "orders_count", "n": len(m2),
                 "corr": m2["Revenue"].corr(m2["n_orders"])})
    # promo activity flag
    promos = pd.read_csv(DATA / "Master" / "promotions.csv")
    promos["start_date"] = pd.to_datetime(promos["start_date"])
    promos["end_date"] = pd.to_datetime(promos["end_date"])
    df2 = df.copy()
    df2["active_promos"] = df2["Date"].apply(
        lambda d: int(((promos["start_date"] <= d) & (promos["end_date"] >= d)).sum()))
    rows.append({"feature": "active_promos_count", "n": len(df2),
                 "corr": df2["Revenue"].corr(df2["active_promos"])})
    # inventory monthly fill rate / stockout
    inv = pd.read_csv(DATA / "Operational" / "inventory.csv",
                      usecols=["snapshot_date", "fill_rate", "stockout_flag",
                               "sell_through_rate"])
    inv["snapshot_date"] = pd.to_datetime(inv["snapshot_date"])
    inv_m = inv.groupby("snapshot_date").agg(
        fill_rate=("fill_rate", "mean"),
        stockout_pct=("stockout_flag", "mean"),
        sell_through=("sell_through_rate", "mean")).reset_index()
    df2["ym"] = df2["Date"].dt.to_period("M").dt.to_timestamp("M")
    inv_m["ym"] = inv_m["snapshot_date"].dt.to_period("M").dt.to_timestamp("M")
    m3 = df2[["Date", "Revenue", "ym"]].merge(inv_m[["ym", "fill_rate", "stockout_pct",
                                                     "sell_through"]], on="ym", how="inner")
    for col in ["fill_rate", "stockout_pct", "sell_through"]:
        rows.append({"feature": col, "n": len(m3),
                     "corr": m3["Revenue"].corr(m3[col])})
    return pd.DataFrame(rows)


def main() -> None:
    df = load_sales()
    section("Basic stats")
    print(df[["Revenue", "COGS", "GrossMargin", "GrossMarginPct"]].describe().round(2).to_string())

    section("YoY")
    yoy = yoy_table(df)
    print(yoy.round(2).to_string(index=False))
    yoy.to_csv(OUT / "yoy_growth.csv", index=False)

    section("Weekly pattern (mean Revenue by DOW)")
    dow = plot_weekly_pattern(df)
    print(dow.round(0).to_string())

    section("Stationarity")
    stat = stationarity(df)
    print(stat.to_string(index=False))
    stat.to_csv(OUT / "stationarity_tests.csv", index=False)

    section("Cross-correlations with exogenous series")
    cc = cross_correlations(df)
    print(cc.round(3).to_string(index=False))
    cc.to_csv(OUT / "exogenous_correlations.csv", index=False)

    plot_overview(df)
    plot_resampled(df)
    plot_decomposition(df)
    pivot = plot_monthly_heatmap(df)
    pivot.to_csv(OUT / "monthly_revenue_pivot.csv")
    plot_woy_avg(df)
    plot_acf_pacf(df)
    plot_yoy_overlay(df)

    section("Holiday windows")
    summary = holiday_effect(df)
    if not summary.empty:
        baseline = float(df["Revenue"].mean())
        plot_holiday_effect(summary, baseline)
        summary.to_csv(OUT / "holiday_window_means.csv")
        norm = (summary / baseline).round(2)
        print("Revenue around holidays / overall mean (rows = days from holiday):")
        print(norm.to_string())

    print(f"\nCharts written to: {OUT}")
    print("Done.")


if __name__ == "__main__":
    main()
