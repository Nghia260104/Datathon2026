"""T3 — Baseline forecasting models.

Each model implements:
    fit(y: pd.Series) -> self     # y is daily, indexed by Date
    predict(dates: DatetimeIndex) -> pd.Series

All targets are forecast in log1p space then inverse-transformed (Revenue/COGS
are strictly positive and right-skewed; EDA showed log helps stationarity).
SeasonalNaive operates in raw space because it's pure indexing.
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

# Lunar New Year (Tết) day-1 dates — same constants as src/features.py
TET_DAY1 = {
    2012: "2012-01-23", 2013: "2013-02-10", 2014: "2014-01-31", 2015: "2015-02-19",
    2016: "2016-02-08", 2017: "2017-01-28", 2018: "2018-02-16", 2019: "2019-02-05",
    2020: "2020-01-25", 2021: "2021-02-12", 2022: "2022-02-01", 2023: "2023-01-22",
    2024: "2024-02-10",
}


def _silence_prophet():
    for name in ["cmdstanpy", "prophet", "prophet.plot", "fbprophet"]:
        lg = logging.getLogger(name)
        lg.setLevel(logging.CRITICAL)
        lg.propagate = False
        for h in list(lg.handlers):
            lg.removeHandler(h)
    logging.getLogger().setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Seasonal naïve
# ---------------------------------------------------------------------------
@dataclass
class SeasonalNaive:
    """y_d = y_{d - lag}. Default lag=364 keeps day-of-week aligned (52*7).

    For dates whose primary lag is missing, falls back to lag*2 (728d). If still
    missing, falls back to last-year-same-DOY mean over the most recent 3 years.
    """

    lag_days: int = 364
    name: str = "seasonal_naive_364"

    def fit(self, y: pd.Series) -> "SeasonalNaive":
        self.history_ = y.copy().sort_index()
        self.history_.index = pd.to_datetime(self.history_.index)
        return self

    def predict(self, dates: pd.DatetimeIndex) -> pd.Series:
        dates = pd.DatetimeIndex(dates)
        out = []
        for d in dates:
            primary = d - pd.Timedelta(days=self.lag_days)
            if primary in self.history_.index:
                out.append(self.history_.loc[primary])
                continue
            secondary = d - pd.Timedelta(days=2 * self.lag_days)
            if secondary in self.history_.index:
                out.append(self.history_.loc[secondary])
                continue
            # 3-year mean on the same calendar day
            samples = []
            for k in range(1, 6):
                cand = d - pd.Timedelta(days=k * self.lag_days)
                if cand in self.history_.index:
                    samples.append(self.history_.loc[cand])
            out.append(np.mean(samples) if samples else self.history_.iloc[-1])
        return pd.Series(out, index=dates, dtype=float)


# ---------------------------------------------------------------------------
# Seasonal mean (last-3-years average on same calendar day)
# ---------------------------------------------------------------------------
@dataclass
class SeasonalMean:
    """Robust variant of seasonal naïve: average of last N years' same calendar day."""

    n_years: int = 3
    lag_days: int = 364
    name: str = "seasonal_mean_3y"

    def fit(self, y: pd.Series) -> "SeasonalMean":
        self.history_ = y.copy().sort_index()
        self.history_.index = pd.to_datetime(self.history_.index)
        return self

    def predict(self, dates: pd.DatetimeIndex) -> pd.Series:
        dates = pd.DatetimeIndex(dates)
        out = []
        for d in dates:
            samples = []
            for k in range(1, self.n_years + 1):
                cand = d - pd.Timedelta(days=k * self.lag_days)
                if cand in self.history_.index:
                    samples.append(self.history_.loc[cand])
            if samples:
                out.append(float(np.mean(samples)))
            else:
                out.append(float(self.history_.iloc[-1]))
        return pd.Series(out, index=dates, dtype=float)


# ---------------------------------------------------------------------------
# ETS (Holt-Winters, weekly seasonality)
# ---------------------------------------------------------------------------
@dataclass
class ETSBaseline:
    """Holt-Winters with damped trend + weekly seasonality on log1p target.

    Yearly seasonality is NOT modeled here — classical ETS only supports a
    single seasonal period. This baseline therefore captures the weekly cycle
    + level/trend; yearly behavior comes from seasonal_naive baselines.
    """

    seasonal_periods: int = 7
    train_from: str | None = None  # e.g. "2019-01-01" to drop pre-regime data
    name: str = "ets_weekly"

    def fit(self, y: pd.Series) -> "ETSBaseline":
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        y = y.sort_index().astype(float)
        if self.train_from is not None:
            y = y[y.index >= pd.Timestamp(self.train_from)]
        self.train_index_ = y.index
        z = np.log1p(y)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model_ = ExponentialSmoothing(
                z,
                trend="add",
                seasonal="add",
                seasonal_periods=self.seasonal_periods,
                damped_trend=True,
                initialization_method="estimated",
            ).fit(optimized=True)
        return self

    def predict(self, dates: pd.DatetimeIndex) -> pd.Series:
        dates = pd.DatetimeIndex(dates)
        last_train = self.train_index_.max()
        steps = (dates.max() - last_train).days
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            full = self.model_.forecast(steps=steps)
        idx = pd.date_range(last_train + pd.Timedelta(days=1), periods=steps, freq="D")
        full = pd.Series(full.values, index=idx)
        out = np.expm1(full.reindex(dates))
        out = out.clip(lower=0)
        return out


# ---------------------------------------------------------------------------
# Prophet (yearly + weekly + Vietnamese holidays)
# ---------------------------------------------------------------------------
def _vietnam_holidays_df() -> pd.DataFrame:
    rows: list[dict] = []
    # Tết — negative effect, wide window
    for y, ds in TET_DAY1.items():
        rows.append({"holiday": "tet", "ds": ds, "lower_window": -10, "upper_window": 10})
    # 30/4 + 1/5 — biggest spike
    for y in range(2012, 2025):
        rows.append({"holiday": "reunification_labour", "ds": f"{y}-04-30", "lower_window": -3, "upper_window": 2})
    # 2/9 National Day — lead spike
    for y in range(2012, 2025):
        rows.append({"holiday": "national_day", "ds": f"{y}-09-02", "lower_window": -5, "upper_window": 1})
    # 1/1 New Year — small lead, deep slump after
    for y in range(2012, 2025):
        rows.append({"holiday": "new_year", "ds": f"{y}-01-01", "lower_window": -3, "upper_window": 5})
    df = pd.DataFrame(rows)
    df["ds"] = pd.to_datetime(df["ds"])
    return df


@dataclass
class ProphetBaseline:
    train_from: str | None = None
    use_post_2019_regressor: bool = True
    yearly_fourier: int = 20
    name: str = "prophet"

    def fit(self, y: pd.Series) -> "ProphetBaseline":
        _silence_prophet()
        from prophet import Prophet

        y = y.sort_index().astype(float)
        if self.train_from is not None:
            y = y[y.index >= pd.Timestamp(self.train_from)]
        self.train_index_ = y.index
        df = pd.DataFrame({"ds": y.index, "y": np.log1p(y.values)})
        if self.use_post_2019_regressor:
            df["post_2019"] = (df["ds"].dt.year >= 2019).astype(int)
        model = Prophet(
            yearly_seasonality=self.yearly_fourier,
            weekly_seasonality=True,
            daily_seasonality=False,
            holidays=_vietnam_holidays_df(),
            seasonality_mode="multiplicative",
            changepoint_prior_scale=0.05,
        )
        if self.use_post_2019_regressor:
            model.add_regressor("post_2019")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(df)
        self.model_ = model
        return self

    def predict(self, dates: pd.DatetimeIndex) -> pd.Series:
        dates = pd.DatetimeIndex(dates)
        future = pd.DataFrame({"ds": dates})
        if self.use_post_2019_regressor:
            future["post_2019"] = (future["ds"].dt.year >= 2019).astype(int)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fc = self.model_.predict(future)
        out = pd.Series(np.expm1(fc["yhat"].values), index=dates)
        return out.clip(lower=0)


# ---------------------------------------------------------------------------
# SARIMA (weekly seasonality)
# ---------------------------------------------------------------------------
@dataclass
class SARIMABaseline:
    order: tuple = (1, 1, 1)
    seasonal_order: tuple = (1, 1, 1, 7)
    train_from: str | None = "2019-01-01"  # SARIMA struggles on full history
    name: str = "sarima_111_111x7"

    def fit(self, y: pd.Series) -> "SARIMABaseline":
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        y = y.sort_index().astype(float)
        if self.train_from is not None:
            y = y[y.index >= pd.Timestamp(self.train_from)]
        self.train_index_ = y.index
        z = np.log1p(y)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model_ = SARIMAX(
                z,
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False, maxiter=200)
        return self

    def predict(self, dates: pd.DatetimeIndex) -> pd.Series:
        dates = pd.DatetimeIndex(dates)
        last_train = self.train_index_.max()
        steps = (dates.max() - last_train).days
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fc = self.model_.forecast(steps=steps)
        idx = pd.date_range(last_train + pd.Timedelta(days=1), periods=steps, freq="D")
        full = pd.Series(fc.values, index=idx)
        out = np.expm1(full.reindex(dates))
        return out.clip(lower=0)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def all_models() -> list:
    return [
        SeasonalNaive(),
        SeasonalMean(n_years=3),
        ETSBaseline(train_from="2019-01-01"),
        ProphetBaseline(train_from=None),
        SARIMABaseline(train_from="2019-01-01"),
    ]
