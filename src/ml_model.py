"""T4 — LightGBM forecasting model on T2 features.

Design:
- Single model per target on horizon-safe features (no short lags 7/14/28).
- log1p target stabilises variance; back-transformed predictions clipped at 0.
- Lag-365 for 2024 test dates is filled from lag-730 (same calendar position
  two years prior), so no iterative/recursive forecasting is needed.
- Ensemble at prediction time with `prophet_full` baseline from T3.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd

# Features to drop — short lags require horizon-aware shifting; we use the
# horizon-uniform set (>=365d) instead so a single model serves all horizons.
DROP_COLS = (
    "rev_lag_7", "cogs_lag_7",
    "rev_lag_14", "cogs_lag_14",
    "rev_lag_28", "cogs_lag_28",
    "Revenue", "COGS",
    "is_train", "is_test",
)

# Numeric columns we always treat as categorical-ish but encode as int (no
# explicit categorical -- LightGBM handles ordinal ints natively).


def make_xy(
    df: pd.DataFrame,
    target: str,
    drop: Iterable[str] = DROP_COLS,
    effective_train_end: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return (X, y, dates) with horizon-safe features only.

    `rev_lag_365` is filled from `rev_lag_730` to cover the 2024 gap (and
    the symmetric `cogs_lag_365` ← `cogs_lag_730`).

    If `effective_train_end` is supplied, additionally NULL out lag_365 +
    lag_365-anchored rolling stats for any row whose lag_365 anchor (Date-365)
    falls *after* train_end — this prevents CV folds from leaking from the
    held-out test window via "shifted" lag features that were pre-computed
    on full-train data. The lag_730 fallback then takes over.
    """
    df = df.copy()
    if effective_train_end is not None:
        cutoff = pd.Timestamp(effective_train_end)
        leak_mask = df["Date"] - pd.Timedelta(days=365) > cutoff
        leak_cols_365 = [
            "rev_lag_365", "cogs_lag_365",
            "rev_roll7_lag365", "rev_roll28_lag365",
            "rev_roll90_lag365", "rev_roll365_lag365",
            "rev_std28_lag365",
        ]
        for c in leak_cols_365:
            if c in df.columns:
                df.loc[leak_mask, c] = np.nan
    df["rev_lag_365"] = df["rev_lag_365"].fillna(df["rev_lag_730"])
    df["cogs_lag_365"] = df["cogs_lag_365"].fillna(df["cogs_lag_730"])
    for c in ("rev_roll7_lag365", "rev_roll28_lag365", "rev_roll90_lag365",
              "rev_roll365_lag365", "rev_std28_lag365"):
        if c in df.columns:
            df[c] = df[c].fillna(df.get(c.replace("365", "730"), df[c]))

    drop = list(drop) + [c for c in df.columns if c.startswith("Date")]
    feature_cols = [c for c in df.columns if c not in drop]
    X = df[feature_cols].copy()
    # Coerce all object/bool to numeric
    for c in X.columns:
        if X[c].dtype == bool:
            X[c] = X[c].astype(int)
    y = df[target].astype(float) if target in df.columns else pd.Series(
        np.nan, index=df.index
    )
    dates = df["Date"]
    return X, y, dates


@dataclass
class LGBForecaster:
    target: str = "Revenue"
    params: dict = field(default_factory=lambda: {
        "objective": "regression_l1",  # MAE is the eval metric of interest
        "metric": "mae",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_data_in_leaf": 30,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 5,
        "lambda_l1": 0.0,
        "lambda_l2": 0.0,
        "verbose": -1,
        "seed": 20260501,
    })
    num_boost_round: int = 2000
    early_stopping_rounds: int = 100
    log1p: bool = True
    name: str = "lgb"

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_valid: pd.DataFrame | None = None,
        y_valid: pd.Series | None = None,
    ) -> "LGBForecaster":
        import lightgbm as lgb

        z_tr = np.log1p(y_train.values) if self.log1p else y_train.values
        d_tr = lgb.Dataset(X_train, label=z_tr)
        valid_sets = [d_tr]
        valid_names = ["train"]
        if X_valid is not None and y_valid is not None and len(X_valid):
            z_va = np.log1p(y_valid.values) if self.log1p else y_valid.values
            d_va = lgb.Dataset(X_valid, label=z_va, reference=d_tr)
            valid_sets.append(d_va)
            valid_names.append("valid")
            callbacks = [
                lgb.early_stopping(self.early_stopping_rounds, verbose=False),
                lgb.log_evaluation(period=0),
            ]
        else:
            callbacks = [lgb.log_evaluation(period=0)]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model_ = lgb.train(
                self.params,
                d_tr,
                num_boost_round=self.num_boost_round,
                valid_sets=valid_sets,
                valid_names=valid_names,
                callbacks=callbacks,
            )
        self.feature_names_ = list(X_train.columns)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        z = self.model_.predict(X[self.feature_names_])
        y = np.expm1(z) if self.log1p else z
        return np.clip(y, 0, None)


@dataclass
class XGBForecaster:
    target: str = "Revenue"
    params: dict = field(default_factory=lambda: {
        "objective": "reg:absoluteerror",
        "eval_metric": "mae",
        "learning_rate": 0.03,
        "max_depth": 6,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 5,
        "reg_lambda": 1.0,
        "seed": 20260501,
        "verbosity": 0,
    })
    num_boost_round: int = 2000
    early_stopping_rounds: int = 100
    log1p: bool = True
    name: str = "xgb"

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_valid: pd.DataFrame | None = None,
        y_valid: pd.Series | None = None,
    ) -> "XGBForecaster":
        import xgboost as xgb

        z_tr = np.log1p(y_train.values) if self.log1p else y_train.values
        d_tr = xgb.DMatrix(X_train, label=z_tr)
        evals = [(d_tr, "train")]
        if X_valid is not None and y_valid is not None and len(X_valid):
            z_va = np.log1p(y_valid.values) if self.log1p else y_valid.values
            d_va = xgb.DMatrix(X_valid, label=z_va)
            evals.append((d_va, "valid"))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.model_ = xgb.train(
                    self.params,
                    d_tr,
                    num_boost_round=self.num_boost_round,
                    evals=evals,
                    early_stopping_rounds=self.early_stopping_rounds,
                    verbose_eval=False,
                )
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.model_ = xgb.train(
                    self.params,
                    d_tr,
                    num_boost_round=self.num_boost_round,
                    evals=evals,
                    verbose_eval=False,
                )
        self.feature_names_ = list(X_train.columns)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        import xgboost as xgb

        d = xgb.DMatrix(X[self.feature_names_])
        z = self.model_.predict(d)
        y = np.expm1(z) if self.log1p else z
        return np.clip(y, 0, None)


def search_blend_weight(
    cv_scores: dict[str, dict[str, np.ndarray]],
    base_models: list[str],
    y_true: np.ndarray,
) -> dict[str, float]:
    """Grid-search a non-negative simplex of weights minimising MAE."""
    from itertools import product

    grid = np.linspace(0, 1, 21)
    best = (np.inf, None)
    keys = list(cv_scores.keys())
    if len(keys) == 1:
        return {keys[0]: 1.0}
    if len(keys) == 2:
        for w in grid:
            blend = w * cv_scores[keys[0]] + (1 - w) * cv_scores[keys[1]]
            mae = float(np.mean(np.abs(blend - y_true)))
            if mae < best[0]:
                best = (mae, {keys[0]: float(w), keys[1]: float(1 - w)})
        return best[1]
    # 3-way
    for w1, w2 in product(grid, grid):
        if w1 + w2 > 1:
            continue
        w3 = 1 - w1 - w2
        blend = (
            w1 * cv_scores[keys[0]]
            + w2 * cv_scores[keys[1]]
            + w3 * cv_scores[keys[2]]
        )
        mae = float(np.mean(np.abs(blend - y_true)))
        if mae < best[0]:
            best = (mae, {keys[0]: float(w1), keys[1]: float(w2), keys[2]: float(w3)})
    return best[1]
