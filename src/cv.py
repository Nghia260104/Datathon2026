"""T3 — Rolling-origin time-series CV harness.

Folds end at 2022-12-31 (last train day) so test windows mirror the eventual
2023-01-01 → 2024-07-01 forecast task.

Holdouts (nested, fixed train end): 90 / 180 / 365 / 548 days.
This lets us measure short-horizon accuracy AND the 548-day horizon
that actually matches the submission window.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

TRAIN_END = pd.Timestamp("2022-12-31")


@dataclass
class Fold:
    name: str
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    @property
    def horizon(self) -> int:
        return (self.test_end - self.test_start).days + 1


def make_folds(holdout_days: Iterable[int] = (90, 180, 365, 548)) -> list[Fold]:
    folds: list[Fold] = []
    for h in holdout_days:
        test_end = TRAIN_END
        test_start = TRAIN_END - pd.Timedelta(days=h - 1)
        train_end = test_start - pd.Timedelta(days=1)
        folds.append(
            Fold(
                name=f"H{h}",
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
            )
        )
    return folds


def score(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    """All inputs are 1-D float series aligned on the same index."""
    y_true = pd.Series(y_true).astype(float)
    y_pred = pd.Series(y_pred).astype(float).reindex(y_true.index)
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    # SMAPE: bounded, robust when y_true near 0
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    smape = float(np.mean(np.where(denom > 0, np.abs(err) / denom, 0.0)) * 100)
    # MAPE only where y_true reasonably non-zero
    mape_mask = np.abs(y_true) > 1e3
    mape = (
        float(np.mean(np.abs(err[mape_mask] / y_true[mape_mask])) * 100)
        if mape_mask.any()
        else float("nan")
    )
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape, "SMAPE": smape}


def split_by_fold(df: pd.DataFrame, fold: Fold, date_col: str = "Date"):
    train = df[df[date_col] <= fold.train_end].copy()
    test = df[(df[date_col] >= fold.test_start) & (df[date_col] <= fold.test_end)].copy()
    return train, test
