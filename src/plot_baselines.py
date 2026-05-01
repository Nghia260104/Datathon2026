"""T3 — Plot baseline forecasts vs actuals on the long-horizon (H548) fold,
plus the 548-day full forecast band.

Outputs:
    output/cv/figs/h548_revenue.png
    output/cv/figs/h548_cogs.png
    output/forecasts/figs/full_horizon_revenue.png
    output/forecasts/figs/full_horizon_cogs.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from baselines import (  # noqa: E402
    ETSBaseline,
    ProphetBaseline,
    SARIMABaseline,
    SeasonalMean,
    SeasonalNaive,
)
from cv import make_folds  # noqa: E402

FEATURES_PATH = ROOT / "output" / "features" / "daily_features.parquet"
OUT_CV_FIG = ROOT / "output" / "cv" / "figs"
OUT_FC_FIG = ROOT / "output" / "forecasts" / "figs"
OUT_CV_FIG.mkdir(parents=True, exist_ok=True)
OUT_FC_FIG.mkdir(parents=True, exist_ok=True)

MODEL_FACTORIES = [
    ("seasonal_naive_364", lambda: SeasonalNaive()),
    ("seasonal_mean_3y", lambda: SeasonalMean(n_years=3)),
    ("ets_weekly_post2019", lambda: ETSBaseline(train_from="2019-01-01")),
    ("prophet_full", lambda: ProphetBaseline(train_from=None)),
    ("prophet_post2019", lambda: ProphetBaseline(train_from="2019-01-01")),
    ("sarima_post2019", lambda: SARIMABaseline(train_from="2019-01-01")),
]


def plot_h548(target: str, train: pd.DataFrame) -> None:
    folds = make_folds()
    f = next(x for x in folds if x.name == "H548")
    y = train[target].astype(float)
    y_train = y[y.index <= f.train_end]
    y_test = y[(y.index >= f.test_start) & (y.index <= f.test_end)]

    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(y_test.index, y_test.values / 1e6, color="black", lw=1.0, label="actual")

    forecasts = pd.read_csv(ROOT / "output" / "forecasts" / "baselines_stacked.csv")
    forecasts["Date"] = pd.to_datetime(forecasts["Date"])

    for model_name, factory in MODEL_FACTORIES:
        m = factory().fit(y_train)
        p = m.predict(y_test.index)
        ax.plot(p.index, p.values / 1e6, lw=0.9, alpha=0.8, label=model_name)
    ax.set_title(f"H548 holdout — {target} (millions VND)")
    ax.set_xlabel("Date")
    ax.set_ylabel(f"{target} (M VND)")
    ax.legend(loc="upper left", fontsize=8, ncols=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = OUT_CV_FIG / f"h548_{target.lower()}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"wrote {out}")


def plot_full_horizon(target: str, train: pd.DataFrame) -> None:
    forecasts = pd.read_csv(ROOT / "output" / "forecasts" / "baselines_stacked.csv")
    forecasts["Date"] = pd.to_datetime(forecasts["Date"])
    fig, ax = plt.subplots(figsize=(13, 5))
    last2y = train.loc[train.index >= "2021-01-01", target]
    ax.plot(last2y.index, last2y.values / 1e6, color="black", lw=0.8, alpha=0.6, label="train (last 2y)")

    pred_cols = [c for c in forecasts.columns if c.endswith(f"__{target}")]
    for col in pred_cols:
        model_name = col.split("__")[0]
        ax.plot(forecasts["Date"], forecasts[col] / 1e6, lw=0.9, alpha=0.85, label=model_name)
    ax.axvline(pd.Timestamp("2023-01-01"), color="red", lw=0.8, linestyle="--", alpha=0.6, label="forecast start")
    ax.set_title(f"548-day forecast — {target}")
    ax.set_xlabel("Date")
    ax.set_ylabel(f"{target} (M VND)")
    ax.legend(loc="upper left", fontsize=8, ncols=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = OUT_FC_FIG / f"full_horizon_{target.lower()}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    df = pd.read_parquet(FEATURES_PATH)
    train = (
        df[["Date", "Revenue", "COGS"]]
        .dropna(subset=["Revenue"])
        .set_index("Date")
        .sort_index()
    )
    for target in ["Revenue", "COGS"]:
        plot_h548(target, train)
        plot_full_horizon(target, train)


if __name__ == "__main__":
    main()
