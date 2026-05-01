"""T3 — Run all baselines × all folds × {Revenue, COGS}.

Outputs:
    output/cv/baselines.csv       per-fold per-model scores
    output/cv/baselines_summary.csv      mean across folds
    output/forecasts/baseline_<model>_<target>.csv    548-day forecasts
    output/cv/baselines_run.log   run log
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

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
from cv import Fold, make_folds, score  # noqa: E402

OUT_CV = ROOT / "output" / "cv"
OUT_FC = ROOT / "output" / "forecasts"
OUT_CV.mkdir(parents=True, exist_ok=True)
OUT_FC.mkdir(parents=True, exist_ok=True)

FEATURES_PATH = ROOT / "output" / "features" / "daily_features.parquet"
TEST_START = pd.Timestamp("2023-01-01")
TEST_END = pd.Timestamp("2024-07-01")
SEED = 20260501

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(OUT_CV / "baselines_run.log", mode="w", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("t3")
# Silence noisy fitters
for n in ["cmdstanpy", "prophet", "prophet.plot", "fbprophet", "matplotlib"]:
    logging.getLogger(n).setLevel(logging.CRITICAL)


def model_factories():
    return [
        ("seasonal_naive_364", lambda: SeasonalNaive()),
        ("seasonal_mean_3y", lambda: SeasonalMean(n_years=3)),
        ("ets_weekly_post2019", lambda: ETSBaseline(train_from="2019-01-01")),
        ("prophet_full", lambda: ProphetBaseline(train_from=None)),
        ("prophet_post2019", lambda: ProphetBaseline(train_from="2019-01-01")),
        ("sarima_111_111x7_post2019", lambda: SARIMABaseline(train_from="2019-01-01")),
    ]


def run_cv(y: pd.Series, target: str, folds: list[Fold]) -> tuple[pd.DataFrame, dict]:
    rows = []
    fold_predictions: dict = {}
    for model_name, factory in model_factories():
        for fold in folds:
            t0 = time.time()
            try:
                np.random.seed(SEED)
                y_train = y[y.index <= fold.train_end]
                y_test = y[(y.index >= fold.test_start) & (y.index <= fold.test_end)]
                m = factory().fit(y_train)
                pred = m.predict(y_test.index)
                s = score(y_test, pred)
                rows.append({
                    "model": model_name,
                    "target": target,
                    "fold": fold.name,
                    "horizon_days": fold.horizon,
                    "train_end": fold.train_end.date().isoformat(),
                    "test_start": fold.test_start.date().isoformat(),
                    "test_end": fold.test_end.date().isoformat(),
                    "fit_predict_seconds": round(time.time() - t0, 2),
                    **{k: round(v, 4) for k, v in s.items()},
                })
                fold_predictions.setdefault((model_name, fold.name), pred)
                log.info(
                    "  %-28s %-8s %-5s  MAE=%.0f  RMSE=%.0f  R2=%.3f  MAPE=%.2f%%  (%.1fs)",
                    model_name, target, fold.name,
                    s["MAE"], s["RMSE"], s["R2"], s["MAPE"], time.time() - t0,
                )
            except Exception as exc:  # noqa: BLE001
                log.exception("FAILED %s %s %s: %s", model_name, target, fold.name, exc)
                rows.append({
                    "model": model_name, "target": target, "fold": fold.name,
                    "horizon_days": fold.horizon,
                    "error": str(exc)[:200],
                })
    return pd.DataFrame(rows), fold_predictions


def fit_full_and_forecast(y: pd.Series, target: str) -> dict[str, pd.Series]:
    """Fit each model on full train, forecast 2023-01-01..2024-07-01."""
    horizon = pd.date_range(TEST_START, TEST_END, freq="D")
    out: dict[str, pd.Series] = {}
    for model_name, factory in model_factories():
        t0 = time.time()
        try:
            np.random.seed(SEED)
            m = factory().fit(y)
            pred = m.predict(horizon)
            out[model_name] = pred
            log.info(
                "  full-fit %-28s %-8s -> mean=%.0f  median=%.0f  (%.1fs)",
                model_name, target, pred.mean(), pred.median(), time.time() - t0,
            )
        except Exception as exc:  # noqa: BLE001
            log.exception("FAILED full %s %s: %s", model_name, target, exc)
    return out


def main():
    log.info("Loading features parquet")
    df = pd.read_parquet(FEATURES_PATH)
    df = df[["Date", "Revenue", "COGS"]].copy()
    train = df.dropna(subset=["Revenue"]).set_index("Date").sort_index()
    log.info("Train rows: %d  span %s -> %s", len(train), train.index.min().date(), train.index.max().date())

    folds = make_folds(holdout_days=(90, 180, 365, 548))
    for f in folds:
        log.info("Fold %s: train<=%s  test=%s..%s  (h=%d)", f.name, f.train_end.date(),
                 f.test_start.date(), f.test_end.date(), f.horizon)

    all_scores = []
    full_forecasts: dict[str, dict[str, pd.Series]] = {}
    for target in ["Revenue", "COGS"]:
        log.info("==== CV  target=%s ====", target)
        y = train[target].astype(float)
        scores_df, _ = run_cv(y, target, folds)
        all_scores.append(scores_df)

        log.info("==== Full-fit + 548-day forecast  target=%s ====", target)
        full_forecasts[target] = fit_full_and_forecast(y, target)

    scores = pd.concat(all_scores, ignore_index=True)
    scores_path = OUT_CV / "baselines.csv"
    scores.to_csv(scores_path, index=False)
    log.info("Wrote %s  (%d rows)", scores_path, len(scores))

    # Summary: mean across folds per (model, target)
    if "MAE" in scores.columns:
        agg_cols = [c for c in ["MAE", "RMSE", "R2", "MAPE", "SMAPE"] if c in scores.columns]
        summary = (
            scores.dropna(subset=["MAE"])
            .groupby(["target", "model"])[agg_cols]
            .mean()
            .round(4)
            .reset_index()
            .sort_values(["target", "MAE"])
        )
        summary.to_csv(OUT_CV / "baselines_summary.csv", index=False)
        log.info("\n%s", summary.to_string(index=False))

    # Persist 548-day forecasts
    submission_template = pd.read_csv(ROOT / "data" / "Analytical" / "sample_submission.csv")
    submission_template["Date"] = pd.to_datetime(submission_template["Date"])
    for target, preds in full_forecasts.items():
        for model_name, series in preds.items():
            df_out = pd.DataFrame({"Date": series.index, target: series.values})
            df_out.to_csv(
                OUT_FC / f"baseline_{model_name}_{target}.csv",
                index=False,
            )
    # Also write a stacked file: one row per Date with one column per (model, target)
    stacked = submission_template[["Date"]].copy()
    for target, preds in full_forecasts.items():
        for model_name, series in preds.items():
            stacked[f"{model_name}__{target}"] = stacked["Date"].map(series.to_dict())
    stacked.to_csv(OUT_FC / "baselines_stacked.csv", index=False)
    log.info("Wrote forecasts to %s", OUT_FC)

    # Run config snapshot for reproducibility
    cfg = {
        "seed": SEED,
        "models": [n for n, _ in model_factories()],
        "folds": [{"name": f.name, "train_end": f.train_end.date().isoformat(),
                   "test_start": f.test_start.date().isoformat(),
                   "test_end": f.test_end.date().isoformat()} for f in folds],
        "test_window": [TEST_START.date().isoformat(), TEST_END.date().isoformat()],
        "feature_file": str(FEATURES_PATH),
    }
    (OUT_CV / "baselines_config.json").write_text(json.dumps(cfg, indent=2))
    log.info("Done.")


if __name__ == "__main__":
    main()
