"""T4 — Train LightGBM (and XGBoost) on T2 features, CV on T3 folds,
generate 548-day forecast, ensemble with prophet_full, write submission.csv.

Outputs:
    output/ml/cv_scores.csv             per-fold per-model metrics
    output/ml/cv_summary.csv            mean across folds
    output/ml/blend_weights.json        optimal CV ensemble weights per target
    output/ml/feature_importance.csv    LGB gain importance (full-fit)
    output/ml/cv_run.log                run log
    output/forecasts/ml_<model>_<target>.csv   548-day forecasts
    output/forecasts/ml_stacked.csv     wide table
    output/submission.csv               final ensemble submission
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

from cv import make_folds, score  # noqa: E402
from ml_model import LGBForecaster, XGBForecaster, make_xy, search_blend_weight  # noqa: E402

OUT_ML = ROOT / "output" / "ml"
OUT_FC = ROOT / "output" / "forecasts"
OUT_SUB = ROOT / "output" / "submission.csv"
OUT_ML.mkdir(parents=True, exist_ok=True)
OUT_FC.mkdir(parents=True, exist_ok=True)

FEATURES_PATH = ROOT / "output" / "features" / "daily_features.parquet"
BASELINES_STACKED = ROOT / "output" / "forecasts" / "baselines_stacked.csv"
SAMPLE_SUB = ROOT / "data" / "Analytical" / "sample_submission.csv"

TEST_START = pd.Timestamp("2023-01-01")
TEST_END = pd.Timestamp("2024-07-01")
SEED = 20260501

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(OUT_ML / "cv_run.log", mode="w", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("t4")
for n in ["lightgbm", "xgboost"]:
    logging.getLogger(n).setLevel(logging.WARNING)


def model_factories():
    return [
        ("lgb_l1", lambda target: LGBForecaster(target=target)),
        ("xgb_mae", lambda target: XGBForecaster(target=target)),
    ]


def cv_one_target(
    df: pd.DataFrame, target: str
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """Run TS-CV for all ML models on one target.

    Returns:
        scores_df: long table of per-fold metrics
        oof_per_fold: nested dict {fold_name: {model_name: pred_array}}
        truth_per_fold: dict {fold_name: y_true array}
    """
    folds = make_folds(holdout_days=(90, 180, 365, 548))
    rows = []
    oof: dict[str, dict[str, np.ndarray]] = {}
    truth: dict[str, np.ndarray] = {}

    for fold in folds:
        # Re-derive features per fold so lag_365 leak-mask uses this fold's train_end.
        X_all, y_all, dates = make_xy(df, target=target, effective_train_end=fold.train_end)
        train_mask = y_all.notna()
        tr_mask = train_mask & (dates <= fold.train_end)
        va_mask = train_mask & (dates >= fold.test_start) & (dates <= fold.test_end)
        if not va_mask.any():
            continue
        X_tr, y_tr = X_all.loc[tr_mask], y_all.loc[tr_mask]
        X_va, y_va = X_all.loc[va_mask], y_all.loc[va_mask]
        # Drop training rows where rev_lag_730 is NaN — the model needs the
        # long-horizon anchors. ~730 early train rows lost; small price.
        anchor_cols = ["rev_lag_730", "cogs_lag_730", "rev_lag_365"]
        good = X_tr[anchor_cols].notna().all(axis=1)
        X_tr, y_tr = X_tr.loc[good], y_tr.loc[good]

        oof.setdefault(fold.name, {})
        truth[fold.name] = y_va.values.astype(float)

        for model_name, factory in model_factories():
            t0 = time.time()
            try:
                m = factory(target).fit(X_tr, y_tr, X_va, y_va)
                pred = m.predict(X_va)
                s = score(y_va.reset_index(drop=True),
                          pd.Series(pred, index=range(len(pred))))
                rows.append({
                    "model": model_name, "target": target,
                    "fold": fold.name, "horizon_days": fold.horizon,
                    "fit_predict_seconds": round(time.time() - t0, 2),
                    **{k: round(v, 4) for k, v in s.items()},
                })
                oof[fold.name][model_name] = pred
                log.info(
                    "  %-10s %-8s %-5s  MAE=%.0f  RMSE=%.0f  R2=%.3f  (%.1fs)",
                    model_name, target, fold.name, s["MAE"], s["RMSE"], s["R2"],
                    time.time() - t0,
                )
            except Exception as exc:  # noqa: BLE001
                log.exception("FAILED %s %s %s: %s", model_name, target, fold.name, exc)

        # Add prophet_full baseline pred for ensemble search (read from
        # prophet_full's CV output if available; otherwise skip for ensemble)
    return pd.DataFrame(rows), oof, truth


def fit_full_and_forecast(
    df: pd.DataFrame, target: str
) -> tuple[dict[str, np.ndarray], pd.DataFrame, pd.DataFrame]:
    """Fit ML models on full train and predict the 548-day test window.

    Returns dict of model_name -> pred array indexed by submission dates,
    plus feature importance table and per-date prediction frame.
    """
    # Full-fit: train_end = last training day; test rows naturally have
    # lag_365 NaN beyond 2024-01, which the lag_730 fallback fills.
    train_end_full = pd.Timestamp("2022-12-31")
    X_all, y_all, dates = make_xy(df, target=target, effective_train_end=train_end_full)
    train_mask = y_all.notna()
    test_mask = (dates >= TEST_START) & (dates <= TEST_END)

    X_tr, y_tr = X_all.loc[train_mask], y_all.loc[train_mask]
    anchor_cols = ["rev_lag_730", "cogs_lag_730", "rev_lag_365"]
    good = X_tr[anchor_cols].notna().all(axis=1)
    X_tr, y_tr = X_tr.loc[good], y_tr.loc[good]
    log.info("  full-fit  target=%s  n_train=%d  n_features=%d",
             target, len(X_tr), X_tr.shape[1])

    # Carve a small validation tail (last 90 days of train) to choose num_rounds
    cutoff = pd.Timestamp("2022-10-02")
    val_mask = dates.loc[X_tr.index] >= cutoff
    X_va = X_tr.loc[val_mask]
    y_va = y_tr.loc[val_mask]

    X_te = X_all.loc[test_mask]
    test_dates = dates.loc[test_mask]

    out: dict[str, np.ndarray] = {}
    fi_rows: list[dict] = []

    for model_name, factory in model_factories():
        t0 = time.time()
        try:
            m = factory(target).fit(X_tr, y_tr, X_va, y_va)
            pred = m.predict(X_te)
            out[model_name] = pred
            log.info(
                "  full-fit %-10s %-8s -> mean=%.0f  median=%.0f  (%.1fs)",
                model_name, target, pred.mean(), float(np.median(pred)),
                time.time() - t0,
            )
            # Feature importance (LGB only)
            if model_name == "lgb_l1":
                imp = m.model_.feature_importance(importance_type="gain")
                for f, g in zip(m.feature_names_, imp):
                    fi_rows.append({"target": target, "feature": f, "gain": float(g)})
        except Exception as exc:  # noqa: BLE001
            log.exception("FAILED full-fit %s %s: %s", model_name, target, exc)

    pred_df = pd.DataFrame({"Date": test_dates.values})
    for k, v in out.items():
        pred_df[f"ml_{k}__{target}"] = v
    fi_df = pd.DataFrame(fi_rows)
    return out, pred_df, fi_df


def build_ensemble(
    cv_oof: dict[str, dict[str, np.ndarray]],
    truth: dict[str, np.ndarray],
    baseline_lookup: dict[str, np.ndarray],
    target: str,
) -> dict[str, float]:
    """Concatenate CV OOF preds across all folds, search blend weights.

    `baseline_lookup` maps fold_name -> prophet_full pred array for the same
    fold dates (computed from baseline forecasts within the train window).
    Falls back to LGB-only if baseline not aligned.
    """
    # Stack truth + each model's OOF in fold order
    models = sorted({m for d in cv_oof.values() for m in d.keys()})
    available_baselines = [k for k in baseline_lookup if k in cv_oof]
    if available_baselines:
        all_models = list(models) + ["prophet_full"]
    else:
        all_models = list(models)

    stacked: dict[str, list[np.ndarray]] = {m: [] for m in all_models}
    truth_concat: list[np.ndarray] = []
    for fold_name, fold_truth in truth.items():
        if fold_name not in cv_oof:
            continue
        ok = True
        for m in models:
            if m not in cv_oof[fold_name]:
                ok = False
                break
        if not ok:
            continue
        if "prophet_full" in all_models:
            bp = baseline_lookup.get(fold_name)
            if bp is None or len(bp) != len(fold_truth):
                continue
        truth_concat.append(fold_truth)
        for m in models:
            stacked[m].append(cv_oof[fold_name][m])
        if "prophet_full" in all_models:
            stacked["prophet_full"].append(baseline_lookup[fold_name])

    if not truth_concat:
        return {m: 1.0 / len(all_models) for m in all_models}

    truth_arr = np.concatenate(truth_concat)
    stacked_arr = {m: np.concatenate(stacked[m]) for m in all_models}
    weights = search_blend_weight(stacked_arr, all_models, truth_arr)

    # Report blend MAE
    blend = sum(weights[m] * stacked_arr[m] for m in all_models)
    log.info("  ensemble target=%s  weights=%s  blend MAE=%.0f", target,
             {k: round(v, 3) for k, v in weights.items()}, float(np.mean(np.abs(blend - truth_arr))))
    return weights


def baseline_cv_preds(target: str) -> dict[str, np.ndarray]:
    """Read prophet_full predictions for each CV fold from baselines.csv-derived
    forecasts. Since baselines.csv only stores scores (not preds per fold), we
    re-create prophet_full per-fold preds by re-running its predict on each fold's
    test window using only that fold's train history.
    Strategy: fit prophet_full once per fold here.
    """
    from baselines import ProphetBaseline

    feat = pd.read_parquet(FEATURES_PATH)
    train_full = feat[["Date", target]].dropna(subset=[target]).set_index("Date").sort_index()[target]

    folds = make_folds(holdout_days=(90, 180, 365, 548))
    out: dict[str, np.ndarray] = {}
    for fold in folds:
        try:
            t0 = time.time()
            y_train = train_full[train_full.index <= fold.train_end]
            test_idx = pd.date_range(fold.test_start, fold.test_end, freq="D")
            np.random.seed(SEED)
            m = ProphetBaseline(train_from=None).fit(y_train)
            pred = m.predict(test_idx).values
            out[fold.name] = pred
            log.info("  prophet_full per-fold %s %s: %d preds (%.1fs)",
                     target, fold.name, len(pred), time.time() - t0)
        except Exception as exc:  # noqa: BLE001
            log.exception("prophet_full per-fold failed %s %s: %s", target, fold.name, exc)
    return out


def write_submission(
    final_revenue: pd.Series, final_cogs: pd.Series
) -> pd.DataFrame:
    template = pd.read_csv(SAMPLE_SUB)
    template["Date"] = pd.to_datetime(template["Date"])
    rev_lookup = dict(zip(final_revenue.index, final_revenue.values))
    cog_lookup = dict(zip(final_cogs.index, final_cogs.values))
    sub = template[["Date"]].copy()
    sub["Revenue"] = sub["Date"].map(rev_lookup).round(2)
    sub["COGS"] = sub["Date"].map(cog_lookup).round(2)
    # Validate row order: Date column must equal sample template order
    assert (sub["Date"].values == template["Date"].values).all(), "Row order mismatch!"
    assert sub["Revenue"].notna().all(), "NaN in Revenue!"
    assert sub["COGS"].notna().all(), "NaN in COGS!"
    sub_out = sub.copy()
    sub_out["Date"] = sub_out["Date"].dt.strftime("%Y-%m-%d")
    sub_out.to_csv(OUT_SUB, index=False)
    log.info("Wrote %s  (%d rows)", OUT_SUB, len(sub_out))
    return sub


def main():
    log.info("Loading features parquet")
    df = pd.read_parquet(FEATURES_PATH)
    log.info("rows=%d cols=%d", *df.shape)

    all_scores = []
    cv_oof: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    truth: dict[str, dict[str, np.ndarray]] = {}
    full_preds: dict[str, dict[str, np.ndarray]] = {}
    pred_frames: list[pd.DataFrame] = []
    fi_frames: list[pd.DataFrame] = []
    blend_weights: dict[str, dict[str, float]] = {}

    # Read baseline 548-day forecasts (for ensemble in full-prediction phase)
    baselines_stacked = pd.read_csv(BASELINES_STACKED)
    baselines_stacked["Date"] = pd.to_datetime(baselines_stacked["Date"])

    for target in ["Revenue", "COGS"]:
        log.info("==== CV  target=%s ====", target)
        scores_df, oof, t = cv_one_target(df, target)
        all_scores.append(scores_df)
        cv_oof[target] = oof
        truth[target] = t

        log.info("==== Per-fold prophet_full preds  target=%s ====", target)
        baseline_oof = baseline_cv_preds(target)

        log.info("==== Ensemble search  target=%s ====", target)
        weights = build_ensemble(oof, t, baseline_oof, target)
        blend_weights[target] = weights

        log.info("==== Full-fit + 548-day forecast  target=%s ====", target)
        preds, pf, fi = fit_full_and_forecast(df, target)
        full_preds[target] = preds
        pred_frames.append(pf)
        fi_frames.append(fi)

    # Persist CV scores
    scores = pd.concat(all_scores, ignore_index=True)
    scores.to_csv(OUT_ML / "cv_scores.csv", index=False)
    log.info("Wrote %s (%d rows)", OUT_ML / "cv_scores.csv", len(scores))

    if "MAE" in scores.columns:
        agg_cols = [c for c in ["MAE", "RMSE", "R2", "MAPE", "SMAPE"] if c in scores.columns]
        summary = (
            scores.dropna(subset=["MAE"])
            .groupby(["target", "model"])[agg_cols]
            .mean().round(4).reset_index()
            .sort_values(["target", "MAE"])
        )
        summary.to_csv(OUT_ML / "cv_summary.csv", index=False)
        log.info("\n%s", summary.to_string(index=False))

    # Persist blend weights
    (OUT_ML / "blend_weights.json").write_text(json.dumps(blend_weights, indent=2))

    # Persist feature importance
    fi_concat = pd.concat([f for f in fi_frames if not f.empty], ignore_index=True)
    if not fi_concat.empty:
        fi_concat.sort_values(["target", "gain"], ascending=[True, False])\
            .to_csv(OUT_ML / "feature_importance.csv", index=False)

    # Persist 548-day forecasts (one CSV per model×target + a stacked file)
    submission_dates = pd.read_csv(SAMPLE_SUB)
    submission_dates["Date"] = pd.to_datetime(submission_dates["Date"])
    horizon = submission_dates["Date"].values

    stacked = submission_dates[["Date"]].copy()
    for target, preds in full_preds.items():
        for model_name, arr in preds.items():
            df_out = pd.DataFrame({"Date": horizon, target: arr})
            df_out.to_csv(OUT_FC / f"ml_{model_name}_{target}.csv", index=False)
            stacked[f"ml_{model_name}__{target}"] = arr
    stacked.to_csv(OUT_FC / "ml_stacked.csv", index=False)

    # ----- Final ensemble for submission -----
    # Apply blend weights from CV onto full-fit predictions + prophet_full
    # full-horizon predictions from the baseline stacked file.
    final = {}
    for target in ["Revenue", "COGS"]:
        weights = blend_weights[target]
        components: dict[str, np.ndarray] = {}
        for k, v in full_preds[target].items():
            components[k] = v
        prophet_col = f"prophet_full__{target}"
        if prophet_col in baselines_stacked.columns:
            components["prophet_full"] = baselines_stacked[prophet_col].values
        # Fill any missing components with zero weight
        used_models = [m for m in weights if m in components]
        # Renormalize over available
        wsum = sum(weights[m] for m in used_models)
        if wsum <= 0:
            wsum = 1.0
        blended = sum(weights[m] / wsum * components[m] for m in used_models)
        blended = np.clip(blended, 0, None)
        final[target] = pd.Series(blended, index=pd.DatetimeIndex(horizon))
        log.info(
            "  final %s blend  mean=%.0f  total=%.2fB  (weights renormed: %s)",
            target, blended.mean(), blended.sum() / 1e9,
            {m: round(weights[m] / wsum, 3) for m in used_models},
        )

    sub = write_submission(final["Revenue"], final["COGS"])
    log.info("Submission preview:\n%s", sub.head().to_string(index=False))

    # Run config snapshot
    cfg = {
        "seed": SEED,
        "models": [n for n, _ in model_factories()],
        "blend_weights": blend_weights,
        "feature_file": str(FEATURES_PATH),
        "test_window": [TEST_START.date().isoformat(), TEST_END.date().isoformat()],
    }
    (OUT_ML / "ml_config.json").write_text(json.dumps(cfg, indent=2))
    log.info("Done.")


if __name__ == "__main__":
    main()
