"""T5 — Explainability artefacts for the T4 LightGBM forecasters.

Reproduces deterministic full-fit models for Revenue and COGS (same seed and
config as `src/run_ml.py`), then produces:

    output/explain/shap_summary_<target>.png    — beeswarm of top-20 features
    output/explain/shap_bar_<target>.png        — mean |SHAP| bar plot
    output/explain/shap_dep_<target>_<f>.png    — dependence plots for top 5 features
    output/explain/pdp_<target>_<feature>.png   — partial dependence plots
    output/explain/shap_top_features.csv        — mean |SHAP| ranking per target
    output/explain/driver_summary.csv           — plain-language driver table
    output/explain/explain_run.log
"""
from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ml_model import LGBForecaster, make_xy  # noqa: E402

OUT = ROOT / "output" / "explain"
OUT.mkdir(parents=True, exist_ok=True)
FEATURES_PATH = ROOT / "output" / "features" / "daily_features.parquet"
TEST_START = pd.Timestamp("2023-01-01")
TEST_END = pd.Timestamp("2024-07-01")
SEED = 20260501

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(OUT / "explain_run.log", mode="w", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("t5")


# -------------------- helpers --------------------
def fit_full(df: pd.DataFrame, target: str) -> tuple[LGBForecaster, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    """Re-fit LGB on full train; return (model, X_train, X_test, X_full, dates)."""
    train_end_full = pd.Timestamp("2022-12-31")
    X_all, y_all, dates = make_xy(df, target=target, effective_train_end=train_end_full)
    train_mask = y_all.notna()
    test_mask = (dates >= TEST_START) & (dates <= TEST_END)

    X_tr, y_tr = X_all.loc[train_mask], y_all.loc[train_mask]
    anchor = ["rev_lag_730", "cogs_lag_730", "rev_lag_365"]
    good = X_tr[anchor].notna().all(axis=1)
    X_tr, y_tr = X_tr.loc[good], y_tr.loc[good]

    cutoff = pd.Timestamp("2022-10-02")
    val_mask = dates.loc[X_tr.index] >= cutoff
    X_va, y_va = X_tr.loc[val_mask], y_tr.loc[val_mask]

    np.random.seed(SEED)
    m = LGBForecaster(target=target).fit(X_tr, y_tr, X_va, y_va)
    log.info("  refit %s  n_train=%d  best_iter=%d  feats=%d",
             target, len(X_tr), m.model_.best_iteration or m.num_boost_round, X_tr.shape[1])
    return m, X_tr, X_all.loc[test_mask], X_all, dates


def shap_target(target: str, df: pd.DataFrame) -> dict:
    log.info("==== SHAP for %s ====", target)
    model, X_tr, X_te, X_all, dates = fit_full(df, target)
    booster = model.model_
    feature_names = model.feature_names_

    # Use a representative sample: full test window (548 rows) + 200 train rows
    np.random.seed(SEED)
    idx_tr = np.random.choice(X_tr.index, size=min(200, len(X_tr)), replace=False)
    X_back = X_tr.loc[idx_tr][feature_names]
    X_eval = pd.concat([X_back, X_te[feature_names]], axis=0)

    explainer = shap.TreeExplainer(booster)
    sv = explainer.shap_values(X_eval)  # log1p space
    log.info("  SHAP matrix shape=%s  base_value=%.4f", sv.shape, float(explainer.expected_value))

    # Save mean |SHAP| ranking
    mean_abs = np.abs(sv).mean(axis=0)
    rank = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    rank["target"] = target
    rank.to_csv(OUT / f"shap_rank_{target}.csv", index=False)

    # Beeswarm
    plt.figure(figsize=(9, 7))
    shap.summary_plot(sv, X_eval, feature_names=feature_names, max_display=20, show=False)
    plt.title(f"SHAP summary — {target} (log1p space, top 20)")
    plt.tight_layout()
    plt.savefig(OUT / f"shap_summary_{target}.png", dpi=120)
    plt.close()

    # Bar
    plt.figure(figsize=(8, 6))
    shap.summary_plot(sv, X_eval, feature_names=feature_names, max_display=20,
                      plot_type="bar", show=False)
    plt.title(f"Mean |SHAP| — {target} (log1p)")
    plt.tight_layout()
    plt.savefig(OUT / f"shap_bar_{target}.png", dpi=120)
    plt.close()

    # Dependence plots for top-5 features (excluding the same-target lag if it dwarfs others)
    top5 = rank["feature"].head(7).tolist()
    for feat in top5[:5]:
        try:
            plt.figure(figsize=(7, 5))
            shap.dependence_plot(feat, sv, X_eval, feature_names=feature_names,
                                 interaction_index="auto", show=False)
            plt.title(f"SHAP dependence — {target} ~ {feat}")
            plt.tight_layout()
            plt.savefig(OUT / f"shap_dep_{target}_{feat}.png", dpi=120)
        except Exception as exc:  # noqa: BLE001
            log.warning("dep plot failed %s %s: %s", target, feat, exc)
        finally:
            plt.close()
    return {"model": model, "rank": rank, "X_eval": X_eval, "shap_values": sv,
            "X_test": X_te, "X_train_sample": X_back}


# -------------------- PDPs --------------------
def pdp(model: LGBForecaster, X_ref: pd.DataFrame, feature: str,
        n_grid: int = 30, q_clip: tuple[float, float] = (0.01, 0.99)) -> pd.DataFrame:
    """1D PDP via marginalisation over X_ref (ICE-mean)."""
    if feature not in X_ref.columns:
        raise KeyError(feature)
    col = X_ref[feature].dropna()
    if pd.api.types.is_integer_dtype(col) and col.nunique() <= n_grid:
        grid = np.sort(col.unique())
    else:
        lo, hi = col.quantile(q_clip[0]), col.quantile(q_clip[1])
        grid = np.linspace(lo, hi, n_grid)
    rows = []
    for v in grid:
        Xc = X_ref.copy()
        Xc[feature] = v
        pred = model.predict(Xc)  # already back-transformed (VND space)
        rows.append({"feature": feature, "value": float(v),
                     "pred_mean": float(np.mean(pred)),
                     "pred_p25": float(np.percentile(pred, 25)),
                     "pred_p75": float(np.percentile(pred, 75))})
    return pd.DataFrame(rows)


def plot_pdp(table: pd.DataFrame, target: str, feature: str, fname: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(table["value"], table["pred_mean"] / 1e6, color="#1f77b4")
    ax.fill_between(table["value"], table["pred_p25"] / 1e6, table["pred_p75"] / 1e6,
                    alpha=0.2, color="#1f77b4")
    ax.set_xlabel(feature)
    ax.set_ylabel(f"{target} (M VND)")
    ax.set_title(f"PDP — {target} ~ {feature}")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fname, dpi=120)
    plt.close(fig)


# -------------------- main --------------------
def main():
    log.info("Loading features parquet")
    df = pd.read_parquet(FEATURES_PATH)
    pdp_features = [
        "promo_max_pct_discount",
        "promo_n_active",
        "dow",
        "near_tet",
        "in_apr30_may1_window",
        "is_post_2019",
        "inv_fill_rate",
        "inv_stockout_pct",
        "inv_sell_through",
        "days_since_regime_break",
        "orders_template",
    ]

    rank_frames = []
    pdp_rows = []

    for target in ["Revenue", "COGS"]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = shap_target(target, df)
        rank_frames.append(res["rank"])

        # PDPs reference: combined X_train sample + test window for stable mean
        X_ref = pd.concat([res["X_train_sample"], res["X_test"]], axis=0)
        log.info("  PDPs over %d reference rows", len(X_ref))
        for feat in pdp_features:
            if feat not in X_ref.columns:
                continue
            try:
                t = pdp(res["model"], X_ref, feat)
                t["target"] = target
                pdp_rows.append(t)
                plot_pdp(t, target, feat, OUT / f"pdp_{target}_{feat}.png")
            except Exception as exc:  # noqa: BLE001
                log.warning("pdp failed %s %s: %s", target, feat, exc)

    rank = pd.concat(rank_frames, ignore_index=True)
    rank.to_csv(OUT / "shap_top_features.csv", index=False)
    log.info("Top SHAP features (head):\n%s",
             rank.groupby("target").head(10).to_string(index=False))

    if pdp_rows:
        pdp_long = pd.concat(pdp_rows, ignore_index=True)
        pdp_long.to_csv(OUT / "pdp_table.csv", index=False)

    # Build a plain-language driver summary by reading PDP min/max + mean.
    drivers = []
    if pdp_rows:
        pdp_long = pd.concat(pdp_rows, ignore_index=True)
        for (target, feat), grp in pdp_long.groupby(["target", "feature"]):
            grp = grp.sort_values("value")
            lo, hi = grp["pred_mean"].iloc[0], grp["pred_mean"].iloc[-1]
            v_lo, v_hi = grp["value"].iloc[0], grp["value"].iloc[-1]
            mid = grp["pred_mean"].mean()
            delta_pct = float((hi - lo) / max(mid, 1e-6) * 100)
            drivers.append({
                "target": target,
                "feature": feat,
                "value_lo": round(float(v_lo), 4),
                "value_hi": round(float(v_hi), 4),
                "pred_at_lo_mvnd": round(lo / 1e6, 3),
                "pred_at_hi_mvnd": round(hi / 1e6, 3),
                "delta_pct_of_mean": round(delta_pct, 2),
            })
    drv_df = pd.DataFrame(drivers).sort_values(
        ["target", "delta_pct_of_mean"], ascending=[True, False],
        key=lambda s: s.abs() if s.name == "delta_pct_of_mean" else s,
    )
    drv_df.to_csv(OUT / "driver_summary.csv", index=False)
    log.info("Driver summary:\n%s", drv_df.to_string(index=False))
    log.info("Done. Files in %s", OUT)


if __name__ == "__main__":
    main()
