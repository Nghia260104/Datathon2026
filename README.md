# Datathon 2026 — Vietnamese Fashion E-commerce

End-to-end analysis and forecasting pipeline for the 2026 datathon dataset.

- **Task 2 — Visualization & Analysis (60 pts):** 8 narrative threads × 4-level commentary (Descriptive → Diagnostic → Predictive → Prescriptive).
- **Task 3 — Sales Forecasting (20 pts):** daily Revenue and COGS for 2023-01-01 → 2024-07-01 (548 days).

## Deliverables

| Output | Path |
|---|---|
| Submission CSV (Task 3) | [`output/submission.csv`](output/submission.csv) |
| Task 2 analysis report | [`output/report/analysis_report.md`](output/report/analysis_report.md) |
| Task 3 technical report | [`output/report/technical_report.md`](output/report/technical_report.md) |
| Task 2 charts (PNG, 20 files) | [`output/charts/`](output/charts/) |
| SHAP / PDP figures | [`output/explain/`](output/explain/) |
| ML CV scores + ensemble weights | [`output/ml/`](output/ml/) |
| T3 baseline scores + 548-day forecasts | [`output/cv/`](output/cv/), [`output/forecasts/`](output/forecasts/) |
| EDA report | [`output/eda/eda_report.md`](output/eda/eda_report.md) |
| T0 sanity audit | [`output/audit/audit_report.md`](output/audit/audit_report.md) |
| Feature table | [`output/features/daily_features.parquet`](output/features/daily_features.parquet) |

## Repo layout

```
data/                   # raw CSVs (Analytical / Master / Operational / Transaction)
data_description/       # schema + cardinality references
requests/               # task specs from the datathon
grading/                # rubrics
plans.md                # high-level plan
tasks/                  # per-stage task files (T0…T7) with status headers
src/                    # reusable Python modules (one per stage)
output/                 # all generated artefacts (audit, eda, features, cv, forecasts, ml, explain, charts, report, submission.csv)
notebooks/              # (optional, empty by default — pipeline is script-driven)
venv/                   # local Python environment (not checked in)
requirements.txt        # pinned dependencies
README.md               # this file
CLAUDE.md               # project memory consumed by the assistant during development
```

## Reproduce end-to-end

Tested on Windows 11 with Python 3.10+ (the existing `venv/` ships Python 3.10.x).
All scripts are seeded with `20260501`; configs are snapshotted under `output/<stage>/*_config.json`.

```bash
# 1. activate the existing venv (Git Bash on Windows shown; PowerShell users: venv\Scripts\Activate.ps1)
source venv/Scripts/activate

# 2. install pinned dependencies (skip if venv already provisioned)
pip install -r requirements.txt

# 3. run pipeline stages in order
python src/audit.py            # T0 — sanity audit               -> output/audit/
python src/eda_sales.py        # T1 — EDA on daily sales         -> output/eda/
python src/features.py         # T2 — daily feature table        -> output/features/
python src/run_baselines.py    # T3 — Prophet / ETS / SARIMA / naïve / mean baselines + 548-day forecasts
python src/run_ml.py           # T4 — LightGBM + XGBoost + ensemble; writes output/submission.csv
python src/explain.py          # T5 — SHAP + PDP artefacts       -> output/explain/
python src/narratives.py       # T6 — Task 2 charts + analysis_report.md
```

A clean run reproduces `output/submission.csv` byte-for-byte.

## Key results

### Task 3 — forecast accuracy on rolling-origin TS-CV

| Target | Best model | Mean MAE | vs Prophet baseline |
|---|---|---:|---:|
| Revenue | Ensemble (LGB 0.50 + XGB 0.40 + Prophet 0.10) | **558,540 VND** | −14.1% |
| COGS | Ensemble (LGB 0.95 + Prophet 0.05) | **487,901 VND** | −14.2% |

Folds: H90 / H180 / H365 / H548 (the H548 fold mirrors the 548-day submission horizon). See `output/report/technical_report.md` for per-fold breakdowns and explainability.

### Task 2 — top quantified prescriptions

- Rebuild planning baselines on the 2019–2022 mean (the 2013–2018 baseline overstates demand by ~36%).
- Reallocate acquisition spend toward highest-LTV channel (multi-x spread vs the lowest channel).
- Run a clearance review on the chronic-slow-mover SKU set identified in Thread 4.
- Default new promotions to stackable; concentrate spend on the top promo channel.
- Target a 2-pp fill_rate improvement in the bottom-quartile months.

Full set of recommendations (with VND-denominated impact estimates) in `output/report/analysis_report.md`.

## Hard-rule compliance

| Rule | Status |
|---|---|
| No external data | ✓ Tết / Vietnamese-holiday dates are calendar facts, hard-coded in `src/features.py` and `src/baselines.py`. |
| No test-period Revenue/COGS as features | ✓ Three-layer enforcement (T0 audit, T2 leakage checks, per-fold `effective_train_end` masking in `src/ml_model.py`). |
| Reproducibility (seeds) | ✓ Seed `20260501` in LightGBM, XGBoost, Prophet; configs in `output/cv/baselines_config.json`, `output/ml/ml_config.json`. |
| Source code attached | ✓ All under `src/`. |
| Submission row order matches sample | ✓ Asserted in `src/run_ml.py: write_submission`. |
| Explainability via SHAP / PDP / feature importance | ✓ `output/explain/shap_*.png` (summary/bar/dependence), `output/explain/pdp_*.png` (22 PDPs), `output/ml/feature_importance.csv`. |

## Documentation map

- High-level plan: [`plans.md`](plans.md)
- Per-stage status: [`tasks/T0…T7`](tasks/)
- Project memory used during development: [`CLAUDE.md`](CLAUDE.md)
