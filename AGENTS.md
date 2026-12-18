# Counterfactual Pricing — AI Agent Guidelines

> This file provides guidelines for any AI agent working on this project.
> For full project context, see `claude.md` in the project root.

---

## Project Summary

Causal pricing engine using Walmart M5 data. Uses Double ML to estimate price elasticity, simulate counterfactual demand, and optimize prices. Built in Python with pandas, doubleml, cvxpy, and Streamlit.

## Current Status

**Phases 0–10 are COMPLETE locally.** Canonical dashboard: `dashboardClaude/app.py`. Cloud deploy is optional.

| Phase | Status | Key Output |
|---|---|---|
| 0 — Setup & Download | Done | `data/raw/` populated |
| 1 — EDA | Done | `data/processed/eda_report.json` |
| 2 — Preprocessing | Done | `data/processed/phase2_preprocessing/weekly_panel.csv` (8.35M rows) |
| 3 — Feature Engineering | Done | `data/processed/phase3_features/weekly_panel_features.csv` (8.35M rows, 23 cols) |
| 4 — Instrument Validation | Done | `data/processed/phase4_validation/` |
| 5 — Double ML | Done | `data/processed/phase5_doubleml/` |
| 6 — Counterfactual Modeling | Done | `causal_analysis/counterfactual_modeling.py` |
| 7 — Price Optimization | Done | `causal_analysis/price_optimization.py` |
| 8 — Evaluation | Done | `causal_analysis/evaluation.py` |
| 9 — Dashboard | Done | `dashboardClaude/app.py` (canonical). |
| 10 — MLOps | Done (local) | Docker, GitHub Actions CI, pytest. Streamlit Cloud / Render deploy is optional. |

## Critical Rules

1. **NEVER modify files in `data/raw/`** — these are original Kaggle CSVs
2. **NEVER generate or use synthetic/fake data** — all analysis must use only real M5 data. Handle missing data with imputation or filtering, not fabrication
3. **All outputs go to `data/processed/`**
4. **Scripts live in `data_processing/`** (flat structure, no nested packages yet)
5. **Run scripts from project root:** `python data_processing/<script>.py`
6. **Large files (~1.5GB)** — use chunked reads, avoid loading entire files into memory
7. **Weekly granularity** — all data is at the product × store × week level
8. **Each phase produces a JSON report** for verification
9. **The main rule is that the USER runs the file and sees the output. The AI agent just checks if the code is working.**

## Key Files

| File | Purpose |
|---|---|
| `claude.md` | Full project context for AI agents (start here) |
| `PROJECT_ROADMAP.md` | Master roadmap with all 10 phases |
| `Guide/PHASE_2_AND_3_GUIDE.md` | Detailed Phase 2 & 3 documentation |
| `data/processed/phase3_features/weekly_panel_features.csv` | **Main modeling table** for all future work |
| `data_processing/preprocess_data.py` | Phase 2 script |
| `dashboardClaude/app.py` | Canonical Streamlit dashboard |
| `Dockerfile` | Container entrypoint: `streamlit run dashboardClaude/app.py` |

## Column Quick Reference (weekly_panel_features.csv)

- **Treatment:** `sell_price`
- **Outcome:** `weekly_sales`
- **IDs:** `id`, `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`
- **Time:** `wm_yr_wk`, `week_start_date`, `month`, `year`
- **Confounders:** `is_event_week`, `snap_week`, `week_of_year`, `week_sin`, `week_cos`
- **Lags:** `lag_1_week_sales`, `lag_1_week_price`
- **Rolling:** `rolling_mean_4w_sales`
- **Price features:** `price_change_pct`, `is_price_drop`
- **Demand trend:** `sales_vs_rolling`
