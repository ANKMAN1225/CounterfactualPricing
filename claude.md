# Counterfactual Pricing for E-Commerce — AI Agent Context

> **Purpose of this file:** Give any AI assistant (Claude, GPT, Gemini, Copilot, Cursor, etc.) full context about this project so it can help effectively without re-asking basic questions.

---

## 1. What This Project Is

A **causal pricing engine** built on the Walmart M5 forecasting dataset. Unlike standard demand forecasting, this project uses **causal ML (Double ML)** to estimate the true effect of price on demand, simulate counterfactual scenarios ("what if price were $8 instead of $10?"), and recommend optimal prices that maximize profit.

**One-line summary:** An AI shopkeeper that learns the best prices by understanding *why* customers buy — not just what happened in the past.

### Core ML Objectives
| Goal | Type | Description |
|---|---|---|
| Causal elasticity estimation | Causal ML (DoubleML) | Learn how demand changes when price changes, removing confounders |
| Counterfactual demand prediction | Inference | Predict demand at prices never actually tried |
| Constrained price optimization | Optimization (CVXPY) | Pick the best price given elasticity + margin rules |
| Uncertainty quantification | Statistics | Confidence intervals on recommendations |

### Key Variables
- **Treatment:** `sell_price` (weekly price)
- **Outcome:** `weekly_sales` (weekly demand)
- **Confounders:** seasonality, holidays, SNAP days, category trends, promotions

---

## 2. Dataset

Uses the **Walmart M5 Forecasting** competition data from Kaggle.

### Raw Files (in `data/raw/` — NEVER modify these)
| File | Description | Size |
|---|---|---|
| `sales_train_validation.csv` | 30,490 SKU-store time series in wide daily format (d_1…d_1913) | ~120 MB |
| `sell_prices.csv` | ~6.8M weekly price records per store-item-week | ~203 MB |
| `calendar.csv` | Maps day columns to dates, events, SNAP days (1,969 days, 2011–2016) | ~103 KB |
| `sales_train_evaluation.csv` | Extended validation (extra 28 days, not used yet) | ~122 MB |
| `sample_submission.csv` | Kaggle submission template (not used) | ~5 MB |

### Processed Files (in `data/processed/`)
| File | Description | Size | Created By |
|---|---|---|---|
| `weekly_panel.csv` | Main weekly panel: 8.35M rows, 14 columns | ~873 MB | Phase 2 |
| `weekly_panel_features.csv` | Panel + 9 engineered features: 8.35M rows, 23 columns | ~1.45 GB | Phase 3 |
| `preprocessing_report.json` | Phase 2 statistics | small | Phase 2 |
| `feature_engineering_report.json` | Phase 3 statistics | small | Phase 3 |
| `eda_report.json` | Phase 1 EDA summary | small | Phase 1 |
| `category_sales_summary.csv` | Category-level sales totals | small | Phase 1 |
| `figures/` | EDA plots from Phase 1 | — | Phase 1 |

### Key Data Facts
- **8,354,260 rows** in the weekly panel (product × store × week)
- **3,049 unique products**, **10 stores** across CA, TX, WI
- **274 unique weeks** (2011-01-29 to 2016-04-23)
- **3 categories:** FOODS, HOBBIES, HOUSEHOLD
- **21% of rows** are missing `sell_price` (normal — not all products sold every week)
- Prices change weekly (not daily)

---

## 3. Project Structure

```
Counterfactual Pricing/
├── data/
│   ├── raw/                              ← Original Kaggle CSVs (READ ONLY)
│   ├── raw/                              ← original Kaggle CSVs (read only)
│   └── processed/                        ← Clean, phase-specific outputs
│       ├── phase1_eda/
│       │   ├── eda_report.json
│       │   ├── category_sales_summary.csv
│       │   └── figures/
│       ├── phase2_preprocessing/
│       │   ├── weekly_panel.csv
│       │   └── preprocessing_report.json
│       ├── phase3_features/
│       │   ├── weekly_panel_features.csv
│       │   └── feature_engineering_report.json
│       └── phase4_validation/
│           ├── usable_products.csv
│           ├── instrument_validation_report.json
│           └── figures/
├── data_processing/                      ← Phase 0-3 scripts
│   ├── download_data.py                  ← Phase 0: Kaggle download via kagglehub
│   ├── explore_data.py                   ← Phase 1: EDA, summary stats, plots
│   ├── preprocess_data.py                ← Phase 2: Wide→long, weekly aggregation, joins
│   ├── feature_engineering.py            ← Phase 3: Lags, rolling, seasonality, price features
│   └── understanding.py                  ← Scratch/notes file
├── causal_analysis/                      ← Phase 4-5 causal scripts
│   └── instrument_validation.py          ← Phase 4: Causal assumption checks
├── Guide/
│   └── PHASE_2_AND_3_GUIDE.md            ← Detailed guide for Phases 2 & 3
├── PROJECT_ROADMAP.md                    ← Master roadmap (10 phases)
├── Professional_Counterfactual_Pricing_Project.docx  ← Production/MLOps spec
├── Counterfactual_Pricing_Project_Explanation.docx   ← Beginner-friendly overview
├── requirements.txt                      ← pandas, numpy, matplotlib, kagglehub
├── under.ipynb                           ← Scratch notebook
├── .venv/                                ← Python virtual environment
└── claude.md                             ← THIS FILE
```

---

## 4. What Has Been Completed

### ✅ Phase 0 — Project Setup & Data Download
- Folder structure created
- Raw M5 data downloaded from Kaggle via `kagglehub`
- `requirements.txt` with base dependencies
- Script: `data_processing/download_data.py`

### ✅ Phase 1 — EDA & Data Understanding
- Explored sales, prices, calendar datasets
- Generated summary statistics and plots
- Outputs: `eda_report.json`, `category_sales_summary.csv`, `figures/`
- Script: `data_processing/explore_data.py`

### ✅ Phase 2 — Data Preprocessing
- Reshaped wide daily sales (d_1…d_1913) into long format
- Aggregated daily → weekly totals per product-store
- Joined weekly prices from `sell_prices.csv`
- Joined calendar features (events, SNAP flags per state)
- Uses chunked processing (300 rows) for memory safety
- Output: `data/processed/weekly_panel.csv` (8.35M rows, 14 columns)
- Script: `data_processing/preprocess_data.py`

### ✅ Phase 3 — Feature Engineering
- Added time features: `week_of_year`, `week_sin`, `week_cos` (cyclical encoding)
- Added lag features: `lag_1_week_sales`, `lag_1_week_price` (per product-store)
- Added rolling features: `rolling_mean_4w_sales` (4-week rolling mean)
- Added price-change features: `price_change_pct`, `is_price_drop` (promotion proxy)
- Added demand trend: `sales_vs_rolling` (current vs recent average)
- Output: `data/processed/weekly_panel_features.csv` (8.35M rows, 23 columns)
- Script: `data_processing/feature_engineering.py`

---

## 5. What Remains To Be Done

### ❌ Phase 4 — Instrument Validation (Causal Assumptions)
- Test overlap assumption (price variation exists at all levels)
- Test instrument strength (price changes are not trivially small)
- Check for weak instruments
- Verify confounders are adequately controlled
- **Input:** `data/processed/weekly_panel_features.csv`

### ❌ Phase 5 — Double ML Training
- Estimate category-level and/or SKU-level price elasticity using `doubleml`
- Use LightGBM or scikit-learn as nuisance learners
- Cross-fitting for robustness
- **Expected output:** Elasticity coefficients per category/SKU
- **Key libraries:** `doubleml`, `lightgbm`, `scikit-learn`

### ❌ Phase 6 — Counterfactual Modeling
- Build demand curves: "predicted sales if price = X"
- Simulate counterfactual scenarios at various price points
- **Depends on:** Phase 5 elasticity estimates

### ❌ Phase 7 — Price Optimization
- CVXPY solver with margin and price-change constraints
- Turn elasticity into actionable recommended prices
- **Key library:** `cvxpy`

### ❌ Phase 8 — Evaluation
- Backtesting on hold-out weeks
- Elasticity sanity checks (most should be negative, -0.5 to -2.0 range)
- Simulated revenue/profit lift vs historical prices
- Constraint satisfaction checks

### ❌ Phase 9 — Dashboard
- Streamlit UI for interactive recommendations
- Product/category/store selection
- Demand curve visualization
- Constraint inputs (min margin, max price change %)
- **Key library:** `streamlit`, `plotly`

### ❌ Phase 10 — MLOps & Deployment
- Docker containerization
- GitHub Actions CI/CD
- Cloud deployment (Streamlit Cloud / Render / Railway)

---

## 6. Column Reference — `weekly_panel_features.csv`

This is the **main input file** for all future phases.

| Column | Source | Description |
|---|---|---|
| `id` | Raw | Unique product-store identifier (e.g., `HOBBIES_1_001_CA_1_validation`) |
| `item_id` | Raw | Product ID (e.g., `HOBBIES_1_001`) |
| `dept_id` | Raw | Department (e.g., `HOBBIES_1`) |
| `cat_id` | Raw | Category: `FOODS`, `HOBBIES`, `HOUSEHOLD` |
| `store_id` | Raw | Store: `CA_1`…`CA_4`, `TX_1`…`TX_3`, `WI_1`…`WI_3` |
| `state_id` | Raw | State: `CA`, `TX`, `WI` |
| `wm_yr_wk` | Raw | Walmart year-week ID (integer) |
| `week_start_date` | Phase 2 | Start date of the week |
| `month` | Phase 2 | Month (1–12) |
| `year` | Phase 2 | Year (2011–2016) |
| `weekly_sales` | Phase 2 | **Outcome variable** — total units sold that week |
| `sell_price` | Phase 2 | **Treatment variable** — price that week |
| `is_event_week` | Phase 2 | 1 if any holiday/event occurred that week |
| `snap_week` | Phase 2 | 1 if SNAP benefits applied (state-matched) |
| `week_of_year` | Phase 3 | ISO week number (1–53) |
| `week_sin` | Phase 3 | sin(2π × week_of_year / 52) — cyclical seasonality |
| `week_cos` | Phase 3 | cos(2π × week_of_year / 52) — cyclical seasonality |
| `lag_1_week_sales` | Phase 3 | Previous week's sales (per product-store) |
| `lag_1_week_price` | Phase 3 | Previous week's price (per product-store) |
| `rolling_mean_4w_sales` | Phase 3 | 4-week rolling average of past sales |
| `price_change_pct` | Phase 3 | % price change vs previous week |
| `is_price_drop` | Phase 3 | 1 if price decreased (promotion proxy) |
| `sales_vs_rolling` | Phase 3 | weekly_sales / rolling_mean_4w_sales |

---

## 7. How to Run Existing Scripts

All scripts must be run from the **project root** directory.

```powershell
cd "D:\WORK\VScode\Counterfactual Pricing"

# Activate virtual environment
.venv\Scripts\Activate.ps1

# Phase 0 — Download data (already done)
python data_processing/download_data.py

# Phase 1 — EDA (already done)
python data_processing/explore_data.py

# Phase 2 — Preprocessing (already done, takes several minutes)
python data_processing/preprocess_data.py

# Phase 3 — Feature engineering (already done, takes several minutes)
python data_processing/feature_engineering.py

# Phase 4 — Instrument validation (ready to run)
python causal_analysis/instrument_validation.py
```

---

## 8. Design Principles & Conventions

1. **Raw data is sacred:** Never modify files in `data/raw/`. All outputs go to `data/processed/`.
2. **NO synthetic/fake data:** Never generate, simulate, or use synthetic data. All analysis, features, and modeling must use only the real Walmart M5 dataset. If data is missing or incomplete, handle it with proper imputation or filtering — do not fabricate replacements.
3. **Scripts in `data_processing/`:** All data pipeline scripts live here (flat structure, no src/ package yet).
4. **Chunked processing:** Large files are read in chunks to avoid OOM (see `SALES_CHUNK_ROWS` in scripts).
5. **Reports:** Each phase produces a JSON report for quick verification.
6. **The main rule is that the USER runs the file and sees the output. The AI agent just checks if the code is working.**
7. **Sequential pipeline:** Each phase depends on the previous one's output.
8. **Weekly granularity:** Everything is aggregated to weekly level because prices change weekly in M5.
9. **Path resolution:** Scripts use `Path(__file__).resolve().parents[1]` for project root.

---

## 9. Known Issues & Gotchas

- **21% missing prices:** Normal — some product-store-weeks have no price record. Rows are kept with NaN price.
- **`lag_1_week_price` missing rate = 21.4%:** Cascades from missing sell_price.
- **`sales_vs_rolling` missing rate = 30%:** Cascades from rolling mean NaNs in early weeks + missing price.
- **Large files:** `weekly_panel.csv` is ~873MB, `weekly_panel_features.csv` is ~1.45GB. Use chunked reads for processing.
- **No cost/margin data:** Will need to assume a margin percentage (e.g., 30%) or derive proxy for optimization phase.
- **No competitor prices:** Skip for v1 or simulate synthetic data later.

---

## 10. Suggested Architecture for Future Phases

The PROJECT_ROADMAP.md envisions migrating to a package structure:

```
src/counterfactual_pricing/
├── config/           # Paths, hyperparameters
├── data/             # Load, clean, reshape
├── features/         # Seasonality, lags, events
├── causal/           # DoubleML elasticity models
├── counterfactual/   # Demand curve simulation
├── optimization/     # CVXPY price optimizer
├── evaluation/       # Metrics & backtests
└── dashboard/        # Streamlit app
```

This migration can happen at Phase 4+ but is not required yet — the current flat `data_processing/` structure works for Phases 0–3.

---

## 11. Required Libraries (Current + Future)

### Currently Installed (`requirements.txt`)
```
pandas>=2.1
numpy>=1.26
matplotlib>=3.8
kagglehub
```

### Needed for Future Phases
```
# Phase 4-5: Causal ML
doubleml
lightgbm
scikit-learn

# Phase 7: Optimization
cvxpy

# Phase 9: Dashboard
streamlit
plotly

# Phase 10: Quality & Deployment
pytest
ruff  # or black
docker  # system-level
```

---

## 12. Quick Reference for AI Agents

### If asked to work on Phase 4 (Instrument Validation):
- Read `data/processed/phase3_features/weekly_panel_features.csv` | **Main modeling table** for all future work |within product-store groups
- Test if price changes are large enough for causal identification
- Verify confounder coverage

### If asked to work on Phase 5 (DoubleML):
- Use `doubleml` library with `DoubleMLPLR` (Partially Linear Regression)
- Treatment = `sell_price`, Outcome = `weekly_sales`
- Confounders = all Phase 3 features + `is_event_week`, `snap_week`, `month`, `year`
- Start with category-level (3 models) before SKU-level
- Use LightGBM as ML learner for nuisance models

### If asked to create new scripts:
- Place in `data_processing/` (current convention) or `src/` if refactoring
- Always read from `data/processed/`, never from `data/raw/` (except Phase 0-2)
- Produce a JSON report alongside main outputs
- Use `Path(__file__).resolve().parents[1]` for project root
- **NEVER generate synthetic or fake data** — use only real M5 data

### If asked about the data:
- Point to `weekly_panel_features.csv` as the main modeling table
- Refer to column reference in Section 6 above
- Note the 21% missing price rate

---

*Last updated: May 24, 2026*
*Phases completed: 0, 1, 2, 3*
*Next phase: 4 (Instrument Validation)*
