# Project Roadmap: Counterfactual Pricing for E-Commerce

**Status:** Planning complete — implementation not started  
**Last updated:** May 18, 2026  
**Mentor workflow:** One phase at a time; wait for explicit approval before moving forward

---

## Current State (What You Already Have)

| Asset | Status |
|---|---|
| `Counterfactual_Pricing_Project_Explanation.docx` | Present — beginner-friendly overview |
| `Professional_Counterfactual_Pricing_Project.docx` | Present — production/MLOps version |
| `data/raw/calendar.csv` | Present (1,969 days, 2011–2016) |
| `data/raw/sales_train_validation.csv` | Present (~30,490 SKU-store series, wide daily format) |
| `data/raw/sell_prices.csv` | Present (~6.8M weekly price records) |
| Python virtual env (`.venv`) | Present with pandas, kaggle, pytest |
| Source code (`src/`) | **Not present yet** (venv references it, but folder is missing) |

**Note:** You have the core M5 files needed to start, but not the full competition bundle (e.g. `sales_train_evaluation.csv`, item metadata). That is fine for learning — we can begin with what you have.

---

## 1. Problem Statement

Online retailers often set prices using patterns from historical sales. The problem is **correlation is not causation**:

- Sales spike during holidays → prices may also be high
- A normal ML model might wrongly conclude: *"Higher price → more sales"*
- Real business question: *"If we change the price, what will actually happen to demand?"*

This project builds a **causal pricing engine** that:

1. Estimates the **true effect** of price on demand (price elasticity)
2. Simulates **counterfactual scenarios** ("What if price were $8 instead of $10?")
3. Recommends **optimal prices** that maximize profit under business rules

**One-line summary:** An AI shopkeeper that learns the best prices by understanding why customers buy — not just what happened in the past.

---

## 2. ML Objective

This is **not** a standard forecasting competition. The primary ML goals are:

| Goal | Type | What it means |
|---|---|---|
| **Causal elasticity estimation** | Causal ML | Learn how much demand changes when price changes, after removing confounders (season, events, trends) |
| **Counterfactual demand prediction** | Inference | Predict demand at prices we never actually tried |
| **Constrained price optimization** | Optimization | Pick the best price given elasticity + margin rules |
| **Uncertainty quantification** | Statistics | Confidence intervals on recommendations |

**Treatment variable:** `price`  
**Outcome variable:** `sales_quantity` (weekly demand)  
**Confounders:** seasonality, holidays, SNAP days, category trends, promotions

---

## 3. Input / Output Structure

### Input (after preprocessing — weekly panel)

Each row = one **product × store × week**:

```
store_id, item_id, wm_yr_wk, week_start_date,
sell_price,          # treatment
weekly_sales,        # outcome
month, week_of_year, is_holiday, snap_flag,
dept_id, cat_id, state_id,
lag_sales, rolling_mean_sales, ...
```

### Output (per SKU-store-week)

```
recommended_price,
predicted_demand_at_recommended_price,
predicted_demand_at_current_price,   # counterfactual baseline
expected_revenue_lift,
expected_profit_lift,
elasticity_estimate,
confidence_interval_lower,
confidence_interval_upper
```

### Dashboard inputs (user-facing)

- Select product / category / store
- Set constraints (min margin, max price change %)
- View demand curve and recommended price

---

## 4. Dataset Understanding

### M5 Files You Have

**`sales_train_validation.csv`** — wide format

- 30,490 rows (unique product-store combinations)
- Columns: `id`, `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`, `d_1` … `d_1913`
- Each `d_*` = daily units sold
- 3 categories: FOODS, HOBBIES, HOUSEHOLD
- 10 stores across CA, TX, WI

**`sell_prices.csv`** — long format

- `store_id`, `item_id`, `wm_yr_wk`, `sell_price`
- Prices change weekly (not daily)
- ~6.8 million rows total

**`calendar.csv`** — time index

- Maps `d_*` → real dates
- Events (SuperBowl, Thanksgiving, etc.)
- SNAP benefit days per state

### Key Data Engineering Insight

M5 is stored in **two different shapes**:

- Sales = wide (one row per SKU-store, many day columns)
- Prices = long (one row per SKU-store-week)

Your first major task will be **reshaping and joining** these into one clean weekly panel.

### What Is Missing (Optional Later)

- Competitor prices (docs mention Scrapy — simulate or scrape separately)
- Product cost / margin data (assume a margin % or derive proxy)
- `sales_train_evaluation.csv` (extra 28 days — not critical for learning)

---

## 5. Suggested Project Architecture

```
counterfactual-pricing/
├── data/
│   ├── raw/              # Original CSVs (never modify)
│   ├── processed/        # Clean weekly panel
│   └── features/         # Model-ready features
├── src/counterfactual_pricing/
│   ├── config/           # Paths, hyperparameters
│   ├── data/             # Load, clean, reshape
│   ├── features/         # Seasonality, lags, events
│   ├── causal/           # DoubleML elasticity models
│   ├── counterfactual/   # Demand curve simulation
│   ├── optimization/     # CVXPY price optimizer
│   ├── evaluation/       # Metrics & backtests
│   └── dashboard/        # Streamlit app
├── notebooks/            # EDA & experiments only
├── tests/                # Unit tests per module
├── docker/               # Dockerfile
├── .github/workflows/    # CI/CD
└── pyproject.toml        # Dependencies & package config
```

### Pipeline Flow

```
Raw M5 CSVs
    → Preprocessing
    → Feature Engineering
    → Double ML Elasticity
    → Counterfactual Demand
    → CVXPY Optimization
    → Streamlit Dashboard
    → Docker Deploy
```

**Design principle:** Each stage is a separate module with clear inputs/outputs. You should be able to run and test each stage independently.

---

## 6. Step-by-Step Phases

| Phase | Name | What You Will Build | Why It Matters |
|---|---|---|---|
| **0** | Project Setup | Folder structure, `pyproject.toml`, config, basic tests | Foundation for reproducible ML engineering |
| **1** | EDA & Data Understanding | Explore sales, prices, calendar; visualize patterns | You cannot model what you do not understand |
| **2** | Data Preprocessing | Wide→long sales reshape; weekly aggregation; join prices + calendar | Creates the training table everything else depends on |
| **3** | Feature Engineering | Seasonality, holidays, lags, rolling stats, promotion proxies | Controls confounders for causal estimation |
| **4** | Instrument Validation | Test causal assumptions (overlap, instrument strength) | Causal ML fails silently if assumptions break |
| **5** | Double ML Training | Estimate category/SKU-level price elasticity | Core causal engine of the project |
| **6** | Counterfactual Modeling | Demand curves: "sales if price = X" | Answers the business what-if questions |
| **7** | Price Optimization | CVXPY solver with margin & price-change constraints | Turns elasticity into actionable prices |
| **8** | Evaluation | Backtesting, elasticity sanity checks, profit simulation | Proves the system works before deployment |
| **9** | Dashboard | Streamlit UI for recommendations & visualizations | Makes the project demo-ready |
| **10** | MLOps & Deployment | Docker, GitHub Actions CI/CD, cloud deploy | Transforms notebook → production-style system |

**Recommended learning order:** Phases 0 → 3 first (data is 60% of real ML work). Do not jump to DoubleML before the panel dataset is clean.

---

## 7. Tools & Libraries Needed

| Category | Tools | Purpose |
|---|---|---|
| **Core** | Python 3.10+, pandas (or polars) | Data processing |
| **ML / Causal** | `doubleml`, `scikit-learn`, `lightgbm` | Elasticity estimation |
| **Optimization** | `cvxpy`, OSQP solver | Constrained price optimization |
| **Viz / UI** | `matplotlib`, `plotly`, `streamlit` | EDA + dashboard |
| **Quality** | `pytest`, `ruff` or `black` | Tests & code quality |
| **MLOps** | Docker, GitHub Actions | Reproducible deployment |
| **Optional** | Scrapy | Competitor price scraping |
| **Dev** | VS Code, Jupyter (EDA only) | Development environment |

---

## 8. Risks & Challenges

| Risk | Why It Happens | Mitigation |
|---|---|---|
| **Confounding** | Holidays/events drive both price and sales | Rich feature set + DoubleML nuisance models |
| **Sparse/zero sales** | Many SKU-days sell 0 units | Filter low-volume SKUs; use weekly aggregation |
| **Scale** | 6.8M price rows, 30K series | Start with one category (e.g. HOBBIES); sample for experiments |
| **Causal assumptions** | No randomized price experiments in M5 | Use promotion/event instruments; sensitivity analysis |
| **Price rarely changes** | Limited variation → weak elasticity signal | Focus on SKUs with price changes; pool by category |
| **No true cost data** | Cannot compute real profit | Assume margin % or use revenue as proxy initially |
| **Overfitting elasticity** | Too many SKUs, too little data each | Hierarchical/category-level elasticity first |
| **Beginner trap: skipping EDA** | Jumping straight to DoubleML | Phase 1–3 are mandatory |

---

## 9. Evaluation Strategy

### Causal / Model Quality

- **Elasticity sign check:** Most products should have negative elasticity (price up → demand down)
- **Plausibility ranges:** Grocery ≈ -0.5 to -2.0; luxury may be closer to 0
- **Cross-fitting stability:** Elasticity should not swing wildly across folds

### Predictive / Counterfactual

- **Hold-out weeks:** Train on early weeks, predict demand on later weeks at observed prices
- **MAPE / RMSE** on counterfactual demand (secondary metric — causality matters more)

### Business Metrics

- **Simulated revenue lift:** Compare optimized vs actual historical prices on hold-out period
- **Constraint satisfaction:** % of recommendations within margin/price-change rules

### Production Readiness

- Pipeline runs end-to-end without manual steps
- Unit tests pass in CI
- Docker image builds and dashboard loads

---

## 10. Deployment Possibilities

| Option | Complexity | Best For |
|---|---|---|
| **Local Streamlit** | Low | Learning & demos |
| **Streamlit Cloud** | Medium | Free public portfolio demo |
| **Docker on Render/Railway** | Medium | Production-style deploy |
| **GitHub Actions CI/CD** | Medium | Automated testing + deploy |
| **Batch pipeline (cron)** | Higher | Real retailer weekly price updates |
| **REST API (FastAPI)** | Higher | Integration with e-commerce backend |

**Target stack (from professional project doc):** Docker + GitHub Actions + Streamlit Cloud/Render

---

## Mentor Workflow Rules

When you say **"Start Phase X"**, the mentor will:

1. Explain what we are building and why
2. Provide small, modular code — not the whole project
3. Explain tradeoffs and beginner mistakes
4. Produce a checkpoint document after each step
5. **Stop and wait** for your next command

The mentor will **not** auto-advance to the next phase.

---

## Open Questions (Decide Before Starting)

1. **Scope:** Start with one category (e.g. HOBBIES — smaller, easier) or all 3?
2. **Goal emphasis:** Learning causal ML deeply, or shipping a portfolio demo faster?
3. **Margin assumption:** Use a fake cost/margin rule (e.g. 30% margin)?
4. **Competitor prices:** Skip for v1, or simulate synthetic competitor data?

---

## Next Step

Roadmap is complete. Waiting for your command.

Suggested first command: **"Start Phase 0"** — project setup & folder structure
