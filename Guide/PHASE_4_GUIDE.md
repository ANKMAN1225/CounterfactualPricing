# Phase 4 — Instrument Validation — Beginner Guide

This guide explains what `instrument_validation.py` does, what every function in the code computes, and how to read the results.

**Important rule:** `data/raw/` is never changed. All new files go to `data/processed/`. No synthetic or fake data is generated — every value comes from real M5 data only.

---

## Project structure (after this phase)

```
Counterfactual Pricing/
├── data/
│   ├── raw/                              ← original Kaggle CSVs (read only)
│   └── processed/
│       ├── phase2_preprocessing/
│       │   └── weekly_panel.csv              ← Phase 2 output
│       ├── phase3_features/
│       │   └── weekly_panel_features.csv     ← Phase 3 output (input for this phase)
│       └── phase4_validation/
│           ├── instrument_validation_report.json   ← Phase 4 (NEW)
│           ├── usable_products.csv           ← Phase 4 (NEW)
│           └── figures/
│               ├── price_variation_by_category.png ← Phase 4 (NEW)
│               ├── price_vs_sales_scatter.png      ← Phase 4 (NEW)
│               └── confounder_balance.png          ← Phase 4 (NEW)
├── data_processing/
│   ├── download_data.py                  ← Phase 0
│   ├── explore_data.py                   ← Phase 1
│   ├── preprocess_data.py                ← Phase 2
│   └── feature_engineering.py            ← Phase 3
├── causal_analysis/
│   └── instrument_validation.py          ← Phase 4 (NEW)
├── Guide/
│   ├── PHASE_2_AND_3_GUIDE.md
│   └── PHASE_4_GUIDE.md                  ← this file
└── requirements.txt
```

---

## Run order

```powershell
# Previous phases must be complete first:
# python data_processing/download_data.py      ← Phase 0
# python data_processing/explore_data.py        ← Phase 1
# python data_processing/preprocess_data.py     ← Phase 2
# python data_processing/feature_engineering.py ← Phase 3

# 5) Validate causal assumptions (Phase 4)  ← NEW
python causal_analysis/instrument_validation.py
```

**Tip:** Run from the **project root** (`Counterfactual Pricing/`):

```powershell
cd "D:\WORK\VScode\Counterfactual Pricing"
python causal_analysis/instrument_validation.py
```

**Runtime:** Several minutes on the full dataset (~8M rows).

---

# Phase 4 — `instrument_validation.py`

## Goal

Check that the data **supports causal estimation** before running Double ML in Phase 5.

## Problem it solves

Double ML gives correct results **only if certain assumptions hold**. The dangerous part: **if assumptions break, the model still runs — it just gives wrong answers silently**.

Phase 4 checks 4 assumptions:

| # | Assumption | What can go wrong |
|---|---|---|
| 1 | Price actually varies per product | A product always costs $3.97 — nothing to learn |
| 2 | Price varies within confounder groups (overlap) | Price always drops on holidays — can't separate effects |
| 3 | Confounders don't perfectly predict price | No independent price variation left for DoubleML |
| 4 | Enough data per product-store | Too few weeks → noisy estimates |

---

## Input

- **Reads:** `data/processed/phase3_features/weekly_panel_features.csv` (from Phase 3)
- **Does NOT read:** `data/raw/` directly

---

## What the script does — function by function

### Constants & thresholds (top of file)

| Constant | Value | Meaning |
|---|---|---|
| `MIN_UNIQUE_PRICES` | 3 | Product must have at least 3 distinct price levels |
| `MIN_WEEKS_WITH_PRICE` | 10 | Product must have at least 10 weeks of observed price |
| `MIN_PRICE_CV` | 0.01 | Price coefficient of variation must be ≥ 1% |
| `FIRST_STAGE_MAX_ROWS` | 500,000 | Max rows sampled for the OLS regression (speed) |

---

### `load_panel()`

- **Reads:** `data/processed/phase3_features/weekly_panel_features.csv`
- **Does:** Loads the CSV, parses `week_start_date` as datetime, coerces `sell_price` and `weekly_sales` to numeric (invalid values become NaN).
- **Returns:** The full panel DataFrame (8.35M rows, 23 columns).
- **Note:** Does NOT drop missing-price rows — that is done inside each step that needs prices.

---

### `compute_price_variation(panel)`

- **Purpose:** For each product-store pair, measure how much the price varies over time.
- **Input:** Full panel (rows with missing `sell_price` are dropped internally).
- **Groups by:** `store_id` + `item_id`

**Computed metrics per product-store:**

| Metric | Meaning |
|---|---|
| `n_weeks` | Number of weeks with a non-null price |
| `n_unique_prices` | Count of distinct price levels |
| `price_mean` | Average price |
| `price_std` | Standard deviation of price |
| `price_min` / `price_max` | Min and max price |
| `price_cv` | Coefficient of variation = std / mean |
| `price_range` | max − min price (in dollars) |
| `price_range_pct` | range as % of mean price |
| `n_price_changes` | Number of week-to-week price changes |
| `total_sales` | Total weekly_sales (context) |
| `cat_id` / `dept_id` | Kept for category summaries later |

**How `n_price_changes` is counted:** Sorts by week, computes `diff()` per group, counts rows where diff is not zero and not NaN. First row of each group (NaN diff) is treated as "no change."

- **Returns:** DataFrame with one row per product-store.

---

### `filter_usable_products(variation)`

- **Purpose:** Flag which product-stores have enough variation for DoubleML.
- **Adds column:** `is_usable` (True/False)

**A product-store passes ALL three filters:**

1. `n_unique_prices >= 3` (enough price levels to fit a trend)
2. `n_weeks >= 10` (enough data points)
3. `price_cv >= 0.01` (prices actually spread out)

Products that fail are excluded from Phase 5 modeling.

- **Returns:** Same DataFrame with `is_usable` column added.

---

### `check_overlap(panel)`

- **Purpose:** Check that price varies **within** confounder groups (not just between them).
- **Splits tested:**

| Split | Group A | Group B |
|---|---|---|
| `is_event_week` | Non-event weeks (=0) | Event weeks (=1) |
| `snap_week` | Non-SNAP weeks (=0) | SNAP weeks (=1) |
| `season_half` | H1: Jan–Jun (month ≤ 6) | H2: Jul–Dec (month > 6) |

For each split, computes count, mean price, std price in both groups, then checks if the price ranges **intersect** (overlap_ok = True means ranges intersect).

- **Returns:** Dict with results per split.

---

### `compute_confounder_correlations(panel)`

- **Purpose:** Compute Pearson correlation between each confounder and `sell_price`.
- **Checks:** All 12 confounder columns from Phase 3.

**What to expect:**
- `lag_1_week_price` → very high (prices are sticky week-to-week) — this is normal
- `is_event_week`, `snap_week` → should be small (< 0.3)
- If a confounder correlates perfectly with price, DoubleML cannot separate their effects

- **Returns:** Dict mapping confounder name → correlation value.

---

### `compute_first_stage_r_squared(panel)`

- **Purpose:** Regress `sell_price` on confounders to see how much price is "explained" by them.
- **Method:** OLS via `numpy.linalg.lstsq` (no sklearn needed).
- **Features used:** `is_event_week`, `snap_week`, `month`, `year`, `week_sin`, `week_cos`, `lag_1_week_sales`, `rolling_mean_4w_sales`.
- **Deliberately excluded:** `lag_1_week_price` (too correlated with treatment), `price_change_pct` and `is_price_drop` (derived from treatment).
- **Sampling:** If > 500K complete rows, samples 500K randomly for speed.
- **Adds intercept:** Column of ones prepended to feature matrix.

**How R² is computed:**
```
R² = 1 − (sum of squared residuals) / (sum of squared deviations from mean)
```

**Interpretation:**
- R² < 0.1 → confounders barely explain price (might be missing important controls)
- R² 0.3–0.9 → sweet spot (confounders explain a lot, but price has independent variation)
- R² > 0.95 → almost no independent price variation left (bad for DoubleML)

- **Returns:** Dict with `r_squared`, `n_rows_used`, and `features_used`.

---

### `category_summary(variation)`

- **Purpose:** Summarize results grouped by category (FOODS, HOBBIES, HOUSEHOLD).
- **Reports per category:** total/usable product-stores, usable %, median CV, median unique prices, median changes, median weeks.
- **Why:** Helps decide which category to start with in Phase 5.
- **Returns:** Dict keyed by category name.

---

### `plot_price_variation(variation)` → `price_variation_by_category.png`

- **What it shows:** Box plot of price coefficient of variation by category.
- **Red dashed line:** The minimum CV threshold (0.01). Products below this line fail the filter.
- **Outliers hidden** for readability.

---

### `plot_price_vs_sales(panel)` → `price_vs_sales_scatter.png`

- **What it shows:** Scatter plot of price vs weekly sales (sampled 50K points).
- **What to look for:** A negative trend (higher price → lower sales = law of demand).
- **Y-axis capped** at 99th percentile to avoid extreme outliers stretching the plot.

---

### `plot_confounder_balance(panel)` → `confounder_balance.png`

- **What it shows:** Two side-by-side histograms:
  - Left: Price distribution for event vs non-event weeks
  - Right: Price distribution for SNAP vs non-SNAP weeks
- **What to look for:** Histograms should overlap substantially. If they are completely separated, the overlap assumption is violated.

---

### `build_report(...)`

- **Purpose:** Assemble all validation results into one JSON-serializable dict.
- **Contains:** Row counts, usable %, filter thresholds, price variation summary, overlap results, correlations, first-stage R², category breakdown, figure names.
- **Saved as:** `instrument_validation_report.json`

---

### `main()`

- **Runs all steps in order:** load → price variation → filter → overlap → correlations → first-stage → category summary → plots → save report + usable CSV.
- **Prints progress** to console as each step completes.
- **Creates directories** if they don't exist.

---

## Outputs (written to `data/processed/phase4_validation/`)

| File | What it is |
|---|---|
| `instrument_validation_report.json` | Full report with all checks |
| `usable_products.csv` | Product-store pairs that passed the variation filter |

### Plots (written to `data/processed/phase4_validation/figures/`)

| Plot | What it shows |
|---|---|
| `price_variation_by_category.png` | Box plot of price CV by category |
| `price_vs_sales_scatter.png` | Scatter of price vs sales |
| `confounder_balance.png` | Price distributions split by event/SNAP |

---

## Common beginner questions

**Q: Why do we drop rows with missing prices inside each function?**  
A: You cannot check if prices vary if the price is unknown. Phase 5 will also require non-null prices.

**Q: Why 3 distinct price levels as the cutoff?**  
A: With only 1 price there is zero variation. With 2 prices you get a single before/after — too fragile. 3+ gives the model enough points to estimate a trend.

**Q: What does "coefficient of variation" mean?**  
A: CV = standard deviation ÷ mean. A product priced $5.00 ± $0.50 has CV = 0.10 (10%). A product always at $3.97 has CV = 0. Higher CV = more variation = better for causal estimation.

**Q: What if very few products pass the filter?**  
A: That is useful information. It means per-SKU elasticity is not feasible. Instead, estimate elasticity at the **category or department level** by pooling products together.

**Q: Why is `lag_1_week_price` excluded from the first-stage regression?**  
A: It is the previous week's treatment value — including it would make R² artificially close to 1.0 (prices are very sticky) and hide whether the *other* confounders actually explain price.

**Q: Is this step strictly necessary? Can I skip to DoubleML?**  
A: You *can* skip it, but you risk getting elasticity estimates that look correct but are wrong. Phase 4 takes minutes but can save weeks of debugging.

---

# Results — Fill in after running

> **Instructions:** Run `python causal_analysis/instrument_validation.py`, then open `instrument_validation_report.json` and fill in the values below.



### How to interpret R²

| R² Range | Meaning | Action |
|---|---|---|
| < 0.1 | Confounders barely explain price | May be missing important controls |
| 0.3 – 0.9 | Sweet spot | ✅ Proceed to Phase 5 |
| > 0.95 | Almost no independent price variation | ⚠️ Results may be fragile |

## 8. Your overall assessment

| Question | Your Answer |
|---|---|
| Which category has the best price variation? | ______ |
| Is overlap OK for all splits? | ______ |
| Any confounders with |r| > 0.5 (besides lag_1_week_price)? | ______ |
| Is first-stage R² in the sweet spot? | ______ |
| Ready to proceed to Phase 5? | ______ |

---

# Quick checklist after you run

- [ ] `data/processed/phase4_validation/instrument_validation_report.json` exists
- [ ] `data/processed/phase4_validation/usable_products.csv` exists
- [ ] `data/processed/phase4_validation/figures/price_variation_by_category.png` exists
- [ ] `data/processed/phase4_validation/figures/price_vs_sales_scatter.png` exists
- [ ] `data/processed/phase4_validation/figures/confounder_balance.png` exists
- [ ] Usable % > 0 (some products pass the filter)
- [ ] Overlap checks mostly pass
- [ ] Results section above is filled in
- [ ] `data/raw/` files unchanged

---

# What comes next (Phase 5)

After you fill in and review the results above:

- **Phase 5:** Double ML elasticity estimation using `doubleml` library
- Use `usable_products.csv` to filter `weekly_panel_features.csv` to only usable product-stores
- Start with the category that has the best price variation (highest usable %)
- Key libraries needed: `doubleml`, `lightgbm`, `scikit-learn`

---

# One-line summary

| Phase | File | One sentence |
|---|---|---|
| 4 | `instrument_validation.py` | Checks that price varies enough and causal assumptions hold before running DoubleML. |
