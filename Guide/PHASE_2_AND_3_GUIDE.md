# Phase 2 & Phase 3 — Beginner Guide

This guide explains what each file does, what files it reads/writes, and the order to run them.

**Important rule:** `data/raw/` is never changed. All new files go to `data/processed/`.

---

## Project structure (unchanged)

```
Counterfactual Pricing/
├── data/
│   ├── raw/                         ← original Kaggle CSVs (read only)
│   └── processed/                   ← outputs from your scripts
│       ├── phase1_eda/
│       ├── phase2_preprocessing/
│       ├── phase3_features/
│       └── phase4_validation/
├── data_processing/
│   ├── download_data.py             ← Phase 0 (data download)
│   ├── explore_data.py              ← Phase 1 (EDA)
│   ├── preprocess_data.py           ← Phase 2 (NEW)
│   ├── feature_engineering.py       ← Phase 3 (NEW)
│   └── PHASE_2_AND_3_GUIDE.md       ← this file
└── requirements.txt
```

---

## Run order (you run these yourself)

```powershell
# 0) Install libraries (once)
pip install -r requirements.txt

# 1) Download data (if needed)
python data_processing/download_data.py

# 2) Explore data (Phase 1)
python data_processing/explore_data.py

# 3) Preprocess into weekly panel (Phase 2)  ← NEW
python data_processing/preprocess_data.py

# 4) Add features (Phase 3)  ← NEW
python data_processing/feature_engineering.py
```

Each step depends on the previous one.

**Tip:** Run from the **project root** (`Counterfactual Pricing/`), not only from inside `data_processing/`:

```powershell
cd "D:\WORK\VScode\Counterfactual Pricing"
python data_processing/preprocess_data.py
```

**Runtime:** Phase 2 can take several minutes. Phase 3 also takes several minutes on the full dataset (~8M weekly rows).

---

# Phase 2 — `preprocess_data.py`

## Goal

Turn messy M5 tables into **one clean weekly table** that ML can use.

## Problem it solves

M5 sales data is stored in **wide** format:

| id | item_id | store_id | d_1 | d_2 | d_3 | ... |
|---|---|---|---|---|---|---|
| HOBBIES_1_001_CA_1 | ... | CA_1 | 0 | 2 | 1 | ... |

That is hard to use directly. We need **long + weekly** format:

| store_id | item_id | wm_yr_wk | weekly_sales | sell_price | ... |
|---|---|---|---|---|---|

## What the script does (step by step)

### Step A — Load calendar

- **Reads:** `data/raw/calendar.csv`
- **Why:** Maps day names (`d_1`, `d_2`, ...) to Walmart week ids (`wm_yr_wk`) and dates.

### Step B — Reshape sales (wide → long)

- **Reads:** `data/raw/sales_train_validation.csv` in chunks (memory safe)
- **Why:** Each `d_*` column becomes one row with `daily_sales`.
- **Chunking:** Processes 300 product-store rows at a time so your laptop does not run out of RAM.

### Step C — Aggregate to weekly sales

- **Groups by:** `store_id`, `item_id`, `wm_yr_wk`
- **Sums:** `daily_sales` → `weekly_sales`
- **Why:** Prices in M5 change weekly, so demand should also be weekly.

### Step D — Join prices

- **Reads:** `data/raw/sell_prices.csv`
- **Join keys:** `store_id`, `item_id`, `wm_yr_wk`
- **Adds:** `sell_price` (this is your **treatment** variable later in causal ML)

### Step E — Join calendar week features

- **Adds:**
  - `week_start_date`
  - `month`, `year`
  - `is_event_week` (holiday/event proxy)
  - `snap_week` (SNAP day flag matched to store state)

## Outputs (written to `data/processed/`)

| File | What it is |
|---|---|
| `phase2_preprocessing/weekly_panel.csv` | Main training table for later phases |
| `phase2_preprocessing/preprocessing_report.json` | Quick stats |

## Key columns in `weekly_panel.csv`

| Column | Meaning |
|---|---|
| `weekly_sales` | Total units sold that week (target/outcome later) |
| `sell_price` | Price that week (treatment later) |
| `is_event_week` | 1 if any event day occurred that week |
| `snap_week` | 1 if SNAP benefits applied that week in that state |
| `cat_id`, `dept_id` | Product grouping info |

## Common beginner questions

**Q: Why only `sales_train_validation.csv` and not evaluation?**  
A: For learning, validation period is enough to build the first panel. Evaluation can be added later.

**Q: What if `sell_price` is missing for some rows?**  
A: The script keeps the row and reports how many are missing in `preprocessing_report.json`.

**Q: Does this edit raw files?**  
A: No. It only reads `data/raw/` and writes `data/processed/`.

**Q: I got `to_numeric() got an unexpected keyword argument 'fill_value'`**  
A: Fixed. Use `errors="coerce"` then `.fillna(0)` — your script should already have this fix.

---

# Phase 3 — `feature_engineering.py`

## Goal

Add extra columns that help models understand **seasonality, trends, and price changes**.

## Problem it solves

Raw weekly sales + price are not enough. Sales also move because of:

- time of year (seasonality)
- past demand (momentum)
- promotions (often show up as price drops)

Phase 3 creates those signals as numeric columns.

## Input

- **Reads:** `data/processed/phase2_preprocessing/weekly_panel.csv` (from Phase 2)
- **Does NOT read:** `data/raw/` directly

## What the script does (step by step)

### Step 1 — Time features

| New column | Meaning |
|---|---|
| `week_of_year` | Week number (1–52) |
| `week_sin`, `week_cos` | Cyclical seasonality encoding |

**Why sin/cos?** Week 52 is close to week 1. Plain numbers do not capture that; sin/cos do.

### Step 2 — Lag features (history)

Computed **per product-store** (grouped by `store_id` + `item_id`):

| New column | Meaning |
|---|---|
| `lag_1_week_sales` | Last week's sales |
| `lag_1_week_price` | Last week's price |

**Why lag?** Helps model recent demand level and price history.

### Step 3 — Rolling average

| New column | Meaning |
|---|---|
| `rolling_mean_4w_sales` | Average sales of previous 4 weeks |

**Why?** Smooth short-term noise and show trend.

### Step 4 — Price-change features

| New column | Meaning |
|---|---|
| `price_change_pct` | % change vs last week's price |
| `is_price_drop` | 1 if price decreased (promotion proxy) |

**Why?** Price drops often increase sales — important confounder for causal pricing.

### Step 5 — Demand vs trend

| New column | Meaning |
|---|---|
| `sales_vs_rolling` | `weekly_sales / rolling_mean_4w_sales` |

**Why?** Values > 1 mean "selling better than recent average."

## Outputs (written to `data/processed/`)

| File | What it is |
|---|---|
| `phase3_features/weekly_panel_features.csv` | Final modeling table (Phase 2 columns + new features) |
| `phase3_features/feature_engineering_report.json` | Lists new features + missing-rate check |

## Common beginner questions

**Q: Why are some lag values empty (NaN)?**  
A: The first week for each product-store has no previous week. That is normal.

**Q: Can I change rolling window from 4 weeks?**  
A: Yes. Edit `ROLLING_WINDOW_WEEKS` at the top of `feature_engineering.py`.

**Q: Is this synthetic data?**  
A: No. All features are computed from real M5 weekly panel values.

---

# Quick checklist after you run

After Phase 2:

- [ ] `data/processed/phase2_preprocessing/weekly_panel.csv` exists
- [ ] `data/processed/phase2_preprocessing/preprocessing_report.json` exists
- [ ] `data/raw/` files unchanged

After Phase 3:

- [ ] `data/processed/phase3_features/weekly_panel_features.csv` exists
- [ ] `data/processed/phase3_features/feature_engineering_report.json` exists
- [ ] New columns appear at the end of the CSV

---

# What comes next (Phase 4+)

After you understand and run Phases 2–3, the next roadmap step is:

- **Phase 4:** Instrument validation (causal assumptions)
- **Phase 5:** Double ML elasticity estimation

You will use `data/processed/phase3_features/weekly_panel_features.csv` as the main input.

---

# One-line summary

| Phase | File | One sentence |
|---|---|---|
| 2 | `preprocess_data.py` | Builds weekly sales + price + calendar table from raw M5 files. |
| 3 | `feature_engineering.py` | Adds seasonality, lag, rolling, and price-change features to that table. |
