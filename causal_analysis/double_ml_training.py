"""
Phase 5 — Double ML Training.

Estimates the causal price elasticity of demand using Double Machine Learning (DoubleML).
Reads from data/processed/phase3_features/weekly_panel_features.csv
Reads from data/processed/phase4_validation/usable_products.csv
Writes to data/processed/phase5_doubleml/

Run from project root:
    python causal_analysis/double_ml_training.py
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np
import warnings

# Suppress sklearn feature name warnings when DoubleML uses numpy arrays with LightGBM
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")

from lightgbm import LGBMRegressor
from doubleml import DoubleMLData, DoubleMLPLR

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PANEL = PROJECT_ROOT / "data" / "processed" / "phase3_features" / "weekly_panel_features.csv"
INPUT_USABLE = PROJECT_ROOT / "data" / "processed" / "phase4_validation" / "usable_products.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "phase5_doubleml"

OUTPUT_REPORT = OUTPUT_DIR / "elasticity_report.json"
OUTPUT_CAT_CSV = OUTPUT_DIR / "category_elasticity.csv"
OUTPUT_DEPT_CSV = OUTPUT_DIR / "department_elasticity.csv"
OUTPUT_SKU_CSV = OUTPUT_DIR / "sku_elasticity_sample.csv"

# --- Variables ---
TREATMENT = "sell_price"
OUTCOME = "weekly_sales"
CONFOUNDERS = [
    "is_event_week",
    "snap_week",
    "month",
    "year",
    "week_sin",
    "week_cos",
    "lag_1_week_sales",
    "lag_1_week_price",
    "rolling_mean_4w_sales",
    "price_change_pct",
    "is_price_drop",
    "sales_vs_rolling",
]


def load_data() -> pd.DataFrame:
    """
    Loads the weekly panel features and the usable products list, 
    and returns a merged DataFrame containing only the usable product-stores.
    """
    print(f"Loading {INPUT_PANEL}...")
    panel = pd.read_csv(INPUT_PANEL, parse_dates=["week_start_date"])
    
    print(f"Loading {INPUT_USABLE}...")
    usable = pd.read_csv(INPUT_USABLE)
    
    # Coerce to numeric
    panel[TREATMENT] = pd.to_numeric(panel[TREATMENT], errors="coerce")
    panel[OUTCOME] = pd.to_numeric(panel[OUTCOME], errors="coerce")
    
    # Filter to only usable items
    merged = panel.merge(
        usable[["store_id", "item_id", "is_usable"]], 
        on=["store_id", "item_id"], 
        how="inner"
    )
    merged = merged[merged["is_usable"] == True].copy()
    
    return merged


def train_doubleml_model(df: pd.DataFrame, group_name: str) -> dict:
    """
    Trains a DoubleMLPLR model on the given DataFrame to estimate price elasticity.
    
    Args:
        df: The pandas DataFrame containing the data for the specific group.
        group_name: An identifier for the group being trained (e.g., "FOODS", "HOUSEHOLD_1").
        
    Returns:
        A dictionary containing the estimated elasticity coefficient, standard error, 
        p-value, and confidence intervals.
    """
    # Keep only required columns and drop missing values
    cols_to_keep = [TREATMENT, OUTCOME] + CONFOUNDERS
    available_cols = [c for c in cols_to_keep if c in df.columns]
    valid_df = df[available_cols].dropna()
    
    # Minimum rows required for meaningful 5-fold cross-fitting
    if len(valid_df) < 150:
        return {"group": group_name, "error": f"Not enough valid rows (found {len(valid_df)})"}

    # Define the nuisance models (LightGBM regressors)
    # LightGBM handles non-linearities and interactions well.
    ml_l = LGBMRegressor(n_estimators=100, random_state=42, n_jobs=1, verbose=-1, device_type="gpu")
    ml_m = LGBMRegressor(n_estimators=100, random_state=42, n_jobs=1, verbose=-1, device_type="gpu")

    # Setup the DoubleML data object
    obj_dml_data = DoubleMLData(
        valid_df, 
        y_col=OUTCOME, 
        d_cols=TREATMENT, 
        x_cols=[c for c in CONFOUNDERS if c in available_cols]
    )

    # Initialize and fit the DoubleML PLR model
    dml_plr = DoubleMLPLR(obj_dml_data, ml_l, ml_m, n_folds=5)
    
    try:
        dml_plr.fit()
    except Exception as e:
        return {"group": group_name, "error": str(e)}

    # Extract results
    coef = float(dml_plr.coef[0])
    se = float(dml_plr.se[0])
    pval = float(dml_plr.pval[0])
    ci = dml_plr.confint()
    ci_lower = float(ci.iloc[0, 0])
    ci_upper = float(ci.iloc[0, 1])

    return {
        "group": group_name,
        "elasticity": round(coef, 6),
        "std_error": round(se, 6),
        "p_value": round(pval, 6),
        "ci_lower": round(ci_lower, 6),
        "ci_upper": round(ci_upper, 6),
        "n_observations": len(valid_df)
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load and prepare data
    panel = load_data()
    print(f"Data loaded. Found {len(panel):,} usable rows.")
    
    report = {
        "phase": "5_double_ml",
        "inputs": [str(INPUT_PANEL.name), str(INPUT_USABLE.name)],
        "category_results": [],
        "department_results": [],
        "sku_sample_results": []
    }
    
    # 1. Category-Level Elasticity
    print("\n--- Estimating Category-Level Elasticities ---")
    cat_results = []
    for cat in panel["cat_id"].unique():
        print(f"Training DoubleML for Category: {cat}...")
        df_cat = panel[panel["cat_id"] == cat]
        res = train_doubleml_model(df_cat, str(cat))
        cat_results.append(res)
    
    cat_df = pd.DataFrame(cat_results)
    cat_df.to_csv(OUTPUT_CAT_CSV, index=False)
    report["category_results"] = cat_results
    
    # 2. Department-Level Elasticity
    print("\n--- Estimating Department-Level Elasticities ---")
    dept_results = []
    for dept in panel["dept_id"].unique():
        print(f"Training DoubleML for Department: {dept}...")
        df_dept = panel[panel["dept_id"] == dept]
        res = train_doubleml_model(df_dept, str(dept))
        dept_results.append(res)
        
    dept_df = pd.DataFrame(dept_results)
    dept_df.to_csv(OUTPUT_DEPT_CSV, index=False)
    report["department_results"] = dept_results
    
    # 3. SKU-Level Elasticity (All SKUs)
    # Create unique identifier for product-store
    panel["product_store_id"] = panel["item_id"] + "_" + panel["store_id"]
    unique_skus = panel["product_store_id"].unique()
    
    print(f"\n--- Estimating SKU-Level Elasticities (All {len(unique_skus)} SKUs) ---")
    sku_results = []
    
    for i, sku in enumerate(unique_skus, 1):
        # Print progress every 100 SKUs to avoid terminal flooding
        if i % 100 == 0 or i == 1:
            print(f"Training DoubleML for SKU {i}/{len(unique_skus)}: {sku}...")
        df_sku = panel[panel["product_store_id"] == sku]
        res = train_doubleml_model(df_sku, str(sku))
        sku_results.append(res)
        
    sku_df = pd.DataFrame(sku_results)
    # Keeping the original filename so it doesn't break downstream phases
    sku_df.to_csv(OUTPUT_SKU_CSV, index=False)
    report["sku_sample_results"] = sku_results
    
    # Write report
    with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        
    print("\n--- Phase 5 Complete ---")
    print(f"Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
