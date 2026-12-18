"""
Phase 6 — Counterfactual Modeling.

Uses the elasticity estimates from Phase 5 to simulate demand curves for various price points.
Reads from data/processed/phase3_features/weekly_panel_features.csv
Reads from data/processed/phase5_doubleml/sku_elasticity_sample.csv
Writes to data/processed/phase6_counterfactual/

Run from project root:
    python causal_analysis/counterfactual_modeling.py
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PANEL = PROJECT_ROOT / "data" / "processed" / "phase3_features" / "weekly_panel_features.csv"
INPUT_ELASTICITY = PROJECT_ROOT / "data" / "processed" / "phase5_doubleml" / "sku_elasticity_sample.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "phase6_counterfactual"

OUTPUT_REPORT = OUTPUT_DIR / "counterfactual_report.json"
OUTPUT_CURVES = OUTPUT_DIR / "counterfactual_demand_curves.csv"

# --- Parameters ---
P_VALUE_THRESHOLD = 0.10
PRICE_SCENARIOS = [-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20]

def load_and_filter_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads the panel data (in chunks) and elasticity estimates.
    Filters elasticity estimates to only those that are statistically significant
    and follow the law of demand (elasticity < 0).
    Only the latest week per SKU is retained to keep the output size manageable.
    """
    print(f"Loading {INPUT_ELASTICITY}...")
    elasticity_df = pd.read_csv(INPUT_ELASTICITY)
    
    # Filter for significant, negative elasticities
    valid_elasticities = elasticity_df[
        (elasticity_df["p_value"] < P_VALUE_THRESHOLD) & 
        (elasticity_df["elasticity"] < 0)
    ].copy()
    
    print(f"Found {len(valid_elasticities)} SKUs with valid, downward-sloping demand curves.")
    
    if len(valid_elasticities) == 0:
        raise ValueError("No valid SKUs found to build counterfactuals.")
        
    print(f"Loading {INPUT_PANEL} in chunks...")
    valid_groups = set(valid_elasticities["group"].unique())
    chunks = []
    
    # Read in chunks to avoid blowing up memory with 8.35M rows
    for chunk in pd.read_csv(INPUT_PANEL, chunksize=200_000):
        chunk["product_store_id"] = chunk["item_id"] + "_" + chunk["store_id"]
        
        # Filter panel to only the valid SKUs
        filtered_chunk = chunk[chunk["product_store_id"].isin(valid_groups)].copy()
        if filtered_chunk.empty:
            continue
            
        # Coerce numerics
        filtered_chunk["sell_price"] = pd.to_numeric(filtered_chunk["sell_price"], errors="coerce")
        filtered_chunk["weekly_sales"] = pd.to_numeric(filtered_chunk["weekly_sales"], errors="coerce")
        
        # Drop rows without price/sales
        filtered_chunk = filtered_chunk.dropna(subset=["sell_price", "weekly_sales"])
        
        if not filtered_chunk.empty:
            chunks.append(filtered_chunk)
            
    if not chunks:
        raise ValueError("No valid historical data found for these SKUs.")
        
    filtered_panel = pd.concat(chunks, ignore_index=True)
    
    print("Filtering to keep only the latest week per SKU to optimize memory and disk space...")
    idx = filtered_panel.groupby("product_store_id")["wm_yr_wk"].idxmax()
    filtered_panel = filtered_panel.loc[idx].copy()
    
    # Join the elasticity coefficient
    merged_panel = filtered_panel.merge(
        valid_elasticities[["group", "elasticity"]],
        left_on="product_store_id",
        right_on="group",
        how="inner"
    )
    
    return merged_panel, valid_elasticities


def generate_demand_curves(df: pd.DataFrame) -> pd.DataFrame:
    """
    Simulates demand and revenue for various price points using the estimated elasticity.
    The elasticity is interpreted linearly: Sales_cf = Sales_act + Beta * (Price_cf - Price_act)
    """
    print("Generating counterfactual scenarios...")
    
    scenarios = []
    
    for pct_change in PRICE_SCENARIOS:
        scenario_df = df[[
            "product_store_id", "wm_yr_wk", "sell_price", "weekly_sales", "elasticity"
        ]].copy()
        
        scenario_df["price_scenario_pct"] = pct_change
        
        # Calculate counterfactual price
        scenario_df["cf_price"] = scenario_df["sell_price"] * (1 + pct_change)
        
        # Calculate counterfactual sales (linear formulation), floored at 0
        scenario_df["cf_sales"] = scenario_df["weekly_sales"] + scenario_df["elasticity"] * (scenario_df["cf_price"] - scenario_df["sell_price"])
        scenario_df["cf_sales"] = scenario_df["cf_sales"].clip(lower=0)
        
        # Calculate revenues
        scenario_df["actual_revenue"] = scenario_df["sell_price"] * scenario_df["weekly_sales"]
        scenario_df["cf_revenue"] = scenario_df["cf_price"] * scenario_df["cf_sales"]
        
        # Calculate expected lift
        scenario_df["revenue_lift"] = scenario_df["cf_revenue"] - scenario_df["actual_revenue"]
        
        scenarios.append(scenario_df)
        
    curves = pd.concat(scenarios, ignore_index=True)
    return curves


def summarize_results(curves: pd.DataFrame, valid_elasticities: pd.DataFrame) -> dict:
    """
    Generates summary statistics for the counterfactual report.
    """
    print("Summarizing results...")
    
    # Average revenue lift by scenario percentage
    agg_scenario = curves.groupby("price_scenario_pct").agg(
        avg_actual_revenue=("actual_revenue", "mean"),
        avg_cf_revenue=("cf_revenue", "mean"),
        avg_revenue_lift=("revenue_lift", "mean")
    ).reset_index()
    
    # Identify the scenario that maximizes revenue on average
    best_scenario = agg_scenario.loc[agg_scenario["avg_revenue_lift"].idxmax()]
    
    report = {
        "phase": "6_counterfactual_modeling",
        "valid_skus_evaluated": len(valid_elasticities),
        "total_sku_weeks_evaluated": int(len(curves) / len(PRICE_SCENARIOS)),
        "price_scenarios_tested": PRICE_SCENARIOS,
        "revenue_optimization": {
            "best_global_price_change": float(best_scenario["price_scenario_pct"]),
            "expected_avg_weekly_revenue_lift": round(float(best_scenario["avg_revenue_lift"]), 2)
        },
        "scenario_summary": agg_scenario.to_dict(orient="records")
    }
    return report


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Load and filter
    panel, valid_elasticities = load_and_filter_data()
    
    # 2. Generate Curves
    curves = generate_demand_curves(panel)
    
    # 3. Save curves
    print(f"Saving demand curves to {OUTPUT_CURVES}...")
    curves.to_csv(OUTPUT_CURVES, index=False)
    
    # 4. Generate and save report
    report = summarize_results(curves, valid_elasticities)
    with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        
    print("\n--- Phase 6 Complete ---")
    print(f"Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
