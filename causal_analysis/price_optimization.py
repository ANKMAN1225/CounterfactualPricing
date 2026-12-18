"""
Phase 7 — Price Optimization.

Uses SKU-level elasticity estimates and the latest observed price/demand to recommend
profit-maximizing prices under margin and price-change constraints (CVXPY).

Reads from data/processed/phase3_features/weekly_panel_features.csv
Reads from data/processed/phase5_doubleml/sku_elasticity_sample.csv
Writes to data/processed/phase7_optimization/

Run from project root:
    python causal_analysis/price_optimization.py
"""

from __future__ import annotations

import json
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PANEL = PROJECT_ROOT / "data" / "processed" / "phase3_features" / "weekly_panel_features.csv"
INPUT_ELASTICITY = PROJECT_ROOT / "data" / "processed" / "phase5_doubleml" / "sku_elasticity_sample.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "phase7_optimization"

OUTPUT_REPORT = OUTPUT_DIR / "optimization_report.json"
OUTPUT_RECOMMENDATIONS = OUTPUT_DIR / "price_recommendations.csv"

# --- Parameters ---
P_VALUE_THRESHOLD = 0.10
ASSUMED_MARGIN = 0.30          # proxy cost = price * (1 - margin)
MAX_PRICE_CHANGE_PCT = 0.15    # ±15% from current price
PANEL_CHUNK_ROWS = 200_000


def load_valid_elasticities() -> pd.DataFrame:
    """Keep statistically significant, negative (downward-sloping) elasticities."""
    elasticity = pd.read_csv(INPUT_ELASTICITY)
    if "error" in elasticity.columns:
        elasticity = elasticity[elasticity["error"].isna()]

    valid = elasticity[
        (elasticity["p_value"] < P_VALUE_THRESHOLD)
        & (elasticity["elasticity"] < 0)
    ].copy()
    if valid.empty:
        raise ValueError("No valid SKU elasticities found for optimization.")
    return valid


def load_latest_observations(valid_groups: set[str]) -> pd.DataFrame:
    """
    Stream the panel and keep the most recent week per product-store with price & sales.
    """
    latest: dict[str, dict] = {}

    usecols = [
        "item_id",
        "store_id",
        "cat_id",
        "state_id",
        "wm_yr_wk",
        "week_start_date",
        "sell_price",
        "weekly_sales",
    ]

    for chunk in pd.read_csv(
        INPUT_PANEL,
        usecols=usecols,
        chunksize=PANEL_CHUNK_ROWS,
        parse_dates=["week_start_date"],
    ):
        chunk["product_store_id"] = chunk["item_id"] + "_" + chunk["store_id"]
        chunk = chunk[chunk["product_store_id"].isin(valid_groups)]
        if chunk.empty:
            continue

        chunk["sell_price"] = pd.to_numeric(chunk["sell_price"], errors="coerce")
        chunk["weekly_sales"] = pd.to_numeric(chunk["weekly_sales"], errors="coerce")
        chunk = chunk.dropna(subset=["sell_price", "weekly_sales"])
        if chunk.empty:
            continue

        for row in chunk.itertuples(index=False):
            pid = row.product_store_id
            prev = latest.get(pid)
            if prev is None or row.wm_yr_wk > prev["wm_yr_wk"]:
                latest[pid] = {
                    "product_store_id": pid,
                    "item_id": row.item_id,
                    "store_id": row.store_id,
                    "cat_id": row.cat_id,
                    "state_id": row.state_id,
                    "wm_yr_wk": int(row.wm_yr_wk),
                    "week_start_date": str(row.week_start_date.date()),
                    "current_price": float(row.sell_price),
                    "current_sales": float(row.weekly_sales),
                }

    if not latest:
        raise ValueError("No panel rows matched valid elasticity SKUs.")

    return pd.DataFrame(latest.values())


def optimize_price(
    current_price: float,
    current_sales: float,
    elasticity: float,
    max_price_change_pct: float = MAX_PRICE_CHANGE_PCT,
    assumed_margin: float = ASSUMED_MARGIN,
    objective: str = "profit",
) -> dict:
    """
    Solve: max (p - cost) * (q0 + beta * (p - p0))  [profit]
       or: max p * (q0 + beta * (p - p0))           [revenue]
    s.t. price bounds and minimum margin price.
    """
    p0 = current_price
    q0 = current_sales
    beta = elasticity
    cost = p0 * (1.0 - assumed_margin)
    min_margin_price = cost / (1.0 - assumed_margin) if assumed_margin < 1.0 else cost

    p = cp.Variable()
    # profit(p) = (p - c) * (q0 + beta * (p - p0)) expands to a concave quadratic when beta < 0
    profit = (
        beta * cp.square(p)
        + (q0 - beta * p0 - beta * cost) * p
        - cost * q0
        + cost * beta * p0
    )
    demand = q0 + beta * (p - p0)
    revenue = p * demand

    price_lower = p0 * (1.0 - max_price_change_pct)
    price_upper = p0 * (1.0 + max_price_change_pct)

    constraints = [
        p >= price_lower,
        p <= price_upper,
        p >= min_margin_price,
        demand >= 0,
    ]

    target = revenue if str(objective).lower().startswith("revenue") else profit
    problem = cp.Problem(cp.Maximize(target), constraints)
    problem.solve(solver=cp.OSQP)

    status = problem.status
    if status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} or p.value is None:
        recommended = float(np.clip(p0, price_lower, price_upper))
        status = "fallback_to_current"
    else:
        recommended = float(p.value)

    pred_demand = max(0.0, q0 + beta * (recommended - p0))
    pred_demand_current = max(0.0, q0)

    current_profit = (p0 - cost) * pred_demand_current
    recommended_profit = (recommended - cost) * pred_demand

    return {
        "recommended_price": round(recommended, 4),
        "predicted_demand_at_recommended_price": round(pred_demand, 4),
        "predicted_demand_at_current_price": round(pred_demand_current, 4),
        "expected_profit_lift": round(recommended_profit - current_profit, 4),
        "expected_revenue_lift": round(
            recommended * pred_demand - p0 * pred_demand_current, 4
        ),
        "price_change_pct": round((recommended - p0) / p0, 6) if p0 > 0 else 0.0,
        "solver_status": status,
        "assumed_unit_cost": round(cost, 4),
        "price_lower_bound": round(price_lower, 4),
        "price_upper_bound": round(price_upper, 4),
        "min_margin_price": round(min_margin_price, 4),
    }


def build_recommendations(elasticity: pd.DataFrame, latest: pd.DataFrame) -> pd.DataFrame:
    merged = latest.merge(
        elasticity[["group", "elasticity", "std_error", "p_value", "ci_lower", "ci_upper"]],
        left_on="product_store_id",
        right_on="group",
        how="inner",
    )

    rows = []
    for rec in merged.itertuples(index=False):
        opt = optimize_price(rec.current_price, rec.current_sales, rec.elasticity)
        rows.append(
            {
                "product_store_id": rec.product_store_id,
                "item_id": rec.item_id,
                "store_id": rec.store_id,
                "cat_id": rec.cat_id,
                "state_id": rec.state_id,
                "wm_yr_wk": rec.wm_yr_wk,
                "week_start_date": rec.week_start_date,
                "current_price": rec.current_price,
                "current_sales": rec.current_sales,
                "elasticity_estimate": rec.elasticity,
                "elasticity_std_error": rec.std_error,
                "elasticity_p_value": rec.p_value,
                "confidence_interval_lower": rec.ci_lower,
                "confidence_interval_upper": rec.ci_upper,
                **opt,
            }
        )

    return pd.DataFrame(rows)


def summarize_report(recommendations: pd.DataFrame) -> dict:
    within_bounds = (
        (recommendations["recommended_price"] >= recommendations["price_lower_bound"])
        & (recommendations["recommended_price"] <= recommendations["price_upper_bound"])
    )
    meets_margin = recommendations["recommended_price"] >= recommendations["min_margin_price"]

    return {
        "phase": "7_price_optimization",
        "inputs": [INPUT_PANEL.name, INPUT_ELASTICITY.name],
        "parameters": {
            "assumed_margin": ASSUMED_MARGIN,
            "max_price_change_pct": MAX_PRICE_CHANGE_PCT,
            "p_value_threshold": P_VALUE_THRESHOLD,
        },
        "n_recommendations": int(len(recommendations)),
        "constraint_satisfaction": {
            "within_price_change_bounds_pct": round(100 * within_bounds.mean(), 2),
            "meets_min_margin_pct": round(100 * meets_margin.mean(), 2),
        },
        "aggregate_lifts": {
            "mean_expected_profit_lift": round(recommendations["expected_profit_lift"].mean(), 4),
            "mean_expected_revenue_lift": round(recommendations["expected_revenue_lift"].mean(), 4),
            "mean_price_change_pct": round(recommendations["price_change_pct"].mean(), 6),
        },
        "solver_status_counts": recommendations["solver_status"]
        .value_counts()
        .astype(int)
        .to_dict(),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading valid elasticities...")
    elasticity = load_valid_elasticities()
    valid_groups = set(elasticity["group"].unique())
    print(f"  {len(valid_groups)} SKUs with valid elasticities.")

    print(f"Loading latest observations from {INPUT_PANEL.name} (chunked)...")
    latest = load_latest_observations(valid_groups)
    print(f"  {len(latest)} product-store rows with latest price/sales.")

    print("Running CVXPY optimization per SKU...")
    recommendations = build_recommendations(elasticity, latest)

    print(f"Saving recommendations to {OUTPUT_RECOMMENDATIONS}...")
    recommendations.to_csv(OUTPUT_RECOMMENDATIONS, index=False)

    report = summarize_report(recommendations)
    with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n--- Phase 7 Complete ---")
    print(f"Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
