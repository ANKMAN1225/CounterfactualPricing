from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st


PRICE_SCENARIO_PCTS = [-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20]


def optimize_price(
    current_price: float,
    current_sales: float,
    elasticity: float,
    assumed_margin: float,
    max_price_change_pct: float,
) -> float:
    p0, q0, beta = current_price, current_sales, elasticity
    cost = p0 * (1.0 - assumed_margin)
    lower = p0 * (1.0 - max_price_change_pct)
    upper = p0 * (1.0 + max_price_change_pct)

    if beta == 0:
        p_star = p0
    else:
        p_star = (beta * (p0 + cost) - q0) / (2.0 * beta)

    return float(np.clip(p_star, lower, upper))


def compute_outcomes(
    current_price: float,
    current_sales: float,
    recommended: float,
    elasticity: float,
    margin: float,
) -> dict:
    cost = current_price * (1.0 - margin)
    pred_q_rec = max(0.0, current_sales + elasticity * (recommended - current_price))
    pred_q_cur = max(0.0, current_sales)
    profit_cur = (current_price - cost) * pred_q_cur
    profit_rec = (recommended - cost) * pred_q_rec
    rev_cur = current_price * pred_q_cur
    rev_rec = recommended * pred_q_rec
    return {
        "predicted_demand": pred_q_rec,
        "profit_current": profit_cur,
        "profit_recommended": profit_rec,
        "profit_lift": profit_rec - profit_cur,
        "revenue_current": rev_cur,
        "revenue_recommended": rev_rec,
        "revenue_lift": rev_rec - rev_cur,
    }


def simulate_demand_curve(
    current_price: float,
    current_sales: float,
    elasticity: float,
    scenario_pcts: list[float],
    margin: float,
) -> pd.DataFrame:
    cost = current_price * (1.0 - margin)
    rows = []
    for pct in scenario_pcts:
        cf_price = current_price * (1 + pct)
        cf_sales = max(0.0, current_sales + elasticity * (cf_price - current_price))
        rows.append(
            {
                "price_scenario_pct": pct,
                "cf_price": cf_price,
                "cf_sales": cf_sales,
                "cf_revenue": cf_price * cf_sales,
                "cf_profit": (cf_price - cost) * cf_sales,
            }
        )
    return pd.DataFrame(rows)


def get_latest_week_curve(curves: pd.DataFrame, product_store_id: str) -> pd.DataFrame:
    sub = curves[curves["product_store_id"] == product_store_id]
    if sub.empty:
        return pd.DataFrame()
    latest_wk = sub["wm_yr_wk"].max()
    latest = sub[sub["wm_yr_wk"] == latest_wk].copy()
    if "cf_profit" not in latest.columns:
        latest["cf_profit"] = np.nan
    return latest.sort_values("price_scenario_pct")


@st.cache_data
def recompute_all_recommendations(recs: pd.DataFrame, margin: float, max_change: float) -> pd.DataFrame:
    out = recs.copy()
    new_prices, new_demands, new_profit_lifts, new_rev_lifts = [], [], [], []
    for _, row in out.iterrows():
        p0 = float(row["current_price"])
        q0 = float(row["current_sales"])
        beta = float(row["elasticity_estimate"])
        rec = optimize_price(p0, q0, beta, margin, max_change)
        oc = compute_outcomes(p0, q0, rec, beta, margin)
        new_prices.append(rec)
        new_demands.append(oc["predicted_demand"])
        new_profit_lifts.append(oc["profit_lift"])
        new_rev_lifts.append(oc["revenue_lift"])
    out["recommended_price"] = new_prices
    out["predicted_demand_at_recommended_price"] = new_demands
    out["expected_profit_lift"] = new_profit_lifts
    out["expected_revenue_lift"] = new_rev_lifts
    out["price_change_pct"] = (out["recommended_price"] / out["current_price"]) - 1
    return out

