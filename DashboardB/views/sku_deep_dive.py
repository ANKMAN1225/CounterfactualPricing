from __future__ import annotations

import streamlit as st

from DashboardB.charts import plot_demand_curve, plot_profit_curve
from DashboardB.data_access import load_counterfactual_curves
from DashboardB.logic import PRICE_SCENARIO_PCTS, compute_outcomes, get_latest_week_curve, simulate_demand_curve
from DashboardB.page_context import prepare_page
from DashboardB.ui.components import card, kpi_grid, page_hero, section_header, why_it_matters


def render() -> None:
    _, settings, theme, recs = prepare_page()
    curves_all = load_counterfactual_curves()

    page_hero(
        title="SKU Deep Dive",
        subtitle="Interactive product intelligence: elasticity, demand/profit curves, and recommendation rationale.",
        kicker="Product Intelligence",
    )

    section_header("Select an SKU", "Pick a product-store to explore curves.", kicker="Input")
    selected = st.selectbox(
        "SKU",
        recs["product_store_id"].tolist(),
        format_func=lambda pid: (
            f"{recs.loc[recs['product_store_id'] == pid, 'item_id'].iloc[0]}  @  "
            f"{recs.loc[recs['product_store_id'] == pid, 'store_id'].iloc[0]}  ·  "
            f"${recs.loc[recs['product_store_id'] == pid, 'current_price'].iloc[0]:.2f}"
        ),
    )

    row = recs.loc[recs["product_store_id"] == selected].iloc[0]
    elasticity = float(row["elasticity_estimate"])
    current_price = float(row["current_price"])
    current_sales = float(row["current_sales"])
    recommended = float(row["recommended_price"])
    outcomes = compute_outcomes(current_price, current_sales, recommended, elasticity, settings.margin)

    section_header("SKU snapshot", "Key facts and recommendation headline.", kicker="Summary")
    kpi_grid(
        [
            {"label": "Elasticity", "value": f"{elasticity:.2f}", "delta": "Units per $1", "delta_cls": "delta-neu", "icon": "🧠"},
            {"label": "Current Price", "value": f"${current_price:,.2f}", "delta": "Baseline", "delta_cls": "delta-neu", "icon": "🏷️"},
            {
                "label": "Recommended Price",
                "value": f"${recommended:,.2f}",
                "delta": f"{(recommended / current_price - 1):+.1%}" if current_price else "—",
                "delta_cls": "delta-pos" if recommended < current_price else ("delta-neg" if recommended > current_price else "delta-neu"),
                "icon": "🎯",
            },
            {"label": "Profit Lift", "value": f"${outcomes['profit_lift']:+,.2f}/wk", "delta": "Projected", "delta_cls": "delta-pos" if outcomes["profit_lift"] >= 0 else "delta-neg", "icon": "💰"},
            {"label": "Current Sales", "value": f"{current_sales:,.0f}", "delta": "Latest week", "delta_cls": "delta-neu", "icon": "🛒"},
            {"label": "Predicted Sales", "value": f"{outcomes['predicted_demand']:,.1f}", "delta": "At recommended", "delta_cls": "delta-neu", "icon": "📦"},
        ]
    )

    curve6 = get_latest_week_curve(curves_all, selected)
    if not curve6.empty:
        curve = curve6.copy()
        if "cf_profit" not in curve.columns or curve["cf_profit"].isna().all():
            cost = current_price * (1.0 - settings.margin)
            curve["cf_profit"] = (curve["cf_price"] - cost) * curve["cf_sales"]
    else:
        curve = simulate_demand_curve(current_price, current_sales, elasticity, PRICE_SCENARIO_PCTS, settings.margin)

    section_header("Demand response", "Predicted weekly sales across price scenarios.", kicker="Curve")
    with card("Demand curve", "Current price (dashed) and optimal recommendation (green)."):
        st.plotly_chart(plot_demand_curve(curve, current_price, recommended, theme), use_container_width=True)
        why_it_matters(
            [
                "Steeper slope = more price sensitive.",
                "Shows whether the recommendation is volume-driven vs margin-driven.",
            ]
        )

    section_header("Profit optimization", "Objective: (price − cost) × demand.", kicker="Primary")
    with card("Profit curve (primary)", "Peak = best trade-off between margin and demand."):
        st.plotly_chart(plot_profit_curve(curve, recommended, theme), use_container_width=True)
        why_it_matters(
            [
                "Interview anchor: causal elasticity → business objective → recommendation.",
                "Optimal at the edge means your price-change constraint is binding.",
            ]
        )
