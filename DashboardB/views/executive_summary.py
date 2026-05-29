from __future__ import annotations

import streamlit as st

from DashboardB.charts import plot_elasticity_distribution, plot_holdout_bars, plot_price_scatter
from DashboardB.data_access import load_reports, load_sku_elasticity
from DashboardB.page_context import prepare_page
from DashboardB.ui.components import card, insight_grid, kpi_grid, page_hero, section_header, why_it_matters


def render() -> None:
    _, settings, theme, recs = prepare_page()
    report6, report7, report8 = load_reports()
    sku_all = load_sku_elasticity()

    page_hero(
        title="Executive Summary",
        subtitle="A guided overview of profit lift, price movements, and the causal logic behind recommendations.",
        kicker="Causal Pricing Optimization",
    )

    total_profit_lift = float(recs["expected_profit_lift"].sum())
    avg_price_change = float(recs["price_change_pct"].mean() * 100)
    n_skus = int(len(recs))
    n_price_cuts = int((recs["price_change_pct"] < -0.005).sum())
    n_price_hikes = int((recs["price_change_pct"] > 0.005).sum())
    avg_el = float(recs["elasticity_estimate"].mean()) if "elasticity_estimate" in recs.columns else float("nan")

    kpi_grid(
        [
            {
                "label": "Total Profit Lift",
                "value": f"${total_profit_lift:+,.2f}/wk",
                "delta": "Portfolio impact",
                "delta_cls": "delta-pos" if total_profit_lift >= 0 else "delta-neg",
                "icon": "💰",
            },
            {
                "label": "Avg Price Change",
                "value": f"{avg_price_change:+.1f}%",
                "delta": "Recommended movement",
                "delta_cls": "delta-neu",
                "icon": "🏷️",
            },
            {"label": "SKUs Analyzed", "value": f"{n_skus:,}", "delta": "In current filter", "delta_cls": "delta-neu", "icon": "🧾"},
            {"label": "Avg Elasticity", "value": f"{avg_el:.2f}", "delta": "Demand sensitivity", "delta_cls": "delta-neu", "icon": "🧠"},
            {"label": "Price Cuts", "value": f"{n_price_cuts:,}", "delta": "Lower price → higher profit", "delta_cls": "delta-pos", "icon": "📉"},
            {"label": "Price Increases", "value": f"{n_price_hikes:,}", "delta": "Higher price → higher profit", "delta_cls": "delta-neg", "icon": "📈"},
        ]
    )

    st.markdown("")
    insight_grid(
        [
            {
                "pill": "Pricing insight",
                "title": "Most lift comes from moderate price moves",
                "body": "The optimizer typically recommends small-to-moderate adjustments inside your constraint band—realistic changes with measurable lift.",
            },
            {
                "pill": "Causal ML",
                "title": "Causal recommendations, not correlation",
                "body": "Elasticities come from DoubleML, controlling for confounders (seasonality, events, store effects).",
            },
            {
                "pill": "Trust signal",
                "title": "Validation is surfaced up front",
                "body": "Hold-out errors and sanity checks are presented as first-class signals for reliability.",
            },
        ]
    )

    section_header(
        "Price movement map",
        "Each point is an SKU. Below the diagonal = price cut; above = price increase. Color shows expected profit lift.",
        kicker="Centerpiece",
    )
    with card("Current vs Recommended Price", "One centerpiece chart per viewport."):
        st.plotly_chart(plot_price_scatter(recs, theme), use_container_width=True)
        why_it_matters(
            [
                "You can instantly explain where prices move and the expected business impact.",
                "Outliers are great discussion points: unique elasticity, constraints binding, or data limitations.",
            ]
        )

    if not sku_all.empty:
        section_header("Elasticity sanity check", "Most SKUs should be negative (demand falls as price rises).", kicker="Sanity")
        with card("Elasticity distribution"):
            st.plotly_chart(plot_elasticity_distribution(sku_all, theme), use_container_width=True)

    fig_h = plot_holdout_bars(report8, theme)
    if fig_h:
        section_header("Validation headline", "Performance on unseen data.", kicker="Trust")
        with card("Hold-out demand prediction error"):
            st.plotly_chart(fig_h, use_container_width=True)
