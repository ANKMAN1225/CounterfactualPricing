from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from DashboardB.charts import plot_elasticity_distribution, plot_price_scatter
from DashboardB.data_access import load_reports, load_sku_elasticity
from DashboardB.page_context import prepare_page
from DashboardB.ui.components import card, page_hero, section_header
from DashboardB.ui.plot_style import apply_plot_theme


def render() -> None:
    _, settings, theme, recs = prepare_page()
    report6, _, _ = load_reports()
    sku_all = load_sku_elasticity()

    page_hero(
        title="Portfolio Analysis",
        subtitle="Aggregate patterns: price movements, elasticity distribution, and scenario-level impact.",
        kicker="Portfolio Explorer",
    )

    section_header("Centerpiece: price movements", "Main portfolio visual for screen-sharing.", kicker="Centerpiece")
    with card("Current vs Recommended"):
        st.plotly_chart(plot_price_scatter(recs, theme), use_container_width=True)

    cols = st.columns(2)
    with cols[0]:
        if not sku_all.empty:
            with card("Elasticity distribution", "Portfolio-level sanity check."):
                st.plotly_chart(plot_elasticity_distribution(sku_all, theme), use_container_width=True)
        else:
            st.info("SKU elasticity file not available.")

    with cols[1]:
        scenario_rows = report6.get("scenario_summary")
        if scenario_rows:
            df = pd.DataFrame(scenario_rows).copy()
            colors = [theme.t["success"] if x >= 0 else theme.t["danger"] for x in df["avg_revenue_lift"]]
            fig = go.Figure(
                go.Bar(
                    x=df["price_scenario_pct"].map(lambda x: f"{x:+.0%}"),
                    y=df["avg_revenue_lift"],
                    marker_color=colors,
                    text=df["avg_revenue_lift"].map(lambda x: f"${x:+.2f}"),
                    textposition="outside",
                )
            )
            fig.update_layout(
                title="Scenario simulator (global % price change)",
                xaxis_title="Price change",
                yaxis_title="Avg revenue lift ($/wk)",
            )
            with card("Scenario simulator"):
                st.plotly_chart(apply_plot_theme(fig, theme, height=420), use_container_width=True)
        else:
            st.info("Scenario summary not available in the Phase 6 report.")
