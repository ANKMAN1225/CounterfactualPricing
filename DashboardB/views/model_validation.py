from __future__ import annotations

import streamlit as st

from DashboardB.charts import plot_holdout_bars
from DashboardB.data_access import load_reports
from DashboardB.page_context import prepare_page
from DashboardB.ui.components import card, kpi_grid, page_hero, section_header, why_it_matters


def render() -> None:
    _, settings, theme, _ = prepare_page()
    report6, report7, report8 = load_reports()

    page_hero(
        title="Model Validation",
        subtitle="Trust & reliability: what was validated and why this is causal—not just correlation.",
        kicker="Trust & Reliability",
    )

    hold = report8.get("holdout_backtest", {})
    mae = hold.get("mae")
    rmse = hold.get("rmse")
    mape = hold.get("mape_pct") if hold else None
    n_preds = hold.get("n_predictions")

    kpi_grid(
        [
            {"label": "Holdout MAE", "value": f"{mae:.2f}" if mae is not None else "—", "delta": "Lower is better", "delta_cls": "delta-neu", "icon": "✅"},
            {"label": "Holdout RMSE", "value": f"{rmse:.2f}" if rmse is not None else "—", "delta": "Large misses", "delta_cls": "delta-neu", "icon": "📏"},
            {"label": "Holdout MAPE", "value": f"{mape:.2f}%" if mape is not None else "—", "delta": "Percent error", "delta_cls": "delta-neu", "icon": "🎯"},
            {"label": "Predictions tested", "value": f"{int(n_preds):,}" if n_preds else "—", "delta": "Holdout rows", "delta_cls": "delta-neu", "icon": "🧪"},
            {"label": "Optimization", "value": "Closed-form", "delta": "Explainable", "delta_cls": "delta-neu", "icon": "⚡"},
            {"label": "Artifacts", "value": "JSON reports", "delta": "Reproducible", "delta_cls": "delta-neu", "icon": "📄"},
        ]
    )

    fig_h = plot_holdout_bars(report8, theme)
    if fig_h:
        section_header("Predictive validation", "Generalization check on unseen data.", kicker="Validation")
        with card("Hold-out error metrics"):
            st.plotly_chart(fig_h, use_container_width=True)
            why_it_matters(
                [
                    "Makes reliability legible during screen-share.",
                    "Stable prediction supports counterfactual simulation.",
                ]
            )

    section_header("Causal methodology", "High-signal explanation in 20–30 seconds.", kicker="Causal ML")
    with card("Why DoubleML?"):
        st.markdown(
            """
            - **Problem**: price and demand co-move due to seasonality, promotions, and store effects.
            - **Solution**: DoubleML estimates the causal effect of price after controlling confounders.
            - **Outcome**: counterfactual demand simulation and profit optimization under constraints.
            """
        )

    section_header("Pipeline flow", "End-to-end system narrative.", kicker="System")
    with card("End-to-end pipeline"):
        steps = [
            "1) Weekly panel",
            "2) Features",
            "3) DoubleML elasticity",
            "4) Counterfactual demand",
            "5) Profit optimization",
            "6) Portfolio analysis",
            "7) Holdout validation",
        ]
        st.write(" → ".join(steps))

    with st.expander("View raw JSON reports"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Phase 6**")
            st.json(report6 if report6 else {"note": "Not available"})
        with c2:
            st.markdown("**Phase 7**")
            st.json(report7 if report7 else {"note": "Not available"})
        with c3:
            st.markdown("**Phase 8**")
            st.json(report8 if report8 else {"note": "Not available"})
