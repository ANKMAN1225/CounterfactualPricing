"""
DashboardB — production-style multipage Streamlit app.

Run from project root:
    streamlit run DashboardB/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from DashboardB.data_access import load_recommendations
from DashboardB.state import init_session_state
from DashboardB.views import (
    executive_summary,
    model_validation,
    portfolio_analysis,
    sku_deep_dive,
    top_recommendations,
)


def main() -> None:
    st.set_page_config(
        page_title="Counterfactual Pricing",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()

    recs_raw = load_recommendations()
    if recs_raw.empty:
        st.error("No recommendations data found. Please run the pipeline first (Phase 7 output missing).")
        return

    # Removed methodology page as requested
    pages = [
        st.Page(executive_summary.render, title="Executive Summary", url_path="executive_summary", default=True, icon="✨"),
        st.Page(top_recommendations.render, title="Top Recommendations", url_path="top_recommendations", icon="🏷️"),
        st.Page(sku_deep_dive.render, title="SKU Deep Dive", url_path="sku_deep_dive", icon="🔎"),
        st.Page(portfolio_analysis.render, title="Portfolio Analysis", url_path="portfolio_analysis", icon="🌐"),
        st.Page(model_validation.render, title="Model Validation", url_path="model_validation", icon="🧪"),
    ]

    pg = st.navigation(pages, position="hidden")

    with st.sidebar:
        st.markdown("## Counterfactual Pricing")
        st.caption("Walmart M5 · Causal pricing & optimization")
        st.divider()

        # Render navigation manually so it appears in the desired order
        for p in pages:
            st.sidebar.page_link(p)

        st.divider()
        st.session_state.dark_mode = st.toggle(
            "Dark mode",
            value=st.session_state.get("dark_mode", False),
        )

    pg.run()


if __name__ == "__main__":
    main()
