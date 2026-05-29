from __future__ import annotations

import streamlit as st

from DashboardB.data_access import load_recommendations
from DashboardB.logic import recompute_all_recommendations
from DashboardB.state import filter_recommendations, render_page_controls
from DashboardB.ui.theme import Theme, inject_css


def prepare_page():
    """Load data, render in-page controls, apply theme, return filtered recommendations."""
    recs_raw = load_recommendations()
    if recs_raw.empty:
        st.error("No recommendations data found. Please run the pipeline first (Phase 7 output missing).")
        st.stop()

    settings = render_page_controls(recs_raw)
    theme = Theme(settings.mode)
    inject_css(theme)

    recs = recompute_all_recommendations(recs_raw, settings.margin, settings.max_price_change)
    recs = filter_recommendations(recs, settings)
    if recs.empty:
        st.warning("No SKUs match the current filter selection.")
        st.stop()

    return recs_raw, settings, theme, recs
