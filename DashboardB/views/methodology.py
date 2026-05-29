from __future__ import annotations

import streamlit as st

from DashboardB.page_context import prepare_page
from DashboardB.ui.components import card, page_hero, section_header


def render() -> None:
    prepare_page()

    page_hero(
        title="Methodology",
        subtitle="Portfolio-grade explanation of the causal pricing system for research demos and interviews.",
        kicker="How it works",
    )

    section_header("Narrative", "Explain the story end-to-end in 60 seconds.", kicker="Story")
    with card("What this product does"):
        st.markdown(
            """
            - Estimate **causal price elasticity** with DoubleML.
            - Generate **counterfactual demand curves** (“what if price were X?”).
            - Optimize **profit** under constraints (margin + max price change).
            - Validate on holdout weeks and surface trust signals.
            """
        )

    section_header("Presentation script", "Ready-to-speak structure.", kicker="Demo")
    with card("Suggested narration"):
        st.markdown(
            """
            1) Profit-optimal prices using **causal**, not correlational, demand sensitivity.
            2) DoubleML controls for confounders like seasonality and events.
            3) Counterfactual outcomes → best price within business constraints.
            4) Validation metrics make recommendations defensible.
            """
        )
