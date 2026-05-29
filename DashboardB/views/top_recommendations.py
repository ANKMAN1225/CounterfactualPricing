from __future__ import annotations

import streamlit as st

from DashboardB.page_context import prepare_page
from DashboardB.ui.components import card, insight_grid, page_hero, section_header, why_it_matters


def render() -> None:
    _, settings, theme, recs = prepare_page()

    page_hero(
        title="Top Recommendations",
        subtitle="Decision-ready outputs: the best moves first, with clear profit rationale and scan-friendly tables.",
        kicker="Pricing Decisions",
    )

    section_header("Top opportunities", "Highest expected profit lift SKUs in the current filter.", kicker="Shortlist")
    c1, c2, c3 = st.columns([1.2, 1.0, 1.0])
    with c1:
        top_n = st.slider("Top N to show", 10, 200, 25, 5)
    with c2:
        only_positive = st.toggle("Only positive lift", value=True)
    with c3:
        only_cuts = st.toggle("Only price cuts", value=False)

    df = recs.copy()
    if only_positive:
        df = df[df["expected_profit_lift"] > 0]
    if only_cuts:
        df = df[df["price_change_pct"] < 0]
    df = df.sort_values("expected_profit_lift", ascending=False).head(int(top_n))

    top5 = df.head(5).copy()
    items = []
    for _, r in top5.iterrows():
        pct = float(r["price_change_pct"]) * 100
        pill = "Price cut" if pct < -0.1 else ("Price increase" if pct > 0.1 else "Small move")
        items.append(
            {
                "pill": pill,
                "title": f"{r['item_id']} @ {r['store_id']} · ${r['current_price']:.2f} → ${r['recommended_price']:.2f}",
                "body": f"Profit lift: ${r['expected_profit_lift']:+.2f}/wk · Elasticity: {r['elasticity_estimate']:.2f} · {pct:+.1f}%",
            }
        )
    insight_grid(items if items else [{"title": "No SKUs match filters", "body": "Adjust filters above.", "pill": "Empty"}])

    section_header("Recommendation table", "Key columns emphasized for quick scanning.", kicker="Decision Table")
    with card("Top recommendations", "Profit lift highlighted in green/red."):
        show = df[
            [
                "product_store_id",
                "item_id",
                "store_id",
                "cat_id",
                "current_price",
                "recommended_price",
                "price_change_pct",
                "current_sales",
                "predicted_demand_at_recommended_price",
                "expected_profit_lift",
                "expected_revenue_lift",
                "elasticity_estimate",
            ]
        ].copy()

        styled = (
            show.style.format(
                {
                    "current_price": "${:,.2f}",
                    "recommended_price": "${:,.2f}",
                    "price_change_pct": lambda x: f"{x*100:+.1f}%",
                    "expected_profit_lift": "${:+,.2f}",
                    "expected_revenue_lift": "${:+,.2f}",
                    "elasticity_estimate": "{:.2f}",
                    "current_sales": "{:,.0f}",
                    "predicted_demand_at_recommended_price": "{:,.1f}",
                }
            )
            .apply(
                lambda s: [
                    "background-color: rgba(5,150,105,0.10)"
                    if v > 0
                    else ("background-color: rgba(220,38,38,0.10)" if v < 0 else "")
                    for v in s
                ],
                subset=["expected_profit_lift"],
            )
        )
        st.dataframe(styled, use_container_width=True, hide_index=True)
        why_it_matters(
            [
                "Clear inputs → outputs → business impact for interviews.",
                "Conditional styling makes scanning easy during screen-sharing.",
            ]
        )
