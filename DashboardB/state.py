from __future__ import annotations

from dataclasses import dataclass

import streamlit as st


DEFAULT_MARGIN = 0.30
DEFAULT_MAX_PRICE_CHANGE = 0.15


@dataclass(frozen=True)
class AppSettings:
    mode: str
    margin: float
    max_price_change: float
    cat_filter: str
    store_filter: str


def init_session_state() -> None:
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = False
    if "margin" not in st.session_state:
        st.session_state.margin = DEFAULT_MARGIN
    if "max_price_change" not in st.session_state:
        st.session_state.max_price_change = DEFAULT_MAX_PRICE_CHANGE
    if "cat_filter" not in st.session_state:
        st.session_state.cat_filter = "All Categories"
    if "store_filter" not in st.session_state:
        st.session_state.store_filter = "All Stores"





def render_page_controls(recs_raw) -> AppSettings:
    """Business controls live in the main page (not the sidebar)."""
    with st.container(border=True):
        st.markdown("#### Global assumptions & filters")
        c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
        with c1:
            st.session_state.margin = st.slider(
                "Assumed margin",
                0.10,
                0.60,
                float(st.session_state.margin),
                0.05,
                help="Assumed base profit margin. Higher margin favors volume (price cuts) while lower margin favors profitability (price hikes)."
            )
        with c2:
            st.session_state.max_price_change = (
                st.slider(
                    "Max price change",
                    5,
                    30,
                    int(float(st.session_state.max_price_change) * 100),
                    5,
                    format="%d%%",
                    help="Maximum allowed percentage change from current price (guardrail to prevent extreme price shocks)."
                )
                / 100.0
            )
        with c3:
            cat_options = ["All Categories"] + sorted(recs_raw["cat_id"].unique())
            idx = (
                cat_options.index(st.session_state.cat_filter)
                if st.session_state.cat_filter in cat_options
                else 0
            )
            st.session_state.cat_filter = st.selectbox("Category", cat_options, index=idx)
        with c4:
            tmp = (
                recs_raw
                if st.session_state.cat_filter == "All Categories"
                else recs_raw[recs_raw["cat_id"] == st.session_state.cat_filter]
            )
            store_options = ["All Stores"] + sorted(tmp["store_id"].unique())
            idx = (
                store_options.index(st.session_state.store_filter)
                if st.session_state.store_filter in store_options
                else 0
            )
            st.session_state.store_filter = st.selectbox("Store", store_options, index=idx)

    return AppSettings(
        mode="dark" if st.session_state.dark_mode else "light",
        margin=float(st.session_state.margin),
        max_price_change=float(st.session_state.max_price_change),
        cat_filter=str(st.session_state.cat_filter),
        store_filter=str(st.session_state.store_filter),
    )


def filter_recommendations(recs, settings: AppSettings):
    out = recs
    if settings.cat_filter != "All Categories":
        out = out[out["cat_id"] == settings.cat_filter]
    if settings.store_filter != "All Stores":
        out = out[out["store_id"] == settings.store_filter]
    return out
