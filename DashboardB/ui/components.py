from __future__ import annotations

from contextlib import contextmanager

import streamlit as st


def page_hero(title: str, subtitle: str, kicker: str) -> None:
    st.markdown(
        f"""
        <div class="page-hero">
          <div class="page-kicker">{kicker}</div>
          <div class="page-title">{title}</div>
          <div class="page-desc">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title: str, desc: str, kicker: str) -> None:
    st.markdown(
        f"""
        <div class="section">
          <div class="section-kicker">{kicker}</div>
          <div class="section-title">{title}</div>
          <div class="section-desc">{desc}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_grid(items: list[dict]) -> None:
    """Native Streamlit KPI row (avoids raw HTML rendering issues)."""
    n = len(items)
    cols = st.columns(n)
    for col, it in zip(cols, items):
        with col:
            with st.container(border=True):
                top_l, top_r = st.columns([4, 1])
                with top_l:
                    st.caption(it["label"].upper())
                with top_r:
                    st.markdown(it.get("icon", ""))
                st.markdown(f"### {it['value']}")
                delta = it.get("delta")
                if delta:
                    cls = it.get("delta_cls", "delta-neu")
                    color = "#059669" if cls == "delta-pos" else ("#DC2626" if cls == "delta-neg" else "#64748B")
                    st.markdown(
                        f"<span style='color:{color}; font-size:0.86rem; font-weight:600;'>{delta}</span>",
                        unsafe_allow_html=True,
                    )


def insight_grid(items: list[dict]) -> None:
    n = len(items)
    cols = st.columns(n)
    for col, it in zip(cols, items):
        with col:
            with st.container(border=True):
                pill = it.get("pill")
                if pill:
                    st.markdown(f"**{pill}**")
                st.markdown(f"**{it['title']}**")
                st.caption(it["body"])


@contextmanager
def card(title: str, subtitle: str | None = None):
    with st.container(border=True):
        st.markdown(f"**{title}**")
        if subtitle:
            st.caption(subtitle)
        yield


def why_it_matters(lines: list[str]) -> None:
    st.markdown("**Why this matters**")
    for ln in lines:
        st.markdown(f"- {ln}")
