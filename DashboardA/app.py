"""
DashboardA — production-style storytelling layout (single file).

Run from project root:
    streamlit run DashboardA/app.py
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components


# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PHASE5_DIR = PROJECT_ROOT / "data" / "processed" / "phase5_doubleml"
PHASE6_DIR = PROJECT_ROOT / "data" / "processed" / "phase6_counterfactual"
PHASE7_DIR = PROJECT_ROOT / "data" / "processed" / "phase7_optimization"
PHASE8_DIR = PROJECT_ROOT / "data" / "processed" / "phase8_evaluation"

DEFAULT_MARGIN = 0.30
DEFAULT_MAX_PRICE_CHANGE = 0.15
PRICE_SCENARIO_PCTS = [-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20]


# ---------------------------------------------------------------------------
# Design tokens (light/dark)
# ---------------------------------------------------------------------------
THEME = {
    "light": {
        "bg": "#F8FAFC",
        "surface": "#FFFFFF",
        "surface_2": "#F1F5F9",
        "border": "#E2E8F0",
        "text": "#0F172A",
        "muted": "#64748B",
        "muted_2": "#94A3B8",
        "grid": "#EEF2F7",
        "primary": "#4F46E5",
        "primary_2": "#7C3AED",
        "success": "#059669",
        "danger": "#DC2626",
        "warning": "#D97706",
        "shadow": "0 1px 2px rgba(15, 23, 42, 0.06), 0 8px 24px rgba(15, 23, 42, 0.06)",
    },
    "dark": {
        "bg": "#0B1220",
        "surface": "#0F172A",
        "surface_2": "#111C33",
        "border": "rgba(148, 163, 184, 0.18)",
        "text": "#E2E8F0",
        "muted": "#94A3B8",
        "muted_2": "#64748B",
        "grid": "rgba(148, 163, 184, 0.12)",
        "primary": "#818CF8",
        "primary_2": "#A78BFA",
        "success": "#34D399",
        "danger": "#F87171",
        "warning": "#FBBF24",
        "shadow": "0 1px 2px rgba(0,0,0,0.30), 0 10px 30px rgba(0,0,0,0.28)",
    },
}


def inject_css(mode: str) -> None:
    t = THEME[mode]
    css = f"""
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

      :root {{
        --bg: {t["bg"]};
        --surface: {t["surface"]};
        --surface-2: {t["surface_2"]};
        --border: {t["border"]};
        --text: {t["text"]};
        --muted: {t["muted"]};
        --muted-2: {t["muted_2"]};
        --grid: {t["grid"]};
        --primary: {t["primary"]};
        --primary-2: {t["primary_2"]};
        --success: {t["success"]};
        --danger: {t["danger"]};
        --warning: {t["warning"]};
        --shadow: {t["shadow"]};
        --radius-lg: 16px;
        --radius-md: 12px;
        --radius-sm: 10px;
      }}

      html, body, [class*="css"] {{
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, "Apple Color Emoji", "Segoe UI Emoji";
        color: var(--text);
      }}

      /* Page background */
      .stApp {{
        background: var(--bg);
      }}

      /* Content lane */
      .block-container {{
        padding-top: 1.1rem;
        padding-bottom: 2rem;
        max-width: 1180px;
      }}

      /* Sidebar – modern dark, compact */
      section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, rgba(15, 23, 42, 0.98) 0%, rgba(15, 23, 42, 0.92) 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.12);
      }}
      section[data-testid="stSidebar"] * {{
        color: #E2E8F0;
      }}
      section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{
        color: rgba(226,232,240,0.80);
      }}

      /* Card system */
      .card {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: var(--radius-lg);
        box-shadow: var(--shadow);
        padding: 16px 18px;
      }}
      .card.soft {{
        background: linear-gradient(180deg, var(--surface) 0%, rgba(79,70,229,0.03) 100%);
      }}
      .card-header {{
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 12px;
        margin-bottom: 10px;
      }}
      .card-title {{
        font-size: 1.05rem;
        font-weight: 650;
        color: var(--text);
        margin: 0;
      }}
      .card-subtitle {{
        font-size: 0.86rem;
        color: var(--muted);
        margin: 0.2rem 0 0 0;
        line-height: 1.4;
      }}

      /* Page header */
      .page-hero {{
        background: radial-gradient(1200px 480px at 20% -10%, rgba(79,70,229,0.35) 0%, rgba(124,58,237,0.18) 35%, rgba(0,0,0,0) 70%),
                    linear-gradient(180deg, rgba(15,23,42,0.00) 0%, rgba(15,23,42,0.00) 100%);
        border: 1px solid var(--border);
        border-radius: var(--radius-lg);
        padding: 18px 18px;
        margin-bottom: 16px;
        background-color: var(--surface);
        box-shadow: var(--shadow);
      }}
      .page-kicker {{
        font-size: 0.78rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--muted);
        margin: 0 0 6px 0;
      }}
      .page-title {{
        font-size: 1.9rem;
        font-weight: 750;
        margin: 0;
        color: var(--text);
      }}
      .page-desc {{
        color: var(--muted);
        font-size: 0.98rem;
        margin: 6px 0 0 0;
        line-height: 1.55;
      }}

      /* KPI cards */
      .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(6, minmax(0, 1fr));
        gap: 12px;
      }}
      @media (max-width: 1100px) {{
        .kpi-grid {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
      }}
      @media (max-width: 680px) {{
        .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      }}
      .kpi {{
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 14px;
        box-shadow: var(--shadow);
        padding: 14px 14px;
      }}
      .kpi-top {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        margin-bottom: 6px;
      }}
      .kpi-label {{
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--muted);
        font-weight: 600;
        margin: 0;
      }}
      .kpi-icon {{
        width: 30px;
        height: 30px;
        border-radius: 10px;
        display: grid;
        place-items: center;
        background: rgba(79,70,229,0.10);
        border: 1px solid rgba(79,70,229,0.16);
        color: var(--primary);
        font-size: 0.95rem;
      }}
      .kpi-value {{
        font-size: 1.55rem;
        font-weight: 780;
        color: var(--text);
        margin: 0;
        line-height: 1.2;
      }}
      .kpi-delta {{
        font-size: 0.86rem;
        margin-top: 4px;
        color: var(--muted);
      }}
      .delta-pos {{ color: var(--success); font-weight: 650; }}
      .delta-neg {{ color: var(--danger); font-weight: 650; }}
      .delta-neu {{ color: var(--muted); font-weight: 600; }}

      /* Insight cards */
      .insight-grid {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 12px;
      }}
      @media (max-width: 900px) {{
        .insight-grid {{ grid-template-columns: repeat(1, minmax(0, 1fr)); }}
      }}
      .insight {{
        border-radius: 14px;
        padding: 14px 14px;
        border: 1px solid var(--border);
        background: var(--surface);
        box-shadow: var(--shadow);
      }}
      .insight-title {{
        font-weight: 700;
        margin: 0 0 6px 0;
        color: var(--text);
      }}
      .insight-body {{
        margin: 0;
        color: var(--muted);
        line-height: 1.55;
        font-size: 0.92rem;
      }}
      .pill {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        border-radius: 999px;
        padding: 4px 10px;
        font-size: 0.78rem;
        font-weight: 650;
        border: 1px solid var(--border);
        color: var(--muted);
        background: rgba(148,163,184,0.10);
      }}
      .pill.good {{
        color: var(--success);
        border-color: rgba(5,150,105,0.22);
        background: rgba(5,150,105,0.10);
      }}
      .pill.bad {{
        color: var(--danger);
        border-color: rgba(220,38,38,0.22);
        background: rgba(220,38,38,0.10);
      }}

      /* Section headers */
      .section {{
        margin-top: 18px;
        margin-bottom: 10px;
      }}
      .section-kicker {{
        font-size: 0.78rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--muted);
        margin: 0 0 6px 0;
      }}
      .section-title {{
        font-size: 1.25rem;
        font-weight: 740;
        margin: 0;
        color: var(--text);
      }}
      .section-desc {{
        margin: 6px 0 0 0;
        color: var(--muted);
        line-height: 1.55;
        font-size: 0.95rem;
      }}

      /* Dataframe wrapper */
      .table-wrap {{
        border-radius: var(--radius-lg);
        overflow: hidden;
        border: 1px solid var(--border);
        box-shadow: var(--shadow);
        background: var(--surface);
        padding: 6px;
      }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached data loading
# ---------------------------------------------------------------------------
@st.cache_data
def load_sku_elasticity() -> pd.DataFrame:
    path = PHASE5_DIR / "sku_elasticity_sample.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data
def load_category_elasticity() -> pd.DataFrame:
    path = PHASE5_DIR / "category_elasticity.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data
def load_recommendations() -> pd.DataFrame:
    path = PHASE7_DIR / "price_recommendations.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data
def load_counterfactual_curves() -> pd.DataFrame:
    path = PHASE6_DIR / "counterfactual_demand_curves.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data
def load_json_report(path_str: str) -> dict:
    path = Path(path_str)
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Core optimization logic (from existing dashboard)
# ---------------------------------------------------------------------------
def optimize_price(
    current_price: float,
    current_sales: float,
    elasticity: float,
    assumed_margin: float,
    max_price_change_pct: float,
) -> float:
    p0, q0, beta = current_price, current_sales, elasticity
    cost = p0 * (1.0 - assumed_margin)
    lower = p0 * (1.0 - max_price_change_pct)
    upper = p0 * (1.0 + max_price_change_pct)

    if beta == 0:
        p_star = p0
    else:
        p_star = (beta * (p0 + cost) - q0) / (2.0 * beta)

    return float(np.clip(p_star, lower, upper))


def compute_outcomes(
    current_price: float,
    current_sales: float,
    recommended: float,
    elasticity: float,
    margin: float,
) -> dict:
    cost = current_price * (1.0 - margin)
    pred_q_rec = max(0.0, current_sales + elasticity * (recommended - current_price))
    pred_q_cur = max(0.0, current_sales)
    profit_cur = (current_price - cost) * pred_q_cur
    profit_rec = (recommended - cost) * pred_q_rec
    rev_cur = current_price * pred_q_cur
    rev_rec = recommended * pred_q_rec
    return {
        "predicted_demand": pred_q_rec,
        "profit_current": profit_cur,
        "profit_recommended": profit_rec,
        "profit_lift": profit_rec - profit_cur,
        "revenue_current": rev_cur,
        "revenue_recommended": rev_rec,
        "revenue_lift": rev_rec - rev_cur,
    }


def simulate_demand_curve(
    current_price: float,
    current_sales: float,
    elasticity: float,
    scenario_pcts: list[float],
    margin: float,
) -> pd.DataFrame:
    cost = current_price * (1.0 - margin)
    rows = []
    for pct in scenario_pcts:
        cf_price = current_price * (1 + pct)
        cf_sales = max(0.0, current_sales + elasticity * (cf_price - current_price))
        rows.append(
            {
                "price_scenario_pct": pct,
                "cf_price": cf_price,
                "cf_sales": cf_sales,
                "cf_revenue": cf_price * cf_sales,
                "cf_profit": (cf_price - cost) * cf_sales,
            }
        )
    return pd.DataFrame(rows)


def get_latest_week_curve(curves: pd.DataFrame, product_store_id: str) -> pd.DataFrame:
    sub = curves[curves["product_store_id"] == product_store_id]
    if sub.empty:
        return pd.DataFrame()
    latest_wk = sub["wm_yr_wk"].max()
    latest = sub[sub["wm_yr_wk"] == latest_wk].copy()
    if "cf_profit" not in latest.columns:
        latest["cf_profit"] = np.nan
    return latest.sort_values("price_scenario_pct")


@st.cache_data
def recompute_all_recommendations(recs: pd.DataFrame, margin: float, max_change: float) -> pd.DataFrame:
    out = recs.copy()
    new_prices, new_demands, new_profit_lifts, new_rev_lifts = [], [], [], []
    for _, row in out.iterrows():
        p0 = float(row["current_price"])
        q0 = float(row["current_sales"])
        beta = float(row["elasticity_estimate"])
        rec = optimize_price(p0, q0, beta, margin, max_change)
        oc = compute_outcomes(p0, q0, rec, beta, margin)
        new_prices.append(rec)
        new_demands.append(oc["predicted_demand"])
        new_profit_lifts.append(oc["profit_lift"])
        new_rev_lifts.append(oc["revenue_lift"])
    out["recommended_price"] = new_prices
    out["predicted_demand_at_recommended_price"] = new_demands
    out["expected_profit_lift"] = new_profit_lifts
    out["expected_revenue_lift"] = new_rev_lifts
    out["price_change_pct"] = (out["recommended_price"] / out["current_price"]) - 1
    return out


# ---------------------------------------------------------------------------
# Plot styling
# ---------------------------------------------------------------------------
def apply_plot_theme(fig: go.Figure, mode: str, height: int = 460) -> go.Figure:
    t = THEME[mode]
    fig.update_layout(
        height=height,
        margin=dict(t=54, b=44, l=54, r=28),
        plot_bgcolor=t["surface"],
        paper_bgcolor=t["surface"],
        font=dict(family="Inter, sans-serif", size=13, color=t["text"]),
        title_font=dict(size=16, color=t["text"]),
        xaxis=dict(gridcolor=t["grid"], showgrid=True, zeroline=False, color=t["muted"]),
        yaxis=dict(gridcolor=t["grid"], showgrid=True, zeroline=False, color=t["muted"]),
        legend=dict(font=dict(color=t["muted"])),
        hoverlabel=dict(bgcolor=t["surface"], bordercolor=t["border"], font_size=13, font_color=t["text"]),
    )
    return fig


def plot_price_scatter(recs: pd.DataFrame, mode: str) -> go.Figure:
    # premium diverging scale: danger → neutral → success
    colorscale = [
        (0.0, THEME[mode]["danger"]),
        (0.5, "#94A3B8"),
        (1.0, THEME[mode]["success"]),
    ]
    fig = px.scatter(
        recs,
        x="current_price",
        y="recommended_price",
        color="expected_profit_lift",
        hover_name="product_store_id",
        size=(recs["price_change_pct"].abs() * 100 + 6),
        labels={
            "current_price": "Current price ($)",
            "recommended_price": "Recommended price ($)",
            "expected_profit_lift": "Profit lift ($/wk)",
        },
        color_continuous_scale=colorscale,
    )
    mx = max(recs["current_price"].max(), recs["recommended_price"].max()) * 1.08
    mn = min(recs["current_price"].min(), recs["recommended_price"].min()) * 0.92
    fig.add_trace(
        go.Scatter(
            x=[mn, mx],
            y=[mn, mx],
            mode="lines",
            line=dict(dash="dash", color=THEME[mode]["muted_2"], width=1.4),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.update_layout(title="Current vs Recommended Price (centerpiece)")
    return apply_plot_theme(fig, mode, height=520)


def plot_elasticity_distribution(sku: pd.DataFrame, mode: str) -> go.Figure:
    df = sku.copy()
    if "error" in df.columns:
        df = df[df["error"].isna()]
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=df["elasticity"],
            nbinsx=28,
            marker_color=THEME[mode]["primary"],
            marker_line=dict(color=THEME[mode]["surface"], width=1),
            opacity=0.90,
        )
    )
    fig.add_vline(x=0, line_color=THEME[mode]["muted_2"], line_width=1.4)
    fig.update_layout(title="Elasticity distribution (sanity check)", xaxis_title="Elasticity", yaxis_title="SKUs")
    return apply_plot_theme(fig, mode, height=420)


def plot_holdout_bars(report8: dict, mode: str) -> go.Figure | None:
    hold = report8.get("holdout_backtest", {})
    if not hold.get("n_predictions"):
        return None
    metrics = ["MAE", "RMSE", "MAPE (%)"]
    values = [hold["mae"], hold["rmse"], hold.get("mape_pct") or 0]
    fig = go.Figure(
        go.Bar(
            x=metrics,
            y=values,
            marker_color=[THEME[mode]["primary"], THEME[mode]["success"], THEME[mode]["warning"]],
            text=[f"{v:.2f}" for v in values],
            textposition="outside",
        )
    )
    fig.update_layout(title="Hold-out prediction error (trust signal)", yaxis_title="Error")
    return apply_plot_theme(fig, mode, height=420)


def plot_demand_curve(curve: pd.DataFrame, current_price: float, recommended: float, mode: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=curve["cf_price"],
            y=curve["cf_sales"],
            mode="lines+markers",
            name="Predicted demand",
            line=dict(color=THEME[mode]["primary"], width=3),
            marker=dict(size=7, color=THEME[mode]["primary"]),
            fill="tozeroy",
            fillcolor="rgba(79, 70, 229, 0.10)" if mode == "light" else "rgba(129, 140, 248, 0.10)",
        )
    )
    fig.add_vline(
        x=current_price,
        line_dash="dash",
        line_color=THEME[mode]["muted_2"],
        annotation_text="Current",
        annotation_position="top left",
        annotation_font=dict(size=11, color=THEME[mode]["muted_2"]),
    )
    fig.add_vline(
        x=recommended,
        line_dash="dot",
        line_color=THEME[mode]["success"],
        line_width=2,
        annotation_text="Optimal",
        annotation_position="top right",
        annotation_font=dict(size=11, color=THEME[mode]["success"]),
    )
    fig.update_layout(title="Demand curve", xaxis_title="Price ($)", yaxis_title="Weekly sales (units)")
    return apply_plot_theme(fig, mode, height=520)


def plot_profit_curve(curve: pd.DataFrame, recommended: float, mode: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=curve["cf_price"],
            y=curve["cf_profit"],
            mode="lines+markers",
            name="Profit",
            line=dict(color=THEME[mode]["primary_2"], width=3),
            marker=dict(size=7, color=THEME[mode]["primary_2"]),
            fill="tozeroy",
            fillcolor="rgba(124, 58, 237, 0.10)" if mode == "light" else "rgba(167, 139, 250, 0.10)",
        )
    )
    fig.add_vline(
        x=recommended,
        line_dash="dot",
        line_color=THEME[mode]["success"],
        line_width=2,
        annotation_text="Optimal",
        annotation_position="top right",
        annotation_font=dict(size=11, color=THEME[mode]["success"]),
    )
    fig.update_layout(title="Profit curve (optimizer target)", xaxis_title="Price ($)", yaxis_title="Weekly profit ($)")
    return apply_plot_theme(fig, mode, height=560)


# ---------------------------------------------------------------------------
# UI primitives (single-file “component” functions)
# ---------------------------------------------------------------------------
def page_hero(title: str, subtitle: str, kicker: str = "Causal Pricing Optimization") -> None:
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


def section_header(title: str, desc: str, kicker: str = "Section") -> None:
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
    html = ['<div class="kpi-grid">']
    for it in items:
        delta = it.get("delta")
        delta_cls = it.get("delta_cls", "delta-neu")
        delta_html = f'<div class="kpi-delta {delta_cls}">{delta}</div>' if delta else '<div class="kpi-delta">&nbsp;</div>'
        html.append(
            f"""
            <div class="kpi">
              <div class="kpi-top">
                <div class="kpi-label">{it["label"]}</div>
                <div class="kpi-icon">{it.get("icon", "")}</div>
              </div>
              <div class="kpi-value">{it["value"]}</div>
              {delta_html}
            </div>
            """
        )
    html.append("</div>")
    # `st.markdown(..., unsafe_allow_html=True)` can be inconsistent across Streamlit builds.
    # `components.html` renders the card grid reliably.
    n = max(1, len(items))
    rows = int(np.ceil(n / 6))
    components.html("\n".join(html), height=rows * 140, scrolling=False)


def insight_grid(items: list[dict]) -> None:
    html = ['<div class="insight-grid">']
    for it in items:
        pill = it.get("pill")
        pill_cls = it.get("pill_cls", "")
        pill_html = f'<div class="pill {pill_cls}">{pill}</div>' if pill else ""
        html.append(
            f"""
            <div class="insight">
              {pill_html}
              <div class="insight-title">{it["title"]}</div>
              <div class="insight-body">{it["body"]}</div>
            </div>
            """
        )
    html.append("</div>")
    n = max(1, len(items))
    rows = int(np.ceil(n / 3))
    components.html("\n".join(html), height=rows * 150, scrolling=False)


@contextmanager
def card(title: str, subtitle: str | None = None):
    """
    Streamlit-safe “card” wrapper.

    Streamlit does not reliably support opening an HTML <div> in one element and closing
    it in another. We render a bordered container (native) and style it via CSS.
    """
    with st.container(border=True):
        st.markdown(f"<div class='card-title'>{title}</div>", unsafe_allow_html=True)
        if subtitle:
            st.markdown(f"<div class='card-subtitle'>{subtitle}</div>", unsafe_allow_html=True)
        yield


def why_it_matters(lines: list[str]) -> None:
    st.markdown(
        "<div style='margin-top:10px; color: var(--muted); font-size: 0.92rem; line-height: 1.6;'>"
        + "<div style='font-weight:700; color: var(--text); margin-bottom:6px;'>Why this matters</div>"
        + "<ul style='margin: 0 0 0 18px; padding: 0;'>"
        + "".join([f"<li>{ln}</li>" for ln in lines])
        + "</ul></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# App state / settings
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Settings:
    mode: str
    margin: float
    max_price_change: float
    cat_filter: str
    store_filter: str
    interview_mode: bool


def build_sidebar(recs_raw: pd.DataFrame) -> tuple[Settings, str, pd.DataFrame]:
    with st.sidebar:
        st.markdown("## Counterfactual Pricing")
        st.markdown("<p style='margin-top:-8px;'>Walmart M5 · Causal pricing & optimization</p>", unsafe_allow_html=True)
        st.markdown("---")

        page = st.radio(
            "Workspace",
            [
                "✨ Executive Summary",
                "🏷️ Top Recommendations",
                "🔎 SKU Deep Dive",
                "🌐 Portfolio Analysis",
                "🧪 Model Validation",
                "📚 Methodology",
            ],
        )

        st.markdown("---")
        st.markdown("### Controls")
        mode = st.toggle("Dark mode", value=False)
        interview_mode = st.toggle("Interview mode", value=True, help="Larger visuals, less density, better screen-share.")

        st.markdown("##### Margin & constraints")
        margin = st.slider("Assumed margin", 0.10, 0.60, DEFAULT_MARGIN, 0.05)
        max_price_change = (
            st.slider("Max price change", 5, 30, int(DEFAULT_MAX_PRICE_CHANGE * 100), 5, format="%d%%") / 100.0
        )

        st.markdown("##### Filters")
        cat_options = ["All Categories"] + sorted(recs_raw["cat_id"].unique())
        cat_filter = st.selectbox("Category", cat_options)
        tmp = recs_raw if cat_filter == "All Categories" else recs_raw[recs_raw["cat_id"] == cat_filter]
        store_options = ["All Stores"] + sorted(tmp["store_id"].unique())
        store_filter = st.selectbox("Store", store_options)

    settings = Settings(
        mode="dark" if mode else "light",
        margin=float(margin),
        max_price_change=float(max_price_change),
        cat_filter=str(cat_filter),
        store_filter=str(store_filter),
        interview_mode=bool(interview_mode),
    )

    filtered = recs_raw.copy()
    if settings.cat_filter != "All Categories":
        filtered = filtered[filtered["cat_id"] == settings.cat_filter]
    if settings.store_filter != "All Stores":
        filtered = filtered[filtered["store_id"] == settings.store_filter]
    return settings, page, filtered


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def executive_summary_page(settings: Settings, recs: pd.DataFrame, sku_all: pd.DataFrame, report8: dict) -> None:
    page_hero(
        title="Executive Summary",
        subtitle="A guided overview of profit lift, price movements, and the causal logic behind recommendations.",
    )

    total_profit_lift = float(recs["expected_profit_lift"].sum())
    avg_price_change = float(recs["price_change_pct"].mean() * 100)
    n_skus = int(len(recs))
    n_price_cuts = int((recs["price_change_pct"] < -0.005).sum())
    n_price_hikes = int((recs["price_change_pct"] > 0.005).sum())
    avg_el = float(recs["elasticity_estimate"].mean()) if "elasticity_estimate" in recs.columns else float("nan")

    kpi_items = [
        {"label": "Total Profit Lift", "value": f"${total_profit_lift:+,.2f}/wk", "delta": "Portfolio impact", "delta_cls": "delta-pos" if total_profit_lift >= 0 else "delta-neg", "icon": "💰"},
        {"label": "Avg Price Change", "value": f"{avg_price_change:+.1f}%", "delta": "Recommended movement", "delta_cls": "delta-neu", "icon": "🏷️"},
        {"label": "SKUs Analyzed", "value": f"{n_skus:,}", "delta": "In current filter", "delta_cls": "delta-neu", "icon": "🧾"},
        {"label": "Avg Elasticity", "value": f"{avg_el:.2f}", "delta": "Demand sensitivity", "delta_cls": "delta-neu", "icon": "🧠"},
        {"label": "Price Cuts", "value": f"{n_price_cuts:,}", "delta": "Lower price → higher profit", "delta_cls": "delta-pos", "icon": "📉"},
        {"label": "Price Increases", "value": f"{n_price_hikes:,}", "delta": "Higher price → higher profit", "delta_cls": "delta-neg", "icon": "📈"},
    ]
    kpi_grid(kpi_items)

    st.markdown("")
    insight_grid(
        [
            {
                "pill": "Pricing insight",
                "pill_cls": "good",
                "title": "Most lift comes from moderate price moves",
                "body": "The optimizer typically recommends small-to-moderate adjustments inside your constraint band—this keeps changes realistic while capturing measurable profit lift.",
            },
            {
                "pill": "Causal ML",
                "pill_cls": "",
                "title": "These are causal recommendations, not correlations",
                "body": "Elasticities come from DoubleML, which controls for confounders (seasonality, events, store effects). The dashboard optimizes profit using those causal effects.",
            },
            {
                "pill": "Trust signal",
                "pill_cls": "",
                "title": "Validation is surfaced up front",
                "body": "Hold-out error metrics and sanity checks are presented as first-class signals so an interviewer can assess reliability quickly.",
            },
        ]
    )

    section_header(
        "Price movement map",
        "This is the main portfolio visual: each point is an SKU. Below the diagonal = price cut; above = price increase. Color shows expected profit lift.",
        kicker="Centerpiece",
    )
    with card("Current vs Recommended Price", "Premium, interview-ready view (one chart per viewport)."):
        st.plotly_chart(plot_price_scatter(recs, settings.mode), use_container_width=True)
        why_it_matters(
            [
                "You can instantly explain *where* the optimizer is moving prices and *why* (profit lift).",
                "Outliers are conversation starters: they often reveal unique elasticity or constraint binding.",
            ]
        )

    if not sku_all.empty:
        section_header(
            "Elasticity sanity check",
            "A fast distribution check to show estimates are mostly in plausible ranges and not dominated by noise.",
            kicker="Sanity",
        )
        with card("Elasticity distribution", "Most SKUs should be negative (demand falls as price rises)."):
            st.plotly_chart(plot_elasticity_distribution(sku_all, settings.mode), use_container_width=True)
            why_it_matters(
                [
                    "Interviewers often ask: “Are the elasticities reasonable?” This answers in one glance.",
                    "Heavy mass near 0 can signal weak price variation or under-identification for some SKUs.",
                ]
            )

    fig_h = plot_holdout_bars(report8, settings.mode)
    if fig_h:
        section_header(
            "Model validation headline",
            "A compact trust signal: how well the model predicts demand on unseen data.",
            kicker="Trust",
        )
        with card("Hold-out demand prediction error", "A smaller but important “trust” section for interviews."):
            st.plotly_chart(fig_h, use_container_width=True)
            why_it_matters(
                [
                    "Shows you measured generalization, not just fit on training data.",
                    "Makes it easier to defend recommendations as stable enough to deploy safely.",
                ]
            )


def top_recommendations_page(settings: Settings, recs: pd.DataFrame) -> None:
    page_hero(
        title="Top Recommendations",
        subtitle="Decision-ready outputs: the best moves first, with clear profit rationale and scan-friendly tables.",
        kicker="Pricing Decisions",
    )

    section_header(
        "Top opportunities",
        "Curated list of the highest expected profit lift SKUs in the current filter.",
        kicker="Shortlist",
    )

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

    # “Top 5” recommendation cards
    top5 = df.head(5).copy()
    items = []
    for _, r in top5.iterrows():
        pct = float(r["price_change_pct"]) * 100
        pill = "Price cut" if pct < -0.1 else ("Price increase" if pct > 0.1 else "Small move")
        pill_cls = "good" if float(r["expected_profit_lift"]) >= 0 else "bad"
        items.append(
            {
                "pill": pill,
                "pill_cls": pill_cls,
                "title": f"{r['item_id']} @ {r['store_id']} · ${r['current_price']:.2f} → ${r['recommended_price']:.2f}",
                "body": f"Expected profit lift: ${r['expected_profit_lift']:+.2f}/wk · Elasticity: {r['elasticity_estimate']:.2f} · Price change: {pct:+.1f}%",
            }
        )
    insight_grid(items if items else [{"title": "No SKUs match filters", "body": "Adjust filters to see recommendations.", "pill": "Empty", "pill_cls": ""}])

    section_header(
        "Recommendation table",
        "Scan-friendly table with the most important columns first.",
        kicker="Decision Table",
    )
    with card("Top recommendations", "Sticky headers + conditional formatting (profit and price direction)."):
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

        def _fmt_money(x: float) -> str:
            return f"${x:,.2f}"

        def _fmt_money_signed(x: float) -> str:
            return f"${x:+,.2f}"

        def _fmt_pct(x: float) -> str:
            return f"{x*100:+.1f}%"

        styled = (
            show.style.format(
                {
                    "current_price": _fmt_money,
                    "recommended_price": _fmt_money,
                    "price_change_pct": _fmt_pct,
                    "expected_profit_lift": _fmt_money_signed,
                    "expected_revenue_lift": _fmt_money_signed,
                    "elasticity_estimate": "{:.2f}",
                    "current_sales": "{:,.0f}",
                    "predicted_demand_at_recommended_price": "{:,.1f}",
                }
            )
            .set_properties(**{"font-size": "12.5px"})
            .set_table_styles(
                [
                    {"selector": "th", "props": "text-align: left; font-weight: 700;"},
                    {"selector": "td", "props": "border-bottom: 1px solid rgba(148,163,184,0.20);"},
                ]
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

        st.markdown('<div class="table-wrap">', unsafe_allow_html=True)
        st.dataframe(styled, use_container_width=True, hide_index=True)
        st.markdown("</div>", unsafe_allow_html=True)

        why_it_matters(
            [
                "This is the “decision artifact” you can discuss in an interview: clear inputs → outputs → business impact.",
                "Conditional styling makes the table scannable during screen-sharing.",
            ]
        )


def sku_deep_dive_page(settings: Settings, recs: pd.DataFrame, curves_all: pd.DataFrame) -> None:
    page_hero(
        title="SKU Deep Dive",
        subtitle="Interactive product intelligence: interpret elasticity, visualize demand/profit curves, and explain the recommendation.",
        kicker="Product Intelligence",
    )

    if recs.empty:
        st.warning("No products match the current filters. Adjust Category/Store in the sidebar.")
        return

    section_header("Select an SKU", "Pick a product-store SKU to see curves and recommendation rationale.", kicker="Input")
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
            {"label": "Profit Lift", "value": f"${outcomes['profit_lift']:+,.2f}/wk", "delta": "Projected change", "delta_cls": "delta-pos" if outcomes["profit_lift"] >= 0 else "delta-neg", "icon": "💰"},
            {"label": "Current Sales", "value": f"{current_sales:,.0f}", "delta": "Latest week", "delta_cls": "delta-neu", "icon": "🛒"},
            {"label": "Predicted Sales", "value": f"{outcomes['predicted_demand']:,.1f}", "delta": "At recommended price", "delta_cls": "delta-neu", "icon": "📦"},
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

    section_header("Demand response", "How predicted weekly sales change across price scenarios.", kicker="Curve")
    with card("Demand curve", "Markers show the current price and the profit-optimal recommendation."):
        st.plotly_chart(plot_demand_curve(curve, current_price, recommended, settings.mode), use_container_width=True)
        why_it_matters(
            [
                "Lets you explain the elasticity as a visible slope: steeper = more price sensitive.",
                "Shows whether the recommendation is driven by volume growth vs margin preservation.",
            ]
        )

    section_header("Profit optimization", "This is the objective the system optimizes: (price − cost) × demand.", kicker="Primary")
    with card("Profit curve (primary)", "The peak indicates the best trade-off between margin and demand."):
        st.plotly_chart(plot_profit_curve(curve, recommended, settings.mode), use_container_width=True)
        why_it_matters(
            [
                "This chart is your interview anchor: it connects causal elasticity → business objective → recommendation.",
                "If the optimal marker sits at the edge, your price-change constraint is binding (also a great discussion point).",
            ]
        )


def portfolio_page(settings: Settings, recs: pd.DataFrame, sku_all: pd.DataFrame, report6: dict) -> None:
    page_hero(
        title="Portfolio Analysis",
        subtitle="Aggregate patterns across all SKUs: where the system recommends changes, elasticity distribution, and scenario-level impact.",
        kicker="Portfolio Explorer",
    )

    section_header(
        "Centerpiece: price movements",
        "Use this during interviews to quickly explain what changed, by how much, and the expected profit impact.",
        kicker="Centerpiece",
    )
    with card("Current vs Recommended", "Large, readable scatter for screen-sharing."):
        st.plotly_chart(plot_price_scatter(recs, settings.mode), use_container_width=True)

    st.markdown("")
    cols = st.columns(2)
    with cols[0]:
        if not sku_all.empty:
            with card("Elasticity distribution", "Portfolio-level sanity check."):
                st.plotly_chart(plot_elasticity_distribution(sku_all, settings.mode), use_container_width=True)
        else:
            st.info("SKU elasticity file not available.")

    with cols[1]:
        scenario_rows = report6.get("scenario_summary")
        if scenario_rows:
            df = pd.DataFrame(scenario_rows).copy()
            colors = [THEME[settings.mode]["success"] if x >= 0 else THEME[settings.mode]["danger"] for x in df["avg_revenue_lift"]]
            fig = go.Figure(
                go.Bar(
                    x=df["price_scenario_pct"].map(lambda x: f"{x:+.0%}"),
                    y=df["avg_revenue_lift"],
                    marker_color=colors,
                    text=df["avg_revenue_lift"].map(lambda x: f"${x:+.2f}"),
                    textposition="outside",
                )
            )
            fig.update_layout(title="Scenario simulator (global % price change)", xaxis_title="Price change", yaxis_title="Avg revenue lift ($/wk)")
            with card("Scenario simulator", "How a uniform price shift changes revenue on average."):
                st.plotly_chart(apply_plot_theme(fig, settings.mode, height=420), use_container_width=True)
        else:
            st.info("Scenario summary not available in the Phase 6 report.")


def model_validation_page(settings: Settings, report6: dict, report7: dict, report8: dict) -> None:
    page_hero(
        title="Model Validation",
        subtitle="Trust & reliability: what was validated, what assumptions matter, and why this is causal—not just correlation.",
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
            {"label": "Holdout RMSE", "value": f"{rmse:.2f}" if rmse is not None else "—", "delta": "Penalizes large misses", "delta_cls": "delta-neu", "icon": "📏"},
            {"label": "Holdout MAPE", "value": f"{mape:.2f}%" if mape is not None else "—", "delta": "Percent error", "delta_cls": "delta-neu", "icon": "🎯"},
            {"label": "Predictions tested", "value": f"{int(n_preds):,}" if n_preds else "—", "delta": "Holdout rows", "delta_cls": "delta-neu", "icon": "🧪"},
            {"label": "Optimization", "value": "Closed-form", "delta": "Fast, explainable solver", "delta_cls": "delta-neu", "icon": "⚡"},
            {"label": "Reports", "value": "JSON", "delta": "Reproducible artifacts", "delta_cls": "delta-neu", "icon": "📄"},
        ]
    )

    fig_h = plot_holdout_bars(report8, settings.mode)
    if fig_h:
        section_header("Predictive validation", "A simple but vital generalization check.", kicker="Validation")
        with card("Hold-out error metrics", "This answers: does the model generalize?"):
            st.plotly_chart(fig_h, use_container_width=True)
            why_it_matters(
                [
                    "Interviewers want to see guardrails: this is one of the most legible ones.",
                    "Even with causal modeling, prediction quality matters for counterfactual simulation stability.",
                ]
            )

    section_header("Causal methodology (interview-ready)", "Short, high-signal explanation you can narrate in 20–30 seconds.", kicker="Causal ML")
    with card("Why DoubleML?", "Causal estimation of price → demand while controlling confounders."):
        st.markdown(
            """
            - **Problem**: price and demand move together due to seasonality, promotions, store effects — correlation is misleading.
            - **Solution**: DoubleML removes confounding by learning nuisance functions for demand and price, then estimating the causal effect of price.
            - **Outcome**: we can simulate **counterfactual demand curves** and **optimize profit** under realistic constraints.
            """,
        )

    section_header("Pipeline flow", "A clean narrative diagram (makes it feel like a product, not a prototype).", kicker="System")
    with card("End-to-end pipeline", "Preprocessing → features → DoubleML → counterfactuals → optimization → evaluation."):
        st.markdown(
            """
            <div style="display:flex; flex-wrap:wrap; gap:10px; align-items:center;">
              <span class="pill">1) Weekly panel</span>
              <span class="pill">2) Features</span>
              <span class="pill">3) DoubleML elasticity</span>
              <span class="pill">4) Counterfactual demand</span>
              <span class="pill">5) Profit optimization</span>
              <span class="pill">6) Portfolio analysis</span>
              <span class="pill">7) Holdout validation</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("View raw JSON reports (for reproducibility)"):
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


def methodology_page() -> None:
    page_hero(
        title="Methodology",
        subtitle="A concise, portfolio-grade explanation of the causal pricing system, designed for research demos and interviews.",
        kicker="How it works",
    )
    section_header("Narrative", "Use this section to explain the story end-to-end in 60 seconds.", kicker="Story")
    with card("What this product does", "Causal pricing optimization on real Walmart M5 data."):
        st.markdown(
            """
            - Estimate **causal price elasticity** with DoubleML.
            - Generate **counterfactual demand curves** (“what if price were X?”).
            - Optimize **profit** under constraints (margin assumption + max price change).
            - Validate on holdout weeks and surface trust signals.
            """,
        )

    section_header("Interview script (30–60s)", "A ready-to-speak structure.", kicker="Interview mode")
    with card("Suggested narration", "Short, crisp, and grounded in business impact."):
        st.markdown(
            """
            1) “This dashboard recommends profit-optimal prices using **causal**, not correlational, demand sensitivity.”
            2) “DoubleML controls for confounders like seasonality and events, giving a cleaner price → demand effect.”
            3) “We simulate counterfactual outcomes and pick the best price within business constraints.”
            4) “Validation metrics and sanity checks are shown so recommendations are defensible.”
            """,
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Counterfactual Pricing — DashboardA",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    recs_raw = load_recommendations()
    if recs_raw.empty:
        st.error("No recommendations data found. Please run the pipeline first (Phase 7 output missing).")
        return

    report6 = load_json_report(str(PHASE6_DIR / "counterfactual_report.json"))
    report7 = load_json_report(str(PHASE7_DIR / "optimization_report.json"))
    report8 = load_json_report(str(PHASE8_DIR / "evaluation_report.json"))
    curves_all = load_counterfactual_curves()
    sku_all = load_sku_elasticity()

    settings, page, filtered_recs_raw = build_sidebar(recs_raw)
    inject_css(settings.mode)

    # Recompute all recommendations using current sidebar settings
    recs = recompute_all_recommendations(recs_raw, settings.margin, settings.max_price_change)
    if settings.cat_filter != "All Categories":
        recs = recs[recs["cat_id"] == settings.cat_filter]
    if settings.store_filter != "All Stores":
        recs = recs[recs["store_id"] == settings.store_filter]

    if recs.empty:
        st.warning("No SKUs match the current filter selection.")
        return

    # Page routing
    if page.startswith("✨"):
        executive_summary_page(settings, recs, sku_all, report8)
    elif page.startswith("🏷️"):
        top_recommendations_page(settings, recs)
    elif page.startswith("🔎"):
        sku_deep_dive_page(settings, recs, curves_all)
    elif page.startswith("🌐"):
        portfolio_page(settings, recs, sku_all, report6)
    elif page.startswith("🧪"):
        model_validation_page(settings, report6, report7, report8)
    else:
        methodology_page()


if __name__ == "__main__":
    main()

