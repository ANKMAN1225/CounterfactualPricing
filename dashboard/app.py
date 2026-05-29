"""
Counterfactual Pricing Dashboard — Stakeholder Edition.

Interactive UI for exploring price elasticity, demand simulation, and profit-optimal pricing.

Run from project root:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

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
# Colour palette (stakeholder-friendly)
# ---------------------------------------------------------------------------
COLORS = {
    "primary": "#4F46E5",       # indigo
    "primary_light": "#818CF8",
    "success": "#059669",       # emerald
    "success_light": "#34D399",
    "warning": "#D97706",       # amber
    "danger": "#DC2626",        # red
    "neutral": "#64748B",       # slate
    "purple": "#7C3AED",
    "orange": "#EA580C",
    "bg_card": "#F8FAFC",
}

# ---------------------------------------------------------------------------
# Custom CSS for a clean, stakeholder-ready look
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
/* Google Font */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* Global font */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Reduce top padding */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 1rem;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #F8FAFC 0%, #EEF2FF 100%);
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 16px 20px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}
div[data-testid="stMetric"] label {
    color: #64748B !important;
    font-weight: 500 !important;
    font-size: 0.8rem !important;
    text-transform: uppercase;
    letter-spacing: 0.03em;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    font-weight: 700 !important;
    color: #1E293B !important;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: #F1F5F9;
    border-radius: 12px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 10px 24px;
    font-weight: 500;
    font-size: 0.9rem;
}
.stTabs [aria-selected="true"] {
    background: white !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.1);
}

/* Info/explanation boxes */
.chart-explanation {
    background: linear-gradient(135deg, #EEF2FF 0%, #F0F9FF 100%);
    border-left: 4px solid #4F46E5;
    border-radius: 0 8px 8px 0;
    padding: 14px 18px;
    margin: 8px 0 16px 0;
    font-size: 0.88rem;
    color: #334155;
    line-height: 1.55;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1E1B4B 0%, #312E81 100%);
}
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: #E0E7FF !important;
}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown span,
section[data-testid="stSidebar"] label {
    color: #C7D2FE !important;
}

/* Hero header */
.hero-header {
    background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 50%, #4F46E5 100%);
    border-radius: 16px;
    padding: 28px 36px;
    margin-bottom: 24px;
    color: white;
}
.hero-header h1 {
    color: white !important;
    font-size: 2rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
    padding: 0 !important;
}
.hero-header p {
    color: #C7D2FE !important;
    font-size: 1rem !important;
    margin: 6px 0 0 0 !important;
}

/* Summary card */
.summary-card {
    background: white;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 20px 24px;
    margin: 8px 0;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}
.summary-card h4 {
    color: #1E293B;
    margin: 0 0 8px 0;
    font-weight: 600;
}
.summary-card p {
    color: #475569;
    margin: 0;
    font-size: 0.9rem;
    line-height: 1.5;
}

/* Insight badge */
.insight-badge {
    display: inline-block;
    background: linear-gradient(135deg, #059669 0%, #10B981 100%);
    color: white;
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    margin-bottom: 8px;
}
.insight-badge-warn {
    background: linear-gradient(135deg, #D97706 0%, #F59E0B 100%);
}

/* Price change indicator */
.price-up { color: #DC2626; font-weight: 600; }
.price-down { color: #059669; font-weight: 600; }
.price-same { color: #64748B; font-weight: 500; }
</style>
"""


# ---------------------------------------------------------------------------
# Data loading (cached)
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
# Core optimization logic (BUG FIXED)
# ---------------------------------------------------------------------------
def optimize_price(
    current_price: float,
    current_sales: float,
    elasticity: float,
    assumed_margin: float,
    max_price_change_pct: float,
) -> float:
    """
    Profit-maximising price via analytical solution of:
        max_p  (p - cost) * (q0 + beta * (p - p0))
    subject to  p in [p0*(1-cap), p0*(1+cap)]

    BUG FIX: The original code clamped p >= cost/(1-margin) which always
    equals p0, preventing any price decrease. Removed that constraint;
    the margin constraint is already implicit in the profit function.
    """
    p0, q0, beta = current_price, current_sales, elasticity
    cost = p0 * (1.0 - assumed_margin)
    lower = p0 * (1.0 - max_price_change_pct)
    upper = p0 * (1.0 + max_price_change_pct)

    if beta == 0:
        p_star = p0
    else:
        # Analytical optimum of the profit quadratic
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
        rows.append({
            "price_scenario_pct": pct,
            "cf_price": cf_price,
            "cf_sales": cf_sales,
            "cf_revenue": cf_price * cf_sales,
            "cf_profit": (cf_price - cost) * cf_sales,
        })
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


# ---------------------------------------------------------------------------
# Recompute recommendations with fixed optimizer
# ---------------------------------------------------------------------------
def recompute_all_recommendations(
    recs: pd.DataFrame,
    margin: float,
    max_change: float,
) -> pd.DataFrame:
    """Re-run optimization for every SKU using the sidebar settings."""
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
# Chart builders (clean, labelled, stakeholder-ready)
# ---------------------------------------------------------------------------
def _apply_clean_layout(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(t=50, b=40, l=50, r=30),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(family="Inter, sans-serif", size=13, color="#334155"),
        title_font=dict(size=16, color="#1E293B"),
        xaxis=dict(gridcolor="#F1F5F9", showgrid=True, zeroline=False),
        yaxis=dict(gridcolor="#F1F5F9", showgrid=True, zeroline=False),
        hoverlabel=dict(bgcolor="white", bordercolor="#E2E8F0", font_size=13),
    )
    return fig


def plot_demand_curve(
    curve: pd.DataFrame,
    current_price: float,
    recommended: float,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=curve["cf_price"], y=curve["cf_sales"],
        mode="lines+markers",
        name="Predicted demand",
        line=dict(color=COLORS["primary"], width=3),
        marker=dict(size=7, color=COLORS["primary"]),
        fill="tozeroy",
        fillcolor="rgba(79, 70, 229, 0.08)",
    ))
    fig.add_vline(x=current_price, line_dash="dash", line_color=COLORS["neutral"],
                  annotation_text="Current price", annotation_position="top left",
                  annotation_font=dict(size=11, color=COLORS["neutral"]))
    fig.add_vline(x=recommended, line_dash="dot", line_color=COLORS["success"], line_width=2,
                  annotation_text="Recommended", annotation_position="top right",
                  annotation_font=dict(size=11, color=COLORS["success"]))
    fig.update_layout(
        title="Demand Curve — How Sales Change with Price",
        xaxis_title="Price ($)",
        yaxis_title="Predicted Weekly Sales (units)",
    )
    return _apply_clean_layout(fig)


def plot_revenue_curve(curve: pd.DataFrame, recommended: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=curve["cf_price"], y=curve["cf_revenue"],
        mode="lines+markers",
        name="Revenue",
        line=dict(color=COLORS["orange"], width=3),
        marker=dict(size=7, color=COLORS["orange"]),
        fill="tozeroy",
        fillcolor="rgba(234, 88, 12, 0.08)",
    ))
    fig.add_vline(x=recommended, line_dash="dot", line_color=COLORS["success"], line_width=2,
                  annotation_text="Recommended", annotation_position="top right",
                  annotation_font=dict(size=11, color=COLORS["success"]))
    fig.update_layout(
        title="Revenue Curve — Price × Demand",
        xaxis_title="Price ($)",
        yaxis_title="Predicted Weekly Revenue ($)",
    )
    return _apply_clean_layout(fig)


def plot_profit_curve(curve: pd.DataFrame, recommended: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=curve["cf_price"], y=curve["cf_profit"],
        mode="lines+markers",
        name="Profit",
        line=dict(color=COLORS["purple"], width=3),
        marker=dict(size=7, color=COLORS["purple"]),
        fill="tozeroy",
        fillcolor="rgba(124, 58, 237, 0.08)",
    ))
    fig.add_vline(x=recommended, line_dash="dot", line_color=COLORS["success"], line_width=2,
                  annotation_text="Recommended", annotation_position="top right",
                  annotation_font=dict(size=11, color=COLORS["success"]))
    fig.update_layout(
        title="Profit Curve — (Price − Cost) × Demand",
        xaxis_title="Price ($)",
        yaxis_title="Predicted Weekly Profit ($)",
    )
    return _apply_clean_layout(fig)


def plot_elasticity_distribution(sku: pd.DataFrame) -> go.Figure:
    df = sku.copy()
    if "error" in df.columns:
        df = df[df["error"].isna()]
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=df["elasticity"], nbinsx=20,
        marker_color=COLORS["primary"],
        marker_line=dict(color="white", width=1),
        opacity=0.85,
    ))
    # Plausible range markers
    fig.add_vrect(x0=-5.0, x1=-0.1, fillcolor="rgba(5, 150, 105, 0.08)",
                  line_width=0, annotation_text="Plausible range",
                  annotation_position="top left",
                  annotation_font=dict(size=11, color=COLORS["success"]))
    fig.add_vline(x=0, line_color="#1E293B", line_width=1.5)
    fig.update_layout(
        title="Price Elasticity Distribution Across SKUs",
        xaxis_title="Elasticity Estimate",
        yaxis_title="Number of SKUs",
    )
    return _apply_clean_layout(fig, height=400)


def plot_recommendations_comparison(recs: pd.DataFrame) -> go.Figure:
    df = recs.sort_values("expected_profit_lift", ascending=True).copy()
    df["label"] = df["item_id"] + " @ " + df["store_id"]
    df["change_pct"] = df["price_change_pct"] * 100

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=df["label"],
        x=df["current_price"],
        name="Current Price",
        orientation="h",
        marker_color=COLORS["neutral"],
        opacity=0.5,
        text=df["current_price"].apply(lambda x: f"${x:.2f}"),
        textposition="inside",
    ))
    fig.add_trace(go.Bar(
        y=df["label"],
        x=df["recommended_price"],
        name="Recommended Price",
        orientation="h",
        marker_color=COLORS["primary"],
        text=df.apply(lambda r: f"${r['recommended_price']:.2f} ({r['change_pct']:+.1f}%)", axis=1),
        textposition="inside",
    ))
    fig.update_layout(
        title="Price Recommendations — Current vs Optimized",
        xaxis_title="Price ($)",
        barmode="overlay",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return _apply_clean_layout(fig, height=max(350, len(df) * 55))


def plot_profit_impact(recs: pd.DataFrame) -> go.Figure:
    df = recs.sort_values("expected_profit_lift", ascending=True).copy()
    df["label"] = df["item_id"] + " @ " + df["store_id"]
    colours = [COLORS["success"] if x >= 0 else COLORS["danger"] for x in df["expected_profit_lift"]]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=df["label"],
        x=df["expected_profit_lift"],
        orientation="h",
        marker_color=colours,
        text=df["expected_profit_lift"].apply(lambda x: f"${x:+.2f}"),
        textposition="outside",
    ))
    fig.update_layout(
        title="Expected Weekly Profit Impact per SKU",
        xaxis_title="Profit Lift ($)",
    )
    return _apply_clean_layout(fig, height=max(350, len(df) * 55))


def plot_scenario_portfolio(report6: dict) -> go.Figure | None:
    rows = report6.get("scenario_summary")
    if not rows:
        return None
    df = pd.DataFrame(rows)
    colours = [COLORS["success"] if x >= 0 else COLORS["danger"] for x in df["avg_revenue_lift"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df["price_scenario_pct"].map(lambda x: f"{x:+.0%}"),
        y=df["avg_revenue_lift"],
        marker_color=colours,
        text=df["avg_revenue_lift"].apply(lambda x: f"${x:+.2f}"),
        textposition="outside",
    ))
    fig.update_layout(
        title="Portfolio Revenue Impact by Price Scenario",
        xaxis_title="Price Change vs Current",
        yaxis_title="Avg Weekly Revenue Lift ($)",
    )
    return _apply_clean_layout(fig, height=400)


def plot_holdout_bars(report8: dict) -> go.Figure | None:
    hold = report8.get("holdout_backtest", {})
    if not hold.get("n_predictions"):
        return None
    metrics = ["MAE", "RMSE", "MAPE (%)"]
    values = [hold["mae"], hold["rmse"], hold.get("mape_pct") or 0]
    colours = [COLORS["primary"], COLORS["success"], COLORS["warning"]]
    fig = go.Figure(go.Bar(
        x=metrics, y=values,
        marker_color=colours,
        text=[f"{v:.2f}" for v in values],
        textposition="outside",
    ))
    fig.update_layout(
        title="Demand Prediction Accuracy (Hold-out Test)",
        yaxis_title="Error",
    )
    return _apply_clean_layout(fig, height=400)


def plot_price_scatter(recs: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        recs, x="current_price", y="recommended_price",
        color="expected_profit_lift",
        hover_name="product_store_id",
        size=abs(recs["price_change_pct"]) * 100 + 5,
        labels={
            "current_price": "Current Price ($)",
            "recommended_price": "Recommended Price ($)",
            "expected_profit_lift": "Profit Lift ($)",
        },
        color_continuous_scale="RdYlGn",
    )
    mx = max(recs["current_price"].max(), recs["recommended_price"].max()) * 1.08
    mn = min(recs["current_price"].min(), recs["recommended_price"].min()) * 0.92
    fig.add_trace(go.Scatter(
        x=[mn, mx], y=[mn, mx],
        mode="lines",
        line=dict(dash="dash", color="#CBD5E1", width=1.5),
        showlegend=False,
        hoverinfo="skip",
    ))
    fig.update_layout(title="Current vs Recommended Price (each dot = one SKU)")
    return _apply_clean_layout(fig, height=420)


# ---------------------------------------------------------------------------
# Helper to render explanation boxes
# ---------------------------------------------------------------------------
def explanation(text: str) -> None:
    st.markdown(f'<div class="chart-explanation">{text}</div>', unsafe_allow_html=True)


def insight_badge(text: str, warn: bool = False) -> None:
    cls = "insight-badge-warn" if warn else "insight-badge"
    st.markdown(f'<span class="insight-badge {cls}">{text}</span>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Counterfactual Pricing — Walmart M5",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # --- Load data ---
    recs_raw = load_recommendations()
    if recs_raw.empty:
        st.error("No recommendations data found. Please run the pipeline first.")
        return

    report6 = load_json_report(str(PHASE6_DIR / "counterfactual_report.json"))
    report7 = load_json_report(str(PHASE7_DIR / "optimization_report.json"))
    report8 = load_json_report(str(PHASE8_DIR / "evaluation_report.json"))
    curves_all = load_counterfactual_curves()
    sku_all = load_sku_elasticity()
    cat_el = load_category_elasticity()

    # -----------------------------------------------------------------------
    # SIDEBAR — Business Settings
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.markdown("## ⚙️ Business Settings")
        st.markdown("---")
        st.markdown("##### Margin & Constraints")
        min_margin = st.slider(
            "Assumed profit margin",
            min_value=0.10, max_value=0.60, value=DEFAULT_MARGIN, step=0.05,
            help="The gross margin assumed for cost estimation. Changing this recalculates all recommendations.",
        )
        max_price_change = st.slider(
            "Max price change allowed",
            min_value=5, max_value=30, value=int(DEFAULT_MAX_PRICE_CHANGE * 100), step=5,
            format="%d%%",
            help="How much (%) the recommended price can deviate from the current price.",
        ) / 100.0

        st.markdown("---")
        st.markdown("##### Product Filters")
        cat_options = ["All Categories"] + sorted(recs_raw["cat_id"].unique())
        cat_filter = st.selectbox("Category", cat_options)

        filtered_recs = recs_raw if cat_filter == "All Categories" else recs_raw[recs_raw["cat_id"] == cat_filter]
        store_options = ["All Stores"] + sorted(filtered_recs["store_id"].unique())
        store_filter = st.selectbox("Store", store_options)
        if store_filter != "All Stores":
            filtered_recs = filtered_recs[filtered_recs["store_id"] == store_filter]

    # -----------------------------------------------------------------------
    # Recompute ALL recommendations with fixed optimizer + sidebar settings
    # -----------------------------------------------------------------------
    recs = recompute_all_recommendations(recs_raw, min_margin, max_price_change)
    filtered_recs = recs if cat_filter == "All Categories" else recs[recs["cat_id"] == cat_filter]
    if store_filter != "All Stores":
        filtered_recs = filtered_recs[filtered_recs["store_id"] == store_filter]

    # -----------------------------------------------------------------------
    # HERO HEADER
    # -----------------------------------------------------------------------
    st.markdown("""
    <div class="hero-header">
        <h1>📊 Counterfactual Pricing Dashboard</h1>
        <p>Causal price elasticity analysis on Walmart M5 data — interactive what-if scenarios and profit-optimal recommendations</p>
    </div>
    """, unsafe_allow_html=True)

    # -----------------------------------------------------------------------
    # TOP-LEVEL KPIs
    # -----------------------------------------------------------------------
    total_profit_lift = recs["expected_profit_lift"].sum()
    avg_price_change = recs["price_change_pct"].mean() * 100
    n_skus = len(recs)
    n_price_cuts = (recs["price_change_pct"] < -0.005).sum()
    n_price_hikes = (recs["price_change_pct"] > 0.005).sum()

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("SKUs Analyzed", f"{n_skus}")
    k2.metric("Total Weekly Profit Lift", f"${total_profit_lift:+.2f}")
    k3.metric("Avg Price Change", f"{avg_price_change:+.1f}%")
    k4.metric("Price Cuts", f"{n_price_cuts}", help="SKUs where lowering price increases profit")
    k5.metric("Price Increases", f"{n_price_hikes}", help="SKUs where raising price increases profit")

    st.markdown("")

    # -----------------------------------------------------------------------
    # TABS
    # -----------------------------------------------------------------------
    tab_overview, tab_sku, tab_portfolio, tab_model = st.tabs([
        "📋  Overview & Recommendations",
        "🔍  SKU Deep Dive",
        "📈  Portfolio Analysis",
        "🧪  Model Validation",
    ])

    # ===================================================================
    # TAB 1 — Overview & Recommendations
    # ===================================================================
    with tab_overview:
        st.markdown("### Price Recommendations Summary")
        explanation(
            "This table shows the <b>profit-optimal price</b> for each SKU, calculated using causal "
            "price elasticity estimates. The model identifies how sensitive each product's demand is "
            "to price changes, then finds the price that maximises profit within your margin and "
            "price-change constraints (set in the sidebar)."
        )

        col_chart, col_impact = st.columns(2)
        with col_chart:
            st.plotly_chart(plot_recommendations_comparison(recs), use_container_width=True)
            explanation(
                "Each bar pair compares the <b>current price</b> (grey) to the <b>recommended price</b> "
                "(indigo). Most recommendations are price cuts — this means the model found that "
                "slightly lower prices drive enough extra demand to increase total profit."
            )

        with col_impact:
            st.plotly_chart(plot_profit_impact(recs), use_container_width=True)
            explanation(
                "The expected <b>weekly profit change</b> if the recommended price is adopted. "
                "Green bars = profit increase, red bars = profit decrease. The total across all "
                f"SKUs is <b>${total_profit_lift:+.2f}/week</b>."
            )

        st.markdown("### Detailed Recommendations Table")
        display_df = recs[[
            "product_store_id", "item_id", "store_id", "cat_id",
            "current_price", "recommended_price", "price_change_pct",
            "current_sales", "predicted_demand_at_recommended_price",
            "expected_profit_lift", "expected_revenue_lift",
            "elasticity_estimate",
        ]].copy()
        display_df.columns = [
            "ID", "Item", "Store", "Category",
            "Current Price ($)", "Recommended Price ($)", "Price Change (%)",
            "Current Sales", "Predicted Sales",
            "Profit Lift ($)", "Revenue Lift ($)",
            "Elasticity",
        ]
        display_df["Price Change (%)"] = display_df["Price Change (%)"].apply(lambda x: f"{x*100:+.1f}%")
        display_df["Current Price ($)"] = display_df["Current Price ($)"].apply(lambda x: f"${x:.2f}")
        display_df["Recommended Price ($)"] = display_df["Recommended Price ($)"].apply(lambda x: f"${x:.2f}")
        display_df["Profit Lift ($)"] = display_df["Profit Lift ($)"].apply(lambda x: f"${x:+.2f}")
        display_df["Revenue Lift ($)"] = display_df["Revenue Lift ($)"].apply(lambda x: f"${x:+.2f}")
        display_df["Current Sales"] = display_df["Current Sales"].apply(lambda x: f"{x:.0f}")
        display_df["Predicted Sales"] = display_df["Predicted Sales"].apply(lambda x: f"{x:.1f}")
        display_df["Elasticity"] = display_df["Elasticity"].apply(lambda x: f"{x:.2f}")

        st.dataframe(display_df, hide_index=True, use_container_width=True)

    # ===================================================================
    # TAB 2 — SKU Deep Dive
    # ===================================================================
    with tab_sku:
        st.markdown("### Explore Individual SKU")
        explanation(
            "Select a product below to see its <b>demand curve</b>, <b>revenue curve</b>, and "
            "<b>profit curve</b>. These show what happens to sales, revenue, and profit as you "
            "move the price up or down from the current level. The dashed line marks the current "
            "price; the dotted green line marks the profit-optimal recommendation."
        )

        # Product selector
        product_options = filtered_recs["product_store_id"].tolist()
        if not product_options:
            st.warning("No products match the current filter. Adjust Category/Store in the sidebar.")
            return

        selected = st.selectbox(
            "Select a product",
            product_options,
            format_func=lambda pid: (
                f"{filtered_recs.loc[filtered_recs['product_store_id'] == pid, 'item_id'].iloc[0]}  @  "
                f"{filtered_recs.loc[filtered_recs['product_store_id'] == pid, 'store_id'].iloc[0]}  ·  "
                f"${filtered_recs.loc[filtered_recs['product_store_id'] == pid, 'current_price'].iloc[0]:.2f}"
            ),
        )

        row = recs.loc[recs["product_store_id"] == selected].iloc[0]
        elasticity = float(row["elasticity_estimate"])
        current_price = float(row["current_price"])
        current_sales = float(row["current_sales"])
        recommended = float(row["recommended_price"])
        outcomes = compute_outcomes(current_price, current_sales, recommended, elasticity, min_margin)

        # SKU KPI cards
        st.markdown(f"#### {row['item_id']} @ {row['store_id']}")
        st.caption(f"Category: {row['cat_id']}  ·  State: {row['state_id']}  ·  Week: {row['week_start_date']}")

        if current_sales == 0:
            st.warning(
                "⚠️ This SKU had **zero sales** in the latest week, so profit/revenue lift "
                "shows $0. Try another SKU with positive sales for a more meaningful analysis."
            )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Elasticity", f"{elasticity:.2f}",
                  help="Units of demand change per $1 price increase")
        m2.metric("Current Price", f"${current_price:.2f}")
        pct_chg = (recommended / current_price - 1) if current_price else 0
        m3.metric("Recommended Price", f"${recommended:.2f}",
                  delta=f"{pct_chg:+.1%}",
                  delta_color="inverse")  # green for price drop (good)
        m4.metric("Profit Lift", f"${outcomes['profit_lift']:+.2f}/wk")

        st.markdown("")

        # Build the what-if curves
        curve6 = get_latest_week_curve(curves_all, selected)
        if not curve6.empty:
            curve = curve6.copy()
            if "cf_profit" not in curve.columns or curve["cf_profit"].isna().all():
                cost = current_price * (1.0 - min_margin)
                curve["cf_profit"] = (curve["cf_price"] - cost) * curve["cf_sales"]
        else:
            curve = simulate_demand_curve(
                current_price, current_sales, elasticity, PRICE_SCENARIO_PCTS, min_margin,
            )

        # Three curves side by side
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                plot_demand_curve(curve, current_price, recommended),
                use_container_width=True,
            )
            explanation(
                "The <b>demand curve</b> shows predicted weekly unit sales at different price points. "
                "Because this product has negative elasticity (demand falls when price rises), "
                "the line slopes downward. The steeper the slope, the more price-sensitive the product."
            )
        with c2:
            st.plotly_chart(
                plot_revenue_curve(curve, recommended),
                use_container_width=True,
            )
            explanation(
                "The <b>revenue curve</b> = Price × Demand. It typically peaks at an intermediate "
                "price — too high and you lose customers, too low and you leave money on the table."
            )

        st.plotly_chart(
            plot_profit_curve(curve, recommended),
            use_container_width=True,
        )
        explanation(
            "The <b>profit curve</b> = (Price − Cost) × Demand. This is what the optimizer actually "
            "maximises. The green dotted line shows the recommended price, which sits at or near the "
            "peak of this curve (subject to your max price-change constraint)."
        )

    # ===================================================================
    # TAB 3 — Portfolio Analysis
    # ===================================================================
    with tab_portfolio:
        st.markdown("### Portfolio-Wide Analysis")
        explanation(
            "These charts show <b>aggregate patterns</b> across all analysed SKUs — how the "
            "portfolio would perform under uniform price scenarios, and the distribution of "
            "price elasticities."
        )

        p1, p2 = st.columns(2)
        with p1:
            fig_s = plot_scenario_portfolio(report6)
            if fig_s:
                st.plotly_chart(fig_s, use_container_width=True)
                explanation(
                    "If we applied the <b>same percentage price change</b> to all SKUs, this is "
                    "the average weekly revenue impact. Negative bars mean that price change would "
                    "reduce revenue on average."
                )
            else:
                st.info("Portfolio scenario data not available.")

        with p2:
            if not sku_all.empty:
                st.plotly_chart(plot_elasticity_distribution(sku_all), use_container_width=True)
                explanation(
                    "Distribution of <b>price elasticity</b> estimates. Most SKUs fall in the "
                    "shaded green zone (−5 to −0.1), meaning a $1 price increase causes between "
                    "0.1 and 5 fewer units sold per week. SKUs outside this range may have "
                    "unreliable estimates."
                )
            else:
                st.info("SKU elasticity data not available.")

        st.markdown("---")

        st.plotly_chart(plot_price_scatter(recs), use_container_width=True)
        explanation(
            "Each dot is one SKU. Points <b>below the diagonal</b> line are products where the "
            "model recommends a <b>lower price</b> (to capture more volume). Points above the "
            "line are products where a price increase is recommended. Dot size shows the magnitude "
            "of price change; colour shows the expected profit impact."
        )

        # Category elasticities
        st.markdown("### Category-Level Elasticities")
        if not cat_el.empty:
            cat_show = cat_el[cat_el["error"].isna()] if "error" in cat_el.columns else cat_el
            display_cats = cat_show[["group", "elasticity", "p_value", "ci_lower", "ci_upper", "n_observations"]].copy()
            display_cats.columns = ["Category", "Elasticity", "p-value", "CI Lower", "CI Upper", "Observations"]
            st.dataframe(display_cats, hide_index=True, use_container_width=True)
            explanation(
                "Pooled elasticity estimates at the category level. These are broader averages "
                "across all products and weeks in each category."
            )

    # ===================================================================
    # TAB 4 — Model Validation
    # ===================================================================
    with tab_model:
        st.markdown("### Model Quality & Validation")
        explanation(
            "Before trusting the recommendations, we need to verify the model's accuracy. "
            "These charts show how well the demand model predicts actual sales on data it "
            "hasn't seen during training (hold-out test)."
        )

        v1, v2 = st.columns(2)
        with v1:
            fig_h = plot_holdout_bars(report8)
            if fig_h:
                st.plotly_chart(fig_h, use_container_width=True)
                explanation(
                    "<b>MAE</b> = average absolute error in units, <b>RMSE</b> = root mean square "
                    "error (penalises large misses), <b>MAPE</b> = mean absolute percentage error. "
                    "Lower values indicate better prediction accuracy."
                )
            else:
                st.info("Hold-out test results not available.")

        with v2:
            # Methodology summary
            st.markdown("""
            <div class="summary-card">
                <h4>📐 Methodology</h4>
                <p>
                    <b>Double Machine Learning (DML)</b> is used to estimate the causal effect of 
                    price on demand, controlling for confounders like promotions, seasonality, and 
                    store effects. Unlike simple correlations, DML isolates the <i>true</i> price 
                    sensitivity by accounting for the fact that prices and demand are both influenced 
                    by external factors.
                </p>
            </div>
            <br>
            <div class="summary-card">
                <h4>🎯 How Recommendations Work</h4>
                <p>
                    For each SKU, we solve: <i>"What price maximises weekly profit, given the 
                    estimated elasticity, current demand, and your margin/price-change constraints?"</i>
                    The result is a simple closed-form optimum, clipped to your allowed range.
                </p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        # Summary stats from reports
        st.markdown("### Pipeline Summary Statistics")
        s1, s2, s3 = st.columns(3)
        with s1:
            st.markdown("""
            <div class="summary-card">
                <h4>Counterfactual Modeling</h4>
                <p>SKUs evaluated: <b>{}</b><br>
                Best global price change: <b>{}</b></p>
            </div>
            """.format(
                report6.get("valid_skus_evaluated", "—"),
                f"{report6.get('revenue_optimization', {}).get('best_global_price_change', 0):.0%}" if report6 else "—",
            ), unsafe_allow_html=True)
        with s2:
            st.markdown("""
            <div class="summary-card">
                <h4>Price Optimization</h4>
                <p>Recommendations generated: <b>{}</b><br>
                Solver: <b>Analytical (closed-form)</b></p>
            </div>
            """.format(report7.get("n_recommendations", len(recs))), unsafe_allow_html=True)
        with s3:
            hold = report8.get("holdout_backtest", {})
            st.markdown("""
            <div class="summary-card">
                <h4>Hold-out Validation</h4>
                <p>Predictions tested: <b>{}</b><br>
                MAE: <b>{}</b> units</p>
            </div>
            """.format(
                hold.get("n_predictions", "—"),
                f"{hold.get('mae', 0):.2f}" if hold else "—",
            ), unsafe_allow_html=True)

        with st.expander("📄 View raw report data"):
            r1, r2, r3 = st.columns(3)
            with r1:
                st.markdown("**Counterfactual Modeling Report**")
                st.json(report6 if report6 else {"note": "Not available"})
            with r2:
                st.markdown("**Optimization Report**")
                st.json(report7 if report7 else {"note": "Not available"})
            with r3:
                st.markdown("**Evaluation Report**")
                st.json(report8 if report8 else {"note": "Not available"})


if __name__ == "__main__":
    main()
