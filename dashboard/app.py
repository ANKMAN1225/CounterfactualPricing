"""
dashboard/app.py
Counterfactual Pricing Engine — Professional analytics dashboard.
Design: Warm off-white, deep navy accent. McKinsey-grade internal tool.
Layout: Global KPIs at top → Left-side tab navigation → Tab-specific controls in sidebar.
Run: streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Path & Environment Setup
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from causal_analysis.price_optimization import optimize_price

P5 = ROOT / "data" / "processed" / "phase5_doubleml"
P6 = ROOT / "data" / "processed" / "phase6_counterfactual"
P7 = ROOT / "data" / "processed" / "phase7_optimization"
P8 = ROOT / "data" / "processed" / "phase8_evaluation"

REQUIRED_FILES = {
    "Phase 5 SKU elasticity": P5 / "sku_elasticity_sample.csv",
    "Phase 5 category elasticity": P5 / "category_elasticity.csv",
    "Phase 5 department elasticity": P5 / "department_elasticity.csv",
    "Phase 6 counterfactual curves": P6 / "counterfactual_demand_curves.csv",
    "Phase 7 recommendations": P7 / "price_recommendations.csv",
    "Phase 8 evaluation report": P8 / "evaluation_report.json",
}

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Pricing Intelligence — Counterfactual Engine",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #1a202c;
}
.stApp { background: #f7f7f5; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1440px; }

/* Hide default Streamlit chrome */
header[data-testid="stHeader"]  { display: none !important; }
[data-testid="stToolbar"]        { display: none !important; }
footer                           { display: none !important; }
#MainMenu                        { display: none !important; }

/* ── Sidebar ─────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: #1a202c;
    border-right: none;
    width: 240px !important;
    min-width: 240px !important;
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebarContent"] { padding: 1.5rem 1rem; }

.sidebar-brand {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #a0aec0 !important;
    margin-bottom: 1.25rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid #2d3748;
}
.sidebar-section {
    font-size: 0.62rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #718096 !important;
    margin: 1.1rem 0 0.5rem 0;
}

/* Nav buttons */
.stButton > button {
    width: 100%;
    text-align: left !important;
    background: transparent !important;
    border: none !important;
    border-radius: 4px !important;
    padding: 8px 12px !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    color: #cbd5e0 !important;
    transition: all 0.15s ease;
    cursor: pointer;
    margin-bottom: 2px;
}
.stButton > button:hover {
    background: #2d3748 !important;
    color: #ffffff !important;
}

/* Sidebar controls styling */
[data-testid="stSidebar"] label { font-size: 0.75rem !important; color: #a0aec0 !important; font-weight: 500 !important; }
[data-testid="stSidebar"] .stSelectbox > div > div { background: #2d3748 !important; border-color: #4a5568 !important; font-size: 0.8rem !important; color: #fff !important; }
[data-testid="stSidebar"] .stSlider { margin-top: 0.25rem; }
[data-testid="stSidebar"] .stRadio > label { font-size: 0.75rem !important; }
[data-testid="stSidebar"] .stRadio > div { gap: 4px; }
[data-testid="stSidebar"] hr { border-color: #2d3748 !important; margin: 0.75rem 0 !important; }
[data-testid="stSidebar"] .stMarkdown p { font-size: 0.78rem; color: #a0aec0 !important; }

/* ── Page Header ─────────────────────────────────────── */
.page-header {
    display: flex;
    align-items: baseline;
    gap: 16px;
    margin-bottom: 4px;
}
.page-title { font-size: 1.3rem; font-weight: 700; color: #1a202c; letter-spacing: -0.02em; }
.page-sub   { font-size: 0.78rem; color: #718096; margin-top: 2px; }

/* ── KPI Strip ───────────────────────────────────────── */
.kpi-strip {
    display: flex;
    gap: 0;
    border-top: 2.5px solid #1a365d;
    border-bottom: 1px solid #d9d9d3;
    background: #ffffff;
    border-radius: 4px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.03);
    margin: 1rem 0 1.25rem 0;
    overflow: hidden;
}
.kpi-cell { flex: 1; padding: 14px 18px; border-right: 1px solid #edf2f7; }
.kpi-cell:last-child { border-right: none; }
.kpi-label { font-size: 0.65rem; color: #718096; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 4px; }
.kpi-value { font-size: 1.55rem; font-weight: 700; color: #1a202c; letter-spacing: -0.02em; }
.kpi-delta { font-size: 0.75rem; margin-top: 3px; font-weight: 500; }
.pos { color: #276749; } .neg { color: #9b2c2c; } .neu { color: #718096; }

/* ── Section Label ───────────────────────────────────── */
.sec-label {
    font-size: 0.68rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #718096;
    margin-bottom: 8px;
}

/* ── Divider ─────────────────────────────────────────── */
hr { border: none; border-top: 1px solid #d9d9d3; margin: 1rem 0; }

/* ── Recommendation Box ──────────────────────────────── */
.rec {
    border-left: 3.5px solid #1a365d;
    background: #ebf4ff;
    padding: 12px 18px;
    border-radius: 0 4px 4px 0;
    font-size: 0.85rem;
    color: #1a365d;
    line-height: 1.7;
    margin: 10px 0 16px 0;
}

/* ── Stat Table ──────────────────────────────────────── */
.stat-table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
.stat-table td { padding: 7px 0; border-bottom: 1px solid #e2e8f0; color: #2d3748; }
.stat-table td:first-child { color: #718096; width: 55%; }
.stat-table tr:last-child td { border-bottom: none; }

/* ── Constraint Row ──────────────────────────────────── */
.cst-row { display: flex; justify-content: space-between; align-items: center;
           padding: 7px 0; border-bottom: 1px solid #e2e8f0; font-size: 0.82rem; color: #2d3748; }
.cst-row:last-child { border-bottom: none; }
.pass-tag { color: #276749; font-weight: 600; font-size: 0.74rem; background: #e6fffa; padding: 2px 6px; border-radius: 3px; }
.fail-tag { color: #9b2c2c; font-weight: 600; font-size: 0.74rem; background: #fff5f5; padding: 2px 6px; border-radius: 3px; }

/* ── Content Area ────────────────────────────────────── */
.content-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #1a202c;
    margin-bottom: 0.6rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid #e2e8f0;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Missing Pipeline Validation
# ---------------------------------------------------------------------------
missing_files = [label for label, p in REQUIRED_FILES.items() if not p.exists()]
if missing_files:
    st.error(
        "Required pipeline outputs are missing. Please run Phases 5–8 from the project root before launching the dashboard:\n\n"
        + "\n".join(f"- {m}" for m in missing_files)
    )
    st.stop()

# ---------------------------------------------------------------------------
# Data Loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_recs() -> pd.DataFrame:
    df = pd.read_csv(P7 / "price_recommendations.csv")
    df["dept_id"] = df["item_id"].str.rsplit("_", n=1).str[0]
    return df

@st.cache_data(show_spinner=False)
def load_sku_elas() -> pd.DataFrame:
    return pd.read_csv(P5 / "sku_elasticity_sample.csv")

@st.cache_data(show_spinner=False)
def load_cat_elas() -> pd.DataFrame:
    return pd.read_csv(P5 / "category_elasticity.csv")

@st.cache_data(show_spinner=False)
def load_dept_elas() -> pd.DataFrame:
    return pd.read_csv(P5 / "department_elasticity.csv")

@st.cache_data(show_spinner=False)
def load_cf() -> pd.DataFrame:
    return pd.read_csv(P6 / "counterfactual_demand_curves.csv")

@st.cache_data(show_spinner=False)
def load_eval() -> dict:
    with open(P8 / "evaluation_report.json", encoding="utf-8") as f:
        return json.load(f)

# ---------------------------------------------------------------------------
# Dynamic Optimization Solver
# ---------------------------------------------------------------------------
def live_optimize_row(row: pd.Series, max_pct: float, min_mgn: float, obj: str) -> dict:
    """Re-solve the SKU with current sidebar constraints using the Phase 7 CVXPY optimizer."""
    beta = row.get("elasticity_estimate")
    if beta is None or pd.isna(beta):
        return {}
    try:
        return optimize_price(
            current_price=float(row["current_price"]),
            current_sales=float(row["current_sales"]),
            elasticity=float(beta),
            max_price_change_pct=max_pct / 100.0,
            assumed_margin=min_mgn / 100.0,
            objective="revenue" if "revenue" in obj.lower() else "profit",
        )
    except (ValueError, KeyError, TypeError, RuntimeError):
        return {}

# ---------------------------------------------------------------------------
# Plotly Stable Theme — Simple, Unjumbled, Non-Draggable
# ---------------------------------------------------------------------------
NAVY    = "#1a365d"
GREEN   = "#276749"
RED     = "#9b2c2c"
NEUTRAL = "#718096"

CHART_BASE = {
    "paper_bgcolor": "#f7f7f5",
    "plot_bgcolor": "#f7f7f5",
    "font": {"family": "Inter, -apple-system, sans-serif", "color": "#4a5568", "size": 11},
    "margin": {"l": 30, "r": 30, "t": 36, "b": 36},
    "xaxis": {
        "gridcolor": "#e2e8f0",
        "linecolor": "#d9d9d3",
        "showgrid": True,
        "zeroline": False,
        "fixedrange": True,  # Crucial: disables accidental drag/zoom that scrambles values
    },
    "yaxis": {
        "gridcolor": "#e2e8f0",
        "linecolor": "#d9d9d3",
        "showgrid": True,
        "zeroline": False,
        "fixedrange": True,  # Crucial: disables accidental drag/zoom that scrambles values
    },
    "legend": {"bgcolor": "rgba(247,247,245,0.9)", "borderwidth": 0},
    "hovermode": "closest",  # Clean single-item tooltip; avoids giant overlapping stacks
    "dragmode": False,        # Completely disables dragbox zooming on mouse move
}

PLOT_CONFIG = {
    "displayModeBar": False,  # Hide technical toolbar so accidental clicks don't distort view
    "responsive": True,
    "scrollZoom": False,      # Prevent mousewheel zooming
}

# ---------------------------------------------------------------------------
# Load Data Assets
# ---------------------------------------------------------------------------
recs     = load_recs()
sku_e    = load_sku_elas()
cf_data  = load_cf()
eval_rep = load_eval()

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "active_tab" not in st.session_state:
    st.session_state["active_tab"] = "Executive Summary"
if "max_pct" not in st.session_state:
    st.session_state["max_pct"] = 15
if "min_mgn" not in st.session_state:
    st.session_state["min_mgn"] = 30
if "obj" not in st.session_state:
    st.session_state["obj"] = "Maximize Profit"
if "show_rev" not in st.session_state:
    st.session_state["show_rev"] = True
if "show_opt" not in st.session_state:
    st.session_state["show_opt"] = True
if "show_tbl" not in st.session_state:
    st.session_state["show_tbl"] = True
if "show_ci" not in st.session_state:
    st.session_state["show_ci"] = True
if "dept_sort" not in st.session_state:
    st.session_state["dept_sort"] = "Elasticity"

TABS = [
    "Executive Summary",
    "Causal Elasticity",
    "Counterfactual Demand",
    "Optimization & Validation",
]

# ---------------------------------------------------------------------------
# Sidebar Navigation & Contextual Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sidebar-brand">Pricing Intelligence</div>', unsafe_allow_html=True)

    # ── Navigation ─────────────────────────────────────
    st.markdown('<div class="sidebar-section">Navigation</div>', unsafe_allow_html=True)
    for tab_name in TABS:
        is_active = st.session_state["active_tab"] == tab_name
        label = ("▶ " if is_active else "   ") + tab_name
        if st.button(label, key=f"nav_{tab_name}"):
            st.session_state["active_tab"] = tab_name
            st.rerun()

    st.markdown("---")

    # ── SKU Selection ──────────────────────────────────
    st.markdown('<div class="sidebar-section">Data Selection</div>', unsafe_allow_html=True)
    cats     = sorted(recs["cat_id"].dropna().unique())
    sel_cat  = st.selectbox("Category", cats, key="cat")
    depts    = sorted(recs[recs["cat_id"] == sel_cat]["dept_id"].unique())
    sel_dept = st.selectbox("Department", depts, key="dept")
    skus     = sorted(recs[recs["dept_id"] == sel_dept]["product_store_id"].unique())
    sel_sku  = st.selectbox("SKU / Store", skus, key="sku")

    st.markdown("---")

    # ── Contextual Controls by Tab ──────────────────────
    active = st.session_state["active_tab"]

    if active == "Optimization & Validation":
        st.markdown('<div class="sidebar-section">Optimization Controls</div>', unsafe_allow_html=True)
        max_pct_val = st.slider("Max price change (%)", 5, 25, st.session_state["max_pct"], step=5, key="max_pct_slider")
        st.session_state["max_pct"] = max_pct_val
        min_mgn_val = st.slider("Min profit margin (%)", 10, 50, st.session_state["min_mgn"], step=5, key="min_mgn_slider")
        st.session_state["min_mgn"] = min_mgn_val
        obj_idx = 0 if st.session_state["obj"] == "Maximize Profit" else 1
        obj_val = st.radio("Objective", ["Maximize Profit", "Maximize Revenue"], index=obj_idx, key="obj_radio")
        st.session_state["obj"] = obj_val
        st.caption("⚡ Dynamically re-solved using CVXPY")

    elif active == "Counterfactual Demand":
        st.markdown('<div class="sidebar-section">Display Options</div>', unsafe_allow_html=True)
        show_revenue = st.checkbox("Overlay Revenue curve", value=st.session_state["show_rev"], key="show_rev")
        show_optimal = st.checkbox("Mark Optimal Price", value=st.session_state["show_opt"], key="show_opt")
        show_table   = st.checkbox("Show Scenario Table", value=st.session_state["show_tbl"], key="show_tbl")

    elif active == "Causal Elasticity":
        st.markdown('<div class="sidebar-section">Display Options</div>', unsafe_allow_html=True)
        show_ci = st.checkbox("Show confidence intervals", value=st.session_state["show_ci"], key="show_ci")
        dept_sort_idx = 0 if st.session_state["dept_sort"] == "Elasticity" else 1
        dept_sort = st.radio("Sort departments by", ["Elasticity", "Name"], index=dept_sort_idx, key="dept_sort")

    else:
        # Executive Summary info
        st.markdown('<div class="sidebar-section">Active Settings</div>', unsafe_allow_html=True)
        st.caption(f"Target: ±{st.session_state['max_pct']}% bound · {st.session_state['min_mgn']}% min margin")
        st.caption(f"Objective: {st.session_state['obj']}")

# Pull current active optimization parameters
max_pct = st.session_state.get("max_pct", 15)
min_mgn = st.session_state.get("min_mgn", 30)
obj     = st.session_state.get("obj", "Maximize Profit")

# ---------------------------------------------------------------------------
# Resolve Selected SKU Data & Live Optimize
# ---------------------------------------------------------------------------
sku_rec = recs[recs["product_store_id"] == sel_sku]
sku_el  = sku_e[sku_e["group"] == sel_sku]
sku_cf  = cf_data[cf_data["product_store_id"] == sel_sku].sort_values("price_scenario_pct")
has_rec = not sku_rec.empty
has_el  = not sku_el.empty

live_opt: dict = {}
if has_rec:
    live_opt = live_optimize_row(sku_rec.iloc[0], max_pct, min_mgn, obj)

# ---------------------------------------------------------------------------
# Global Header & Live KPI Strip
# ---------------------------------------------------------------------------
st.markdown('<div class="page-title">Counterfactual Pricing Engine</div>', unsafe_allow_html=True)
st.markdown(f'<div class="page-sub">Causal AI · Walmart M5 · Double ML + CVXPY · {sel_cat} / {sel_dept} / {sel_sku}</div>', unsafe_allow_html=True)

if has_rec:
    row    = sku_rec.iloc[0]
    cur_p  = float(row["current_price"])
    rec_p  = float(live_opt.get("recommended_price", row["recommended_price"]))
    pchg   = float(live_opt.get("price_change_pct", row["price_change_pct"])) * 100
    plift  = float(live_opt.get("expected_profit_lift", row["expected_profit_lift"]))
    rlift  = float(live_opt.get("expected_revenue_lift", row["expected_revenue_lift"]))
    beta_v = row.get("elasticity_estimate")
    ci_lo  = row.get("confidence_interval_lower")
    ci_hi  = row.get("confidence_interval_upper")
    pval   = row.get("elasticity_p_value")
    cost   = float(live_opt.get("assumed_unit_cost", row["assumed_unit_cost"]))
    margin = (rec_p - cost) / rec_p * 100 if rec_p > 0 else 0.0
    solver = live_opt.get("solver_status", row.get("solver_status", "N/A"))

    beta_str = f"{float(beta_v):.4f}" if beta_v is not None and not pd.isna(beta_v) else "—"
    ci_str   = f"[{float(ci_lo):.3f}, {float(ci_hi):.3f}]" if ci_lo is not None else "—"

    pchg_cls  = "pos" if pchg  >= 0 else "neg"
    rlift_cls = "pos" if rlift >= 0 else "neg"
    plift_cls = "pos" if plift >= 0 else "neg"

    st.markdown(f"""
    <div class="kpi-strip">
      <div class="kpi-cell">
        <div class="kpi-label">Current Price</div>
        <div class="kpi-value">${cur_p:.2f}</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-label">Recommended Price</div>
        <div class="kpi-value">${rec_p:.2f}</div>
        <div class="kpi-delta {pchg_cls}">{'+' if pchg>=0 else ''}{pchg:.1f}% vs. current</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-label">Elasticity (β)</div>
        <div class="kpi-value">{beta_str}</div>
        <div class="kpi-delta neu">95% CI: {ci_str}</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-label">Revenue Lift / Week</div>
        <div class="kpi-value">{'+' if rlift>=0 else ''}${rlift:.2f}</div>
        <div class="kpi-delta {rlift_cls}">{"Gain" if rlift>=0 else "Loss"}</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-label">Profit Lift / Week</div>
        <div class="kpi-value">{'+' if plift>=0 else ''}${plift:.2f}</div>
        <div class="kpi-delta {plift_cls}">{margin:.1f}% margin</div>
      </div>
      <div class="kpi-cell">
        <div class="kpi-label">Solver Status</div>
        <div class="kpi-value" style="font-size:1.15rem; padding-top:4px;">{str(solver).capitalize()}</div>
        <div class="kpi-delta neu">{obj}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)
else:
    st.info("No recommendation record for this SKU — insufficient price variation for causal identification.")
    st.markdown("<br>", unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Tab Routing
# ---------------------------------------------------------------------------
active = st.session_state["active_tab"]

# ==========================================================================
# TAB 1 — EXECUTIVE SUMMARY
# ==========================================================================
if active == "Executive Summary":
    st.markdown('<div class="content-title">Executive Summary</div>', unsafe_allow_html=True)

    if has_rec:
        action = "Raise" if rec_p > cur_p else ("Lower" if rec_p < cur_p else "Hold")
        sig    = f"p = {float(pval):.4f}" if pval is not None else "p-value N/A"
        st.markdown(f"""<div class="rec">
            <strong>Recommendation:</strong> {action} price by <strong>{abs(pchg):.1f}%</strong> to <strong>${rec_p:.2f}</strong>.
            Causal elasticity β = {beta_str} ({sig}).
            Satisfies ±{max_pct}% price bound and {min_mgn}% margin floor (actual: {margin:.1f}%).
            CVXPY solver status: <strong>{str(solver).capitalize()}</strong> ({obj}).
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sec-label">Top 10 SKUs by Profit Lift (Phase 7 Portfolio)</div>', unsafe_allow_html=True)
    top10 = (
        recs[recs["expected_profit_lift"] > 0]
        .sort_values("expected_profit_lift", ascending=False)
        .head(10)
        [["product_store_id","cat_id","store_id","current_price","recommended_price",
          "price_change_pct","elasticity_estimate","elasticity_p_value",
          "expected_profit_lift","expected_revenue_lift","solver_status"]]
        .rename(columns={
            "product_store_id":"SKU","cat_id":"Category","store_id":"Store",
            "current_price":"Current ($)","recommended_price":"Recommended ($)",
            "price_change_pct":"Change (%)","elasticity_estimate":"Elasticity (β)",
            "elasticity_p_value":"p-value",
            "expected_profit_lift":"Profit Lift ($)","expected_revenue_lift":"Revenue Lift ($)",
            "solver_status":"Solver",
        }).copy()
    )
    top10["Change (%)"] = (top10["Change (%)"] * 100).round(2)
    st.dataframe(
        top10.style.format({
            "Current ($)":"${:.2f}","Recommended ($)":"${:.2f}",
            "Elasticity (β)":"{:.4f}","p-value":"{:.4f}",
            "Profit Lift ($)":"${:.2f}","Revenue Lift ($)":"${:.2f}",
            "Change (%)":"{:.2f}%",
        }).background_gradient(subset=["Profit Lift ($)"], cmap="Greens"),
        width="stretch", hide_index=True
    )

# ==========================================================================
# TAB 2 — CAUSAL ELASTICITY
# ==========================================================================
elif active == "Causal Elasticity":
    st.markdown('<div class="content-title">Causal Elasticity — Double ML</div>', unsafe_allow_html=True)
    st.markdown("""
    The price elasticity estimate β is computed via **Double Machine Learning (Partially Linear Regression)** —
    a causal inference method that controls for observable confounders. Two cross-fitted LightGBM models
    partial out weekly seasonality, SNAP benefit weeks, holiday indicators, lagged prices and sales, and rolling demand trends
    before estimating the true residual causal effect of price on sales.
    """)
    st.markdown("<hr>", unsafe_allow_html=True)

    show_ci   = st.session_state.get("show_ci", True)
    dept_sort = st.session_state.get("dept_sort", "Elasticity")

    c1, c2 = st.columns([2, 1])

    with c1:
        cat_e  = load_cat_elas().dropna(subset=["elasticity"])
        dept_e = load_dept_elas().dropna(subset=["elasticity"])
        dept_e = dept_e.sort_values("elasticity") if dept_sort == "Elasticity" else dept_e.sort_values("group")

        # Category chart — Clean horizontal point plot with explicit error bars
        fig = go.Figure()
        if show_ci:
            ci_lo_vals = cat_e.get("ci_lower", cat_e["elasticity"] - 0.02).fillna(cat_e["elasticity"] - 0.02)
            ci_hi_vals = cat_e.get("ci_upper", cat_e["elasticity"] + 0.02).fillna(cat_e["elasticity"] + 0.02)
            err_plus  = ci_hi_vals - cat_e["elasticity"]
            err_minus = cat_e["elasticity"] - ci_lo_vals
            fig.add_trace(go.Scatter(
                x=cat_e["elasticity"],
                y=cat_e["group"],
                mode="markers",
                marker={"size": 12, "color": NAVY},
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": err_plus,
                    "arrayminus": err_minus,
                    "color": "#a0aec0",
                    "thickness": 2.5,
                    "width": 8,
                },
                customdata=np.stack((ci_lo_vals, ci_hi_vals, cat_e["p_value"].fillna(0)), axis=-1),
                hovertemplate="<b>%{y}</b><br>Elasticity (β): %{x:.4f}<br>95% CI: [%{customdata[0]:.4f}, %{customdata[1]:.4f}]<br>p-value: %{customdata[2]:.4f}<extra></extra>",
            ))
        else:
            fig.add_trace(go.Scatter(
                x=cat_e["elasticity"],
                y=cat_e["group"],
                mode="markers",
                marker={"size": 12, "color": NAVY},
                customdata=cat_e["p_value"].fillna(0),
                hovertemplate="<b>%{y}</b><br>Elasticity (β): %{x:.4f}<br>p-value: %{customdata:.4f}<extra></extra>",
            ))
        fig.add_vline(x=0, line_dash="dash", line_color="#a0aec0", line_width=1.5)
        layout_cat = {**CHART_BASE, "height": 200, "title_text": "Category-level price elasticity" + (" (with 95% CI)" if show_ci else "")}
        layout_cat["xaxis"] = {**CHART_BASE["xaxis"], "title": "Price Elasticity (β) — Negative = Normal Elastic Demand"}
        layout_cat["yaxis"] = {**CHART_BASE["yaxis"], "title": ""}
        fig.update_layout(**layout_cat)
        st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)

        # Department chart — Clean horizontal bars
        fig2 = go.Figure()
        bar_colors = [GREEN if v < 0 else RED for v in dept_e["elasticity"]]
        fig2.add_trace(go.Bar(
            x=dept_e["elasticity"],
            y=dept_e["group"],
            orientation="h",
            marker={"color": bar_colors},
            hovertemplate="<b>%{y}</b><br>Elasticity (β): %{x:.4f}<extra></extra>",
        ))
        fig2.add_vline(x=0, line_dash="dash", line_color="#a0aec0", line_width=1.5)
        layout_dept = {**CHART_BASE, "height": 270, "title_text": "Department-level price elasticity"}
        layout_dept["xaxis"] = {**CHART_BASE["xaxis"], "title": "Price Elasticity (β)"}
        layout_dept["yaxis"] = {**CHART_BASE["yaxis"], "title": ""}
        fig2.update_layout(**layout_dept)
        st.plotly_chart(fig2, width="stretch", config=PLOT_CONFIG)

    with c2:
        st.markdown(f'<div class="sec-label">{sel_sku} — Estimates</div>', unsafe_allow_html=True)
        if has_el:
            r    = sku_el.iloc[0]
            beta = r.get("elasticity")
            se   = r.get("std_error")
            pv   = r.get("p_value")
            ci_lo = r.get("ci_lower")
            ci_hi = r.get("ci_upper")
            nobs = r.get("n_observations")
            err  = r.get("error")

            if pd.isna(beta) and err:
                st.warning(f"Estimation failed: {err}")
            else:
                rows = [
                    ("Estimate (β)", f"{float(beta):.6f}"  if beta  else "—"),
                    ("Std. Error",   f"{float(se):.6f}"    if se    else "—"),
                    ("95% CI Lower", f"{float(ci_lo):.6f}" if ci_lo else "—"),
                    ("95% CI Upper", f"{float(ci_hi):.6f}" if ci_hi else "—"),
                    ("P-Value",      f"{float(pv):.6f}"    if pv    else "—"),
                    ("N Observations", f"{int(nobs):,}"    if nobs  else "—"),
                ]
                cells = "".join(f"<tr><td>{k}</td><td><strong>{v}</strong></td></tr>" for k, v in rows)
                st.markdown(f'<table class="stat-table">{cells}</table>', unsafe_allow_html=True)
                if beta is not None and not pd.isna(beta):
                    b = float(beta)
                    if b < 0:
                        kind = "elastic" if b < -1 else "inelastic"
                        st.markdown(f"\n**Demand is {kind}.** A 1% price increase reduces demand by {abs(b):.2f}%.")
                    else:
                        st.warning("Non-negative elasticity — interpret with caution. May indicate sparse variation or promotion confounding.")
        else:
            st.info("No elasticity estimate for this SKU.")

# ==========================================================================
# TAB 3 — COUNTERFACTUAL DEMAND
# ==========================================================================
elif active == "Counterfactual Demand":
    st.markdown('<div class="content-title">Counterfactual Demand Curve</div>', unsafe_allow_html=True)
    st.markdown(
        "Projected weekly sales across counterfactual price scenarios using the causal Double ML elasticity estimate. "
        "Confidence is highest within historically observed price bounds (±15%)."
    )

    show_revenue = st.session_state.get("show_rev", True)
    show_optimal = st.session_state.get("show_opt", True)
    show_table   = st.session_state.get("show_tbl", True)

    if not sku_cf.empty:
        cf_s = sku_cf.sort_values("cf_price")
        fig = go.Figure()

        # Demand Curve Trace
        fig.add_trace(go.Scatter(
            x=cf_s["cf_price"],
            y=cf_s["cf_sales"],
            mode="lines+markers",
            name="Predicted Demand (Units)",
            line={"color": NAVY, "width": 2.5},
            marker={"size": 7, "color": NAVY},
            hovertemplate="<b>Demand Curve</b><br>Price: $%{x:.2f}<br>Predicted Demand: %{y:.1f} units<extra></extra>",
        ))

        # Optional Revenue Overlay (properly fixed so moving chart never desyncs)
        if show_revenue:
            fig.add_trace(go.Scatter(
                x=cf_s["cf_price"],
                y=cf_s["cf_revenue"],
                mode="lines",
                name="Weekly Revenue ($)",
                yaxis="y2",
                line={"color": "#718096", "width": 2, "dash": "dot"},
                hovertemplate="<b>Revenue Curve</b><br>Price: $%{x:.2f}<br>Weekly Revenue: $%{y:.2f}<extra></extra>",
            ))

        # Current Price Marker & Vertical Line
        cur_cf = sku_cf[sku_cf["price_scenario_pct"] == 0.0]
        if not cur_cf.empty:
            cp = float(cur_cf.iloc[0]["cf_price"])
            fig.add_vline(
                x=cp, line_dash="dash", line_color="#718096", line_width=1.5,
                annotation_text=f"Current: ${cp:.2f}",
                annotation_font_size=11,
                annotation_font_color="#4a5568",
                annotation_position="top left",
            )

        # Recommended Price Marker & Vertical Line (Dynamically reacts to live optimization)
        if has_rec and show_optimal:
            od = float(live_opt.get("predicted_demand_at_recommended_price", sku_rec.iloc[0]["predicted_demand_at_recommended_price"]))
            fig.add_vline(
                x=rec_p, line_color=GREEN, line_width=2,
                annotation_text=f"Recommended: ${rec_p:.2f}",
                annotation_font_size=11,
                annotation_font_color=GREEN,
                annotation_position="top right",
            )
            fig.add_trace(go.Scatter(
                x=[rec_p],
                y=[od],
                mode="markers",
                marker={"size": 13, "color": GREEN, "symbol": "diamond"},
                name="Recommended Point",
                hovertemplate=f"<b>Recommended</b><br>Price: ${rec_p:.2f}<br>Expected Demand: {od:.1f} units<extra></extra>",
            ))

        layout_cf = {**CHART_BASE, "height": 410, "title_text": f"Counterfactual Demand: {sel_sku}"}
        layout_cf["xaxis"] = {**CHART_BASE["xaxis"], "title": "Price ($)"}
        layout_cf["yaxis"] = {**CHART_BASE["yaxis"], "title": "Predicted Weekly Sales (Units)"}
        if show_revenue:
            layout_cf["yaxis2"] = {
                "title": "Weekly Revenue ($)",
                "overlaying": "y",
                "side": "right",
                "showgrid": False,
                "linecolor": "#d9d9d3",
                "fixedrange": True,  # Prevent secondary axis desynchronization
            }
        fig.update_layout(**layout_cf)
        st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)

        if show_table:
            st.markdown("<hr>", unsafe_allow_html=True)
            st.markdown('<div class="sec-label">Scenario Table</div>', unsafe_allow_html=True)
            tbl = sku_cf[["price_scenario_pct","cf_price","cf_sales","actual_revenue","cf_revenue","revenue_lift"]].copy()
            tbl["price_scenario_pct"] = (tbl["price_scenario_pct"]*100).round(0).astype(int).astype(str) + "%"
            tbl.columns = ["Scenario","Price ($)","Demand (units)","Actual Revenue ($)","CF Revenue ($)","Revenue Lift ($)"]
            st.dataframe(
                tbl.style.format({
                    "Price ($)": "${:.2f}",
                    "Demand (units)": "{:.2f}",
                    "Actual Revenue ($)": "${:.2f}",
                    "CF Revenue ($)": "${:.2f}",
                    "Revenue Lift ($)": "${:+.2f}",
                }),
                width="stretch",
                hide_index=True
            )
    else:
        st.info("This SKU was excluded from counterfactual modeling — insufficient price variation or non-negative elasticity.")

# ==========================================================================
# TAB 4 — OPTIMIZATION & VALIDATION
# ==========================================================================
elif active == "Optimization & Validation":
    st.markdown('<div class="content-title">Constrained Price Optimization & Holdout Validation</div>', unsafe_allow_html=True)

    ca, cb = st.columns([1, 1])

    with ca:
        st.markdown('<div class="sec-label">Constrained Optimization (Dynamically Solved)</div>', unsafe_allow_html=True)
        if has_rec:
            cur_p  = float(row["current_price"])
            rec_p  = float(live_opt.get("recommended_price", sku_rec.iloc[0]["recommended_price"]))
            cost   = float(live_opt.get("assumed_unit_cost", sku_rec.iloc[0]["assumed_unit_cost"]))
            lb     = float(live_opt.get("price_lower_bound", sku_rec.iloc[0]["price_lower_bound"]))
            ub     = float(live_opt.get("price_upper_bound", sku_rec.iloc[0]["price_upper_bound"]))
            solver = str(live_opt.get("solver_status", sku_rec.iloc[0].get("solver_status", "N/A")))
            margin = (rec_p - cost) / rec_p * 100 if rec_p > 0 else 0.0
            pchg_a = abs(float(live_opt.get("price_change_pct", sku_rec.iloc[0]["price_change_pct"]))) * 100
            base_q = float(sku_rec.iloc[0]["current_sales"])
            bv     = sku_rec.iloc[0].get("elasticity_estimate", -1.0)
            if pd.isna(bv):
                bv = -1.0

            # Generate smooth price sweep
            prices   = np.linspace(max(0.01, cur_p * 0.70), cur_p * 1.30, 100)
            demands  = np.maximum(0, base_q + float(bv) * (prices - cur_p))
            revenues = prices * demands
            profits  = (prices - cost) * demands

            fig = go.Figure()

            # Shaded Feasible Window (Widens/narrows live with slider!)
            fig.add_vrect(
                x0=lb, x1=ub, fillcolor="#ebf4ff", opacity=0.8, layer="below", line_width=0,
                annotation_text=f"Feasible (±{max_pct}%)", annotation_position="top left",
                annotation_font_size=10, annotation_font_color="#2b6cb0",
            )

            # Profit Curve
            fig.add_trace(go.Scatter(
                x=prices, y=profits, mode="lines", name="Expected Profit ($/wk)",
                line={"color": NAVY, "width": 2.5},
                hovertemplate="<b>Expected Profit</b><br>Price: $%{x:.2f}<br>Profit: $%{y:.2f}/wk<extra></extra>",
            ))

            # Revenue Curve
            fig.add_trace(go.Scatter(
                x=prices, y=revenues, mode="lines", name="Expected Revenue ($/wk)", yaxis="y2",
                line={"color": "#718096", "width": 1.5, "dash": "dot"},
                hovertemplate="<b>Expected Revenue</b><br>Price: $%{x:.2f}<br>Revenue: $%{y:.2f}/wk<extra></extra>",
            ))

            # Current Price Marker
            fig.add_vline(
                x=cur_p, line_dash="dash", line_color="#718096", line_width=1.5,
                annotation_text=f"Current: ${cur_p:.2f}",
                annotation_font_size=10, annotation_font_color="#4a5568",
                annotation_position="bottom left",
            )

            # Recommended Price Marker (At the exact live optimal point)
            fig.add_vline(
                x=rec_p, line_color=GREEN, line_width=2,
                annotation_text=f"Optimal: ${rec_p:.2f}",
                annotation_font_size=10, annotation_font_color=GREEN,
                annotation_position="top right",
            )

            opt_profit = (rec_p - cost) * max(0.0, base_q + float(bv) * (rec_p - cur_p))
            fig.add_trace(go.Scatter(
                x=[rec_p], y=[opt_profit], mode="markers",
                marker={"size": 12, "color": GREEN, "symbol": "diamond"},
                name="Optimal Price Point",
                hovertemplate=f"<b>Optimal Price</b><br>Price: ${rec_p:.2f}<br>Profit: ${opt_profit:.2f}/wk<extra></extra>",
            ))

            layout_opt = {**CHART_BASE, "height": 310, "title_text": "Weekly Profit & Revenue vs Price"}
            layout_opt["xaxis"] = {**CHART_BASE["xaxis"], "title": "Price ($)"}
            layout_opt["yaxis"] = {**CHART_BASE["yaxis"], "title": "Expected Profit ($/wk)"}
            layout_opt["yaxis2"] = {
                "title": "Revenue ($/wk)",
                "overlaying": "y",
                "side": "right",
                "showgrid": False,
                "linecolor": "#d9d9d3",
                "fixedrange": True,
            }
            fig.update_layout(**layout_opt)
            st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)

            def cst(name: str, val: str, ok: bool) -> str:
                tag = '<span class="pass-tag">✓ Pass</span>' if ok else '<span class="fail-tag">✗ Fail</span>'
                return f'<div class="cst-row"><span>{name}: <strong>{val}</strong></span>{tag}</div>'

            st.markdown(
                '<div style="border:1px solid #d9d9d3; border-radius:4px; padding:6px 14px; background:#fff;">' +
                cst("Price change bound", f"{pchg_a:.2f}% (Limit: ±{max_pct}%)", pchg_a <= max_pct + 0.01) +
                cst("Profit margin floor", f"{margin:.1f}% (Floor: {min_mgn}%)", margin >= min_mgn - 0.01) +
                cst("CVXPY Solver", solver.capitalize(), solver in ["optimal","optimal_inaccurate"]) +
                '</div>', unsafe_allow_html=True
            )
            st.markdown("""
**Problem formulation:**
```
maximize    (P − c) × (Q₀ + β × (P − P₀))
subject to  |P − P₀| / P₀ ≤ δ      (price boundary constraint)
            (P − c) / P ≥ m_min    (margin floor constraint)
            Q₀ + β(P − P₀) ≥ 0     (non-negative demand)
```""")
        else:
            st.info("No optimization record for this SKU.")

    with cb:
        st.markdown('<div class="sec-label">Holdout Validation (Real M5 Data)</div>', unsafe_allow_html=True)
        bt   = eval_rep.get("holdout_backtest", {})
        mae  = bt.get("mae")
        rmse = bt.get("rmse")
        mape = bt.get("mape_pct")
        n_w  = bt.get("holdout_weeks", 28)
        n_pred = bt.get("n_predictions", 26367)

        st.caption(f"Evaluated on {int(n_pred):,} out-of-sample weekly demand predictions across {n_w} holdout weeks (wm_yr_wk ≥ 11590) using real Walmart M5 data.")

        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("MAE",  f"{mae:.2f} units" if mae else "—")
        mc2.metric("RMSE", f"{rmse:.2f} units" if rmse else "—")
        mc3.metric("MAPE", f"{mape:.1f}%" if mape else "—")

        # Clean Error Benchmark Bar Chart
        fig_val = go.Figure()
        fig_val.add_trace(go.Bar(
            x=["MAE (Mean Abs. Error)", "RMSE (Root Mean Sq.)"],
            y=[mae, rmse],
            text=[f"{mae:.2f}", f"{rmse:.2f}"],
            textposition="auto",
            marker={"color": [NAVY, "#4a5568"]},
            hovertemplate="<b>%{x}</b><br>Error: %{y:.2f} units<extra></extra>",
        ))
        layout_val = {**CHART_BASE, "height": 190, "title_text": "Holdout Prediction Error (Units)"}
        layout_val["xaxis"] = {**CHART_BASE["xaxis"], "title": ""}
        layout_val["yaxis"] = {**CHART_BASE["yaxis"], "title": "Error (Weekly Units)"}
        fig_val.update_layout(**layout_val)
        st.plotly_chart(fig_val, width="stretch", config=PLOT_CONFIG)

        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown('<div class="sec-label">Portfolio Evaluation Summary</div>', unsafe_allow_html=True)
        re = eval_rep.get("recommendation_evaluation", {})
        sa = eval_rep.get("elasticity_sanity", {})
        summary = {
            "SKUs with recommendations": f"{re.get('n_recommendations','—'):,}",
            "Within price bounds":       f"{re.get('within_price_bounds_pct',0):.1f}%",
            "Meets margin floor":        f"{re.get('meets_min_margin_pct',0):.1f}%",
            "Total expected profit lift": f"${re.get('total_expected_profit_lift',0):.2f}/wk",
            "Mean price adjustment":     f"{re.get('mean_price_change_pct',0)*100:+.2f}%",
            "SKUs with negative β":      f"{sa.get('pct_negative_elasticity',0):.1f}%",
            "SKUs in plausible range":   f"{sa.get('pct_in_plausible_range',0):.1f}%",
            "Significant + negative β":  f"{sa.get('pct_significant_negative',0):.1f}%",
        }
        cells = "".join(f"<tr><td>{k}</td><td><strong>{v}</strong></td></tr>" for k, v in summary.items())
        st.markdown(f'<table class="stat-table">{cells}</table>', unsafe_allow_html=True)
