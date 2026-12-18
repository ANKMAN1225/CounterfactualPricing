"""
Unit Tests for Streamlit Dashboard Apps (Phases 9 & 10).

Canonical UI: dashboardClaude/app.py
"""

import json
from pathlib import Path

import pandas as pd

from causal_analysis.price_optimization import optimize_price


DASHBOARD_REQUIRED_REC_COLS = {
    "product_store_id",
    "item_id",
    "cat_id",
    "store_id",
    "current_price",
    "current_sales",
    "recommended_price",
    "price_change_pct",
    "elasticity_estimate",
    "expected_profit_lift",
    "expected_revenue_lift",
    "assumed_unit_cost",
    "price_lower_bound",
    "price_upper_bound",
    "predicted_demand_at_recommended_price",
}

DASHBOARD_REQUIRED_FILES = [
    Path("dashboardClaude") / "app.py",
    Path("data") / "processed" / "phase5_doubleml" / "sku_elasticity_sample.csv",
    Path("data") / "processed" / "phase5_doubleml" / "category_elasticity.csv",
    Path("data") / "processed" / "phase5_doubleml" / "department_elasticity.csv",
    Path("data") / "processed" / "phase6_counterfactual" / "counterfactual_demand_curves.csv",
    Path("data") / "processed" / "phase7_optimization" / "price_recommendations.csv",
    Path("data") / "processed" / "phase8_evaluation" / "evaluation_report.json",
]


def test_canonical_dashboard_app_exists(project_root_dir: Path):
    app = project_root_dir / "dashboardClaude" / "app.py"
    assert app.exists(), "Canonical dashboard is dashboardClaude/app.py"


def test_dashboard_processed_data_files_exist(project_root_dir: Path):
    """Verify dashboard UI assets when pipeline outputs are present."""
    p7 = project_root_dir / "data" / "processed" / "phase7_optimization" / "price_recommendations.csv"
    p8 = project_root_dir / "data" / "processed" / "phase8_evaluation" / "evaluation_report.json"

    if p7.exists():
        df_recs = pd.read_csv(p7)
        assert not df_recs.empty, "price_recommendations.csv should not be empty"
        missing = DASHBOARD_REQUIRED_REC_COLS - set(df_recs.columns)
        assert not missing, f"price_recommendations.csv missing columns: {missing}"

    if p8.exists():
        with open(p8, encoding="utf-8") as f:
            report = json.load(f)
        assert "phase" in report or "holdout_backtest" in report
        hold = report.get("holdout_backtest", {})
        if hold.get("n_predictions"):
            assert "mae" in hold and "rmse" in hold


def test_dashboard_required_files_when_pipeline_complete(project_root_dir: Path):
    recs = project_root_dir / "data" / "processed" / "phase7_optimization" / "price_recommendations.csv"
    if not recs.exists():
        return
    for rel in DASHBOARD_REQUIRED_FILES:
        path = project_root_dir / rel
        assert path.exists(), f"Dashboard requires {rel}"


def test_dashboard_metric_formatters():
    current_p = 10.00
    rec_p = 11.50
    pct_chg = (rec_p - current_p) / current_p * 100
    assert f"{pct_chg:+.1f}%" == "+15.0%"


def test_live_optimize_respects_tighter_price_cap():
    """Sidebar max-price-change must keep the live recommendation in bounds."""
    current_price = 10.00
    tight = 0.05
    result = optimize_price(
        current_price=current_price,
        current_sales=50.0,
        elasticity=-1.5,
        max_price_change_pct=tight,
        assumed_margin=0.30,
        objective="profit",
    )
    rec = result["recommended_price"]
    assert current_price * (1.0 - tight) - 1e-6 <= rec <= current_price * (1.0 + tight) + 1e-6
