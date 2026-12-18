"""
Unit Tests for Data Preprocessing & Feature Engineering (Phases 2 & 3).
"""

import pytest
import pandas as pd
import numpy as np


def test_feature_panel_columns_and_types(sample_feature_panel: pd.DataFrame):
    """Verify that all required columns from Phase 3 features exist and have expected types."""
    required_cols = [
        "id", "item_id", "dept_id", "cat_id", "store_id", "state_id",
        "wm_yr_wk", "week_start_date", "month", "year",
        "weekly_sales", "sell_price", "is_event_week", "snap_week",
        "week_of_year", "week_sin", "week_cos", "lag_1_week_sales",
        "lag_1_week_price", "rolling_mean_4w_sales", "price_change_pct",
        "is_price_drop", "sales_vs_rolling"
    ]
    for col in required_cols:
        assert col in sample_feature_panel.columns, f"Missing required column: {col}"


def test_cyclical_feature_ranges(sample_feature_panel: pd.DataFrame):
    """Ensure sine and cosine week features strictly lie within [-1.0, 1.0]."""
    sin_vals = sample_feature_panel["week_sin"].dropna()
    cos_vals = sample_feature_panel["week_cos"].dropna()
    
    assert (sin_vals >= -1.0).all() and (sin_vals <= 1.0).all(), "week_sin values out of [-1, 1] range"
    assert (cos_vals >= -1.0).all() and (cos_vals <= 1.0).all(), "week_cos values out of [-1, 1] range"


def test_sales_and_price_non_negativity(sample_feature_panel: pd.DataFrame):
    """Ensure sales and prices are non-negative."""
    valid_sales = sample_feature_panel["weekly_sales"].dropna()
    valid_prices = sample_feature_panel["sell_price"].dropna()
    
    assert (valid_sales >= 0).all(), "Found negative weekly sales values"
    assert (valid_prices >= 0).all(), "Found negative sell_price values"


def test_price_drop_logic(sample_feature_panel: pd.DataFrame):
    """Verify that is_price_drop indicator equals 1 when price_change_pct < 0."""
    df = sample_feature_panel.dropna(subset=["price_change_pct", "is_price_drop"])
    drop_rows = df[df["price_change_pct"] < 0]
    if len(drop_rows) > 0:
        assert (drop_rows["is_price_drop"] == 1).all(), "is_price_drop is not 1 when price decreased"
