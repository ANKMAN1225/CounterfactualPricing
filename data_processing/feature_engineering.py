"""
Phase 3 — Add modeling features to the weekly panel.

Reads from data/processed/phase2_preprocessing/weekly_panel.csv  (created in Phase 2)
Writes to data/processed/phase3_features/weekly_panel_features.csv

Run from project root (after preprocess_data.py):
    python data_processing/feature_engineering.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# --- paths ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "phase2_preprocessing"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "phase3_features"

INPUT_PANEL = "weekly_panel.csv"
OUTPUT_PANEL = "weekly_panel_features.csv"
OUTPUT_REPORT = "feature_engineering_report.json"

# How many past weeks to use for rolling averages
ROLLING_WINDOW_WEEKS = 4


def load_weekly_panel() -> pd.DataFrame:
    """Load Phase 2 output."""
    path = INPUT_DIR / INPUT_PANEL
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run preprocess_data.py first."
        )

    panel = pd.read_csv(path, parse_dates=["week_start_date"])
    panel["sell_price"] = pd.to_numeric(panel["sell_price"], errors="coerce")
    panel["weekly_sales"] = pd.to_numeric(panel["weekly_sales"], errors="coerce")
    return panel


def add_time_features(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Basic calendar features derived from week_start_date.

    Cyclical encoding helps models understand seasonality without
    treating December and January as far apart numbers.
    """
    panel = panel.copy()
    panel["week_of_year"] = panel["week_start_date"].dt.isocalendar().week.astype(int)

    # sin/cos encoding: week 52 is close to week 1
    panel["week_sin"] = np.sin(2 * np.pi * panel["week_of_year"] / 52)
    panel["week_cos"] = np.cos(2 * np.pi * panel["week_of_year"] / 52)

    return panel


def add_lag_features(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Lag features = previous weeks for the same product-store.

    Important: group by store_id + item_id so lags do not mix products.
    """
    panel = panel.sort_values(["store_id", "item_id", "wm_yr_wk"]).copy()

    group = panel.groupby(["store_id", "item_id"], group_keys=False)

    panel["lag_1_week_sales"] = group["weekly_sales"].shift(1)
    panel["lag_1_week_price"] = group["sell_price"].shift(1)

    return panel


def add_rolling_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Rolling mean of sales over the last N weeks (excluding current week)."""
    panel = panel.sort_values(["store_id", "item_id", "wm_yr_wk"]).copy()
    group = panel.groupby(["store_id", "item_id"], group_keys=False)

    panel["rolling_mean_4w_sales"] = (
        group["weekly_sales"]
        .shift(1)
        .rolling(window=ROLLING_WINDOW_WEEKS, min_periods=1)
        .mean()
    )

    return panel


def add_price_features(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Price-change features (useful confounders / promotion proxies).

    price_change_pct: percent change vs previous week
    is_price_drop: simple promotion proxy (price decreased)
    """
    panel = panel.copy()

    panel["price_change_pct"] = (
        (panel["sell_price"] - panel["lag_1_week_price"]) / panel["lag_1_week_price"]
    )

    panel["is_price_drop"] = (panel["sell_price"] < panel["lag_1_week_price"]).astype(int)

    # Replace infinite values when previous price was 0
    panel["price_change_pct"] = panel["price_change_pct"].replace(
        [np.inf, -np.inf], np.nan
    )

    return panel


def add_demand_trend_feature(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Compare current sales to rolling average.

    Values > 1 mean demand is above recent average.
    """
    panel = panel.copy()
    panel["sales_vs_rolling"] = panel["weekly_sales"] / panel["rolling_mean_4w_sales"]
    panel["sales_vs_rolling"] = panel["sales_vs_rolling"].replace(
        [np.inf, -np.inf], np.nan
    )
    return panel


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Run all Phase 3 feature steps in order."""
    panel = add_time_features(panel)
    panel = add_lag_features(panel)
    panel = add_rolling_features(panel)
    panel = add_price_features(panel)
    panel = add_demand_trend_feature(panel)
    return panel


def build_report(panel: pd.DataFrame) -> dict:
    """Summary of created features for quick checking."""
    feature_cols = [
        "week_of_year",
        "week_sin",
        "week_cos",
        "lag_1_week_sales",
        "lag_1_week_price",
        "rolling_mean_4w_sales",
        "price_change_pct",
        "is_price_drop",
        "sales_vs_rolling",
    ]

    missing = panel[feature_cols].isna().mean().round(4).to_dict()

    return {
        "phase": "3_feature_engineering",
        "input_file": f"data/processed/phase2_preprocessing/{INPUT_PANEL}",
        "output_file": f"data/processed/phase3_features/{OUTPUT_PANEL}",
        "rows": int(len(panel)),
        "columns": list(panel.columns),
        "new_feature_columns": feature_cols,
        "missing_rate_by_feature": missing,
        "notes": {
            "is_event_week": "Already from Phase 2 (1 if any event day in week).",
            "snap_week": "Already from Phase 2 (state-specific SNAP week flag).",
            "is_price_drop": "Promotion proxy: price lower than previous week.",
        },
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Phase 3: adding features to weekly panel...")
    print("Reading from:", INPUT_DIR / INPUT_PANEL)

    panel = load_weekly_panel()
    featured = build_features(panel)

    output_path = OUTPUT_DIR / OUTPUT_PANEL
    report_path = OUTPUT_DIR / OUTPUT_REPORT

    featured.to_csv(output_path, index=False)

    report = build_report(featured)
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print("Done. Raw data was NOT modified.")
    print("Saved:", output_path)
    print("Saved:", report_path)
    print("Rows:", len(featured))


if __name__ == "__main__":
    main()
