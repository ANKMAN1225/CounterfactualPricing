"""
Phase 2 — Preprocess M5 data into a weekly panel.

Reads ONLY from data/raw/
Writes ONLY to data/processed/

What this script does:
  1. Reshape wide daily sales (d_1, d_2, ...) into long format
  2. Sum daily sales into weekly totals per product-store
  3. Join weekly prices and calendar information

Run from project root (after explore_data.py):
    python data_processing/preprocess_data.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

# --- paths ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "phase2_preprocessing"

SALES_FILE = "sales_train_validation.csv"
CALENDAR_FILE = "calendar.csv"
PRICES_FILE = "sell_prices.csv"

OUTPUT_PANEL = "weekly_panel.csv"
OUTPUT_REPORT = "preprocessing_report.json"

ID_COLUMNS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
SALES_CHUNK_ROWS = 300
DAY_PREFIX = "d_"


def day_columns(columns) -> list[str]:
    """Return column names like d_1, d_2, ... from the sales file."""
    return [col for col in columns if col.startswith(DAY_PREFIX)]


def load_calendar() -> pd.DataFrame:
    """Load calendar and keep columns needed for joins."""
    calendar = pd.read_csv(RAW_DIR / CALENDAR_FILE, parse_dates=["date"])
    calendar["is_event"] = (
        calendar["event_name_1"].notna() | calendar["event_name_2"].notna()
    ).astype(int)
    return calendar


def build_day_to_week_map(calendar: pd.DataFrame) -> pd.Series:
    """Map each day column name (d_1) to Walmart week id (wm_yr_wk)."""
    return calendar.set_index("d")["wm_yr_wk"]


def build_week_calendar(calendar: pd.DataFrame) -> pd.DataFrame:
    """
    One row per week with calendar features used later in modeling.

    We aggregate day-level calendar rows to week-level.
    """
    week_calendar = (
        calendar.groupby("wm_yr_wk", as_index=False)
        .agg(
            week_start_date=("date", "min"),
            month=("month", "first"),
            year=("year", "first"),
            is_event_week=("is_event", "max"),
            snap_ca_week=("snap_CA", "max"),
            snap_tx_week=("snap_TX", "max"),
            snap_wi_week=("snap_WI", "max"),
        )
    )
    return week_calendar


def melt_chunk_to_daily(chunk: pd.DataFrame, day_to_week: pd.Series) -> pd.DataFrame:
    """
    Convert one wide chunk into daily rows with a week id attached.

    Input shape (wide):  one row per product-store, many d_* columns
    Output shape (long): one row per product-store per day
    """
    days = day_columns(chunk.columns)

    daily = chunk.melt(
        id_vars=ID_COLUMNS,
        value_vars=days,
        var_name="d",
        value_name="daily_sales",
    )

    daily["wm_yr_wk"] = daily["d"].map(day_to_week)
    daily = daily.dropna(subset=["wm_yr_wk"])
    daily["daily_sales"] = pd.to_numeric(daily["daily_sales"], errors="coerce").fillna(0)
    return daily


def aggregate_chunk_to_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    """Sum daily sales into weekly_sales for each product-store-week."""
    weekly = (
        daily.groupby(ID_COLUMNS + ["wm_yr_wk"], as_index=False)["daily_sales"]
        .sum()
        .rename(columns={"daily_sales": "weekly_sales"})
    )
    return weekly


def combine_weekly_chunks(chunks: list[pd.DataFrame]) -> pd.DataFrame:
    """
    Merge partial weekly sums from all chunks.

    The same product-store-week can appear in theory across chunks only once,
    but we sum again to stay safe.
    """
    combined = pd.concat(chunks, ignore_index=True)
    panel = (
        combined.groupby(ID_COLUMNS + ["wm_yr_wk"], as_index=False)["weekly_sales"]
        .sum()
    )
    return panel


def load_prices() -> pd.DataFrame:
    """Load weekly prices (already weekly in M5)."""
    prices = pd.read_csv(RAW_DIR / PRICES_FILE)
    prices["sell_price"] = pd.to_numeric(prices["sell_price"], errors="coerce")
    return prices


def add_state_snap(panel: pd.DataFrame, week_calendar: pd.DataFrame) -> pd.DataFrame:
    """
    Pick the correct SNAP flag based on store state (CA, TX, WI).
    """
    panel = panel.merge(week_calendar, on="wm_yr_wk", how="left")

    panel["snap_week"] = 0
    panel.loc[panel["state_id"] == "CA", "snap_week"] = panel["snap_ca_week"]
    panel.loc[panel["state_id"] == "TX", "snap_week"] = panel["snap_tx_week"]
    panel.loc[panel["state_id"] == "WI", "snap_week"] = panel["snap_wi_week"]

    return panel


def build_weekly_panel() -> pd.DataFrame:
    """Full Phase 2 pipeline."""
    calendar = load_calendar()
    day_to_week = build_day_to_week_map(calendar)
    week_calendar = build_week_calendar(calendar)

    weekly_chunks: list[pd.DataFrame] = []

    reader = pd.read_csv(RAW_DIR / SALES_FILE, chunksize=SALES_CHUNK_ROWS)
    for chunk in reader:
        daily = melt_chunk_to_daily(chunk, day_to_week)
        weekly_chunk = aggregate_chunk_to_weekly(daily)
        weekly_chunks.append(weekly_chunk)

    panel = combine_weekly_chunks(weekly_chunks)

    prices = load_prices()
    panel = panel.merge(
        prices,
        on=["store_id", "item_id", "wm_yr_wk"],
        how="left",
    )

    panel = add_state_snap(panel, week_calendar)

    # Order columns for readability
    column_order = ID_COLUMNS + [
        "wm_yr_wk",
        "week_start_date",
        "month",
        "year",
        "weekly_sales",
        "sell_price",
        "is_event_week",
        "snap_week",
    ]
    panel = panel[column_order].sort_values(
        ["store_id", "item_id", "wm_yr_wk"]
    ).reset_index(drop=True)

    return panel


def build_report(panel: pd.DataFrame) -> dict:
    """Small JSON summary so you can quickly verify preprocessing."""
    missing_price_rows = int(panel["sell_price"].isna().sum())
    return {
        "phase": "2_preprocessing",
        "input_files": [
            f"data/raw/{SALES_FILE}",
            f"data/raw/{CALENDAR_FILE}",
            f"data/raw/{PRICES_FILE}",
        ],
        "output_file": f"data/processed/{OUTPUT_PANEL}",
        "rows": int(len(panel)),
        "columns": list(panel.columns),
        "unique_products": int(panel["item_id"].nunique()),
        "unique_stores": int(panel["store_id"].nunique()),
        "unique_weeks": int(panel["wm_yr_wk"].nunique()),
        "date_start": str(panel["week_start_date"].min().date()),
        "date_end": str(panel["week_start_date"].max().date()),
        "rows_missing_price": missing_price_rows,
        "rows_missing_price_pct": round(100 * missing_price_rows / len(panel), 2),
        "total_weekly_units": int(panel["weekly_sales"].sum()),
    }


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("Phase 2: building weekly panel from raw M5 files...")
    print("Reading from:", RAW_DIR)
    print("Writing to:", PROCESSED_DIR)

    panel = build_weekly_panel()

    panel_path = PROCESSED_DIR / OUTPUT_PANEL
    report_path = PROCESSED_DIR / OUTPUT_REPORT

    panel.to_csv(panel_path, index=False)

    report = build_report(panel)
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print("Done. Raw data was NOT modified.")
    print("Saved:", panel_path)
    print("Saved:", report_path)
    print("Rows:", len(panel))


if __name__ == "__main__":
    main()
