"""
Phase 1 — Explore the M5 dataset.
Reads ONLY from data/raw/
Writes ONLY to data/processed/
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "phase1_eda"
FIGURES_DIR = PROCESSED_DIR / "figures"

REQUIRED_RAW_FILES = (
    "calendar.csv",
    "sell_prices.csv",
    "sales_train_validation.csv",
    "sales_train_evaluation.csv",
    "sample_submission.csv",
)

SALES_ID_COLUMNS = ("id", "item_id", "dept_id", "cat_id", "store_id", "state_id")
SALES_CHUNK_ROWS = 500
DAY_PREFIX = "d_"


def check_raw_files() -> list[str]:
    return [name for name in REQUIRED_RAW_FILES if not (RAW_DIR / name).is_file()]


def day_columns(columns) -> list[str]:
    return [c for c in columns if c.startswith(DAY_PREFIX)]


def load_calendar() -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / "calendar.csv", parse_dates=["date"])


def load_sales_metadata() -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / "sales_train_evaluation.csv", usecols=list(SALES_ID_COLUMNS))


def iter_sales_chunks():
    return pd.read_csv(RAW_DIR / "sales_train_evaluation.csv", chunksize=SALES_CHUNK_ROWS)


def summarize_calendar(calendar: pd.DataFrame) -> dict:
    events = calendar["event_name_1"].notna() | calendar["event_name_2"].notna()
    return {
        "row_count": len(calendar),
        "date_start": str(calendar["date"].min().date()),
        "date_end": str(calendar["date"].max().date()),
        "unique_weeks": int(calendar["wm_yr_wk"].nunique()),
        "event_days": int(events.sum()),
    }


def summarize_sales_metadata(metadata: pd.DataFrame) -> dict:
    return {
        "series_count": len(metadata),
        "unique_items": int(metadata["item_id"].nunique()),
        "unique_stores": int(metadata["store_id"].nunique()),
        "categories": metadata["cat_id"].value_counts().astype(int).to_dict(),
    }


def summarize_sales_volumes() -> dict:
    total_units = 0
    series_count = 0
    max_daily = 0

    for chunk in iter_sales_chunks():
        days = day_columns(chunk.columns)
        values = chunk[days].to_numpy()
        row_totals = values.sum(axis=1)
        total_units += int(row_totals.sum())
        series_count += len(chunk)
        max_daily = max(max_daily, int(values.max()))

    return {
        "series_count": series_count,
        "total_units_sold": total_units,
        "max_single_day_units": max_daily,
        "avg_units_per_series": round(total_units / series_count, 2),
    }


def summarize_prices() -> dict:
    row_count = 0
    min_p, max_p, total = float("inf"), float("-inf"), 0.0

    for chunk in pd.read_csv(RAW_DIR / "sell_prices.csv", chunksize=250_000):
        prices = chunk["sell_price"]
        row_count += len(chunk)
        min_p = min(min_p, float(prices.min()))
        max_p = max(max_p, float(prices.max()))
        total += float(prices.sum())

    return {
        "row_count": row_count,
        "min_price": round(min_p, 4),
        "max_price": round(max_p, 4),
        "mean_price": round(total / row_count, 4),
    }


def category_sales_table(metadata: pd.DataFrame) -> pd.DataFrame:
    cat_by_id = metadata.set_index("id")["cat_id"].to_dict()
    totals: dict[str, int] = {}

    for chunk in iter_sales_chunks():
        days = day_columns(chunk.columns)
        chunk = chunk.copy()
        chunk["total_units"] = chunk[days].sum(axis=1)
        chunk["cat_id"] = chunk["id"].map(cat_by_id)
        for cat, val in chunk.groupby("cat_id")["total_units"].sum().items():
            totals[cat] = totals.get(cat, 0) + int(val)

    return (
        pd.DataFrame({"cat_id": list(totals), "total_units": list(totals.values())})
        .sort_values("total_units", ascending=False)
        .reset_index(drop=True)
    )


def save_plots(calendar: pd.DataFrame, category_sales: pd.DataFrame) -> list[str]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    saved = []

    fig, ax = plt.subplots(figsize=(8, 4))
    calendar.groupby("month")["date"].count().sort_index().plot(kind="bar", ax=ax)
    ax.set_title("Days per month (M5 calendar)")
    ax.set_xlabel("Month")
    fig.tight_layout()
    p1 = FIGURES_DIR / "calendar_days_by_month.png"
    fig.savefig(p1, dpi=120)
    plt.close(fig)
    saved.append(p1.name)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(category_sales["cat_id"], category_sales["total_units"])
    ax.set_title("Total units sold by category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Units")
    fig.tight_layout()
    p2 = FIGURES_DIR / "sales_total_by_category.png"
    fig.savefig(p2, dpi=120)
    plt.close(fig)
    saved.append(p2.name)

    return saved


def main() -> None:
    missing = check_raw_files()
    if missing:
        print("Missing files in data/raw/:", ", ".join(missing))
        print("Run: python data_processing/download_data.py")
        return

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    calendar = load_calendar()
    metadata = load_sales_metadata()

    report = {
        "data_source": "Walmart M5 (Kaggle) — read-only from data/raw/",
        "calendar": summarize_calendar(calendar),
        "sales_metadata": summarize_sales_metadata(metadata),
        "sales_volumes": summarize_sales_volumes(),
        "prices": summarize_prices(),
    }

    category_sales = category_sales_table(metadata)
    report["figures"] = save_plots(calendar, category_sales)

    report_path = PROCESSED_DIR / "eda_report.json"
    summary_path = PROCESSED_DIR / "category_sales_summary.csv"

    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    category_sales.to_csv(summary_path, index=False)

    
    print("Outputs:")
    print(" ", report_path)
    print(" ", summary_path)
    for name in report["figures"]:
        print(" ", FIGURES_DIR / name)


if __name__ == "__main__":
    main()
