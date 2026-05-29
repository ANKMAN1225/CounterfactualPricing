"""
Phase 4 — Instrument Validation (Causal Assumption Checks).

Reads from data/processed/phase3_features/weekly_panel_features.csv  (created in Phase 3)
Writes to data/processed/phase4_validation/instrument_validation_report.json
Writes to data/processed/phase4_validation/usable_products.csv
Writes plots to data/processed/phase4_validation/figures/

Run from project root (after feature_engineering.py):
    python causal_analysis/instrument_validation.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # headless backend — no GUI window needed
import matplotlib.pyplot as plt  # noqa: E402

# --- paths ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "phase3_features"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "phase4_validation"
FIGURES_DIR = OUTPUT_DIR / "figures"

INPUT_PANEL = "weekly_panel_features.csv"
OUTPUT_REPORT = "instrument_validation_report.json"
OUTPUT_USABLE = "usable_products.csv"

# --- filter thresholds ---
# A product-store must meet ALL of these to be considered "usable" for DoubleML
MIN_UNIQUE_PRICES = 3       # at least 3 distinct price levels
MIN_WEEKS_WITH_PRICE = 10   # at least 10 weeks of observed price
MIN_PRICE_CV = 0.01         # coefficient of variation >= 1%

# --- confounders to check correlation with price ---
CONFOUNDER_COLS = [
    "is_event_week",
    "snap_week",
    "month",
    "year",
    "week_sin",
    "week_cos",
    "lag_1_week_sales",
    "lag_1_week_price",
    "rolling_mean_4w_sales",
    "price_change_pct",
    "is_price_drop",
    "sales_vs_rolling",
]

# --- features used in first-stage regression ---
# Deliberately excludes lag_1_week_price (too correlated with treatment)
# and price_change_pct / is_price_drop (derived from treatment)
FIRST_STAGE_FEATURES = [
    "is_event_week",
    "snap_week",
    "month",
    "year",
    "week_sin",
    "week_cos",
    "lag_1_week_sales",
    "rolling_mean_4w_sales",
]

# Max rows for the OLS regression (sampling for speed)
FIRST_STAGE_MAX_ROWS = 500_000


# ---------------------------------------------------------------------------
# Step 1: Load data
# ---------------------------------------------------------------------------

def load_panel() -> pd.DataFrame:
    """
    Load the Phase 3 weekly panel with features.

    Reads weekly_panel_features.csv and coerces sell_price / weekly_sales
    to numeric (invalid values become NaN instead of crashing).
    """
    path = INPUT_DIR / INPUT_PANEL
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run feature_engineering.py first."
        )

    panel = pd.read_csv(path, parse_dates=["week_start_date"])
    panel["sell_price"] = pd.to_numeric(panel["sell_price"], errors="coerce")
    panel["weekly_sales"] = pd.to_numeric(panel["weekly_sales"], errors="coerce")
    return panel


# ---------------------------------------------------------------------------
# Step 2: Price variation per product-store
# ---------------------------------------------------------------------------

def compute_price_variation(panel: pd.DataFrame) -> pd.DataFrame:
    """
    For each product-store pair, measure how much the price varies over time.

    Computed metrics per product-store:
      - n_weeks:          number of weeks with a non-null price
      - n_unique_prices:  count of distinct price levels
      - price_mean/std/min/max: basic price statistics
      - price_cv:         coefficient of variation (std / mean)
      - price_range:      max price − min price
      - price_range_pct:  range as a percentage of mean price
      - n_price_changes:  number of week-to-week price changes
      - total_sales:      total weekly_sales across all weeks (context)
      - cat_id, dept_id:  kept for category-level summaries later

    Only rows with a non-null sell_price are used.
    """
    priced = panel.dropna(subset=["sell_price"]).copy()

    # --- aggregate statistics per product-store ---
    group = priced.groupby(["store_id", "item_id"])

    variation = group.agg(
        n_weeks=("sell_price", "count"),
        n_unique_prices=("sell_price", "nunique"),
        price_mean=("sell_price", "mean"),
        price_std=("sell_price", "std"),
        price_min=("sell_price", "min"),
        price_max=("sell_price", "max"),
        total_sales=("weekly_sales", "sum"),
        cat_id=("cat_id", "first"),
        dept_id=("dept_id", "first"),
    ).reset_index()

    # Coefficient of variation (std / mean)
    variation["price_cv"] = variation["price_std"] / variation["price_mean"]
    variation["price_cv"] = variation["price_cv"].fillna(0.0)

    # Price range in dollars and as a percentage of mean
    variation["price_range"] = variation["price_max"] - variation["price_min"]
    variation["price_range_pct"] = (
        variation["price_range"] / variation["price_mean"]
    )
    variation["price_range_pct"] = variation["price_range_pct"].fillna(0.0)

    # --- count week-to-week price changes ---
    priced_sorted = priced.sort_values(["store_id", "item_id", "wm_yr_wk"])
    price_diff = (
        priced_sorted
        .groupby(["store_id", "item_id"])["sell_price"]
        .diff()
    )
    # First row in each group has NaN diff → treat as "no change"
    priced_sorted["price_changed"] = (
        price_diff.notna() & price_diff.ne(0)
    ).astype(int)

    n_changes = (
        priced_sorted
        .groupby(["store_id", "item_id"])["price_changed"]
        .sum()
        .reset_index()
        .rename(columns={"price_changed": "n_price_changes"})
    )

    variation = variation.merge(n_changes, on=["store_id", "item_id"], how="left")
    variation["n_price_changes"] = variation["n_price_changes"].fillna(0).astype(int)

    return variation


# ---------------------------------------------------------------------------
# Step 3: Filter usable product-stores
# ---------------------------------------------------------------------------

def filter_usable_products(variation: pd.DataFrame) -> pd.DataFrame:
    """
    Flag product-stores that have enough price variation for causal estimation.

    A product-store is "usable" if ALL of these hold:
      1. n_unique_prices  >= MIN_UNIQUE_PRICES  (at least 3 distinct prices)
      2. n_weeks          >= MIN_WEEKS_WITH_PRICE (at least 10 weeks of data)
      3. price_cv         >= MIN_PRICE_CV         (CV >= 1%)

    Adds an 'is_usable' boolean column.
    """
    variation = variation.copy()
    variation["is_usable"] = (
        (variation["n_unique_prices"] >= MIN_UNIQUE_PRICES)
        & (variation["n_weeks"] >= MIN_WEEKS_WITH_PRICE)
        & (variation["price_cv"] >= MIN_PRICE_CV)
    )
    return variation


# ---------------------------------------------------------------------------
# Step 4: Overlap / common support check
# ---------------------------------------------------------------------------

def check_overlap(panel: pd.DataFrame) -> dict:
    """
    Check that price varies within confounder groups (overlap assumption).

    For each binary confounder (event week, SNAP week), split the data into
    group=0 and group=1, then compare price mean/std/range. If the price
    ranges of the two groups intersect, overlap is OK.

    Also checks seasonal overlap: first half (Jan–Jun) vs second half (Jul–Dec).
    """
    priced = panel.dropna(subset=["sell_price"])
    results: dict = {}

    # --- Binary confounder splits ---
    for col in ["is_event_week", "snap_week"]:
        if col not in priced.columns:
            continue

        group_0 = priced.loc[priced[col] == 0, "sell_price"]
        group_1 = priced.loc[priced[col] == 1, "sell_price"]

        mean_0 = round(float(group_0.mean()), 4) if len(group_0) > 0 else None
        mean_1 = round(float(group_1.mean()), 4) if len(group_1) > 0 else None
        std_0 = round(float(group_0.std()), 4) if len(group_0) > 0 else None
        std_1 = round(float(group_1.std()), 4) if len(group_1) > 0 else None
        min_0 = float(group_0.min()) if len(group_0) > 0 else None
        min_1 = float(group_1.min()) if len(group_1) > 0 else None
        max_0 = float(group_0.max()) if len(group_0) > 0 else None
        max_1 = float(group_1.max()) if len(group_1) > 0 else None

        # Overlap exists if price ranges intersect
        if min_0 is not None and min_1 is not None:
            overlap_ok = bool((min_0 <= max_1) and (min_1 <= max_0))
        else:
            overlap_ok = False

        results[col] = {
            f"{col}=0_count": int(len(group_0)),
            f"{col}=0_mean_price": mean_0,
            f"{col}=0_std_price": std_0,
            f"{col}=1_count": int(len(group_1)),
            f"{col}=1_mean_price": mean_1,
            f"{col}=1_std_price": std_1,
            "overlap_ok": overlap_ok,
        }

    # --- Seasonal split: H1 (Jan-Jun) vs H2 (Jul-Dec) ---
    priced_m = priced.dropna(subset=["month"])
    h1 = priced_m.loc[priced_m["month"] <= 6, "sell_price"]
    h2 = priced_m.loc[priced_m["month"] > 6, "sell_price"]

    results["season_half"] = {
        "h1_count": int(len(h1)),
        "h1_mean_price": round(float(h1.mean()), 4) if len(h1) > 0 else None,
        "h1_std_price": round(float(h1.std()), 4) if len(h1) > 0 else None,
        "h2_count": int(len(h2)),
        "h2_mean_price": round(float(h2.mean()), 4) if len(h2) > 0 else None,
        "h2_std_price": round(float(h2.std()), 4) if len(h2) > 0 else None,
        "overlap_ok": bool(
            len(h1) > 0 and len(h2) > 0
            and float(h1.min()) <= float(h2.max())
            and float(h2.min()) <= float(h1.max())
        ),
    }

    return results


# ---------------------------------------------------------------------------
# Step 5: Confounder-treatment correlations
# ---------------------------------------------------------------------------

def compute_confounder_correlations(panel: pd.DataFrame) -> dict:
    """
    Compute Pearson correlation between each confounder and sell_price.

    High correlation (|r| > 0.5) between a confounder and treatment is a
    warning sign — it means the confounder and price move together tightly,
    making it harder to separate their effects.

    lag_1_week_price is expected to be very high (prices are sticky).
    """
    priced = panel.dropna(subset=["sell_price"])
    correlations: dict = {}

    for col in CONFOUNDER_COLS:
        if col not in priced.columns:
            continue
        valid = priced[["sell_price", col]].dropna()
        if len(valid) < 10:
            correlations[col] = None
            continue
        corr = float(valid["sell_price"].corr(valid[col]))
        correlations[col] = round(corr, 6)

    return correlations


# ---------------------------------------------------------------------------
# Step 6: First-stage regression (price ~ confounders)
# ---------------------------------------------------------------------------

def compute_first_stage_r_squared(panel: pd.DataFrame) -> dict:
    """
    Regress sell_price on confounders using OLS to measure first-stage R².

    This checks: "How much of price variation is explained by confounders?"
    Uses numpy least-squares (no sklearn dependency required).
    Samples if dataset is too large for speed.

    Ideal R²:
      0.3 – 0.9 → confounders explain a lot but not everything (good)
      < 0.1     → confounders don't explain price (might be missing controls)
      > 0.95    → almost no independent price variation left (bad for DoubleML)
    """
    priced = panel.dropna(subset=["sell_price"])
    available_cols = [c for c in FIRST_STAGE_FEATURES if c in priced.columns]

    subset = priced[["sell_price"] + available_cols].dropna()

    # Sample if too large (OLS on millions of rows is slow)
    if len(subset) > FIRST_STAGE_MAX_ROWS:
        subset = subset.sample(n=FIRST_STAGE_MAX_ROWS, random_state=42)

    if len(subset) < 100:
        return {
            "r_squared": None,
            "n_rows_used": int(len(subset)),
            "note": "Too few complete rows for regression",
        }

    y = subset["sell_price"].values
    X = subset[available_cols].values

    # Add intercept column (column of ones)
    ones = np.ones((X.shape[0], 1))
    X_with_intercept = np.concatenate([ones, X], axis=1)

    # OLS via numpy least-squares: beta = argmin ||Xb - y||²
    try:
        beta, _, _, _ = np.linalg.lstsq(X_with_intercept, y, rcond=None)
        y_pred = X_with_intercept @ beta
        ss_res = float(np.sum((y - y_pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    except np.linalg.LinAlgError:
        return {
            "r_squared": None,
            "n_rows_used": int(len(subset)),
            "note": "Least-squares solver failed (singular matrix)",
        }

    return {
        "r_squared": round(r_squared, 6),
        "n_rows_used": int(len(subset)),
        "features_used": available_cols,
    }


# ---------------------------------------------------------------------------
# Step 7: Category-level summary
# ---------------------------------------------------------------------------

def category_summary(variation: pd.DataFrame) -> dict:
    """
    Summarize price variation and usability grouped by cat_id.

    For each category (FOODS, HOBBIES, HOUSEHOLD), reports:
      - total and usable product-store counts
      - usable percentage
      - median price CV, unique prices, changes, weeks
    """
    summary: dict = {}
    for cat, group in variation.groupby("cat_id"):
        total = len(group)
        usable = int(group["is_usable"].sum())
        summary[str(cat)] = {
            "total_product_stores": total,
            "usable_product_stores": usable,
            "usable_pct": round(100.0 * usable / total, 2) if total > 0 else 0.0,
            "median_price_cv": round(float(group["price_cv"].median()), 6),
            "median_unique_prices": int(group["n_unique_prices"].median()),
            "median_n_changes": int(group["n_price_changes"].median()),
            "median_weeks": int(group["n_weeks"].median()),
        }
    return summary


# ---------------------------------------------------------------------------
# Step 8: Diagnostic plots
# ---------------------------------------------------------------------------

def plot_price_variation(variation: pd.DataFrame) -> str:
    """
    Box plot of price coefficient of variation by category.

    Shows how much price varies for each product-store, grouped by category.
    The red dashed line marks the minimum CV threshold for usability.
    Outliers are hidden to keep the plot readable.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    categories = sorted(variation["cat_id"].unique())
    data = [
        variation.loc[variation["cat_id"] == cat, "price_cv"].dropna().values
        for cat in categories
    ]

    ax.boxplot(data, tick_labels=categories, showfliers=False)
    ax.set_title("Price Coefficient of Variation by Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("Price CV (std / mean)")
    ax.axhline(
        y=MIN_PRICE_CV, color="red", linestyle="--", alpha=0.7,
        label=f"Minimum threshold ({MIN_PRICE_CV})",
    )
    ax.legend()
    fig.tight_layout()

    path = FIGURES_DIR / "price_variation_by_category.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path.name


def plot_price_vs_sales(panel: pd.DataFrame) -> str:
    """
    Scatter plot of price vs weekly sales (sampled for performance).

    A negative trend (higher price → lower sales) is expected if the
    law of demand holds in the data. Points are very transparent because
    millions of rows overlap.
    """
    priced = panel.dropna(subset=["sell_price", "weekly_sales"])

    # Sample for plotting speed
    sample_n = min(50_000, len(priced))
    sample = priced.sample(n=sample_n, random_state=42)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(
        sample["sell_price"],
        sample["weekly_sales"],
        alpha=0.05,
        s=2,
        color="steelblue",
    )
    ax.set_title("Price vs Weekly Sales (sampled)")
    ax.set_xlabel("Sell Price ($)")
    ax.set_ylabel("Weekly Sales (units)")
    # Cap y-axis at 99th percentile to avoid extreme outliers stretching the plot
    ax.set_ylim(bottom=0, top=float(sample["weekly_sales"].quantile(0.99)))
    fig.tight_layout()

    path = FIGURES_DIR / "price_vs_sales_scatter.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path.name


def plot_confounder_balance(panel: pd.DataFrame) -> str:
    """
    Overlapping histograms of price split by event week and SNAP week.

    If the histograms overlap substantially, the overlap assumption holds.
    If they are completely separated, causal estimation may be biased.
    """
    priced = panel.dropna(subset=["sell_price"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, col, title in [
        (axes[0], "is_event_week", "Event Week"),
        (axes[1], "snap_week", "SNAP Week"),
    ]:
        if col not in priced.columns:
            continue
        for val, label, color in [
            (0, f"No {title}", "steelblue"),
            (1, title, "coral"),
        ]:
            subset = priced.loc[priced[col] == val, "sell_price"]
            ax.hist(
                subset, bins=50, alpha=0.5, label=label,
                color=color, density=True,
            )
        ax.set_title(f"Price Distribution: {title}")
        ax.set_xlabel("Sell Price ($)")
        ax.set_ylabel("Density")
        ax.legend()

    fig.tight_layout()
    path = FIGURES_DIR / "confounder_balance.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path.name


# ---------------------------------------------------------------------------
# Step 9: Assemble report
# ---------------------------------------------------------------------------

def build_report(
    panel: pd.DataFrame,
    variation: pd.DataFrame,
    overlap: dict,
    correlations: dict,
    first_stage: dict,
    cat_summary: dict,
    figures: list[str],
) -> dict:
    """
    Assemble all validation results into a single JSON-serializable dict.
    """
    total = len(variation)
    usable = int(variation["is_usable"].sum())

    return {
        "phase": "4_instrument_validation",
        "input_file": f"data/processed/phase3_features/{INPUT_PANEL}",
        "output_files": [
            f"data/processed/phase4_validation/{OUTPUT_REPORT}",
            f"data/processed/phase4_validation/{OUTPUT_USABLE}",
        ],
        "total_rows_in_panel": int(len(panel)),
        "rows_with_price": int(panel["sell_price"].notna().sum()),
        "rows_without_price": int(panel["sell_price"].isna().sum()),
        "total_product_stores": total,
        "usable_product_stores": usable,
        "usable_pct": round(100.0 * usable / total, 2) if total > 0 else 0.0,
        "filter_thresholds": {
            "min_unique_prices": MIN_UNIQUE_PRICES,
            "min_weeks_with_price": MIN_WEEKS_WITH_PRICE,
            "min_price_cv": MIN_PRICE_CV,
        },
        "price_variation_summary": {
            "median_unique_prices": int(variation["n_unique_prices"].median()),
            "median_price_cv": round(float(variation["price_cv"].median()), 6),
            "median_n_changes": int(variation["n_price_changes"].median()),
            "median_price_range_pct": round(
                float(variation["price_range_pct"].median()), 4
            ),
        },
        "overlap_check": overlap,
        "confounder_correlations_with_price": correlations,
        "first_stage_regression": first_stage,
        "category_summary": cat_summary,
        "figures": figures,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Phase 4: validating causal assumptions...")
    print("Reading from:", INPUT_DIR / INPUT_PANEL)

    # Step 1: Load data
    panel = load_panel()
    n_with_price = int(panel["sell_price"].notna().sum())
    print(f"Loaded {len(panel):,} rows, {n_with_price:,} with price")

    # Step 2: Compute price variation per product-store
    print("Computing price variation per product-store...")
    variation = compute_price_variation(panel)

    # Step 3: Filter usable products
    variation = filter_usable_products(variation)
    usable_count = int(variation["is_usable"].sum())
    total_count = len(variation)
    print(
        f"Usable product-stores: {usable_count:,} / {total_count:,} "
        f"({100 * usable_count / total_count:.1f}%)"
    )

    # Step 4: Overlap check
    print("Checking overlap assumption...")
    overlap = check_overlap(panel)

    # Step 5: Confounder correlations
    print("Computing confounder-price correlations...")
    correlations = compute_confounder_correlations(panel)

    # Step 6: First-stage R²
    print("Running first-stage regression (price ~ confounders)...")
    first_stage = compute_first_stage_r_squared(panel)
    r2 = first_stage.get("r_squared")
    print(f"First-stage R²: {r2 if r2 is not None else 'N/A'}")

    # Step 7: Category summary
    cat_sum = category_summary(variation)

    # Step 8: Diagnostic plots
    print("Generating diagnostic plots...")
    figures = [
        plot_price_variation(variation),
        plot_price_vs_sales(panel),
        plot_confounder_balance(panel),
    ]

    # Step 9: Save outputs
    report = build_report(
        panel, variation, overlap, correlations, first_stage, cat_sum, figures
    )

    report_path = OUTPUT_DIR / OUTPUT_REPORT
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    usable_path = OUTPUT_DIR / OUTPUT_USABLE
    usable_products = variation.loc[variation["is_usable"]].copy()
    usable_products.to_csv(usable_path, index=False)

    print("Done. Raw data was NOT modified. No synthetic data was generated.")
    print("Saved:", report_path)
    print("Saved:", usable_path)
    print(f"Saved {len(figures)} figures to {FIGURES_DIR}")
    print(f"Usable product-stores: {usable_count:,} / {total_count:,}")


if __name__ == "__main__":
    main()
