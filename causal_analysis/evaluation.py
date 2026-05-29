"""
Phase 8 — Evaluation.

Backtests counterfactual demand on hold-out weeks, checks elasticity plausibility,
and measures simulated revenue/profit lift from Phase 7 recommendations.

Reads from data/processed/phase3_features/weekly_panel_features.csv
Reads from data/processed/phase5_doubleml/sku_elasticity_sample.csv
Reads from data/processed/phase5_doubleml/category_elasticity.csv
Reads from data/processed/phase7_optimization/price_recommendations.csv
Writes to data/processed/phase8_evaluation/

Run from project root:
    python causal_analysis/evaluation.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PANEL = PROJECT_ROOT / "data" / "processed" / "phase3_features" / "weekly_panel_features.csv"
INPUT_SKU_ELASTICITY = PROJECT_ROOT / "data" / "processed" / "phase5_doubleml" / "sku_elasticity_sample.csv"
INPUT_CAT_ELASTICITY = PROJECT_ROOT / "data" / "processed" / "phase5_doubleml" / "category_elasticity.csv"
INPUT_RECOMMENDATIONS = (
    PROJECT_ROOT / "data" / "processed" / "phase7_optimization" / "price_recommendations.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "phase8_evaluation"
FIGURES_DIR = OUTPUT_DIR / "figures"

OUTPUT_REPORT = OUTPUT_DIR / "evaluation_report.json"

# --- Parameters ---
HOLDOUT_WEEKS = 28
P_VALUE_THRESHOLD = 0.10
ELASTICITY_PLAUSIBLE_MIN = -5.0
ELASTICITY_PLAUSIBLE_MAX = -0.1
PANEL_CHUNK_ROWS = 200_000


def check_elasticity_sanity(sku: pd.DataFrame, category: pd.DataFrame) -> dict:
    """Sign and range checks on estimated elasticities."""
    sku_ok = sku[sku["error"].isna()] if "error" in sku.columns else sku.copy()
    sku_coef = sku_ok["elasticity"].dropna()

    negative_pct = 100 * (sku_coef < 0).mean() if len(sku_coef) else 0.0
    plausible_pct = 100 * (
        (sku_coef >= ELASTICITY_PLAUSIBLE_MIN) & (sku_coef <= ELASTICITY_PLAUSIBLE_MAX)
    ).mean() if len(sku_coef) else 0.0

    sig_negative = sku_ok[
        (sku_ok["p_value"] < P_VALUE_THRESHOLD) & (sku_ok["elasticity"] < 0)
    ]
    cat_ok = category[category["error"].isna()] if "error" in category.columns else category

    return {
        "sku_sample_n": int(len(sku_coef)),
        "pct_negative_elasticity": round(negative_pct, 2),
        "pct_in_plausible_range": round(plausible_pct, 2),
        "plausible_range": [ELASTICITY_PLAUSIBLE_MIN, ELASTICITY_PLAUSIBLE_MAX],
        "pct_significant_negative": round(
            100 * len(sig_negative) / max(len(sku_ok), 1), 2
        ),
        "category_elasticities": cat_ok[
            ["group", "elasticity", "p_value", "ci_lower", "ci_upper"]
        ].to_dict(orient="records"),
    }


def load_holdout_data(valid_groups: set[str]) -> tuple[pd.DataFrame, int]:
    """
    Load hold-out weeks for valid SKUs. Returns evaluation rows and cutoff week.
    """
    print("  Scanning panel for week range (chunked)...")
    max_week = 0
    for chunk in pd.read_csv(INPUT_PANEL, usecols=["wm_yr_wk"], chunksize=PANEL_CHUNK_ROWS):
        max_week = max(max_week, int(chunk["wm_yr_wk"].max()))

    cutoff_week = max_week - HOLDOUT_WEEKS + 1
    print(f"  Hold-out: wm_yr_wk >= {cutoff_week} (last {HOLDOUT_WEEKS} weeks).")

    parts: list[pd.DataFrame] = []
    usecols = ["item_id", "store_id", "wm_yr_wk", "sell_price", "weekly_sales", "cat_id"]

    for chunk in pd.read_csv(INPUT_PANEL, usecols=usecols, chunksize=PANEL_CHUNK_ROWS):
        chunk["product_store_id"] = chunk["item_id"] + "_" + chunk["store_id"]
        chunk = chunk[
            chunk["product_store_id"].isin(valid_groups)
            & (chunk["wm_yr_wk"] >= cutoff_week)
        ]
        if chunk.empty:
            continue
        chunk["sell_price"] = pd.to_numeric(chunk["sell_price"], errors="coerce")
        chunk["weekly_sales"] = pd.to_numeric(chunk["weekly_sales"], errors="coerce")
        chunk = chunk.dropna(subset=["sell_price", "weekly_sales"])
        if not chunk.empty:
            parts.append(chunk)

    if not parts:
        raise ValueError("No hold-out rows found for evaluation.")

    return pd.concat(parts, ignore_index=True), cutoff_week


def counterfactual_predict(
    actual_price: np.ndarray,
    actual_sales: np.ndarray,
    observed_price: np.ndarray,
    elasticity: float,
) -> np.ndarray:
    """Linear demand: q_hat = q0 + beta * (p_obs - p0). Uses each row's actual week as q0 anchor."""
    return np.maximum(0.0, actual_sales + elasticity * (observed_price - actual_price))


def run_holdout_backtest(
    holdout: pd.DataFrame,
    elasticity_map: dict[str, float],
) -> dict:
    """Predict demand at observed hold-out prices using elasticity from training period."""
    preds = []
    actuals = []

    for pid, group in holdout.groupby("product_store_id"):
        beta = elasticity_map.get(pid)
        if beta is None:
            continue

        group = group.sort_values("wm_yr_wk")
        # Anchor each prediction to the first hold-out week in the window
        anchor = group.iloc[0]
        p0, q0 = anchor["sell_price"], anchor["weekly_sales"]

        pred = counterfactual_predict(
            np.full(len(group), p0),
            np.full(len(group), q0),
            group["sell_price"].to_numpy(),
            beta,
        )
        preds.extend(pred)
        actuals.extend(group["weekly_sales"].to_numpy())

    if not preds:
        return {"n_predictions": 0}

    preds_arr = np.array(preds)
    actuals_arr = np.array(actuals)
    mask = actuals_arr > 0

    mae = float(np.mean(np.abs(preds_arr - actuals_arr)))
    rmse = float(np.sqrt(np.mean((preds_arr - actuals_arr) ** 2)))
    mape = float(
        np.mean(np.abs((preds_arr[mask] - actuals_arr[mask]) / actuals_arr[mask])) * 100
    ) if mask.any() else None

    return {
        "n_predictions": int(len(preds_arr)),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape_pct": round(mape, 2) if mape is not None else None,
    }


def evaluate_recommendations(recommendations: pd.DataFrame) -> dict:
    """Constraint satisfaction and lift summary from Phase 7."""
    within_bounds = (
        (recommendations["recommended_price"] >= recommendations["price_lower_bound"])
        & (recommendations["recommended_price"] <= recommendations["price_upper_bound"])
    )
    meets_margin = recommendations["recommended_price"] >= recommendations["min_margin_price"]

    return {
        "n_recommendations": int(len(recommendations)),
        "within_price_bounds_pct": round(100 * within_bounds.mean(), 2),
        "meets_min_margin_pct": round(100 * meets_margin.mean(), 2),
        "total_expected_profit_lift": round(recommendations["expected_profit_lift"].sum(), 2),
        "total_expected_revenue_lift": round(recommendations["expected_revenue_lift"].sum(), 2),
        "mean_price_change_pct": round(recommendations["price_change_pct"].mean(), 6),
    }


def save_figures(
    sku: pd.DataFrame,
    recommendations: pd.DataFrame,
    holdout_metrics: dict,
) -> list[str]:
    """Generate evaluation plots."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    sku_ok = sku[sku["error"].isna()] if "error" in sku.columns else sku
    coefs = sku_ok["elasticity"].dropna()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(coefs, bins=20, color="steelblue", edgecolor="white")
    ax.axvline(ELASTICITY_PLAUSIBLE_MIN, color="red", linestyle="--", label="Plausible min")
    ax.axvline(ELASTICITY_PLAUSIBLE_MAX, color="red", linestyle="--", label="Plausible max")
    ax.axvline(0, color="black", linestyle="-", linewidth=0.8)
    ax.set_xlabel("SKU elasticity estimate")
    ax.set_ylabel("Count")
    ax.set_title("Phase 8: SKU Elasticity Distribution")
    ax.legend()
    fig.tight_layout()
    path1 = FIGURES_DIR / "elasticity_distribution.png"
    fig.savefig(path1, dpi=120)
    plt.close(fig)
    saved.append(path1.name)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(
        recommendations["current_price"],
        recommendations["recommended_price"],
        alpha=0.7,
        c=recommendations["expected_profit_lift"],
        cmap="viridis",
    )
    lim = max(
        recommendations["current_price"].max(),
        recommendations["recommended_price"].max(),
    )
    ax.plot([0, lim], [0, lim], "k--", linewidth=0.8, label="No change")
    ax.set_xlabel("Current price ($)")
    ax.set_ylabel("Recommended price ($)")
    ax.set_title("Phase 8: Price Recommendations vs Current")
    fig.colorbar(ax.collections[0], ax=ax, label="Expected profit lift")
    ax.legend()
    fig.tight_layout()
    path2 = FIGURES_DIR / "recommended_vs_current_price.png"
    fig.savefig(path2, dpi=120)
    plt.close(fig)
    saved.append(path2.name)

    if holdout_metrics.get("n_predictions", 0) > 0:
        fig, ax = plt.subplots(figsize=(6, 4))
        metrics = ["MAE", "RMSE", "MAPE (%)"]
        values = [
            holdout_metrics["mae"],
            holdout_metrics["rmse"],
            holdout_metrics.get("mape_pct") or 0,
        ]
        ax.bar(metrics, values, color=["#4C72B0", "#55A868", "#C44E52"])
        ax.set_title("Hold-out Counterfactual Demand Error")
        ax.set_ylabel("Error")
        fig.tight_layout()
        path3 = FIGURES_DIR / "holdout_error_metrics.png"
        fig.savefig(path3, dpi=120)
        plt.close(fig)
        saved.append(path3.name)

    return saved


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading elasticity and recommendations...")
    sku = pd.read_csv(INPUT_SKU_ELASTICITY)
    category = pd.read_csv(INPUT_CAT_ELASTICITY)
    recommendations = pd.read_csv(INPUT_RECOMMENDATIONS)

    elasticity_sanity = check_elasticity_sanity(sku, category)
    recommendation_metrics = evaluate_recommendations(recommendations)

    sku_valid = sku[
        (sku["p_value"] < P_VALUE_THRESHOLD)
        & (sku["elasticity"] < 0)
        & (sku["error"].isna() if "error" in sku.columns else True)
    ]
    elasticity_map = dict(zip(sku_valid["group"], sku_valid["elasticity"]))
    valid_groups = set(elasticity_map.keys())

    print("Running hold-out backtest...")
    holdout, cutoff_week = load_holdout_data(valid_groups)
    holdout_metrics = run_holdout_backtest(holdout, elasticity_map)
    holdout_metrics["holdout_weeks"] = HOLDOUT_WEEKS
    holdout_metrics["cutoff_wm_yr_wk"] = cutoff_week

    figure_files = save_figures(sku, recommendations, holdout_metrics)

    report = {
        "phase": "8_evaluation",
        "inputs": [
            INPUT_PANEL.name,
            INPUT_SKU_ELASTICITY.name,
            INPUT_CAT_ELASTICITY.name,
            INPUT_RECOMMENDATIONS.name,
        ],
        "elasticity_sanity": elasticity_sanity,
        "holdout_backtest": holdout_metrics,
        "recommendation_evaluation": recommendation_metrics,
        "figures": [f"figures/{name}" for name in figure_files],
    }

    with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n--- Phase 8 Complete ---")
    print(f"Outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
