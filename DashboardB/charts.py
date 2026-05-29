from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go

from DashboardB.ui.plot_style import apply_plot_theme
from DashboardB.ui.theme import Theme


def plot_price_scatter(recs, theme: Theme) -> go.Figure:
    colorscale = [
        (0.0, theme.t["danger"]),
        (0.5, "#94A3B8"),
        (1.0, theme.t["success"]),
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
            line=dict(dash="dash", color=theme.t["muted_2"], width=1.4),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.update_layout(title="Current vs Recommended Price (centerpiece)")
    return apply_plot_theme(fig, theme, height=520)


def plot_elasticity_distribution(sku, theme: Theme) -> go.Figure:
    df = sku.copy()
    if "error" in df.columns:
        df = df[df["error"].isna()]
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=df["elasticity"],
            nbinsx=28,
            marker_color=theme.t["primary"],
            marker_line=dict(color=theme.t["surface"], width=1),
            opacity=0.90,
        )
    )
    fig.add_vline(x=0, line_color=theme.t["muted_2"], line_width=1.4)
    fig.update_layout(title="Elasticity distribution (sanity check)", xaxis_title="Elasticity", yaxis_title="SKUs")
    return apply_plot_theme(fig, theme, height=420)


def plot_holdout_bars(report8: dict, theme: Theme) -> go.Figure | None:
    hold = report8.get("holdout_backtest", {})
    if not hold.get("n_predictions"):
        return None
    metrics = ["MAE", "RMSE", "MAPE (%)"]
    values = [hold["mae"], hold["rmse"], hold.get("mape_pct") or 0]
    fig = go.Figure(
        go.Bar(
            x=metrics,
            y=values,
            marker_color=[theme.t["primary"], theme.t["success"], theme.t["warning"]],
            text=[f"{v:.2f}" for v in values],
            textposition="outside",
        )
    )
    fig.update_layout(title="Hold-out prediction error (trust signal)", yaxis_title="Error")
    return apply_plot_theme(fig, theme, height=420)


def plot_demand_curve(curve, current_price: float, recommended: float, theme: Theme) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=curve["cf_price"],
            y=curve["cf_sales"],
            mode="lines+markers",
            name="Predicted demand",
            line=dict(color=theme.t["primary"], width=3),
            marker=dict(size=7, color=theme.t["primary"]),
            fill="tozeroy",
            fillcolor="rgba(79, 70, 229, 0.10)" if theme.mode == "light" else "rgba(129, 140, 248, 0.10)",
        )
    )
    fig.add_vline(
        x=current_price,
        line_dash="dash",
        line_color=theme.t["muted_2"],
        annotation_text="Current",
        annotation_position="top left",
        annotation_font=dict(size=11, color=theme.t["muted_2"]),
    )
    fig.add_vline(
        x=recommended,
        line_dash="dot",
        line_color=theme.t["success"],
        line_width=2,
        annotation_text="Optimal",
        annotation_position="top right",
        annotation_font=dict(size=11, color=theme.t["success"]),
    )
    fig.update_layout(title="Demand curve", xaxis_title="Price ($)", yaxis_title="Weekly sales (units)")
    return apply_plot_theme(fig, theme, height=520)


def plot_profit_curve(curve, recommended: float, theme: Theme) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=curve["cf_price"],
            y=curve["cf_profit"],
            mode="lines+markers",
            name="Profit",
            line=dict(color=theme.t["primary_2"], width=3),
            marker=dict(size=7, color=theme.t["primary_2"]),
            fill="tozeroy",
            fillcolor="rgba(124, 58, 237, 0.10)" if theme.mode == "light" else "rgba(167, 139, 250, 0.10)",
        )
    )
    fig.add_vline(
        x=recommended,
        line_dash="dot",
        line_color=theme.t["success"],
        line_width=2,
        annotation_text="Optimal",
        annotation_position="top right",
        annotation_font=dict(size=11, color=theme.t["success"]),
    )
    fig.update_layout(title="Profit curve (optimizer target)", xaxis_title="Price ($)", yaxis_title="Weekly profit ($)")
    return apply_plot_theme(fig, theme, height=560)

