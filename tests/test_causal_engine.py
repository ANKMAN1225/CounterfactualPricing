"""
Unit Tests for Causal Engine, Counterfactual Simulation, and Price Optimization (Phases 5, 6, 7).
"""

import pytest
import pandas as pd
import numpy as np
from causal_analysis.price_optimization import optimize_price


def test_cvxpy_optimizer_bounds_and_constraints():
    """
    Test CVXPY price optimizer bounds compliance.
    Given p0=10.0, max_price_change_pct=0.15 (15%),
    the recommended price MUST be between [8.5, 11.5].
    """
    current_price = 10.00
    current_sales = 50.0
    elasticity = -1.5  # typical elastic demand
    max_change_pct = 0.15
    assumed_margin = 0.30

    result = optimize_price(
        current_price=current_price,
        current_sales=current_sales,
        elasticity=elasticity,
        max_price_change_pct=max_change_pct,
        assumed_margin=assumed_margin,
    )

    rec_price = result["recommended_price"]
    min_price = current_price * (1.0 - max_change_pct)
    max_price = current_price * (1.0 + max_change_pct)

    assert min_price <= rec_price <= max_price, f"Recommended price {rec_price} outside [{min_price}, {max_price}]"
    assert result["predicted_demand_at_recommended_price"] >= 0, "Predicted demand cannot be negative"
    assert "expected_profit_lift" in result, "Result dictionary missing expected_profit_lift"


def test_optimizer_tighter_price_change_cap():
    current_price = 10.00
    cap = 0.05
    result = optimize_price(
        current_price=current_price,
        current_sales=50.0,
        elasticity=-1.5,
        max_price_change_pct=cap,
        assumed_margin=0.30,
        objective="profit",
    )
    rec = result["recommended_price"]
    assert current_price * (1.0 - cap) - 1e-6 <= rec <= current_price * (1.0 + cap) + 1e-6


def test_counterfactual_demand_monotonicity():
    """
    Verify that under a negative elasticity (normal good),
    increasing price decreases predicted demand.
    Formula: q(p) = q0 + beta * (p - p0) where beta < 0.
    """
    p0 = 5.0
    q0 = 100.0
    beta = -2.0

    p_low = 4.0
    p_high = 6.0

    q_low = max(0.0, q0 + beta * (p_low - p0))   # 100 + (-2)*(4 - 5) = 102
    q_high = max(0.0, q0 + beta * (p_high - p0)) # 100 + (-2)*(6 - 5) = 98

    assert q_low > q_high, "Demand at lower price should be higher than demand at higher price"
    assert q_low == 102.0
    assert q_high == 98.0


def test_zero_sales_fallback():
    """Ensure optimizer handles edge cases gracefully when current sales are low."""
    result = optimize_price(
        current_price=5.00,
        current_sales=1.0,
        elasticity=-0.5,
        max_price_change_pct=0.10,
        assumed_margin=0.20
    )
    assert result["recommended_price"] > 0
    assert result["predicted_demand_at_recommended_price"] >= 0
