# Difficulties Found

This file tracks challenges, edge cases, and data anomalies encountered during the project, along with their solutions or mitigations.

1. **Weak Confounders (Low First-Stage R² in Phase 4)**
   - **Problem:** In Phase 4 (Instrument Validation), the first-stage regression predicting price from our confounders (events, SNAP, seasonality, past sales) yielded a very low R² (~3.1%). This indicates we don't have strong data on *why* Walmart changes its prices (likely driven by unobserved factors like competitor pricing or supplier costs). Weak confounders can make it harder for DoubleML to isolate the pure causal effect of price.
   - **Resolution:** This is a known limitation of the M5 dataset. To mitigate the noise, we will restrict our Phase 5 DoubleML models to only the `FOODS` category and strictly use the `usable_products.csv` list (products with at least 3 unique prices and sufficient variance). We may also need to aggregate elasticity at the category/department level rather than per-SKU to boost signal strength.
