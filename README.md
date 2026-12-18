# Counterfactual Pricing Engine

Causal pricing engine built on the Walmart M5 retail dataset. Uses Double Machine Learning (DoubleML) to separate seasonal and holiday demand effects from price changes, estimate product-level price elasticity, simulate counterfactual demand, and optimize prices with convex optimization.

## Architecture

- **`data_processing/`** — Data exploration, weekly panel preprocessing, feature engineering (lags, rolling means, cyclical week encodings, SNAP/event flags), and pipeline runner (`run_pipeline.py`).
- **`causal_analysis/`** — Double ML elasticity estimation (`double_ml_training.py`), counterfactual demand simulation (`counterfactual_modeling.py`), and CVXPY price optimization (`price_optimization.py`), plus evaluation (`evaluation.py`).
- **`dashboardClaude/`** — Interactive Streamlit dashboard (`app.py`) for exploring SKU elasticity, simulating "what-if" price changes, and viewing portfolio recommendations.
- **`tests/`** — Unit tests for the causal pricing and optimization modules.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run tests
pytest tests/

# Launch the Streamlit dashboard
streamlit run dashboardClaude/app.py
```

### Docker

```bash
docker compose up --build
```
