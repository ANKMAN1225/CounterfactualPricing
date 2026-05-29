# Counterfactual Pricing — GitHub Copilot Instructions
# For full context, read claude.md in the project root.

## Project Context
This is a causal pricing engine using the Walmart M5 dataset. It estimates price elasticity via Double ML, simulates counterfactual demand, and optimizes prices.

## Status
Phases 0-3 are complete (data download, EDA, preprocessing, feature engineering). The main modeling table is `data/processed/phase3_features/weekly_panel_features.csv` — **Main modeling table** for all future work — with 8.35M rows and 23 columns.

## Conventions
- Never modify files in `data/raw/`
- Never generate or use synthetic/fake data — all work must use only real M5 data
- All script outputs go to `data/processed/`
- Scripts live in `data_processing/` and are run from project root
- Each phase produces a JSON report alongside its main output
- Use chunked file reads for anything over 100MB
- Treatment variable: `sell_price`, Outcome variable: `weekly_sales`
- All data is weekly granularity (product × store × week)

## Next Phase
Phase 4: Instrument Validation — test causal assumptions (overlap, instrument strength) using `weekly_panel_features.csv`

## Tech Stack
Python 3.10+, pandas, numpy, matplotlib, kagglehub. Future: doubleml, lightgbm, scikit-learn, cvxpy, streamlit, plotly, pytest.
