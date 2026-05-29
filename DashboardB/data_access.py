from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PHASE5_DIR = PROJECT_ROOT / "data" / "processed" / "phase5_doubleml"
PHASE6_DIR = PROJECT_ROOT / "data" / "processed" / "phase6_counterfactual"
PHASE7_DIR = PROJECT_ROOT / "data" / "processed" / "phase7_optimization"
PHASE8_DIR = PROJECT_ROOT / "data" / "processed" / "phase8_evaluation"


@st.cache_data
def load_sku_elasticity() -> pd.DataFrame:
    path = PHASE5_DIR / "sku_elasticity_sample.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data
def load_category_elasticity() -> pd.DataFrame:
    path = PHASE5_DIR / "category_elasticity.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data
def load_recommendations() -> pd.DataFrame:
    path = PHASE7_DIR / "price_recommendations.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data
def load_counterfactual_curves() -> pd.DataFrame:
    path = PHASE6_DIR / "counterfactual_demand_curves.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data
def load_json_report(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_reports() -> tuple[dict, dict, dict]:
    report6 = load_json_report(PHASE6_DIR / "counterfactual_report.json")
    report7 = load_json_report(PHASE7_DIR / "optimization_report.json")
    report8 = load_json_report(PHASE8_DIR / "evaluation_report.json")
    return report6, report7, report8

