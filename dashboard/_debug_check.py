import pandas as pd, numpy as np
from pathlib import Path

root = Path('d:/WORK/VScode/Counterfactual Pricing')
recs = pd.read_csv(root / 'data/processed/phase7_optimization/price_recommendations.csv')
print('Columns:', recs.columns.tolist())

# Show the bug
row = recs.iloc[0]
p0 = row['current_price']
margin = 0.30
cost = p0 * (1.0 - margin)
min_margin_price = cost / (1.0 - margin)
print(f'\n=== THE BUG ===')
print(f'p0={p0}, cost={cost:.4f}, min_margin_price={min_margin_price:.4f}')
print(f'min_margin_price always equals p0: {abs(min_margin_price - p0) < 0.001}')

print('\n=== WHAT p_star WOULD BE without bad clamp ===')
for _, row in recs.iterrows():
    p0 = row['current_price']
    q0 = row['current_sales']
    beta = row['elasticity_estimate']
    margin = 0.30
    cost = p0 * (1.0 - margin)
    lower = p0 * 0.85
    upper = p0 * 1.15
    if beta != 0:
        p_star = (beta * (p0 + cost) - q0) / (2.0 * beta)
    else:
        p_star = p0
    recommended_fixed = float(np.clip(p_star, lower, upper))
    pct = (recommended_fixed / p0 - 1) * 100
    print(f"{row['product_store_id']}: p0=${p0:.2f}, p*=${p_star:.2f}, clipped=${recommended_fixed:.2f} ({pct:+.1f}%), beta={beta:.2f}, q0={q0:.1f}")
