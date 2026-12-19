"""Where does a 60/40-style portfolio's risk come from?

Decomposes volatility and 99% historical Expected Shortfall into per-asset
Euler contributions, compares them with capital weights, and overlays the
equal-risk-contribution (risk parity) budget.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import riskplot as rp

names = ["US Equity", "Intl Equity", "IG Credit", "Treasuries", "Gold"]
vol = np.array([0.17, 0.19, 0.07, 0.06, 0.15])
corr = np.array(
    [
        [1.00, 0.85, 0.45, -0.25, 0.05],
        [0.85, 1.00, 0.45, -0.20, 0.10],
        [0.45, 0.45, 1.00, 0.30, 0.10],
        [-0.25, -0.20, 0.30, 1.00, 0.25],
        [0.05, 0.10, 0.10, 0.25, 1.00],
    ]
)
cov = pd.DataFrame(np.outer(vol, vol) * corr, index=names, columns=names)
weights = pd.Series([0.35, 0.20, 0.15, 0.25, 0.05], index=names)

rng = np.random.default_rng(42)
daily = pd.DataFrame(
    rng.multivariate_normal(np.zeros(5), cov / 252, size=5000) * 1.0, columns=names
)

vol_table = rp.risk_contributions(weights, cov)
es_table = rp.risk_contributions(weights, returns=daily, measure="es", alpha=0.99)
erc = rp.risk_parity_weights(cov)

print(vol_table.round(4))
print("risk-parity weights:\n", erc.round(3))

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
rp.risk_contribution_chart(vol_table, budget=[0.2] * 5, ax=axes[0])
rp.risk_contribution_chart(es_table, ax=axes[1])
fig.tight_layout()
fig.savefig("risk_contribution_example.png", dpi=120)
