"""Hierarchical risk parity: cluster assets by correlation, allocate by
recursive bisection, and compare with simpler allocations.

Run:  python examples/hrp_example.py
"""

import numpy as np
import pandas as pd

import riskplot as rp

rng = np.random.default_rng(7)
n = 750  # ~3 years of daily returns
equity, rates, commod = rng.normal(0, 0.01, (3, n))
returns = pd.DataFrame(
    {
        "US_EQ": equity + rng.normal(0, 0.004, n),
        "EU_EQ": 0.9 * equity + rng.normal(0, 0.006, n),
        "EM_EQ": 1.2 * equity + rng.normal(0, 0.009, n),
        "UST_10Y": 0.5 * rates - 0.1 * equity + rng.normal(0, 0.002, n),
        "BUND_10Y": 0.45 * rates + rng.normal(0, 0.002, n),
        "GOLD": 0.8 * commod + rng.normal(0, 0.004, n),
        "OIL": 1.6 * commod + 0.3 * equity + rng.normal(0, 0.012, n),
    }
)

train, test = returns.iloc[:500], returns.iloc[500:]
hrp = rp.hrp_weights(train, method="single")
print("HRP weights:\n", hrp.weights.round(3))
print("Clusters:\n", hrp.clusters(3))

allocations = {
    "HRP": hrp.weights,
    "Inverse variance": rp.inverse_variance_weights(train),
    "Min variance": rp.min_variance_weights(train),
    "Equal weight": pd.Series(1 / returns.shape[1], index=returns.columns),
}
print("\nOut-of-sample risk (annualised):")
print(rp.allocation_summary(allocations, returns=test, periods_per_year=252).round(3))

fig, axes = rp.hrp_dashboard(hrp, n_clusters=3)
fig.savefig("hrp_dashboard.png", dpi=120, bbox_inches="tight")
fig, axes = rp.quasi_diagonal_heatmap(hrp)
fig.savefig("hrp_quasi_diagonal.png", dpi=120, bbox_inches="tight")
print("saved hrp_dashboard.png, hrp_quasi_diagonal.png")
