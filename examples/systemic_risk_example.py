"""Systemic-risk monitors: financial turbulence and the absorption ratio.

Simulates daily returns for six asset classes with a calm regime and a crisis
regime in which volatility rises and correlations jump towards one,
then draws the turbulence / absorption-ratio dashboard.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from riskplot.charts import systemic_risk_dashboard, turbulent_periods

rng = np.random.default_rng(42)
assets = ["US equity", "Intl equity", "EM equity", "Treasuries", "Credit", "Gold"]
vol = np.array([0.16, 0.18, 0.22, 0.06, 0.08, 0.15]) / np.sqrt(252)

calm_corr = np.array(
    [
        [1.0, 0.8, 0.7, -0.3, 0.4, 0.0],
        [0.8, 1.0, 0.8, -0.2, 0.4, 0.1],
        [0.7, 0.8, 1.0, -0.2, 0.4, 0.2],
        [-0.3, -0.2, -0.2, 1.0, 0.3, 0.2],
        [0.4, 0.4, 0.4, 0.3, 1.0, 0.1],
        [0.0, 0.1, 0.2, 0.2, 0.1, 1.0],
    ]
)
crisis_corr = 0.35 * calm_corr + 0.65 * np.ones_like(calm_corr)
np.fill_diagonal(crisis_corr, 1.0)


def simulate(n, corr, vol_mult):
    cov = np.outer(vol, vol) * corr * vol_mult**2
    return rng.multivariate_normal(np.zeros(len(vol)), cov, size=n)


returns = pd.DataFrame(
    np.vstack(
        [
            simulate(900, calm_corr, 1.0),
            simulate(80, crisis_corr, 2.5),
            simulate(500, calm_corr, 1.1),
        ]
    ),
    index=pd.bdate_range("2019-01-01", periods=1480),
    columns=assets,
)

fig, axes, results = systemic_risk_dashboard(
    returns, turbulence_window=250, ar_window=250
)
flags, episodes = turbulent_periods(results["turbulence"], quantile=0.9)
print("Longest turbulent episodes:")
print(episodes.sort_values("length", ascending=False).head())
print(results["regimes"].round(3))

if __name__ == "__main__":
    fig.savefig("systemic_risk_example.png", dpi=120, bbox_inches="tight")
    plt.show()
