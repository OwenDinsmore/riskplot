#!/usr/bin/env python3
"""Scenario stress-testing example.

Simulates eight years of daily returns for five asset classes with two
injected sell-offs, then runs the three stress views on a 50/20/20/5/5
portfolio:

* the five worst non-overlapping one-month windows replayed on today's
  weights (buy-and-hold P&L, max drawdown, per-asset contributions);
* a hypothetical -25% equity / +1% rates-proxy shock propagated to the other
  assets through the conditional Gaussian expectation;
* a reverse stress test: the most likely one-month move that costs 15%.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from riskplot.charts.stress import (
    factor_shock,
    historical_stress,
    reverse_stress,
    stress_dashboard,
)


def simulate(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = ["Equity", "Credit", "Govt bonds", "Gold", "Commodities"]
    vol = np.array([0.17, 0.07, 0.06, 0.15, 0.20]) / np.sqrt(252)
    corr = np.array(
        [
            [1.0, 0.6, -0.3, 0.05, 0.4],
            [0.6, 1.0, 0.1, 0.05, 0.3],
            [-0.3, 0.1, 1.0, 0.25, -0.1],
            [0.05, 0.05, 0.25, 1.0, 0.3],
            [0.4, 0.3, -0.1, 0.3, 1.0],
        ]
    )
    n = 252 * 8
    x = rng.multivariate_normal(
        np.array([0.07, 0.04, 0.025, 0.03, 0.03]) / 252,
        np.outer(vol, vol) * corr,
        size=n,
    )
    x[500:520] += np.array([-0.012, -0.004, 0.002, 0.001, -0.01])  # sell-off
    x[1500:1515] += np.array([-0.015, -0.006, -0.003, -0.004, -0.012])  # 2022-style
    idx = pd.bdate_range("2017-01-02", periods=n)
    return pd.DataFrame(x, index=idx, columns=names)


def main() -> None:
    returns = simulate()
    weights = {
        "Equity": 0.5,
        "Credit": 0.2,
        "Govt bonds": 0.2,
        "Gold": 0.05,
        "Commodities": 0.05,
    }

    hist = historical_stress(returns, weights, window=21, n_worst=5)
    print("Worst one-month windows (buy-and-hold on current weights):")
    print(
        hist.summary()[
            ["start", "end", "pnl", "max_drawdown", "worst_asset"]
        ].to_string(float_format="{:.2%}".format)
    )

    monthly_cov = returns.cov() * 21
    shock = factor_shock(monthly_cov, {"Equity": -0.25}, weights=weights)
    print(f"\n-25% equity shock -> portfolio {shock.pnl:.2%} ± {shock.pnl_std:.2%}")
    print(shock.summary().round(4))

    rev = reverse_stress(monthly_cov, weights, loss=0.15)
    print(
        f"\nMost likely -15% month: {rev.distance:.2f} sigma, "
        f"p = {rev.probability:.3%} under a Gaussian model"
    )
    print(rev.summary().round(4))

    fig, _ = stress_dashboard(hist, shock, rev)
    fig.savefig("stress_dashboard.png", dpi=120)
    plt.close(fig)
    print("\nsaved stress_dashboard.png")


if __name__ == "__main__":
    main()
