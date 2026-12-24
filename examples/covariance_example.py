#!/usr/bin/env python3
"""Covariance estimation example: shrinkage vs the sample matrix.

Simulates 60 assets driven by a market factor and three sectors, then shows
that with a 6-month estimation window the sample covariance matrix produces
min-variance portfolios whose realised risk is far above what the matrix
predicted, while shrinkage and eigenvalue clipping close most of that gap.
"""

import numpy as np
import pandas as pd

from riskplot.charts import covariance as cv


def simulate(t=1500, n=60, seed=7):
    rng = np.random.default_rng(seed)
    market = rng.standard_normal(t) * 0.009
    sectors = rng.standard_normal((t, 3)) * 0.006
    beta = rng.uniform(0.6, 1.4, n)
    sector = rng.integers(0, 3, n)
    idio = rng.uniform(0.008, 0.02, n)
    x = np.outer(market, beta) + sectors[:, sector] + rng.standard_normal((t, n)) * idio
    idx = pd.bdate_range("2019-01-01", periods=t)
    return pd.DataFrame(x, index=idx, columns=[f"S{i:02d}" for i in range(n)])


def main():
    returns = simulate()
    print(cv.eigen_spectrum(returns).summary().round(3), "\n")
    print(cv.covariance_diagnostics(returns.iloc[-126:]).round(4), "\n")
    bt = cv.covariance_backtest(returns, window=126, horizon=21, periods_per_year=252)
    print(bt.summary().round(3))
    print("lowest realised risk:", bt.best())
    fig, _ = cv.covariance_dashboard(
        returns, window=126, horizon=21, periods_per_year=252
    )
    fig.savefig("covariance_dashboard.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
