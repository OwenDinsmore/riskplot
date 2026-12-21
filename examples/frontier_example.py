#!/usr/bin/env python3
"""Efficient frontier example.

Simulates five years of daily returns for six asset classes and estimates the
annualised covariance with Ledoit-Wolf shrinkage.  Expected returns come from
capital-market assumptions rather than the sample mean: five years of daily
data pin down volatility well but a mean only to about vol / sqrt(5), which is
the usual reason raw historical frontiers look erratic.  Plots the frontier
(max 60% per asset, with the capital market line and a 60/40 portfolio) and
the weight transition map.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import riskplot as rp

NAMES = ["Treasuries", "IG Credit", "HY Credit", "US Equity", "Intl Equity", "Gold"]
ASSUMED_RETURNS = pd.Series([0.03, 0.04, 0.055, 0.075, 0.07, 0.04], index=NAMES)


def simulate_returns(seed: int = 7) -> pd.DataFrame:
    names = NAMES
    ann_mu = ASSUMED_RETURNS.to_numpy()
    ann_vol = np.array([0.05, 0.07, 0.10, 0.16, 0.18, 0.15])
    corr = np.array(
        [
            [1.00, 0.70, 0.20, -0.20, -0.10, 0.30],
            [0.70, 1.00, 0.55, 0.20, 0.20, 0.20],
            [0.20, 0.55, 1.00, 0.65, 0.60, 0.05],
            [-0.20, 0.20, 0.65, 1.00, 0.80, 0.00],
            [-0.10, 0.20, 0.60, 0.80, 1.00, 0.10],
            [0.30, 0.20, 0.05, 0.00, 0.10, 1.00],
        ]
    )
    cov = np.outer(ann_vol, ann_vol) * corr / 252
    rng = np.random.default_rng(seed)
    x = rng.multivariate_normal(ann_mu / 252, cov, size=5 * 252)
    dates = pd.bdate_range("2021-01-01", periods=len(x))
    return pd.DataFrame(x, index=dates, columns=names)


def main(outdir: str = ".") -> None:
    returns = simulate_returns()
    sample_mu, cov = rp.estimate_inputs(
        returns, periods_per_year=252, shrinkage="ledoit_wolf"
    )
    print(f"Ledoit-Wolf shrinkage intensity: {cov.attrs['shrinkage']:.3f}")
    print("sample means vs assumptions:")
    print(pd.DataFrame({"sample": sample_mu, "assumed": ASSUMED_RETURNS}).round(3))

    result = rp.efficient_frontier(
        ASSUMED_RETURNS, cov, risk_free=0.02, bounds=(0.0, 0.6)
    )
    print(result.summary())

    sixty_forty = {"US Equity": 0.6, "Treasuries": 0.4}
    gap = result.efficiency(sixty_forty)
    print(
        f"60/40: return {gap['return']:.2%}, vol {gap['volatility']:.2%}; "
        f"frontier offers +{gap['return_gap']:.2%} return at the same vol, "
        f"or {gap['vol_gap']:.2%} less vol for the same return"
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    rp.frontier_plot(result, ax=axes[0], portfolios={"60/40": sixty_forty})
    rp.frontier_weights_plot(result, ax=axes[1])
    fig.tight_layout()
    path = f"{outdir}/frontier_example.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
