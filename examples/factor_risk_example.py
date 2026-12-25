#!/usr/bin/env python3
"""Factor risk model example: how much of a tilted portfolio's tracking error
is factor bets versus stock picking?

Simulates five years of daily returns for 50 stocks driven by a market factor
and two style factors, builds a portfolio that overweights high-beta names,
then decomposes its tracking error against an equal-weight benchmark with
both a regression model (known factors) and a statistical PCA model, and
checks the model's volatility forecasts out of sample.
"""

import numpy as np
import pandas as pd

from riskplot.charts import factorrisk as fr


def simulate(t=1260, n=50, seed=4):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-02", periods=t)
    f = rng.standard_normal((t, 3)) * [0.011, 0.006, 0.004]
    b = np.column_stack(
        [rng.uniform(0.5, 1.6, n), rng.normal(0, 1, n), rng.normal(0, 1, n)]
    )
    e = rng.standard_normal((t, n)) * rng.uniform(0.008, 0.02, n)
    assets = [f"S{i:02d}" for i in range(n)]
    returns = pd.DataFrame(f @ b.T + e, index=idx, columns=assets)
    factors = pd.DataFrame(f, index=idx, columns=["market", "value", "momentum"])
    return returns, factors, pd.Series(b[:, 0], index=assets)


def main():
    returns, factors, beta = simulate()
    bench = pd.Series(1 / len(beta), index=beta.index)
    tilt = beta - beta.mean()
    port = (bench + 0.01 * tilt / tilt.std()).clip(lower=0)
    port /= port.sum()

    model = fr.fit_factor_model(returns, factors=factors, halflife=250)
    print(model.summary().to_string())
    dec = fr.decompose_risk(model, port, benchmark=bench)
    print()
    print(dec.summary.to_string())
    print()
    print(dec.factors.round(4).to_string())

    pca = fr.fit_factor_model(returns)
    print(f"\nPCA picked {pca.n_factors} factors (Bai-Ng IC_p2)")
    print(fr.decompose_risk(pca, port, benchmark=bench).summary.to_string())

    bt = fr.risk_forecast_backtest(
        returns, port, factors=factors, benchmark=bench, window=250
    )
    print()
    print(bt.summary.to_string())

    fig, _ = fr.factor_risk_dashboard(returns, port, factors=factors, benchmark=bench)
    fig.savefig("factor_risk_example.png", dpi=120)
    print("\nsaved factor_risk_example.png")


if __name__ == "__main__":
    main()
