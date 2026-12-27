"""VaR backtesting example.

Simulates GARCH(1,1) returns and backtests three 99% one-day VaR models:
a constant (unconditional) VaR, a 250-day historical-simulation VaR and the
true GARCH conditional VaR.  The constant and historical models breach in
clusters; the conditional model does not.

Run:  python examples/var_backtest_example.py
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from riskplot.charts import varbacktest as vb  # noqa: E402

ALPHA = 0.01


def simulate(n=2000, seed=11):
    rng = np.random.default_rng(seed)
    omega, a, b = 0.03, 0.10, 0.88
    s2 = omega / (1 - a - b)
    r, sig = np.empty(n), np.empty(n)
    for t in range(n):
        sig[t] = np.sqrt(s2)
        r[t] = sig[t] * rng.standard_normal()
        s2 = omega + a * r[t] ** 2 + b * s2
    idx = pd.bdate_range("2018-01-01", periods=n)
    return pd.Series(r / 100, index=idx), pd.Series(sig / 100, index=idx)


def main():
    returns, sigma = simulate()
    z = -stats.norm.ppf(ALPHA)
    models = pd.DataFrame(
        {
            "constant": z * returns.std(),
            "historical_250d": -returns.rolling(250).quantile(ALPHA).shift(1),
            "garch": z * sigma,
        }
    )

    bt = vb.var_backtest(returns, models["historical_250d"], ALPHA, n_sim=999, seed=0)
    print(bt.to_markdown())
    print()

    table = vb.compare_var_models(
        returns, models, ALPHA, benchmark="constant", n_sim=499, seed=0
    )
    print(table.round(4).to_string())

    fig, _ = vb.var_backtest_dashboard(bt)
    fig.savefig("var_backtest_dashboard.png", dpi=120)
    fig, _ = vb.model_comparison_plot(table)
    fig.savefig("var_model_comparison.png", dpi=120)
    print("\nsaved var_backtest_dashboard.png and var_model_comparison.png")


if __name__ == "__main__":
    main()
