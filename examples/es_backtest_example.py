#!/usr/bin/env python3
"""Expected-shortfall backtest example: a normal model on fat-tailed P&L.

Simulates four years of daily P&L with GARCH-like volatility and Student-t(3)
shocks, then backtests two 97.5% ES models that both track volatility
perfectly: one assumes normal shocks, the other the true t(3) shape.  The
breach *count* of the normal model looks fine; the Acerbi-Szekely severity
tests and the FZ0 comparison show its ES is too small.
"""

import numpy as np
import pandas as pd
from scipy import stats

from riskplot.charts import esbacktest as eb

ALPHA = 0.025


def simulate(t=1000, seed=3):
    rng = np.random.default_rng(seed)
    sig = np.empty(t)
    r = np.empty(t)
    s2 = 1e-4
    for i in range(t):
        sig[i] = np.sqrt(s2)
        r[i] = sig[i] * rng.standard_t(3) / np.sqrt(3)
        s2 = 2e-6 + 0.08 * r[i] ** 2 + 0.9 * s2
    idx = pd.bdate_range("2021-01-04", periods=t)
    return pd.Series(r, index=idx), pd.Series(sig, index=idx)


def main():
    r, sig = simulate()
    var_n = sig * -stats.norm.ppf(ALPHA)
    es_n = eb.implied_es(var_n, ALPHA)
    var_t = sig * -stats.t.ppf(ALPHA, 3) / np.sqrt(3)
    es_t = eb.implied_es(var_t, ALPHA, "t", 3)

    bt = eb.es_backtest(r, var_n, es_n, alpha=ALPHA, n_sim=5000)
    print(bt.summary().to_string())
    print()
    print(bt.tests.round(4).to_string())
    print()
    table = eb.compare_es_models(
        r, {"normal": (var_n, es_n), "t(3)": (var_t, es_t, "t", 3)}
    )
    print(table.round(3).to_string())

    fig, _ = eb.es_backtest_dashboard(r, var_n, es_n, alpha=ALPHA, n_sim=5000)
    fig.savefig("es_backtest_example.png", dpi=120)
    print("\nsaved es_backtest_example.png")


if __name__ == "__main__":
    main()
