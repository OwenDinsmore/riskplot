"""Short-rate models (Vasicek / CIR / Hull-White) on a simulated monthly rate."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

from riskplot.charts import shortrate as sr
from riskplot.charts.shortrate import HullWhite, ShortRateFit


def simulate(n=12 * 40, seed=7):
    truth = ShortRateFit(
        "cir", {"kappa": 0.4, "theta": 0.035, "sigma": 0.06}, {}, 0.0, 1, 1 / 12, 0.02
    )
    _, paths = sr.simulate_paths(truth, n / 12, n, 1, seed=seed)
    idx = pd.date_range("1986-01-31", periods=n + 1, freq="ME")
    return pd.Series(paths[0], index=idx, name="short_rate")


def main():
    rates = simulate()
    pd.set_option("display.width", 160)
    table = sr.compare_models(rates)
    print(table[["kappa", "theta", "sigma", "half_life", "aic", "aic_weight"]])
    vas, cir = sr.fit_vasicek(rates), sr.fit_cir(rates)
    print("Feller ratio (CIR):", round(cir.feller_ratio, 2))
    print("P(r<0) in 1/2/5y (Vasicek):")
    print(sr.prob_negative(vas, [1, 2, 5]).round(4))
    print(sr.yield_curve(cir, [1, 2, 5, 10, 30]).round(4))
    market = pd.Series([0.030, 0.032, 0.036, 0.040, 0.043], index=[1, 2, 5, 10, 30])
    hw = HullWhite.from_fit(vas, market.index, market.to_numpy())
    print("HW P(0,10) vs market:", hw.zero_price(0.0, 10.0, hw.r0), np.exp(-0.4))
    bt = sr.forecast_backtest(
        rates, horizon=12, min_train=120, refit_every=6, models=("vasicek", "cir")
    )
    print(bt["table"].round(4))
    fig = sr.shortrate_dashboard(rates, horizon=12, market=market)
    fig.savefig("shortrate_dashboard.png", dpi=110)


if __name__ == "__main__":
    main()
