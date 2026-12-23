#!/usr/bin/env python3
"""Credit portfolio loss example (Vasicek one-factor / ASRF model).

Builds a 400-name loan book with lognormal exposures (a handful of large
names), PDs from 0.1% to 5% and sector-like asset correlations, then:

* simulates 100,000 one-year loss scenarios (Gaussian and Student-t copula)
  and reports EL, VaR / ES at 99.9%, economic capital and the gap to the
  infinitely granular ASRF VaR;
* lists the top ES contributors (contributions sum exactly to ES);
* compares the economic capital with the Basel IRB capital of the same book;
* saves a four-panel dashboard.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from riskplot.charts.creditportfolio import (
    basel_irb_capital,
    credit_portfolio_dashboard,
    simulate_portfolio_loss,
)


def main() -> None:
    rng = np.random.default_rng(7)
    n = 400
    book = pd.DataFrame(
        {
            "ead": rng.lognormal(mean=0.0, sigma=1.2, size=n),
            "pd": np.exp(rng.uniform(np.log(0.001), np.log(0.05), size=n)),
            "lgd": rng.choice([0.25, 0.45, 0.6], size=n),
            "rho": rng.choice([0.12, 0.18, 0.24], size=n),
        },
        index=[f"obligor_{i:03d}" for i in range(n)],
    )

    gauss = simulate_portfolio_loss(book, alpha=0.999, n_sims=100_000, seed=1)
    student = simulate_portfolio_loss(
        book, alpha=0.999, n_sims=100_000, copula="t", dof=6, seed=1
    )
    table = pd.concat(
        [gauss.summary().rename("gaussian"), student.summary().rename("t(6)")], axis=1
    )
    print(table.round(3).to_string())

    print("\nTop 5 ES contributors (Gaussian copula):")
    cols = ["ead", "pd", "es_contribution", "es_share", "asrf_capital"]
    print(gauss.obligors.sort_values("es_contribution", ascending=False)[cols].head())

    irb = basel_irb_capital(book["pd"], lgd=book["lgd"], maturity=2.5, ead=book["ead"])
    print(
        f"\nEconomic capital (VaR - EL): {gauss.economic_capital:.2f}"
        f"  vs Basel IRB capital: {irb['capital'].sum():.2f}"
    )

    fig, _ = credit_portfolio_dashboard(gauss)
    fig.savefig("credit_portfolio_dashboard.png", dpi=120)
    plt.close(fig)
    print("saved credit_portfolio_dashboard.png")


if __name__ == "__main__":
    main()
