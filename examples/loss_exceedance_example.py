"""Loss exceedance curves: gross vs net of a reinsurance layer, with tolerance.

Simulates 10,000 years of catastrophe events, builds aggregate (AEP) annual
losses, and compares gross losses with losses net of an excess-of-loss layer
against a board-approved risk-tolerance curve.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import riskplot as rp


def main():
    rng = np.random.default_rng(42)
    n_years = 10_000
    counts = rng.poisson(0.8, n_years)
    events = pd.DataFrame(
        {
            "year": np.repeat(np.arange(n_years), counts),
            "loss": rng.pareto(1.8, counts.sum()) * 2e6,
        }
    )
    gross = rp.annual_losses(events, n_years=n_years, kind="aep")
    # Net of a 20M xs 10M per-event layer.
    events["net"] = events["loss"] - np.clip(events["loss"] - 10e6, 0, 20e6)
    net = rp.annual_losses(events, n_years=n_years, loss_col="net", kind="aep")

    tolerance = {5e6: 0.15, 20e6: 0.01, 50e6: 0.004}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    rp.exceedance_curve(
        {"Gross": gross, "Net": net},
        return_periods=[100, 250],
        ci=0.9,
        random_state=0,
        tolerance=tolerance,
        value_fmt="{:,.0f}",
        ax=axes[0],
    )
    ax = rp.exceedance_curve(
        {"Gross": gross, "Net": net},
        axis="probability",
        tolerance=tolerance,
        ax=axes[1],
    )
    print(rp.loss_quantiles(net, return_periods=[10, 100, 250]))
    print("Tolerance breaches:\n", ax.tolerance_breaches)
    fig.tight_layout()
    fig.savefig("loss_exceedance_example.png", dpi=120)


if __name__ == "__main__":
    main()
