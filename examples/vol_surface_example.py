#!/usr/bin/env python3
"""Implied volatility surface example: fit SVI smiles to an option book and
screen it for static arbitrage.

Builds a synthetic equity-index book (six expiries, puts below the forward and
calls above, with discounting and a dividend yield) from an arbitrage-free
SSVI surface plus quote noise, corrupts two quotes, and then:

1. runs the model-free quote screen (finds the bad quotes),
2. fits one raw-SVI slice per expiry from the option *prices*,
3. checks every slice for butterfly arbitrage and consecutive slices for
   calendar arbitrage, and
4. reads ATM vol, skew and interpolated vols off the surface.
"""

import numpy as np
import pandas as pd

from riskplot.charts import volsurface as vs


def ssvi_vol(k, T, rho=-0.65, eta=1.2, gamma=0.45):
    theta = 0.035 * T + 0.0015
    phi = eta / (theta**gamma * (1 + theta) ** (1 - gamma))
    w = theta / 2 * (1 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + 1 - rho**2))
    return np.sqrt(w / T)


def option_book(seed=7):
    rng = np.random.default_rng(seed)
    spot, r, q = 4800.0, 0.04, 0.015
    rows = []
    for T in (1 / 12, 0.25, 0.5, 1.0, 1.5, 2.0):
        F, df = spot * np.exp((r - q) * T), np.exp(-r * T)
        sd = 0.18 * np.sqrt(T)
        strikes = F * np.exp(np.linspace(-3 * sd, 1.5 * sd, 15))
        iv = ssvi_vol(np.log(strikes / F), T) + rng.normal(0, 0.0004, len(strikes))
        kind = np.where(strikes < F, "put", "call")
        price = vs.black_price(F, strikes, T, iv, df, kind)
        rows.append(
            pd.DataFrame(
                {
                    "T": T,
                    "strike": strikes,
                    "forward": F,
                    "df": df,
                    "kind": kind,
                    "price": price,
                }
            )
        )
    book = pd.concat(rows, ignore_index=True)
    # two bad quotes: a stale 3-month put and a mispriced 1-year call
    i = book.index[book["T"] == 0.25][5]
    book.loc[i, "price"] *= 1.6
    j = book.index[book["T"] == 1.0][12]
    book.loc[j, "price"] *= 1.5
    return book


def main():
    book = option_book()

    print("Model-free quote screen")
    issues = vs.check_quotes(book)
    print(issues.to_string(index=False) if len(issues) else "  none")

    # drop the middle strike of each broken butterfly before fitting
    bad = {round(s[1], 6) for s in issues.loc[issues["type"] == "butterfly", "strikes"]}
    clean = book[~np.round(book["strike"], 6).isin(bad)]

    surf = vs.fit_surface(clean)
    pd.set_option("display.width", 140)
    cols = [
        "n_quotes",
        "atm_vol",
        "atm_skew",
        "rmse_vol",
        "rho",
        "left_wing",
        "min_g",
        "butterfly_arb",
        "calendar_arb_next",
    ]
    print("\nSVI slices")
    print(surf.summary[cols].round(4).to_string())

    print("\nInterpolated vols (total variance linear in T)")
    k = np.array([-0.2, -0.1, 0.0, 0.1])
    for T in (0.1, 0.75, 1.25):
        print(
            f"  T={T:<5} "
            + "  ".join(
                f"k={kk:+.1f}: {v:.4f}" for kk, v in zip(k, surf.implied_vol(k, T))
            )
        )

    fig, _ = vs.vol_surface_dashboard(surf)
    fig.savefig("vol_surface_dashboard.png", dpi=120)
    fig, _ = vs.surface_heatmap(surf)
    fig.savefig("vol_surface_heatmap.png", dpi=120)
    print("\nSaved vol_surface_dashboard.png and vol_surface_heatmap.png")


if __name__ == "__main__":
    main()
