"""Option-implied risk-neutral density from one expiry's option quotes.

Run: python examples/rnd_example.py
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402

from riskplot.charts import rnd as R  # noqa: E402

spot, T, r, q = 100.0, 0.25, 0.04, 0.015
F = spot * np.exp((r - q) * T)
D = np.exp(-r * T)

# synthetic equity-index skew: vol rises for low strikes
strikes = np.arange(70, 131, 2.5)
k = np.log(strikes / F)
vols = 0.18 - 0.35 * k + 0.6 * k**2
puts = R.black_price(F, strikes, T, vols, D, call=False)
calls = R.black_price(F, strikes, T, vols, D)

curve = R.otm_calls(strikes, F, D, calls=calls, puts=puts)
print("arbitrage-free quotes:", R.quote_screen(curve.strike, curve.call, F, D).ok.all())

dens = R.smoothed_density(curve.strike, curve.call, spot, T, r, q)
print(
    f"ATM vol {dens['atm_vol']:.1%}, mass in quoted range {dens['mass_in_range']:.1%}"
)
mom = R.density_moments(dens)
mq = R.density_moments(dens, truncate="quoted")
print(
    f"log-return skew {mom['log_skew']:+.2f} (quoted range {mq['log_skew']:+.2f}), "
    f"excess kurtosis {mom['log_excess_kurtosis']:+.1f} "
    f"(quoted range {mq['log_excess_kurtosis']:+.1f}) - the wings drive the tails"
)
print(R.tail_probabilities(dens).round(4).to_string(index=False))
print(
    R.density_quantiles(dens, levels=(0.01, 0.05, 0.5)).round(3).to_string(index=False)
)

mix = R.lognormal_mixture(curve.strike, curve.call, spot, T, r, q)
print(
    f"mixture: {mix['weight']:.0%} weight on mean {mix['means'][0]:.1f} "
    f"(vol {mix['vols'][0]:.0%}), fit rmse {mix['rmse_vol'] * 1e4:.1f} vol bp"
)

fig = R.rnd_dashboard(curve.strike, curve.call, spot, T, r, q)
fig.savefig("rnd_dashboard.png", dpi=110)
print("saved rnd_dashboard.png")
