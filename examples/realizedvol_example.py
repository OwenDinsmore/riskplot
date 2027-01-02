"""Realized volatility, jump tests and HAR forecasts on simulated 5-minute data.

Run: python examples/realizedvol_example.py  (writes realizedvol_dashboard.png)
"""

from riskplot.charts import realizedvol as RV

# 5-minute prices: stochastic vol, ~1 jump every 4 days, small microstructure noise
sim = RV.simulate_intraday(
    n_days=750, jump_rate=0.25, jump_size=0.008, noise_std=0.0002, seed=1
)
prices = sim["prices"]

r = RV.intraday_returns(prices)  # within-day log returns (overnight dropped)
m = RV.daily_measures(r, alpha=0.001)  # RV, BV, MedRV, TQ, RQ, semivariances, BNS z
print({k: v for k, v in RV.jump_summary(m).items() if k != "jump_day_share_ci"})

lm = RV.intraday_jumps(r)  # Lee-Mykland bar-level jump flags
print("bar-level jumps flagged:", int(lm["jump"].sum()), "of", len(sim["jumps"]))

print(RV.signature(prices)["ann_vol"].round(4))  # noise bias at the finest steps

fit = RV.fit_har(m, "har", horizon=5)  # Corsi HAR, Newey-West SEs
print(fit["params"].round(3), round(fit["r2"], 3))

fc = RV.forecast_backtest(m, horizon=1, min_train=250)  # point-in-time refits
print(RV.evaluate_forecasts(fc).round(3).T)

fig = RV.realizedvol_dashboard(prices)
fig.savefig("realizedvol_dashboard.png", dpi=120)
