"""Mortality and longevity risk with the Lee-Carter model.

Simulates a Lee-Carter population (ages 50-100, 1971-2020) with Poisson
deaths, fits the model, forecasts the mortality index, projects period and
cohort life expectancy at 65, values a whole-life annuity under simulated
mortality and compares its run-off 99.5% quantile with the Solvency II style
20% longevity shock, backtests the forecast and saves a dashboard.  Replace
the simulated tables with real deaths/exposures (e.g. a Human Mortality
Database extract pivoted with ``lv.mortality_from_long``).
"""

import matplotlib

matplotlib.use("Agg")

from riskplot.charts import longevity as lv  # noqa: E402

sim = lv.simulate_mortality(seed=1)
lc = lv.lee_carter(deaths=sim["deaths"], exposure=sim["exposure"])
print(lc.to_markdown())  # ~99% of variance explained, drift about -0.8 a year

print(lv.forecast_kappa(lc, horizon=10).round(2))
print("cohort e65:", round(lv.cohort_life_expectancy(lc, 65), 2))
print(lv.life_expectancy_forecast(lc, 65, horizon=20, seed=0).iloc[[0, 9, 19]].round(2))

res = lv.annuity_distribution(lc, age=65, rate=0.03, n_sims=5000, seed=0)
print(res.summary().round(4))  # 20% shock capital ~2.4x the run-off 99.5% trend capital

print(
    lv.backtest(
        deaths=sim["deaths"], exposure=sim["exposure"], holdout=10, age=65, seed=0
    )
)

fig, axes = lv.longevity_dashboard(lc, age=65, rate=0.03)
fig.savefig("longevity_dashboard.png", dpi=120)
fig, axes = lv.parameter_plot(lc)
fig.savefig("longevity_parameters.png", dpi=120)
