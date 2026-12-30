#!/usr/bin/env python3
"""Withdrawal / sequence-of-returns risk on a synthetic 120-year real return history."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from riskplot.charts import withdrawal as wd

rng = np.random.default_rng(42)
real = pd.Series(rng.normal(0.05, 0.17, 120).clip(-0.6, 1.0), index=range(1900, 2020))

cohorts = wd.historical_cohorts(real, horizon=30, rule=0.04)
print(wd.cohort_summary(cohorts).round(3))

res = wd.success_curve(real, horizon=30, block=5, seed=0)
print("safe withdrawal rates:\n", res["swr"].round(4))

paths = wd.bootstrap_paths(real, 30, 2000, block=5, seed=0)
rules = [wd.fixed_real(0.045), wd.guardrails(0.045), wd.floor_ceiling(0.045)]
print(wd.compare_rules(paths, rules).round(3))

seq = wd.sequence_risk(real.iloc[:30], rate=0.045, seed=0)
print(seq["orders"][["safemax", "terminal", "terminal_no_withdrawal"]])

print("GBM perpetual ruin at 4%:", round(wd.ruin_probability(0.04, 0.05, 0.17), 3))

fig = wd.withdrawal_dashboard(real, rate=0.045, block=5)
fig.savefig("withdrawal_dashboard.png", dpi=100)
plt.close(fig)
