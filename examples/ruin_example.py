"""Insurance ruin theory: ruin probability, capital and parameter risk.

Run with ``python examples/ruin_example.py``; writes ruin_dashboard.png.
"""

import numpy as np

from riskplot.charts import ruin

theta = 0.2  # 20% safety loading on the expected claims

# Same mean claim (2.0), light vs heavy tail
light = ruin.exponential(2.0)
heavy = ruin.pareto(alpha=2.5, scale=3.0)

u = [0, 10, 25, 50, 100]
print(ruin.ruin_table(u, theta, light).round(4))
print(ruin.ruin_table(u, theta, heavy).round(4))

for sev in (light, heavy):
    cap = ruin.capital_for_target(0.01, theta, sev)
    print(f"{sev.name}: capital for 1% ruin = {cap['capital']:.1f}")

# Monte Carlo finite-horizon ruin (one claim per unit time on average)
mc = ruin.finite_time_ruin([0, 10, 25], theta, heavy, T=[10, 50, 200], n_paths=4000)
print(mc.round(4))

# Parameter risk from 300 observed claims, premium income fixed at 2.4 per unit time
claims = heavy.sample(np.random.default_rng(1), 300)
boot = ruin.bootstrap_ruin(claims, u=25.0, premium=2.4, n_boot=200)
print("psi(25):", round(boot["psi"], 4), "90% CI:", np.round(boot["psi_ci"], 4))

fig = ruin.ruin_dashboard(theta, heavy, u=25.0, T=200.0)
fig.savefig("ruin_dashboard.png", dpi=110)
