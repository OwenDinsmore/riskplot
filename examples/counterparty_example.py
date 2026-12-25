#!/usr/bin/env python3
"""Counterparty credit exposure example: EE/PFE, collateral, netting and CVA.

One counterparty faces us on three trades:

- a 10-year payer swap and a 5-year receiver swap in one netting set under a
  CSA (threshold, MTA and a 10-day margin period of risk), revalued on Hull-
  White short-rate paths, and
- a 1-year FX forward outside the netting agreement.

The script

1. checks the FX forward's simulated EE/PFE against the closed form,
2. prints the book's exposure profile (EE peak, PFE, EEPE, IMM EAD),
3. prices CVA (independent and with wrong-way risk) and DVA, and
4. allocates CVA to trades (Euler / pro-rata, standalone and incremental) and
   reports the netting benefit, then saves a dashboard.
"""

import numpy as np

from riskplot.charts import counterparty as cp


def main(n_paths=4000, out="counterparty_dashboard.png"):
    hw = cp.HullWhite(kappa=0.05, sigma=0.01, f0=0.03)
    payer = cp.swap_schedule(10, 0.5)
    receiver = cp.swap_schedule(5, 0.5)
    t = cp.simulation_grid(payer, steps_per_period=6)
    r = hw.simulate(t, n_paths, seed=42)
    D = cp.discount_factors(r, t)

    v_pay = cp.swap_values(hw, r, t, payer, notional=100e6)
    v_rec = cp.swap_values(
        hw,
        r,
        t,
        receiver,
        notional=60e6,
        payer=False,
        fixed_rate=cp.par_swap_rate(hw, receiver) + 0.002,
    )
    v_fx, _ = cp.simulate_fx_forward(
        1.10, 1.12, 1.0, t, sigma=0.1, notional=50e6, n_paths=n_paths, seed=7
    )

    # 1. simulation vs closed form for the FX forward
    cf = cp.fx_forward_exposure(1.10, 1.12, 1.0, t, sigma=0.1, notional=50e6)
    sim = cp.exposure_profile(v_fx, t, pfe_q=0.95)
    err = np.max(np.abs(sim.ee - cf["ee"])) / cf["ee"].max()
    print(f"FX forward: max EE error vs closed form {err:.1%} of peak EE")

    # 2. the book
    book = cp.CounterpartyBook(t, discount=D)
    book.add_trade("payer_10y", v_pay, "isda")
    book.add_trade("receiver_5y", v_rec, "isda")
    book.add_trade("fx_fwd_1y", v_fx)
    book.set_csa("isda", cp.CSA(threshold=1e6, mta=250e3, mpor=10 / 250))
    prof = book.profile()
    s = prof.summary
    print(
        f"Peak EE {s['peak_ee'] / 1e6:.2f}m at {s['peak_ee_t']:.2f}y, "
        f"peak PFE99 {s['peak_pfe_0.99'] / 1e6:.2f}m, "
        f"EEPE {s['eepe'] / 1e6:.2f}m, EAD {s['ead'] / 1e6:.2f}m"
    )

    # 3. CVA and DVA
    spread = 0.015
    for b in (0.0, 0.5):
        res = book.cva(spread, recovery=0.4, wwr=b)
        print(
            f"CVA (wwr b={b:g}): {res.value / 1e3:,.0f}k +/- {res.std_error / 1e3:,.0f}k"
        )
    d = book.dva(own_spread=0.008, counterparty_spread=spread)
    print(f"DVA (first-to-default): {d.value / 1e3:,.0f}k")

    # 4. allocation and netting benefit
    alloc = book.allocate(spread)
    print(
        (alloc[["cva_standalone", "cva_allocated", "cva_incremental"]] / 1e3).round(0)
    )
    nb = book.netting_benefit(spread)
    print(f"Netting + collateral cut CVA by {nb['benefit_pct']:.0%}")

    fig, _ = cp.counterparty_dashboard(book, spread)
    fig.savefig(out, dpi=110)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
