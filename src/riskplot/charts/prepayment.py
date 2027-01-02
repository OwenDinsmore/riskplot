"""Mortgage prepayment risk: pool cash flows, PSA/CPR speeds and MBS duration.

A mortgage pass-through is a bond whose borrowers hold a call option: they
prepay (refinance) when rates fall, returning principal at par exactly when it
is worth most, and slow down when rates rise, extending the bond when it is
worth least.  That is *prepayment risk* - it shortens and lengthens the cash
flows with rates, gives the price-rate curve negative convexity and makes
static (fixed-speed) duration misleading.  This module builds the cash flows,
measures average life and duration under fixed speeds, models the
rate-dependent speed with a refinancing S-curve, measures effective duration
and convexity, and estimates speeds and S-curves from observed pool data.

Conventions: rates are annual decimals (``0.065`` = 6.5%) paid monthly, time
is in months, balances are in currency.  ``note_rate`` is the borrowers' rate
(WAC) that drives amortisation; ``pass_through_rate`` is what investors
receive (note rate less servicing/guarantee fees).  Prices are per 100 of
current balance and discount at a monthly-compounded yield with no payment
delay.

Speeds
    :func:`cpr_to_smm`, :func:`smm_to_cpr` - conditional prepayment rate
    (annual) vs single monthly mortality, ``SMM = 1 - (1 - CPR)^(1/12)``.
    :func:`psa_cpr` - PSA benchmark speeds: 100 PSA ramps 0.2% CPR a month to
    6% at month 30 and stays there; ``k`` PSA is ``k / 100`` times that.
    :func:`refi_cpr` - refinancing S-curve: CPR as a logistic function of the
    incentive ``note_rate - market_rate``, times a seasoning ramp.

Cash flows and analytics
    :func:`pool_cashflows` - monthly scheduled principal, prepayments,
    interest and balance for a level-payment pool under any SMM vector.
    :func:`pool_analytics` - price (or yield from price), weighted average
    life, Macaulay / modified duration and convexity of the cash flows.
    :func:`effective_duration` - price, effective duration and convexity when
    prepayments respond to rates (rates shifted up and down in parallel), next
    to the static duration at the base speed and the no-prepay bond.
    :func:`price_rate_profile` - prices, average lives and CPRs across a grid
    of rate shifts, for the MBS and the matching non-callable bond.

Estimation
    :func:`empirical_smm` - observed SMM/CPR from pool balance histories (the
    prepaid share of the balance left after scheduled principal), with Wilson
    intervals when loan counts are given.
    :func:`fit_refi_curve` - weighted least-squares S-curve fit of observed
    speeds on incentive, with standard errors.

Plots
    :func:`cashflow_plot`, :func:`price_rate_plot`, :func:`scurve_plot`,
    :func:`prepayment_dashboard`.

References: Fabozzi (ed.), *The Handbook of Mortgage-Backed Securities*;
Hayre (ed.), *Salomon Smith Barney Guide to Mortgage-Backed and Asset-Backed
Securities* (2001); PSA Standard Prepayment Model (Public Securities
Association, 1985).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

__all__ = [
    "cpr_to_smm",
    "smm_to_cpr",
    "psa_cpr",
    "refi_cpr",
    "pool_cashflows",
    "pool_analytics",
    "effective_duration",
    "price_rate_profile",
    "empirical_smm",
    "fit_refi_curve",
    "cashflow_plot",
    "price_rate_plot",
    "scurve_plot",
    "prepayment_dashboard",
]


# --------------------------------------------------------------------------
# speeds
# --------------------------------------------------------------------------


def cpr_to_smm(cpr):
    """Single monthly mortality from an annual conditional prepayment rate."""
    cpr = np.asarray(cpr, dtype=float)
    if np.any((cpr < 0) | (cpr > 1)):
        raise ValueError("cpr must be in [0, 1]")
    out = 1.0 - (1.0 - cpr) ** (1.0 / 12.0)
    return float(out) if out.ndim == 0 else out


def smm_to_cpr(smm):
    """Annual conditional prepayment rate from a single monthly mortality."""
    smm = np.asarray(smm, dtype=float)
    if np.any((smm < 0) | (smm > 1)):
        raise ValueError("smm must be in [0, 1]")
    out = 1.0 - (1.0 - smm) ** 12.0
    return float(out) if out.ndim == 0 else out


def psa_cpr(months, speed=100.0, age=0):
    """CPR under the PSA benchmark for loan ages ``age + months``.

    ``months`` is an int (months 1..months) or an array of months since the
    start of the projection; ``age`` is the pool's seasoning at the start.
    100 PSA is ``min(0.06, 0.002 * loan_age)``; the result is capped at 1.
    """
    if speed < 0:
        raise ValueError("speed must be non-negative")
    m = np.arange(1, int(months) + 1) if np.ndim(months) == 0 else np.asarray(months)
    loan_age = m + age
    return np.minimum(1.0, speed / 100.0 * np.minimum(0.06, 0.002 * loan_age))


def refi_cpr(
    incentive,
    base=0.06,
    max_cpr=0.45,
    midpoint=0.0075,
    slope=250.0,
    loan_age=None,
    ramp_months=30,
):
    """Refinancing S-curve speed.

    ``CPR = base + (max_cpr - base) / (1 + exp(-slope * (incentive - midpoint)))``

    where ``incentive = note_rate - market_rate`` (decimal).  With
    ``loan_age`` the CPR is multiplied by ``min(1, loan_age / ramp_months)``
    (PSA-style seasoning).  Defaults give ~6% CPR out of the money and ~45%
    deep in the money, with half the refinancing response at a 75bp
    incentive (10%-90% of it between about -10bp and +160bp).
    """
    if not 0 <= base <= max_cpr <= 1:
        raise ValueError("need 0 <= base <= max_cpr <= 1")
    x = np.asarray(incentive, dtype=float)
    cpr = base + (max_cpr - base) * stats.logistic.cdf(slope * (x - midpoint))
    if loan_age is not None:
        if ramp_months <= 0:
            raise ValueError("ramp_months must be positive")
        cpr = cpr * np.minimum(1.0, np.asarray(loan_age, dtype=float) / ramp_months)
    return float(cpr) if np.ndim(cpr) == 0 else cpr


# --------------------------------------------------------------------------
# cash flows
# --------------------------------------------------------------------------


def _smm_vector(term, smm=None, cpr=None, psa=None, age=0):
    given = sum(v is not None for v in (smm, cpr, psa))
    if given > 1:
        raise ValueError("give at most one of smm, cpr, psa")
    if psa is not None:
        return cpr_to_smm(psa_cpr(term, psa, age=age))
    if cpr is not None:
        smm = cpr_to_smm(cpr)
    if smm is None:
        smm = 0.0
    s = np.broadcast_to(np.asarray(smm, dtype=float), (term,)).copy()
    if s.shape != (term,):
        raise ValueError("smm/cpr vector must have one value per month")
    if np.any((s < 0) | (s > 1)):
        raise ValueError("smm must be in [0, 1]")
    return s


def pool_cashflows(
    balance,
    note_rate,
    term,
    smm=None,
    cpr=None,
    psa=None,
    pass_through_rate=None,
    age=0,
):
    """Monthly cash flows of a level-payment mortgage pool.

    Parameters
    ----------
    balance : float
        Current pool balance.
    note_rate : float
        Borrower (WAC) rate, annual; drives the scheduled payment.
    term : int
        Remaining term in months.
    smm, cpr, psa :
        Prepayment speed: a monthly SMM or annual CPR (scalar or one value per
        month), or a PSA speed (e.g. ``150``).  Default: no prepayments.
    pass_through_rate : float, optional
        Investor coupon; defaults to ``note_rate``.
    age : int
        Loan age at the start (used by ``psa``).

    Returns a DataFrame indexed by month 1..term with ``begin_balance``,
    ``payment`` (borrower scheduled payment), ``scheduled_principal``,
    ``prepayment``, ``interest`` (to investors), ``servicing`` (note minus
    pass-through interest), ``cashflow`` (to investors), ``end_balance``,
    ``smm`` and ``cpr``.

    Each month the scheduled payment re-amortises the surviving balance over
    the remaining term, so with constant SMM ``end_balance_t = balance *
    (scheduled factor at t) * (1 - SMM)^t`` exactly.
    """
    term = int(term)
    if term <= 0:
        raise ValueError("term must be a positive number of months")
    if balance < 0:
        raise ValueError("balance must be non-negative")
    if note_rate < 0:
        raise ValueError("note_rate must be non-negative")
    pt = note_rate if pass_through_rate is None else pass_through_rate
    if pt < 0 or pt > note_rate + 1e-12:
        raise ValueError("pass_through_rate must be in [0, note_rate]")
    s = _smm_vector(term, smm, cpr, psa, age)
    c = note_rate / 12.0
    rows = np.zeros((term, 8))
    b = float(balance)
    for t in range(term):
        n_left = term - t
        if c > 0:
            pay = b * c / (1.0 - (1.0 + c) ** (-n_left))
        else:
            pay = b / n_left
        interest_note = b * c
        sched = min(b, pay - interest_note)
        prepay = s[t] * (b - sched)
        end = b - sched - prepay
        if t == term - 1:
            end = 0.0  # absorb rounding in the final month
        rows[t] = (
            b,
            pay,
            sched,
            prepay,
            b * pt / 12.0,
            b * (c - pt / 12.0),
            sched + prepay + b * pt / 12.0,
            end,
        )
        b = end
    out = pd.DataFrame(
        rows,
        columns=[
            "begin_balance",
            "payment",
            "scheduled_principal",
            "prepayment",
            "interest",
            "servicing",
            "cashflow",
            "end_balance",
        ],
        index=pd.RangeIndex(1, term + 1, name="month"),
    )
    out["smm"] = s
    out["cpr"] = smm_to_cpr(s)
    return out


def pool_analytics(cashflows, yield_=None, price=None):
    """Price or yield, average life, duration and convexity of pool cash flows.

    Give ``yield_`` (annual, monthly compounded) to get the price, or
    ``price`` (per 100 of the starting balance) to solve for the yield.

    Returns a dict with ``price``, ``yield``, ``wal`` (weighted average life
    of principal, years), ``macaulay_duration`` and ``modified_duration``
    (years), ``convexity`` (years^2), ``dv01`` (price change per 100 for 1bp)
    and ``final_month`` (last month with principal).  Duration here is
    *static*: cash flows are held fixed while the yield moves.
    """
    if (yield_ is None) == (price is None):
        raise ValueError("give exactly one of yield_ and price")
    cf = cashflows["cashflow"].to_numpy(float)
    principal = (cashflows["scheduled_principal"] + cashflows["prepayment"]).to_numpy(
        float
    )
    b0 = float(cashflows["begin_balance"].iloc[0])
    if b0 <= 0:
        raise ValueError("pool has no balance")
    t = np.arange(1, len(cf) + 1, dtype=float)

    def pv(y):
        return 100.0 / b0 * float(np.sum(cf * (1 + y / 12.0) ** (-t)))

    if price is not None:
        if price <= 0:
            raise ValueError("price must be positive")
        y = optimize.brentq(lambda y: pv(y) - price, -0.5, 5.0, xtol=1e-14)
    else:
        y = float(yield_)
    p = pv(y)
    disc = (1 + y / 12.0) ** (-t)
    w = cf * disc
    mac_m = float(np.sum(t * w) / np.sum(w))
    mod = mac_m / 12.0 / (1 + y / 12.0)
    conv = float(np.sum(t * (t + 1) * w) / np.sum(w)) / 144.0 / (1 + y / 12.0) ** 2
    nz = np.nonzero(principal > 1e-9 * b0)[0]
    return {
        "price": p,
        "yield": y,
        "wal": float(np.sum(t * principal) / np.sum(principal)) / 12.0,
        "macaulay_duration": mac_m / 12.0,
        "modified_duration": mod,
        "convexity": conv,
        "dv01": mod * p / 1e4,
        "final_month": int(t[nz[-1]]) if len(nz) else 0,
    }


def _scenario(
    balance, note_rate, term, pass_through_rate, market_rate, shift, age, curve_kw
):
    incentive = note_rate - (market_rate + shift)
    loan_age = age + np.arange(1, term + 1)
    cpr = refi_cpr(incentive, loan_age=loan_age, **curve_kw)
    cf = pool_cashflows(
        balance,
        note_rate,
        term,
        cpr=np.clip(cpr, 0, 1),
        pass_through_rate=pass_through_rate,
    )
    return cf, float(np.mean(cpr))


def effective_duration(
    balance,
    note_rate,
    term,
    yield_,
    market_rate,
    pass_through_rate=None,
    age=0,
    bump=0.0025,
    curve=None,
):
    """Effective duration and convexity with rate-dependent prepayments.

    Rates move in parallel: the discount yield and the borrowers' market
    mortgage rate both shift by ``±bump``.  Each scenario re-projects the
    cash flows with :func:`refi_cpr` at the shifted incentive (``curve`` is a
    dict of :func:`refi_cpr` keyword arguments), so shorter cash flows when
    rates fall cap the price rise.  This is a single-path (static-rate)
    projection with no burnout or OAS.

    Returns a dict with ``price`` and the base-scenario ``cpr``; the
    effective ``duration`` and ``convexity``; ``static_duration`` and
    ``static_convexity`` (the base cash flows held fixed, i.e. the analytic
    modified duration); ``bond_duration`` / ``bond_convexity`` of the
    non-callable (no-prepay) pool; ``negative_convexity`` (bool); and
    ``prices`` for the down/base/up scenarios.
    """
    if bump <= 0:
        raise ValueError("bump must be positive")
    curve = dict(curve or {})
    prices, cprs = {}, {}
    base_cf = None
    for name, sh in (("down", -bump), ("base", 0.0), ("up", bump)):
        cf, mc = _scenario(
            balance, note_rate, term, pass_through_rate, market_rate, sh, age, curve
        )
        prices[name] = pool_analytics(cf, yield_=yield_ + sh)["price"]
        cprs[name] = mc
        if sh == 0.0:
            base_cf = cf
    p0, pd_, pu = prices["base"], prices["down"], prices["up"]
    dur = (pd_ - pu) / (2 * p0 * bump)
    conv = (pd_ + pu - 2 * p0) / (p0 * bump**2)
    static = pool_analytics(base_cf, yield_=yield_)
    bond = pool_analytics(
        pool_cashflows(balance, note_rate, term, pass_through_rate=pass_through_rate),
        yield_=yield_,
    )
    return {
        "price": p0,
        "cpr": cprs["base"],
        "duration": dur,
        "convexity": conv,
        "static_duration": static["modified_duration"],
        "static_convexity": static["convexity"],
        "wal": static["wal"],
        "bond_duration": bond["modified_duration"],
        "bond_convexity": bond["convexity"],
        "bond_price": bond["price"],
        "negative_convexity": bool(conv < 0),
        "prices": prices,
        "scenario_cpr": cprs,
    }


def price_rate_profile(
    balance,
    note_rate,
    term,
    yield_,
    market_rate,
    shifts=None,
    pass_through_rate=None,
    age=0,
    curve=None,
):
    """MBS and non-callable bond prices across parallel rate shifts.

    Returns a DataFrame indexed by ``shift`` (decimal) with ``mbs_price``,
    ``bond_price``, ``wal`` (MBS, years), ``cpr`` (mean projected CPR) and
    ``option_cost`` (``bond_price - mbs_price``).  The option cost is the
    value given up to prepayments at that rate level: positive at premium
    prices (par paydowns of an above-market coupon), and negative for
    discount pools, where base-speed turnover returns principal at par early.
    """
    shifts = np.linspace(-0.03, 0.03, 25) if shifts is None else np.asarray(shifts)
    curve = dict(curve or {})
    bond_cf = pool_cashflows(
        balance, note_rate, term, pass_through_rate=pass_through_rate
    )
    rows = []
    for sh in shifts:
        cf, mc = _scenario(
            balance, note_rate, term, pass_through_rate, market_rate, sh, age, curve
        )
        a = pool_analytics(cf, yield_=yield_ + sh)
        bp = pool_analytics(bond_cf, yield_=yield_ + sh)["price"]
        rows.append(
            {
                "shift": float(sh),
                "mbs_price": a["price"],
                "bond_price": bp,
                "wal": a["wal"],
                "cpr": mc,
                "option_cost": bp - a["price"],
            }
        )
    return pd.DataFrame(rows).set_index("shift")


# --------------------------------------------------------------------------
# estimation
# --------------------------------------------------------------------------


def empirical_smm(
    begin_balance,
    end_balance,
    note_rate,
    remaining_term,
    loans=None,
    loans_prepaid=None,
    confidence=0.95,
):
    """Observed monthly prepayment speeds from pool balances.

    For each month the scheduled principal is recomputed from the beginning
    balance, note rate and remaining term (months, including this one); the
    prepayment is whatever else left the pool, and

    ``SMM = prepayment / (begin_balance - scheduled_principal)``.

    Inputs are array-likes (one row per pool-month) or scalars that broadcast.
    With ``loans`` (loan count at the start of the month) and
    ``loans_prepaid``, a Wilson interval for the loan-count prepay rate is
    returned as ``smm_low`` / ``smm_high`` (balance-weighted SMM can sit
    outside it when loan sizes differ).  Curtailments and defaults are
    counted as prepayments.

    Returns a DataFrame with ``scheduled_principal``, ``prepayment``, ``smm``,
    ``cpr`` and, with counts, ``count_smm``, ``smm_low``, ``smm_high``,
    ``cpr_low``, ``cpr_high``.
    """
    b0 = np.asarray(begin_balance, dtype=float)
    b1 = np.asarray(end_balance, dtype=float)
    r = np.asarray(note_rate, dtype=float)
    n = np.asarray(remaining_term, dtype=float)
    b0, b1, r, n = np.broadcast_arrays(b0, b1, r, n)
    if np.any(b0 <= 0):
        raise ValueError("begin_balance must be positive")
    if np.any(n < 1):
        raise ValueError("remaining_term must be >= 1")
    c = r / 12.0
    with np.errstate(divide="ignore", invalid="ignore"):
        pay = np.where(c > 0, b0 * c / (1.0 - (1.0 + c) ** (-n)), b0 / n)
    sched = np.minimum(b0, pay - b0 * c)
    prepay = b0 - sched - b1
    avail = b0 - sched
    with np.errstate(divide="ignore", invalid="ignore"):
        smm = np.where(avail > 0, prepay / avail, np.nan)
    if np.any(smm < -1e-9) or np.any(smm > 1 + 1e-9):
        raise ValueError(
            "end_balance inconsistent with scheduled amortisation "
            "(negative or >100% prepayment)"
        )
    smm = np.clip(smm, 0.0, 1.0)
    out = pd.DataFrame(
        {
            "scheduled_principal": sched.ravel(),
            "prepayment": np.maximum(prepay, 0.0).ravel(),
            "smm": smm.ravel(),
        }
    )
    out["cpr"] = smm_to_cpr(out["smm"].to_numpy())
    if (loans is None) != (loans_prepaid is None):
        raise ValueError("give both loans and loans_prepaid, or neither")
    if loans is not None:
        k = np.broadcast_to(np.asarray(loans_prepaid, dtype=float), b0.shape).ravel()
        m = np.broadcast_to(np.asarray(loans, dtype=float), b0.shape).ravel()
        if np.any(m <= 0) or np.any((k < 0) | (k > m)):
            raise ValueError("need 0 <= loans_prepaid <= loans and loans > 0")
        z = stats.norm.ppf(0.5 + confidence / 2)
        p = k / m
        den = 1 + z**2 / m
        centre = (p + z**2 / (2 * m)) / den
        half = z * np.sqrt(p * (1 - p) / m + z**2 / (4 * m**2)) / den
        out["count_smm"] = p
        out["smm_low"] = np.clip(centre - half, 0, 1)
        out["smm_high"] = np.clip(centre + half, 0, 1)
        out["cpr_low"] = smm_to_cpr(out["smm_low"].to_numpy())
        out["cpr_high"] = smm_to_cpr(out["smm_high"].to_numpy())
    return out


def _curve(x, base, max_cpr, midpoint, slope):
    return base + (max_cpr - base) * stats.logistic.cdf(slope * (x - midpoint))


def fit_refi_curve(incentive, cpr, weights=None, p0=None):
    """Fit the :func:`refi_cpr` S-curve to observed speeds.

    Weighted nonlinear least squares of ``cpr`` on ``incentive`` (use the
    pool balance as ``weights`` so big pools count more).  Returns a dict with
    ``params`` (Series: base, max_cpr, midpoint, slope), ``se`` (asymptotic
    standard errors, scaled by the residual variance), ``fitted``, ``rmse``
    and ``n``.  Pass ``params`` back to :func:`refi_cpr` as keywords.
    """
    x = np.asarray(incentive, dtype=float)
    y = np.asarray(cpr, dtype=float)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("incentive and cpr must be 1-D arrays of equal length")
    ok = np.isfinite(x) & np.isfinite(y)
    w = np.ones_like(x) if weights is None else np.asarray(weights, dtype=float)
    ok &= np.isfinite(w) & (w > 0)
    x, y, w = x[ok], y[ok], w[ok]
    if len(x) < 6:
        raise ValueError("need at least 6 observations to fit the S-curve")
    if p0 is None:
        lo, hi = np.quantile(y, [0.05, 0.95])
        p0 = [max(lo, 0.0), min(max(hi, lo + 0.01), 1.0), float(np.median(x)), 400.0]
    sigma = 1.0 / np.sqrt(w / w.mean())
    popt, pcov = optimize.curve_fit(
        _curve,
        x,
        y,
        p0=p0,
        sigma=sigma,
        bounds=([0, 0, -0.1, 1.0], [1, 1, 0.1, 1e4]),
        maxfev=20000,
    )
    names = ["base", "max_cpr", "midpoint", "slope"]
    fitted = _curve(x, *popt)
    return {
        "params": pd.Series(popt, index=names),
        "se": pd.Series(np.sqrt(np.clip(np.diag(pcov), 0, None)), index=names),
        "fitted": fitted,
        "rmse": float(np.sqrt(np.average((y - fitted) ** 2, weights=w))),
        "n": int(len(x)),
    }


# --------------------------------------------------------------------------
# plots
# --------------------------------------------------------------------------


def cashflow_plot(cashflows, ax=None, title="Pool cash flows"):
    """Stacked monthly interest, scheduled principal and prepayments."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 4.5))
    m = cashflows.index.to_numpy()
    ax.stackplot(
        m,
        cashflows["interest"],
        cashflows["scheduled_principal"],
        cashflows["prepayment"],
        labels=["interest", "scheduled principal", "prepayment"],
        colors=["#9ecae1", "#3182bd", "#e6550d"],
        alpha=0.9,
    )
    ax.set_xlabel("month")
    ax.set_ylabel("cash flow")
    ax.set_title(title)
    ax.legend(loc="upper right", frameon=False)
    ax2 = ax.twinx()
    ax2.plot(m, cashflows["end_balance"], color="k", lw=1.2, label="balance")
    ax2.set_ylabel("balance")
    ax2.set_ylim(bottom=0)
    return ax.figure, ax


def price_rate_plot(profile, ax=None, title="Price vs rate shift"):
    """MBS price curve (negative convexity) against the non-callable bond."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    x = profile.index.to_numpy() * 1e4
    ax.plot(x, profile["bond_price"], color="#636363", ls="--", label="no-prepay bond")
    ax.plot(x, profile["mbs_price"], color="#3182bd", lw=2, label="MBS")
    ax.fill_between(
        x,
        profile["mbs_price"],
        profile["bond_price"],
        color="#fdae6b",
        alpha=0.4,
        label="bond - MBS (prepayment cost)",
    )
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("parallel rate shift (bp)")
    ax.set_ylabel("price per 100")
    ax.set_title(title)
    ax.legend(frameon=False)
    return ax.figure, ax


def scurve_plot(
    incentive=None,
    cpr=None,
    params=None,
    weights=None,
    ax=None,
    title="Refinancing S-curve",
):
    """Observed speeds by incentive with a fitted (or given) S-curve."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    lo, hi = -0.02, 0.03
    if incentive is not None and cpr is not None:
        x = np.asarray(incentive, dtype=float)
        s = (
            None
            if weights is None
            else 20 + 180 * np.asarray(weights) / np.max(weights)
        )
        ax.scatter(x * 1e4, cpr, s=s, alpha=0.5, color="#3182bd", label="observed")
        lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    grid = np.linspace(lo, hi, 200)
    kw = {} if params is None else dict(params)
    ax.plot(grid * 1e4, refi_cpr(grid, **kw), color="#e6550d", lw=2, label="S-curve")
    ax.set_xlabel("refinancing incentive: note rate - market rate (bp)")
    ax.set_ylabel("CPR")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title(title)
    ax.legend(frameon=False)
    return ax.figure, ax


def prepayment_dashboard(
    balance,
    note_rate,
    term,
    yield_,
    market_rate,
    pass_through_rate=None,
    age=0,
    curve=None,
    psa_speeds=(50, 100, 200, 400),
):
    """Cash flows, price-rate curve, S-curve and WAL by PSA speed in one figure."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    curve = dict(curve or {})
    cf, _ = _scenario(
        balance, note_rate, term, pass_through_rate, market_rate, 0.0, age, curve
    )
    cashflow_plot(cf, ax=axes[0, 0], title="Projected cash flows (base rates)")
    prof = price_rate_profile(
        balance,
        note_rate,
        term,
        yield_,
        market_rate,
        pass_through_rate=pass_through_rate,
        age=age,
        curve=curve,
    )
    price_rate_plot(prof, ax=axes[0, 1])
    scurve_plot(params=curve, ax=axes[1, 0])
    inc0 = note_rate - market_rate
    axes[1, 0].axvline(inc0 * 1e4, color="k", ls=":", lw=1)
    ax = axes[1, 1]
    wals = []
    for sp in psa_speeds:
        c = pool_cashflows(
            balance,
            note_rate,
            term,
            psa=sp,
            pass_through_rate=pass_through_rate,
            age=age,
        )
        wals.append(pool_analytics(c, yield_=yield_)["wal"])
    ax.bar([f"{s:g} PSA" for s in psa_speeds], wals, color="#6baed6")
    for i, v in enumerate(wals):
        ax.text(i, v, f"{v:.1f}y", ha="center", va="bottom")
    ax.set_ylabel("weighted average life (years)")
    ax.set_title("Average life by PSA speed")
    eff = effective_duration(
        balance,
        note_rate,
        term,
        yield_,
        market_rate,
        pass_through_rate=pass_through_rate,
        age=age,
        curve=curve,
    )
    fig.suptitle(
        f"Prepayment risk: effective duration {eff['duration']:.2f} "
        f"(static {eff['static_duration']:.2f}, no-prepay {eff['bond_duration']:.2f}), "
        f"effective convexity {eff['convexity']:.1f}"
    )
    fig.tight_layout()
    return fig
