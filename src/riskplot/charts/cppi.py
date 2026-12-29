"""Portfolio insurance (CPPI / TIPP): floors, multipliers and gap risk.

Constant proportion portfolio insurance keeps a risky exposure of
``E = m * max(V - F, 0)`` - a multiple ``m`` of the *cushion* above a floor
``F`` - and holds the rest in a safe asset.  With continuous rebalancing the
floor can never be breached; with discrete rebalancing it is breached whenever
the risky asset falls by more than ``1 / m`` within one rebalancing period
(*gap risk*).  TIPP ratchets the floor up to a fraction of the running peak
wealth.  This module backtests the rule point in time, measures gap risk
analytically and from the data, sweeps the multiplier on bootstrap paths and
draws the convex payoff.

Backtest
    :func:`cppi_backtest` - exposure is set at the *start* of each period
    from wealth and floor known then (no look-ahead), with a leverage cap,
    an optional rebalancing band, proportional costs, a floor that accrues at
    the safe rate and an optional TIPP ratchet.  Records every floor breach
    and its gap loss and compares with buy-and-hold.

Gap risk
    :func:`gap_risk` - lognormal per-period breach probability
    ``P(r < -1/m) = Phi((log(1 - 1/m) - (mu - sigma^2/2) dt) / (sigma sqrt dt))``
    and the probability of at least one breach over a horizon (an upper bound
    when the leverage cap binds, because a capped exposure needs a larger
    fall to breach).
    :func:`empirical_gap_frequency` - share of observed returns below
    ``-1/m`` with Clopper-Pearson intervals, and the largest multiplier the
    worst observed period would have survived.

Multiplier choice
    :func:`multiplier_sweep` - moving-block bootstrap risky paths (common
    random numbers across multipliers): terminal wealth quantiles,
    probability of ending below and of ever breaching the floor, expected
    shortfall below the floor, mean exposure, versus buy-and-hold and a
    constant-mix portfolio with the same mean exposure.

Payoff
    :func:`cppi_payoff` - continuous-time terminal value under geometric
    Brownian motion: ``V_T = F_T + C_0 (S_T/S_0)^m exp(-(m-1)(r + m sigma^2/2) T)``.

Plots
    :func:`cppi_path_plot`, :func:`gap_risk_plot`, :func:`multiplier_sweep_plot`,
    :func:`payoff_plot`, :func:`cppi_dashboard`.

References: Black and Jones (1987); Perold and Sharpe (1988); Estep and
Kritzman (1988) on TIPP; Black and Perold (1992); Cont and Tankov (2009) on
gap risk; Kunsch (1989) on the moving-block bootstrap.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "cppi_backtest",
    "gap_risk",
    "empirical_gap_frequency",
    "multiplier_sweep",
    "cppi_payoff",
    "cppi_path_plot",
    "gap_risk_plot",
    "multiplier_sweep_plot",
    "payoff_plot",
    "cppi_dashboard",
]


# ----------------------------------------------------------------- helpers
def _as_series(returns) -> pd.Series:
    if isinstance(returns, pd.DataFrame):
        if returns.shape[1] != 1:
            raise ValueError("pass a single risky return series (one column)")
        returns = returns.iloc[:, 0]
    if not isinstance(returns, pd.Series):
        returns = pd.Series(np.asarray(returns, dtype=float))
    s = returns.astype(float).dropna()
    if len(s) < 2:
        raise ValueError("need at least 2 non-missing returns")
    if (s < -1).any():
        raise ValueError("simple returns cannot be below -1")
    return s


def _safe_array(rf, index: pd.Index) -> np.ndarray:
    if isinstance(rf, pd.Series):
        out = rf.reindex(index).astype(float)
        if out.isna().any():
            raise ValueError("rf series must cover every return date")
        return out.to_numpy()
    rf = np.asarray(rf, dtype=float)
    if rf.ndim == 0:
        return np.full(len(index), float(rf))
    if rf.shape != (len(index),):
        raise ValueError("rf must be a scalar or match the returns length")
    return rf


def _check_params(multiplier, floor, max_leverage, tipp, band, cost_bps):
    if multiplier < 0:
        raise ValueError("multiplier must be >= 0")
    if not 0 <= floor < 1:
        raise ValueError("floor is a fraction of initial wealth in [0, 1)")
    if max_leverage is not None and max_leverage <= 0:
        raise ValueError("max_leverage must be positive (or None for no cap)")
    if tipp is not None and not 0 < tipp < 1:
        raise ValueError("tipp is a fraction of peak wealth in (0, 1)")
    if band is not None and band < 0:
        raise ValueError("band must be >= 0")
    if cost_bps < 0:
        raise ValueError("cost_bps must be >= 0")


def _simulate(
    R: np.ndarray,
    rf: np.ndarray,
    multiplier: float,
    floor: float,
    max_leverage: float | None,
    tipp: float | None,
    band: float | None,
    cost_bps: float,
    accrue_floor: bool,
) -> dict[str, np.ndarray]:
    """Vectorised CPPI over paths. ``R`` is (n_paths, T); ``rf`` is (T,)."""
    n, T = R.shape
    V = np.ones(n)
    F = np.full(n, float(floor))
    peak = np.ones(n)
    E = np.zeros(n)  # risky holding (value) carried into the period
    cap = np.inf if max_leverage is None else float(max_leverage)
    out = {
        k: np.empty((n, T))
        for k in ("wealth", "floor", "exposure", "turnover", "cost", "gap")
    }
    breach = np.zeros((n, T), dtype=bool)
    for t in range(T):
        cushion = np.maximum(V - F, 0.0)
        target = np.minimum(multiplier * cushion, cap * V)
        if band is None:
            trade = np.ones(n, dtype=bool)
        else:
            trade = np.abs(target - E) > band * V + 1e-15
            trade |= cushion <= 0  # always de-risk once the cushion is gone
        new_E = np.where(trade, target, E)
        traded = np.abs(new_E - E)
        cost = traded * cost_bps / 1e4
        B = V - new_E - cost
        started_above = V > F + 1e-12
        out["exposure"][:, t] = new_E / V
        out["turnover"][:, t] = traded / V
        out["cost"][:, t] = cost / V
        E = new_E * (1 + R[:, t])
        V = E + B * (1 + rf[t])
        if accrue_floor:
            F = F * (1 + rf[t])
        if tipp is not None:
            peak = np.maximum(peak, V)
            F = np.maximum(F, tipp * peak)
        gap = np.maximum(F - V, 0.0)
        breach[:, t] = started_above & (gap > 1e-12)
        out["wealth"][:, t] = V
        out["floor"][:, t] = F
        out["gap"][:, t] = gap
    out["breach"] = breach
    return out


def _max_drawdown(w: np.ndarray) -> float:
    w = np.concatenate([[1.0], w])
    peak = np.maximum.accumulate(w)
    return float(np.max(1 - w / peak))


def _block_paths(r: np.ndarray, n_paths: int, horizon: int, block: int, rng):
    n = len(r)
    block = max(1, min(block, n))
    n_blocks = math.ceil(horizon / block)
    starts = rng.integers(0, n - block + 1, size=(n_paths, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_paths, -1)
    return r[idx[:, :horizon]]


# ----------------------------------------------------------------- backtest
def cppi_backtest(
    returns,
    multiplier: float = 4.0,
    floor: float = 0.8,
    rf=0.0,
    max_leverage: float | None = 1.0,
    tipp: float | None = None,
    band: float | None = None,
    cost_bps: float = 0.0,
    accrue_floor: bool = True,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """Point-in-time CPPI (or TIPP) backtest on one risky return series.

    Wealth starts at 1 in cash.  At the start of period ``t`` the target
    exposure ``min(m * max(V - F, 0), max_leverage * V)`` is computed from
    wealth and floor *known then*; the period's risky return ``r_t`` and safe
    return ``rf_t`` are applied afterwards.  ``floor`` is a fraction of
    initial wealth; with ``accrue_floor`` it grows at the safe rate (a
    zero-coupon guarantee).  ``tipp`` ratchets the floor up to ``tipp`` times
    the running peak wealth.  With ``band`` the portfolio is only rebalanced
    when the exposure drifts more than ``band`` (fraction of wealth) from
    target, except that it always de-risks once the cushion is gone.
    ``cost_bps`` is charged on traded notional.

    Returns a DataFrame indexed like ``returns`` with columns ``wealth``,
    ``floor``, ``cushion``, ``exposure`` (start-of-period risky weight),
    ``risky_return``, ``cppi_return``, ``turnover``, ``cost``, ``gap_loss``
    (``max(F - V, 0)`` at the end of the period) and ``breach`` (period that
    started above the floor and ended below it).  ``attrs["summary"]`` holds a
    CPPI vs buy-and-hold table and ``attrs["params"]`` the inputs.
    """
    _check_params(multiplier, floor, max_leverage, tipp, band, cost_bps)
    s = _as_series(returns)
    rfa = _safe_array(rf, s.index)
    sim = _simulate(
        s.to_numpy()[None, :],
        rfa,
        multiplier,
        floor,
        max_leverage,
        tipp,
        band,
        cost_bps,
        accrue_floor,
    )
    w = sim["wealth"][0]
    prev = np.concatenate([[1.0], w[:-1]])
    df = pd.DataFrame(
        {
            "wealth": w,
            "floor": sim["floor"][0],
            "cushion": w - sim["floor"][0],
            "exposure": sim["exposure"][0],
            "risky_return": s.to_numpy(),
            "cppi_return": w / prev - 1,
            "turnover": sim["turnover"][0],
            "cost": sim["cost"][0],
            "gap_loss": sim["gap"][0],
            "breach": sim["breach"][0],
        },
        index=s.index,
    )
    bh = np.cumprod(1 + s.to_numpy())
    df.attrs["summary"] = _summary(df, bh, periods_per_year)
    df.attrs["params"] = dict(
        multiplier=multiplier,
        floor=floor,
        max_leverage=max_leverage,
        tipp=tipp,
        band=band,
        cost_bps=cost_bps,
        accrue_floor=accrue_floor,
    )
    return df


def _summary(df: pd.DataFrame, bh: np.ndarray, ppy: int) -> pd.DataFrame:
    def stats_for(w, r):
        n = len(r)
        total = w[-1] - 1
        ann = w[-1] ** (ppy / n) - 1 if w[-1] > 0 else -1.0
        vol = float(np.std(r, ddof=1) * np.sqrt(ppy)) if n > 1 else np.nan
        return dict(
            total_return=total,
            ann_return=ann,
            ann_vol=vol,
            max_drawdown=_max_drawdown(w),
            worst_period=float(np.min(r)),
        )

    cppi = stats_for(df["wealth"].to_numpy(), df["cppi_return"].to_numpy())
    cppi.update(
        mean_exposure=float(df["exposure"].mean()),
        share_cash_locked=float((df["exposure"] <= 1e-12).mean()),
        n_breaches=int(df["breach"].sum()),
        max_gap_loss=float(df["gap_loss"].max()),
        min_wealth_over_floor=(
            float((df["wealth"] / df["floor"]).min())
            if (df["floor"] > 0).all()
            else np.nan
        ),
        ends_above_floor=bool(df["wealth"].iloc[-1] >= df["floor"].iloc[-1] - 1e-12),
        turnover=float(df["turnover"].sum()),
        total_cost=float(df["cost"].sum()),
    )
    hold = stats_for(bh, df["risky_return"].to_numpy())
    hold.update(mean_exposure=1.0, share_cash_locked=0.0)
    return pd.DataFrame({"cppi": cppi, "buy_and_hold": hold}).T


# ----------------------------------------------------------------- gap risk
def gap_risk(
    multipliers,
    sigma: float,
    mu: float = 0.0,
    periods_per_year: int = 252,
    rebalance_every: int = 1,
    horizon_years: float = 1.0,
) -> pd.DataFrame:
    """Lognormal gap risk by multiplier.

    ``sigma`` and ``mu`` are *annual* volatility and drift of the risky
    asset; rebalancing happens every ``rebalance_every`` periods.  For each
    multiplier the per-rebalance breach probability is
    ``P(S_{t+dt}/S_t - 1 < -1/m)`` (zero for ``m <= 1``) and
    ``p_horizon = 1 - (1 - p)^k`` with ``k`` rebalances in the horizon,
    treating the exposure as uncapped (an upper bound otherwise).  Also
    reports the expected number of breaches and the crash size ``1/m``.
    """
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    if rebalance_every < 1 or periods_per_year < 1:
        raise ValueError("rebalance_every and periods_per_year must be >= 1")
    m = np.atleast_1d(np.asarray(multipliers, dtype=float))
    if (m < 0).any():
        raise ValueError("multipliers must be >= 0")
    dt = rebalance_every / periods_per_year
    k = max(1, int(round(horizon_years / dt)))
    with np.errstate(divide="ignore", invalid="ignore"):
        thresh = np.where(m > 1, np.log1p(-1.0 / np.where(m > 1, m, 2.0)), -np.inf)
    z = (thresh - (mu - 0.5 * sigma**2) * dt) / (sigma * math.sqrt(dt))
    p = np.where(m > 1, stats.norm.cdf(z), 0.0)
    return pd.DataFrame(
        {
            "crash_size": np.where(m > 0, 1 / np.where(m > 0, m, 1), np.inf),
            "p_per_rebalance": p,
            "p_horizon": -np.expm1(k * np.log1p(-p)),
            "expected_breaches": k * p,
        },
        index=pd.Index(m, name="multiplier"),
    )


def empirical_gap_frequency(returns, multipliers, alpha: float = 0.05) -> pd.DataFrame:
    """Share of observed returns that would have gapped through the floor.

    For each multiplier ``m`` counts periods with ``r < -1/m`` and gives a
    two-sided Clopper-Pearson ``1 - alpha`` interval.  ``attrs["max_safe_multiplier"]``
    is ``1 / |worst return|``, the largest multiplier the worst observed
    period would not have breached (inf if no period lost money).
    """
    s = _as_series(returns)
    m = np.atleast_1d(np.asarray(multipliers, dtype=float))
    n = len(s)
    r = s.to_numpy()
    rows = []
    for mi in m:
        k = int((r < -1 / mi).sum()) if mi > 1 else 0
        lo = stats.beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
        hi = stats.beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
        rows.append(dict(n_gaps=k, frequency=k / n, ci_low=lo, ci_high=hi))
    out = pd.DataFrame(rows, index=pd.Index(m, name="multiplier"))
    worst = float(r.min())
    out.attrs["max_safe_multiplier"] = 1 / -worst if worst < 0 else np.inf
    out.attrs["n"] = n
    return out


# ----------------------------------------------------------------- sweep
def multiplier_sweep(
    returns,
    multipliers=(1, 2, 3, 4, 6, 8, 12),
    floor: float = 0.8,
    rf=0.0,
    horizon: int | None = 252,
    n_paths: int = 1000,
    block: int = 20,
    max_leverage: float | None = 1.0,
    tipp: float | None = None,
    cost_bps: float = 0.0,
    seed: int | None = 0,
) -> pd.DataFrame:
    """CPPI outcomes by multiplier on moving-block bootstrap paths.

    The same resampled risky paths are used for every multiplier and for the
    benchmarks.  ``rf`` must be a scalar per-period rate here.  Rows are
    ``m=<multiplier>``, ``buy_and_hold`` and ``constant_mix`` (rebalanced
    every period to the mean exposure of the middle multiplier).  Columns:
    terminal wealth mean and 5/50/95% quantiles, ``p_end_below_floor``,
    ``p_any_breach``, ``shortfall_given_breach`` (mean ``F - V`` at the end
    when below), ``mean_exposure`` and ``p_loss``.
    """
    s = _as_series(returns)
    if np.ndim(rf) != 0:
        raise ValueError("multiplier_sweep takes a scalar per-period rf")
    horizon = len(s) if horizon is None else int(horizon)
    if horizon < 1 or n_paths < 1:
        raise ValueError("horizon and n_paths must be >= 1")
    rng = np.random.default_rng(seed)
    R = _block_paths(s.to_numpy(), n_paths, horizon, block, rng)
    rfa = np.full(horizon, float(rf))
    rows = {}

    def describe(V_T, F_T, any_breach, expo):
        below = V_T < F_T - 1e-12
        short = (F_T - V_T)[below]
        q = np.quantile(V_T, [0.05, 0.5, 0.95])
        return dict(
            mean=float(V_T.mean()),
            q05=q[0],
            median=q[1],
            q95=q[2],
            p_loss=float((V_T < 1).mean()),
            p_end_below_floor=float(below.mean()),
            p_any_breach=float(np.mean(any_breach)),
            shortfall_given_breach=float(short.mean()) if short.size else 0.0,
            mean_exposure=float(expo),
        )

    expos = {}
    F_T = None
    for m in multipliers:
        _check_params(m, floor, max_leverage, tipp, None, cost_bps)
        sim = _simulate(
            R, rfa, float(m), floor, max_leverage, tipp, None, cost_bps, True
        )
        F_T = sim["floor"][:, -1]
        expos[m] = sim["exposure"].mean()
        rows[f"m={m:g}"] = describe(
            sim["wealth"][:, -1], F_T, sim["breach"].any(axis=1), expos[m]
        )
    F_fixed = floor * (1 + float(rf)) ** horizon
    bh = np.prod(1 + R, axis=1)
    bh_paths = np.cumprod(1 + R, axis=1)
    floor_path = floor * np.cumprod(np.full(horizon, 1 + float(rf)))
    rows["buy_and_hold"] = describe(
        bh, np.full(n_paths, F_fixed), (bh_paths < floor_path).any(axis=1), 1.0
    )
    ms = list(multipliers)
    w = float(expos[ms[len(ms) // 2]]) if ms else 0.5
    cm_paths = np.cumprod(1 + w * R + (1 - w) * float(rf), axis=1)
    rows["constant_mix"] = describe(
        cm_paths[:, -1],
        np.full(n_paths, F_fixed),
        (cm_paths < floor_path).any(axis=1),
        w,
    )
    out = pd.DataFrame(rows).T
    out.attrs.update(floor=floor, horizon=horizon, n_paths=n_paths, constant_mix_w=w)
    return out


# ----------------------------------------------------------------- payoff
def cppi_payoff(
    s_ratio,
    multiplier: float,
    floor: float,
    sigma: float,
    r: float = 0.0,
    T: float = 1.0,
) -> np.ndarray:
    """Continuous-time CPPI terminal value (initial wealth 1) vs ``S_T / S_0``.

    With continuous rebalancing, no leverage cap, a floor accruing at the
    continuously compounded rate ``r`` and GBM volatility ``sigma``, the
    cushion is ``C_T = C_0 (S_T/S_0)^m exp(-(m - 1)(r + m sigma^2 / 2) T)``
    and ``V_T = F_0 e^{rT} + C_T``.
    """
    x = np.asarray(s_ratio, dtype=float)
    if (x <= 0).any():
        raise ValueError("s_ratio must be positive")
    c0 = 1 - floor
    m = float(multiplier)
    cT = c0 * x**m * np.exp(-(m - 1) * (r + m * sigma**2 / 2) * T)
    return floor * math.exp(r * T) + cT


# ----------------------------------------------------------------- plots
def cppi_path_plot(bt: pd.DataFrame, axes=None):
    """Wealth vs floor vs buy-and-hold (top) and risky exposure (bottom)."""
    if axes is None:
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1, ax2 = axes
    bh = (1 + bt["risky_return"]).cumprod()
    ax1.plot(bt.index, bt["wealth"], label="CPPI", lw=1.4)
    ax1.plot(bt.index, bh, label="buy and hold", lw=1, alpha=0.7)
    ax1.plot(bt.index, bt["floor"], label="floor", color="k", ls="--", lw=1)
    b = bt.index[bt["breach"].to_numpy()]
    if len(b):
        ax1.scatter(b, bt.loc[b, "wealth"], color="red", zorder=3, label="breach")
    p = bt.attrs.get("params", {})
    ax1.set_title(
        f"CPPI m={p.get('multiplier', '?')}, floor={p.get('floor', '?')}"
        + (f", TIPP {p['tipp']}" if p.get("tipp") else "")
    )
    ax1.set_ylabel("wealth")
    ax1.legend(fontsize=8)
    ax2.fill_between(bt.index, bt["exposure"], step="pre", alpha=0.5)
    ax2.set_ylabel("risky weight")
    ax2.set_ylim(bottom=0)
    return ax1.figure


def gap_risk_plot(
    returns=None,
    multipliers=np.arange(1, 21),
    sigma: float | None = None,
    mu: float = 0.0,
    periods_per_year: int = 252,
    ax=None,
):
    """Per-period breach probability by multiplier: lognormal vs observed."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    m = np.asarray(multipliers, dtype=float)
    if sigma is None:
        if returns is None:
            raise ValueError("pass returns or sigma")
        s = _as_series(returns)
        sigma = float(s.std(ddof=1) * math.sqrt(periods_per_year))
        mu = float(s.mean() * periods_per_year)
    g = gap_risk(m, sigma, mu, periods_per_year)
    ax.plot(m, g["p_per_rebalance"], marker="o", ms=3, label="lognormal")
    if returns is not None:
        e = empirical_gap_frequency(returns, m)
        ax.plot(m, e["frequency"], marker="s", ms=3, label="observed")
        ax.fill_between(m, e["ci_low"], e["ci_high"], alpha=0.2)
        ms = e.attrs["max_safe_multiplier"]
        if np.isfinite(ms):
            ax.axvline(ms, color="k", ls=":", lw=1, label=f"worst day: m<{ms:.1f}")
    ax.set_yscale("symlog", linthresh=1e-5)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("multiplier m")
    ax.set_ylabel("P(gap through floor) per period")
    ax.set_title("Gap risk: fall larger than 1/m in one period")
    ax.legend(fontsize=8)
    return ax.figure


def multiplier_sweep_plot(sweep: pd.DataFrame, ax=None):
    """Terminal wealth 5-95% range and median by multiplier, with breach odds."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(sweep))
    ax.vlines(x, sweep["q05"], sweep["q95"], lw=6, alpha=0.4)
    ax.plot(x, sweep["median"], "o", color="k", label="median")
    if "floor" in sweep.attrs:
        ax.axhline(sweep.attrs["floor"], color="k", ls="--", lw=1, label="floor")
    ax.set_xticks(x, sweep.index, rotation=30, fontsize=8)
    ax.set_ylabel("terminal wealth (5-95%)")
    ax2 = ax.twinx()
    ax2.plot(x, sweep["p_any_breach"], color="red", marker="x", label="P(breach)")
    ax2.set_ylabel("P(ever below floor)", color="red")
    ax2.set_ylim(0, max(0.05, float(sweep["p_any_breach"].max()) * 1.2))
    ax.set_title("CPPI outcomes by multiplier (bootstrap)")
    ax.legend(fontsize=8, loc="upper left")
    return ax.figure


def payoff_plot(
    returns=None,
    multiplier: float = 4.0,
    floor: float = 0.8,
    sigma: float = 0.2,
    T: float = 1.0,
    horizon: int = 252,
    n_paths: int = 500,
    seed: int | None = 0,
    ax=None,
):
    """Convex CPPI payoff vs the risky asset's gross return.

    Draws the continuous-time curve and, if ``returns`` are given, bootstrap
    (discrete daily, leverage-capped) outcomes over ``horizon`` periods.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    if returns is not None:
        s = _as_series(returns)
        sigma = float(s.std(ddof=1) * math.sqrt(252))
        R = _block_paths(
            s.to_numpy(), n_paths, horizon, 20, np.random.default_rng(seed)
        )
        sim = _simulate(
            R, np.zeros(horizon), multiplier, floor, 1.0, None, None, 0.0, True
        )
        ax.scatter(
            np.prod(1 + R, axis=1),
            sim["wealth"][:, -1],
            s=6,
            alpha=0.4,
            label="bootstrap (capped, daily)",
        )
        T = horizon / 252
    x = np.linspace(0.4, 1.8, 200)
    if returns is not None:
        gross = np.prod(1 + R, axis=1)
        x = np.linspace(max(0.05, gross.min()), gross.max(), 200)
    ax.plot(
        x, cppi_payoff(x, multiplier, floor, sigma, 0.0, T), label="continuous CPPI"
    )
    ax.plot(x, x, color="grey", ls=":", label="risky asset")
    ax.axhline(floor, color="k", ls="--", lw=1)
    ax.set_xlabel("risky asset S_T / S_0")
    ax.set_ylabel("CPPI wealth")
    ax.set_title(f"CPPI payoff (m={multiplier:g}, floor={floor:g})")
    ax.legend(fontsize=8)
    return ax.figure


def cppi_dashboard(
    returns, multiplier: float = 4.0, floor: float = 0.8, tipp: float | None = None
):
    """Backtest path, gap risk, multiplier sweep and payoff on one figure."""
    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(3, 2)
    bt = cppi_backtest(returns, multiplier=multiplier, floor=floor, tipp=tipp)
    cppi_path_plot(bt, axes=[fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0])])
    gap_risk_plot(returns, ax=fig.add_subplot(gs[1, 1]))
    sweep = multiplier_sweep(returns, floor=floor, tipp=tipp, n_paths=400)
    multiplier_sweep_plot(sweep, ax=fig.add_subplot(gs[2, 0]))
    payoff_plot(
        returns,
        multiplier=multiplier,
        floor=floor,
        n_paths=300,
        ax=fig.add_subplot(gs[2, 1]),
    )
    fig.tight_layout()
    return fig
