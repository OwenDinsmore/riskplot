"""Structural (Merton / KMV) credit risk from equity prices.

How far is a firm from default, judging only from its share price, equity
volatility and debt?  Merton (1974) treats equity as a call option on the
firm's assets struck at the face value of debt.  Inverting that option gives
the unobserved asset value and asset volatility, and from them the distance
to default (DD), the default probability, the risky-debt value and the credit
spread the model implies.

Functions
---------
:func:`merton_equity`
    Forward model: equity value, equity volatility, debt value, spread and
    default probabilities from asset value ``V`` and asset volatility
    ``sigma_V``.
:func:`solve_merton`
    One-date inversion of the two Merton equations
    ``E = V N(d1) - D e^{-rT} N(d2)`` and ``sigma_E E = N(d1) sigma_V V``
    for ``(V, sigma_V)`` (nested Brent root finding, so it can't wander off to
    negative values).
:func:`iterative_merton`
    KMV / Vassalou-Xing (2004) iterative estimator from a daily equity
    series: invert ``V_t`` each day with a trial ``sigma_V``, re-estimate
    ``sigma_V`` (and the drift ``mu``) from the implied asset returns, repeat
    until it converges.  Uses only the data passed in.
:func:`rolling_merton`
    Point-in-time DD/PD history: re-runs :func:`iterative_merton` on a
    trailing window ending at each evaluation date, so a value at date ``t``
    uses nothing after ``t``.
:func:`naive_dd`
    Bharath & Shumway (2008) closed-form "naive" distance to default (no
    solving), a robustness benchmark.
:func:`kmv_default_point`
    The KMV default point: short-term debt plus half the long-term debt.
:func:`first_passage_pd`
    Black-Cox style probability that assets touch a flat barrier at any time
    before the horizon (always >= the Merton terminal PD).
:func:`credit_spread_curve`
    Model spread term structure across maturities.

Plots
-----
:func:`asset_distribution_plot` (the classic KMV picture: simulated asset
paths, the lognormal asset density at the horizon and the default point),
:func:`dd_history_plot`, :func:`spread_term_structure_plot`,
:func:`pd_sensitivity_heatmap` and the 2x2 :func:`merton_dashboard`.  All
return ``(fig, ax)`` (``(fig, axes)`` for the dashboard).

Conventions
-----------
Rates and volatilities are annual and continuously compounded; ``T`` is in
years.  ``D`` is the face value of debt due at ``T`` (for KMV-style use, pass
the default point).  "Physical" DD and PD use the asset drift ``mu``;
"risk-neutral" ones use ``r`` (``N(-d2)``, the probability embedded in the
spread).  Physical Merton PDs are known to understate default rates for
investment-grade firms; KMV maps DD to empirical default frequencies instead.
Treat the PD as a ranking measure unless you calibrate it.

References
----------
Merton, R. (1974). On the pricing of corporate debt. Journal of Finance 29.
Black, F. & Cox, J. (1976). Valuing corporate securities: some effects of
bond indenture provisions. Journal of Finance 31.
Crosbie, P. & Bohn, J. (2003). Modeling default risk. Moody's KMV.
Vassalou, M. & Xing, Y. (2004). Default risk in equity returns. Journal of
Finance 59.
Bharath, S. & Shumway, T. (2008). Forecasting default with the Merton
distance to default model. Review of Financial Studies 21.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

__all__ = [
    "MertonResult",
    "merton_equity",
    "solve_merton",
    "iterative_merton",
    "IterativeMertonResult",
    "rolling_merton",
    "naive_dd",
    "kmv_default_point",
    "first_passage_pd",
    "credit_spread_curve",
    "asset_distribution_plot",
    "dd_history_plot",
    "spread_term_structure_plot",
    "pd_sensitivity_heatmap",
    "merton_dashboard",
]

_N = stats.norm.cdf


def _check_positive(**kwargs) -> None:
    for name, value in kwargs.items():
        arr = np.asarray(value, dtype=float)
        if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
            raise ValueError(f"{name} must be finite and > 0, got {value!r}")


def _d1d2(V, sigma, D, r, T):
    V, sigma, D, r, T = (np.asarray(x, dtype=float) for x in (V, sigma, D, r, T))
    s = sigma * np.sqrt(T)
    d1 = (np.log(V / D) + (r + 0.5 * sigma**2) * T) / s
    return d1, d1 - s


def _call(V, sigma, D, r, T):
    d1, d2 = _d1d2(V, sigma, D, r, T)
    return V * _N(d1) - D * np.exp(-r * T) * _N(d2), d1, d2


# ---------------------------------------------------------------------------
# Forward model and one-date inversion
# ---------------------------------------------------------------------------


@dataclass
class MertonResult:
    """Merton model quantities for one firm at one date.

    ``dd`` / ``pd`` are physical (drift ``mu``); ``dd_rn`` / ``pd_rn`` are
    risk-neutral (``d2`` and ``N(-d2)``).  ``spread`` is the continuously
    compounded yield spread of the risky zero-coupon debt over ``r``;
    ``recovery`` is the expected recovery per unit of face value given
    default (risk-neutral).
    """

    asset_value: float
    asset_vol: float
    equity_value: float
    equity_vol: float
    debt_face: float
    debt_value: float
    rate: float
    horizon: float
    mu: float
    leverage: float
    dd: float
    pd: float
    dd_rn: float
    pd_rn: float
    spread: float
    recovery: float
    delta: float

    def to_dict(self) -> dict:
        return asdict(self)

    def to_series(self) -> pd.Series:
        return pd.Series(self.to_dict())

    def summary(self) -> str:
        return (
            f"V={self.asset_value:,.4g} sigma_V={self.asset_vol:.2%} "
            f"leverage={self.leverage:.1%} DD={self.dd:.2f} PD={self.pd:.3%} "
            f"(risk-neutral {self.pd_rn:.3%}) spread={self.spread * 1e4:.0f}bp"
        )


def merton_equity(
    V: float,
    sigma_V: float,
    D: float,
    r: float = 0.0,
    T: float = 1.0,
    mu: float | None = None,
) -> MertonResult:
    """Merton quantities from asset value ``V`` and asset volatility ``sigma_V``.

    ``mu`` is the physical asset drift used for ``dd``/``pd``; it defaults to
    ``r`` (then physical and risk-neutral measures coincide).
    """
    _check_positive(V=V, sigma_V=sigma_V, D=D, T=T)
    mu = r if mu is None else float(mu)
    E, d1, d2 = _call(V, sigma_V, D, r, T)
    E, d1, d2 = float(E), float(d1), float(d2)
    pv_debt = D * np.exp(-r * T)
    B = float(V - E)
    with np.errstate(divide="ignore"):
        spread = float(-np.log(B / pv_debt) / T) if B > 0 else np.inf
    n_d1 = float(_N(d1))
    eq_vol = n_d1 * V * sigma_V / E if E > 0 else np.inf
    dd = (np.log(V / D) + (mu - 0.5 * sigma_V**2) * T) / (sigma_V * np.sqrt(T))
    pd_rn = float(_N(-d2))
    rec = float(V * np.exp(r * T) * _N(-d1) / (D * pd_rn)) if pd_rn > 0 else np.nan
    return MertonResult(
        asset_value=float(V),
        asset_vol=float(sigma_V),
        equity_value=E,
        equity_vol=float(eq_vol),
        debt_face=float(D),
        debt_value=B,
        rate=float(r),
        horizon=float(T),
        mu=mu,
        leverage=float(pv_debt / V),
        dd=float(dd),
        pd=float(_N(-dd)),
        dd_rn=d2,
        pd_rn=pd_rn,
        spread=max(spread, 0.0),
        recovery=rec,
        delta=n_d1,
    )


def _invert_V(E, sigma, D, r, T, tol=1e-10, max_iter=200):
    """Asset value(s) with Merton equity value ``E`` (vectorised Newton).

    The call value is increasing and convex in ``V`` and the start
    ``E + D e^{-rT}`` is never below the root, so Newton decreases
    monotonically to it.
    """
    E, D, r = (np.asarray(x, dtype=float) for x in (E, D, r))
    V = E + D * np.exp(-r * T)
    for _ in range(max_iter):
        c, d1, _ = _call(V, sigma, D, r, T)
        delta = np.maximum(_N(d1), 1e-300)
        step = (c - E) / delta
        V = np.maximum(V - step, E)  # V can never be below E
        if np.all(np.abs(step) <= tol * np.maximum(V, 1.0)):
            break
    return V


def solve_merton(
    E: float,
    sigma_E: float,
    D: float,
    r: float = 0.0,
    T: float = 1.0,
    mu: float | None = None,
) -> MertonResult:
    """Implied asset value and volatility from equity value and volatility.

    Solves ``E = V N(d1) - D e^{-rT} N(d2)`` and ``sigma_E E = N(d1) sigma_V V``.
    For each trial ``sigma_V`` the first equation pins down ``V`` (Newton,
    monotone); Brent's method then finds the ``sigma_V`` matching
    ``sigma_E``.  Raises ``ValueError`` if no solution exists (equity
    volatility too low for the leverage: ``sigma_E`` must exceed the value
    implied as ``sigma_V -> 0``).
    """
    _check_positive(E=E, sigma_E=sigma_E, D=D, T=T)

    def gap(s):
        V = float(_invert_V(E, s, D, r, T))
        d1, _ = _d1d2(V, s, D, r, T)
        return float(_N(d1) * V * s / E) - sigma_E

    lo, hi = 1e-6, max(5.0, 2 * sigma_E)
    g_lo, g_hi = gap(lo), gap(hi)
    if g_lo > 0 or g_hi < 0:
        raise ValueError(
            f"no Merton solution for E={E}, sigma_E={sigma_E}, D={D}: "
            f"implied equity vol spans [{g_lo + sigma_E:.4g}, {g_hi + sigma_E:.4g}]"
        )
    s = optimize.brentq(gap, lo, hi, xtol=1e-12)
    V = float(_invert_V(E, s, D, r, T))
    return merton_equity(V, s, D, r, T, mu=mu)


# ---------------------------------------------------------------------------
# Time-series estimation
# ---------------------------------------------------------------------------


@dataclass
class IterativeMertonResult:
    """Output of :func:`iterative_merton`.

    ``history`` has one row per date: equity, debt, implied asset value,
    leverage, DD/PD (physical and risk-neutral) and spread, all computed with
    the converged ``asset_vol`` and ``mu``.
    """

    asset_vol: float
    mu: float
    equity_vol: float
    n_iter: int
    converged: bool
    history: pd.DataFrame

    @property
    def latest(self) -> pd.Series:
        return self.history.iloc[-1]


def _as_series(x, index, name) -> pd.Series:
    if isinstance(x, pd.Series):
        s = x.reindex(index)
        if s.isna().any():
            raise ValueError(f"{name} has missing values on the equity dates")
        return s.astype(float)
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 0:
        return pd.Series(float(arr), index=index)
    if len(arr) != len(index):
        raise ValueError(f"{name} length {len(arr)} != equity length {len(index)}")
    return pd.Series(arr, index=index)


def iterative_merton(
    equity: pd.Series,
    debt,
    r=0.0,
    T: float = 1.0,
    periods_per_year: int = 252,
    tol: float = 1e-6,
    max_iter: int = 100,
) -> IterativeMertonResult:
    """KMV / Vassalou-Xing iterative estimation of asset volatility and DD.

    Parameters
    ----------
    equity
        Market value of equity (price x shares) per period, a Series with a
        date-like index (or array).
    debt
        Default point / face value of debt: scalar or a series aligned to
        ``equity`` (e.g. forward-filled quarterly balance-sheet values; see
        :func:`kmv_default_point`).
    r
        Risk-free rate(s), scalar or aligned series.
    T
        Horizon in years (1 is standard).
    periods_per_year
        Sampling frequency of ``equity`` (252 daily, 52 weekly, 12 monthly).

    Starting from ``sigma_V = sigma_E E / (E + D)``, each iteration inverts
    ``V_t`` from ``E_t`` and replaces ``sigma_V`` with the annualised standard
    deviation of ``log V_t`` changes, stopping when it moves by less than
    ``tol``.  The drift is ``mu = mean(dlog V) * periods_per_year +
    sigma_V^2 / 2``.
    """
    if not isinstance(equity, pd.Series):
        equity = pd.Series(np.asarray(equity, dtype=float))
    equity = equity.astype(float)
    if len(equity) < 3:
        raise ValueError("need at least 3 equity observations")
    _check_positive(equity=equity.to_numpy(), T=T, periods_per_year=periods_per_year)
    D = _as_series(debt, equity.index, "debt")
    _check_positive(debt=D.to_numpy())
    rr = _as_series(r, equity.index, "r")

    E = equity.to_numpy()
    Dv, rv = D.to_numpy(), rr.to_numpy()
    eq_ret = np.diff(np.log(E))
    sigma_E = float(np.std(eq_ret, ddof=1) * np.sqrt(periods_per_year))
    if not sigma_E > 0:
        raise ValueError("equity series has zero volatility")
    sigma = sigma_E * float(np.mean(E / (E + Dv)))
    converged = False
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        V = _invert_V(E, sigma, Dv, rv, T)
        new = float(np.std(np.diff(np.log(V)), ddof=1) * np.sqrt(periods_per_year))
        new = max(new, 1e-8)
        if abs(new - sigma) < tol:
            sigma = new
            converged = True
            break
        sigma = new
    if not converged:
        warnings.warn(
            f"iterative_merton did not converge in {max_iter} iterations",
            RuntimeWarning,
            stacklevel=2,
        )
    V = _invert_V(E, sigma, Dv, rv, T)
    mu = float(np.mean(np.diff(np.log(V))) * periods_per_year + 0.5 * sigma**2)
    hist = _history_frame(equity.index, E, Dv, rv, V, sigma, mu, T)
    return IterativeMertonResult(
        asset_vol=sigma,
        mu=mu,
        equity_vol=sigma_E,
        n_iter=n_iter,
        converged=converged,
        history=hist,
    )


def _history_frame(index, E, D, r, V, sigma, mu, T) -> pd.DataFrame:
    _, d1, d2 = _call(V, sigma, D, r, T)
    s = sigma * np.sqrt(T)
    dd = (np.log(V / D) + (mu - 0.5 * sigma**2) * T) / s
    pv = D * np.exp(-r * T)
    B = np.maximum(V - E, 1e-300)
    spread = np.maximum(-np.log(B / pv) / T, 0.0)
    return pd.DataFrame(
        {
            "equity": E,
            "debt": D,
            "asset_value": V,
            "asset_vol": sigma,
            "mu": mu,
            "leverage": pv / V,
            "dd": dd,
            "pd": _N(-dd),
            "dd_rn": d2,
            "pd_rn": _N(-d2),
            "spread": spread,
            "horizon": float(T),
        },
        index=index,
    )


def rolling_merton(
    equity: pd.Series,
    debt,
    r=0.0,
    T: float = 1.0,
    window: int = 252,
    step: int = 21,
    periods_per_year: int = 252,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Point-in-time DD/PD history from a trailing estimation window.

    At every ``step``-th date (and always the last one) the iterative
    estimator runs on the ``window`` observations ending at that date, and
    the row reports that date's asset value, asset volatility, drift, DD, PD
    and spread.  Nothing after the evaluation date is used, so the history can
    be backtested against later defaults or spreads.  ``min_periods``
    (default ``window``) is the shortest window allowed at the start.
    """
    if not isinstance(equity, pd.Series):
        equity = pd.Series(np.asarray(equity, dtype=float))
    if window < 3 or step < 1:
        raise ValueError("window must be >= 3 and step >= 1")
    min_periods = window if min_periods is None else int(min_periods)
    if min_periods < 3:
        raise ValueError("min_periods must be >= 3")
    D = _as_series(debt, equity.index, "debt")
    rr = _as_series(r, equity.index, "r")
    n = len(equity)
    ends = list(range(min_periods - 1, n, step))
    if not ends:
        raise ValueError(f"need at least min_periods={min_periods} observations")
    if ends[-1] != n - 1:
        ends.append(n - 1)
    rows = []
    for end in ends:
        start = max(0, end - window + 1)
        sl = slice(start, end + 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            res = iterative_merton(
                equity.iloc[sl],
                D.iloc[sl],
                rr.iloc[sl],
                T=T,
                periods_per_year=periods_per_year,
            )
        row = res.history.iloc[-1].to_dict()
        row["equity_vol"] = res.equity_vol
        row["converged"] = bool(res.converged)
        row["window"] = end - start + 1
        rows.append(row)
    return pd.DataFrame(rows, index=equity.index[ends])


def naive_dd(
    equity: float,
    debt: float,
    equity_vol: float,
    past_return: float,
    T: float = 1.0,
) -> dict:
    """Bharath & Shumway (2008) naive distance to default.

    ``sigma_D = 0.05 + 0.25 sigma_E``; asset value ``E + F``; asset vol the
    value-weighted average of equity and debt vol; drift = the firm's past
    one-year equity return.  Returns ``dd``, ``pd`` and ``asset_vol``.
    Vectorises over array inputs.
    """
    _check_positive(equity=equity, debt=debt, equity_vol=equity_vol, T=T)
    E, F, sE, mu = (
        np.asarray(x, dtype=float) for x in (equity, debt, equity_vol, past_return)
    )
    sD = 0.05 + 0.25 * sE
    sV = E / (E + F) * sE + F / (E + F) * sD
    dd = (np.log((E + F) / F) + (mu - 0.5 * sV**2) * T) / (sV * np.sqrt(T))
    pd_ = _N(-dd)
    if dd.ndim == 0:
        return {"dd": float(dd), "pd": float(pd_), "asset_vol": float(sV)}
    return {"dd": dd, "pd": pd_, "asset_vol": sV}


def kmv_default_point(short_term_debt, long_term_debt, long_term_weight: float = 0.5):
    """KMV default point: short-term debt + ``long_term_weight`` x long-term debt."""
    if not 0 <= long_term_weight <= 1:
        raise ValueError("long_term_weight must be in [0, 1]")
    std = short_term_debt
    ltd = long_term_debt
    if isinstance(std, pd.Series) or isinstance(ltd, pd.Series):
        return std + long_term_weight * ltd
    return np.asarray(std, dtype=float) + long_term_weight * np.asarray(
        ltd, dtype=float
    )


def first_passage_pd(
    V: float,
    sigma_V: float,
    barrier: float,
    T: float = 1.0,
    mu: float = 0.0,
):
    """Probability that GBM assets hit ``barrier`` at any time before ``T``.

    Black-Cox flat barrier with drift ``m = mu - sigma^2/2``:
    ``N((ln(K/V) - mT)/(s)) + (K/V)^{2m/sigma^2} N((ln(K/V) + mT)/s)``,
    ``s = sigma sqrt(T)``.  Equals 1 if ``V <= barrier``.  Pass ``mu=r`` for
    the risk-neutral version.  Vectorises over ``V``/``sigma_V``/``T``.
    """
    _check_positive(V=V, sigma_V=sigma_V, barrier=barrier, T=T)
    V, sig, K, T, mu = (
        np.asarray(x, dtype=float) for x in (V, sigma_V, barrier, T, mu)
    )
    m = mu - 0.5 * sig**2
    s = sig * np.sqrt(T)
    lk = np.log(K / V)
    with np.errstate(over="ignore", invalid="ignore"):
        p = _N((lk - m * T) / s) + np.exp(2 * m * lk / sig**2) * _N((lk + m * T) / s)
    p = np.where(V <= K, 1.0, np.clip(np.nan_to_num(p, nan=1.0), 0.0, 1.0))
    return float(p) if p.ndim == 0 else p


def credit_spread_curve(
    V: float,
    sigma_V: float,
    D: float,
    r: float = 0.0,
    maturities=None,
) -> pd.DataFrame:
    """Merton spread, risk-neutral PD and recovery across maturities.

    The same face value ``D`` is assumed due at each maturity.  Low leverage
    gives an upward-sloping curve, high leverage a humped one and a firm
    already under water (``V < D e^{-rT}``) a downward-sloping one.
    """
    if maturities is None:
        maturities = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10])
    rows = []
    for t in np.asarray(maturities, dtype=float):
        res = merton_equity(V, sigma_V, D, r, t)
        rows.append(
            {
                "maturity": t,
                "spread": res.spread,
                "pd_rn": res.pd_rn,
                "recovery": res.recovery,
            }
        )
    return pd.DataFrame(rows).set_index("maturity")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def _ax(ax, figsize=(8, 5)):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def asset_distribution_plot(
    result: MertonResult,
    n_paths: int = 30,
    seed: int | None = 0,
    ax=None,
):
    """KMV picture: simulated asset paths, horizon density and default point.

    Paths follow GBM with the result's ``mu`` and ``asset_vol`` over
    ``horizon``.  The lognormal density of ``V_T`` is drawn sideways at the
    horizon with the part below the default point shaded (its area is the
    physical PD), and the DD is annotated.
    """
    fig, ax = _ax(ax, (9, 5.5))
    V0, s, mu, T, D = (
        result.asset_value,
        result.asset_vol,
        result.mu,
        result.horizon,
        result.debt_face,
    )
    rng = np.random.default_rng(seed)
    steps = 100
    dt = T / steps
    t = np.linspace(0, T, steps + 1)
    z = rng.standard_normal((n_paths, steps))
    logp = np.cumsum((mu - 0.5 * s**2) * dt + s * np.sqrt(dt) * z, axis=1)
    paths = V0 * np.exp(np.hstack([np.zeros((n_paths, 1)), logp]))
    ax.plot(t, paths.T, color="0.6", lw=0.7, alpha=0.6)
    ax.plot(
        t, V0 * np.exp(mu * t), color="tab:blue", lw=2, label="Expected asset value"
    )
    ax.axhline(D, color="tab:red", ls="--", lw=1.5, label="Default point")

    m = np.log(V0) + (mu - 0.5 * s**2) * T
    sd = s * np.sqrt(T)
    lo = min(np.exp(m - 3.1 * sd), D * 0.8, paths.min())
    hi = max(np.exp(m + 3.1 * sd), paths.max())
    y = np.linspace(lo, hi, 400)
    dens = stats.lognorm.pdf(y, sd, scale=np.exp(m))
    width = 0.25 * T
    x = T + width * dens / dens.max()
    ax.plot(x, y, color="tab:blue", lw=1.5)
    below = y <= D
    ax.fill_betweenx(
        y[below], T, x[below], color="tab:red", alpha=0.4, label=f"PD = {result.pd:.2%}"
    )
    ax.annotate(
        "",
        xy=(T * 1.02, D),
        xytext=(T * 1.02, V0 * np.exp(mu * T)),
        arrowprops={"arrowstyle": "<->", "color": "black"},
    )
    ax.text(
        T * 1.03, (D + V0 * np.exp(mu * T)) / 2, f"DD = {result.dd:.2f}σ", va="center"
    )
    ax.set_xlim(0, T + width * 1.15)
    ax.set_ylim(lo, hi * 1.02)
    ax.set_xlabel("Years")
    ax.set_ylabel("Asset value")
    ax.set_title("Merton asset value distribution and default point")
    ax.legend(loc="upper left", fontsize=8)
    return fig, ax


def dd_history_plot(
    history: pd.DataFrame, ax=None, risk_neutral: bool = False, log_pd: bool = True
):
    """Distance to default over time with PD on a secondary (log) axis.

    ``history`` is :attr:`IterativeMertonResult.history` or the output of
    :func:`rolling_merton`.
    """
    for col in ("dd", "pd"):
        if col not in history:
            raise ValueError(f"history needs a {col!r} column")
    fig, ax = _ax(ax, (10, 4.5))
    dd_col, pd_col = ("dd_rn", "pd_rn") if risk_neutral else ("dd", "pd")
    ax.plot(
        history.index,
        history[dd_col],
        color="tab:blue",
        lw=1.6,
        label="Distance to default",
    )
    ax.set_ylabel("Distance to default (σ)", color="tab:blue")
    ax2 = ax.twinx()
    ax2.plot(
        history.index, history[pd_col], color="tab:red", lw=1.2, alpha=0.8, label="PD"
    )
    if log_pd and (history[pd_col] > 0).any():
        ax2.set_yscale("log")
    ax2.set_ylabel("Default probability", color="tab:red")
    ax.set_title(
        "Merton distance to default" + (" (risk-neutral)" if risk_neutral else "")
    )
    ax.grid(alpha=0.3)
    ax.twin_ax = ax2
    return fig, ax


def spread_term_structure_plot(
    V: float,
    sigma_V: float,
    debts,
    r: float = 0.0,
    maturities=None,
    ax=None,
):
    """Merton credit-spread curves for several debt levels (leverages)."""
    fig, ax = _ax(ax)
    if maturities is None:
        maturities = np.linspace(0.1, 10, 60)
    for D in np.atleast_1d(debts):
        curve = credit_spread_curve(V, sigma_V, float(D), r, maturities)
        lev = float(D) / V
        ax.plot(curve.index, curve["spread"] * 1e4, lw=1.8, label=f"D/V = {lev:.0%}")
    ax.set_xlabel("Maturity (years)")
    ax.set_ylabel("Spread (bp)")
    ax.set_title(f"Merton credit spread term structure (σ_V = {sigma_V:.0%})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    return fig, ax


def pd_sensitivity_heatmap(
    leverages=None,
    asset_vols=None,
    r: float = 0.0,
    mu: float | None = None,
    T: float = 1.0,
    ax=None,
    annotate: bool = True,
):
    """Merton PD across leverage (``D / V``) and asset volatility.

    Returns ``(fig, ax)``; the PD grid is attached as ``ax.pd_grid``.
    """
    leverages = (
        np.linspace(0.2, 0.95, 8) if leverages is None else np.asarray(leverages, float)
    )
    asset_vols = (
        np.linspace(0.05, 0.5, 10)
        if asset_vols is None
        else np.asarray(asset_vols, float)
    )
    mu = r if mu is None else mu
    L, S = np.meshgrid(leverages, asset_vols, indexing="ij")
    dd = (np.log(1 / L) + (mu - 0.5 * S**2) * T) / (S * np.sqrt(T))
    grid = pd.DataFrame(_N(-dd), index=leverages, columns=asset_vols)
    grid.index.name, grid.columns.name = "leverage", "asset_vol"
    fig, ax = _ax(ax, (9, 5.5))
    with np.errstate(divide="ignore"):
        shown = np.log10(np.clip(grid.to_numpy(), 1e-6, 1))
    im = ax.imshow(
        shown, aspect="auto", cmap="RdYlGn_r", origin="lower", vmin=-6, vmax=0
    )
    ax.set_xticks(range(len(asset_vols)), [f"{v:.0%}" for v in asset_vols])
    ax.set_yticks(range(len(leverages)), [f"{v:.0%}" for v in leverages])
    ax.set_xlabel("Asset volatility")
    ax.set_ylabel("Leverage D / V")
    ax.set_title(f"Merton {T:g}y default probability")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("log10 PD")
    if annotate:
        for i in range(len(leverages)):
            for j in range(len(asset_vols)):
                p = grid.iat[i, j]
                txt = (
                    f"{p:.0%}" if p >= 0.01 else (f"{p:.1e}" if p >= 1e-6 else "<1e-6")
                )
                ax.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="white" if shown[i, j] > -1.5 else "black",
                )
    ax.pd_grid = grid
    return fig, ax


def merton_dashboard(
    history: pd.DataFrame,
    result: MertonResult | None = None,
    figsize=(14, 9),
):
    """2x2 dashboard: DD/PD history, asset vs equity vs debt, horizon asset
    distribution and spread term structure at the latest date."""
    for col in ("equity", "debt", "asset_value", "asset_vol", "dd", "pd"):
        if col not in history:
            raise ValueError(f"history needs a {col!r} column")
    if result is None:
        last = history.iloc[-1]
        mu = float(last["mu"]) if "mu" in history else 0.0
        result = _row_result(last, mu)
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    dd_history_plot(history, ax=axes[0, 0])
    ax = axes[0, 1]
    ax.plot(
        history.index, history["asset_value"], label="Asset value (implied)", lw=1.6
    )
    ax.plot(history.index, history["equity"], label="Equity", lw=1.2)
    ax.plot(
        history.index,
        history["debt"],
        label="Default point",
        lw=1.2,
        ls="--",
        color="tab:red",
    )
    ax.set_title("Implied asset value vs equity and debt")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    asset_distribution_plot(result, ax=axes[1, 0])
    lev = result.debt_face / result.asset_value
    debts = sorted(
        {
            result.debt_face,
            result.asset_value * min(lev * 1.5, 0.98),
            result.asset_value * lev * 0.5,
        }
    )
    spread_term_structure_plot(
        result.asset_value, result.asset_vol, debts, r=result.rate, ax=axes[1, 1]
    )
    fig.tight_layout()
    return fig, axes


def _row_result(row: pd.Series, mu: float = 0.0) -> MertonResult:
    """Rebuild a :class:`MertonResult` from one history row."""
    T = float(row["horizon"]) if "horizon" in row else 1.0
    # recover r from leverage = D e^{-rT} / V
    r = float(-np.log(row["leverage"] * row["asset_value"] / row["debt"]) / T)
    return merton_equity(
        float(row["asset_value"]),
        float(row["asset_vol"]),
        float(row["debt"]),
        r,
        T,
        mu=mu,
    )
