"""Kelly sizing: growth-optimal leverage, its uncertainty and its drawdown risk.

The Kelly fraction ``f*`` maximises the expected log growth of wealth
``g(f) = E[log(1 + rf + f (r - rf))]``.  Betting more than ``f*`` lowers
growth *and* raises risk; betting ``2 f*`` or more has growth at or below zero.
In practice ``f*`` is estimated from a short, noisy sample, so the full Kelly
bet is usually too large.  This module computes the fraction, shows how
uncertain it is, what fractional Kelly buys in drawdown protection, and how a
point-in-time Kelly rule would actually have traded.

Sizing
    :func:`kelly_bet` - discrete win/lose bet (``p``, odds ``b``, loss ``a``):
    closed-form ``f* = p / a - q / b`` and its growth.
    :func:`kelly_fraction` - single return stream: empirical ``f*`` (exact
    maximiser of the sample mean log growth, inside the no-ruin bounds) next
    to the Gaussian approximation ``(mu - rf) / sigma^2``, with a
    moving-block bootstrap CI for ``f*``.
    :func:`multi_kelly` - several assets: empirical growth-optimal weights
    (SLSQP, optional long-only / gross leverage cap) next to the Gaussian
    ``Sigma^-1 (mu - rf)``.
    :func:`growth_curve` - empirical and Gaussian ``g(f)`` over a grid.

Uncertainty
    :func:`estimation_adjusted` - with ``n`` observations the Gaussian Kelly
    estimate has error variance ``1 / (n sigma^2)``, so the expected growth of
    betting ``c`` times the *estimated* Kelly is
    ``c S^2 - c^2 (S^2 + 1/n) / 2`` (``S`` = per-period Sharpe).  The
    fraction maximising it is ``c* = S^2 / (S^2 + 1/n)``; ``S^2`` is estimated
    without the ``1/n`` upward bias.  Returns ``c*`` and the growth table.

Drawdown risk
    :func:`prob_ever_below` - continuous-time result (Thorp): betting ``c``
    times Kelly, the probability that wealth *ever* falls to ``x`` times its
    starting value is ``x ** (2 / c - 1)`` (1 for ``c >= 2``).
    :func:`simulate_wealth` - block-bootstrap wealth paths for several Kelly
    multiples: median growth, terminal wealth quantiles, probability of a loss
    and of breaching a drawdown or a wealth floor at the horizon.

Point in time
    :func:`rolling_kelly` - leverage from a trailing window ending ``lag``
    periods before each return (no look-ahead), optional estimation shrinkage,
    leverage cap/floor and costs; compared with buy-and-hold and with the
    full-sample (look-ahead) fixed Kelly fraction.

Plots
    :func:`growth_curve_plot`, :func:`drawdown_risk_plot`,
    :func:`wealth_fan_plot`, :func:`rolling_kelly_plot`, :func:`kelly_dashboard`.

References: Kelly (1956); Thorp (2006), "The Kelly criterion in blackjack,
sports betting and the stock market"; MacLean, Thorp and Ziemba (2011);
Kunsch (1989) on the moving-block bootstrap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize

__all__ = [
    "KellyResult",
    "kelly_bet",
    "kelly_fraction",
    "multi_kelly",
    "growth_curve",
    "estimation_adjusted",
    "prob_ever_below",
    "simulate_wealth",
    "rolling_kelly",
    "growth_curve_plot",
    "drawdown_risk_plot",
    "wealth_fan_plot",
    "rolling_kelly_plot",
    "kelly_dashboard",
]

_EPS = 1e-9


# ----------------------------------------------------------------- helpers
def _as_series(returns) -> pd.Series:
    if isinstance(returns, pd.DataFrame):
        if returns.shape[1] != 1:
            raise ValueError("pass a single return series (one column)")
        returns = returns.iloc[:, 0]
    if not isinstance(returns, pd.Series):
        returns = pd.Series(np.asarray(returns, dtype=float))
    s = returns.astype(float).dropna()
    if len(s) < 3:
        raise ValueError("need at least 3 non-missing returns")
    if (s < -1).any():
        raise ValueError("simple returns cannot be below -1")
    return s


def _no_ruin_bounds(excess: np.ndarray, base: float) -> tuple[float, float]:
    """Fractions ``f`` for which ``1 + base + f * excess > 0`` for every row."""
    lo, hi = -np.inf, np.inf
    neg = excess < 0
    pos = excess > 0
    if neg.any():
        hi = np.min(-(1 + base) / excess[neg])
    if pos.any():
        lo = np.max(-(1 + base) / excess[pos])
    return float(lo), float(hi)


def _mean_log_growth(f: float, excess: np.ndarray, base: float) -> float:
    w = 1 + base + f * excess
    if np.any(w <= 0):
        return -np.inf
    return float(np.mean(np.log(w)))


def _empirical_f(
    excess: np.ndarray, base: float, max_leverage: float | None
) -> tuple[float, float, tuple[float, float]]:
    lo, hi = _no_ruin_bounds(excess, base)
    if max_leverage is not None:
        lo, hi = max(lo, -max_leverage), min(hi, max_leverage)
    if not np.isfinite(lo) or not np.isfinite(hi):
        # all excess returns share a sign: growth is monotone, so f* is the
        # bound (or unbounded without a cap)
        raise ValueError(
            "f* is unbounded (excess returns never change sign); pass max_leverage"
        )
    a = lo + (hi - lo) * 1e-7 if np.isfinite(lo) else lo
    b = hi - (hi - lo) * 1e-7
    res = optimize.minimize_scalar(
        lambda f: -_mean_log_growth(f, excess, base),
        bounds=(a, b),
        method="bounded",
        options={"xatol": 1e-10},
    )
    return float(res.x), float(-res.fun), (lo, hi)


def _block_indices(n: int, block: int, rng: np.random.Generator, size: int):
    block = max(1, min(block, n))
    nb = int(math.ceil(size / block))
    starts = rng.integers(0, n - block + 1, size=nb)
    return (starts[:, None] + np.arange(block)[None, :]).ravel()[:size]


# ----------------------------------------------------------------- sizing
def kelly_bet(p: float, b: float, a: float = 1.0) -> dict:
    """Kelly fraction for a bet winning ``b`` w.p. ``p`` and losing ``a`` otherwise.

    Returns ``f`` (fraction of wealth staked; 0 if the edge is not positive),
    ``f_unconstrained`` (may be negative), ``growth`` per bet at ``f``,
    ``edge`` (expected return per unit staked) and ``max_fraction`` (``1/a``,
    the ruin bound).
    """
    if not 0 < p < 1:
        raise ValueError("p must be in (0, 1)")
    if b <= 0 or a <= 0:
        raise ValueError("b and a must be positive")
    q = 1 - p
    f_raw = p / a - q / b
    f = max(f_raw, 0.0)
    growth = p * math.log1p(b * f) + q * math.log1p(-a * f) if f < 1 / a else -np.inf
    return {
        "f": f,
        "f_unconstrained": f_raw,
        "growth": growth,
        "edge": p * b - q * a,
        "max_fraction": 1 / a,
    }


@dataclass
class KellyResult:
    """Output of :func:`kelly_fraction`."""

    f_star: float
    growth: float
    f_gaussian: float
    growth_gaussian: float
    mean_excess: float
    variance: float
    sharpe: float
    bounds: tuple[float, float]
    n: int
    rf: float
    ci: tuple[float, float] | None = None
    boot: np.ndarray | None = field(default=None, repr=False)
    returns: pd.Series | None = field(default=None, repr=False)

    def summary(self) -> pd.Series:
        lo, hi = self.ci if self.ci is not None else (np.nan, np.nan)
        return pd.Series(
            {
                "f_star": self.f_star,
                "f_gaussian": self.f_gaussian,
                "growth_at_f_star": self.growth,
                "growth_half_kelly": (
                    _mean_log_growth(
                        self.f_star / 2, self.returns.to_numpy() - self.rf, self.rf
                    )
                    if self.returns is not None
                    else np.nan
                ),
                "ci_low": lo,
                "ci_high": hi,
                "p_f_negative": (
                    float(np.mean(self.boot < 0)) if self.boot is not None else np.nan
                ),
                "sharpe": self.sharpe,
                "no_ruin_max": self.bounds[1],
                "n": self.n,
            }
        )


def kelly_fraction(
    returns,
    rf: float = 0.0,
    max_leverage: float | None = None,
    n_boot: int = 500,
    block: int = 20,
    ci: float = 0.90,
    seed: int | None = 0,
) -> KellyResult:
    """Growth-optimal fraction for one return stream.

    ``f_star`` exactly maximises the sample ``mean(log(1 + rf + f (r - rf)))``
    over fractions that never ruin on any observed row (and within
    ``+/- max_leverage``).  ``f_gaussian`` is ``(mu - rf) / sigma^2`` and its
    growth uses ``rf + f mu_x - f^2 sigma^2 / 2``.  ``n_boot > 0`` adds a
    moving-block bootstrap CI of ``f_star`` (blocks of ``block`` periods).
    """
    s = _as_series(returns)
    x = s.to_numpy() - rf
    f, g, bounds = _empirical_f(x, rf, max_leverage)
    mu, var = float(x.mean()), float(x.var(ddof=1))
    if var <= 0:
        raise ValueError("returns have zero variance")
    fg = mu / var
    gg = rf + fg * mu - 0.5 * fg**2 * var
    res = KellyResult(
        f_star=f,
        growth=g,
        f_gaussian=fg,
        growth_gaussian=gg,
        mean_excess=mu,
        variance=var,
        sharpe=mu / math.sqrt(var),
        bounds=bounds,
        n=len(x),
        rf=rf,
        returns=s,
    )
    if n_boot > 0:
        rng = np.random.default_rng(seed)
        boot = np.empty(n_boot)
        for i in range(n_boot):
            xb = x[_block_indices(len(x), block, rng, len(x))]
            try:
                boot[i] = _empirical_f(xb, rf, max_leverage)[0]
            except ValueError:
                boot[i] = np.nan
        boot = boot[np.isfinite(boot)]
        alpha = (1 - ci) / 2
        res.boot = boot
        res.ci = (float(np.quantile(boot, alpha)), float(np.quantile(boot, 1 - alpha)))
    return res


def growth_curve(returns, fractions=None, rf: float = 0.0) -> pd.DataFrame:
    """Empirical and Gaussian per-period log growth over a grid of fractions.

    Fractions that would ruin on an observed row get ``-inf`` empirical growth.
    The default grid spans 0 to 2.5 times the empirical Kelly fraction.
    """
    s = _as_series(returns)
    x = s.to_numpy() - rf
    mu, var = float(x.mean()), float(x.var(ddof=1))
    if fractions is None:
        try:
            f_star = _empirical_f(x, rf, None)[0]
        except ValueError:
            f_star = mu / var
        fractions = np.linspace(min(0.0, 2.5 * f_star), max(0.0, 2.5 * f_star), 101)
    fractions = np.asarray(fractions, dtype=float)
    emp = np.array([_mean_log_growth(f, x, rf) for f in fractions])
    gau = rf + fractions * mu - 0.5 * fractions**2 * var
    return pd.DataFrame(
        {"fraction": fractions, "empirical": emp, "gaussian": gau}
    ).set_index("fraction")


def multi_kelly(
    returns: pd.DataFrame,
    rf: float = 0.0,
    long_only: bool = False,
    max_gross: float | None = None,
) -> pd.DataFrame:
    """Growth-optimal weights for several assets.

    Maximises ``mean(log(1 + rf + w . (r - rf)))`` with SLSQP (``long_only``
    forces ``w >= 0``; ``max_gross`` caps ``sum |w|``).  The ``gaussian``
    column is the unconstrained ``Sigma^-1 (mu - rf)``.  Returns a frame of
    weights with a ``growth`` row (per-period sample log growth).
    """
    if not isinstance(returns, pd.DataFrame) or returns.shape[1] < 1:
        raise ValueError("pass a DataFrame of asset returns (one column per asset)")
    df = returns.astype(float).dropna()
    if len(df) < df.shape[1] + 2:
        raise ValueError("too few rows for the number of assets")
    x = df.to_numpy() - rf
    mu = x.mean(axis=0)
    cov = np.cov(x, rowvar=False).reshape(len(mu), len(mu))
    w_g = np.linalg.solve(cov, mu)

    def neg_growth(w):
        port = 1 + rf + x @ w
        if np.any(port <= _EPS):
            return 1e6 * (1 + np.sum(np.maximum(_EPS - port, 0)))
        return -float(np.mean(np.log(port)))

    def neg_grad(w):
        port = 1 + rf + x @ w
        if np.any(port <= _EPS):
            return np.zeros_like(w)
        return -(x / port[:, None]).mean(axis=0)

    cons = [{"type": "ineq", "fun": lambda w: 1 + rf + x @ w - 1e-6}]
    if max_gross is not None:
        # smooth version of sum|w| <= cap via split is overkill for SLSQP;
        # sqrt(w^2 + eps) keeps the constraint differentiable
        cons.append(
            {"type": "ineq", "fun": lambda w: max_gross - np.sum(np.sqrt(w**2 + 1e-12))}
        )
    bounds = [(0.0, None)] * len(mu) if long_only else None
    w0 = np.zeros(len(mu))
    res = optimize.minimize(
        neg_growth,
        w0,
        jac=neg_grad,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"maxiter": 500, "ftol": 1e-14},
    )
    w = res.x
    out = pd.DataFrame(
        {"empirical": w, "gaussian": w_g}, index=list(df.columns)
    ).astype(float)
    g_emp = -neg_growth(w)
    port_g = 1 + rf + x @ w_g
    g_gau = float(np.mean(np.log(port_g))) if np.all(port_g > 0) else -np.inf
    out.loc["growth"] = [g_emp, g_gau]
    out.attrs["converged"] = bool(res.success)
    return out


# ----------------------------------------------------------- uncertainty
def estimation_adjusted(returns, rf: float = 0.0, multiples=None) -> dict:
    """Kelly multiple that maximises expected growth given estimation error.

    Uses the Gaussian model with known variance: the estimated Kelly
    ``mu_hat / sigma^2`` has error variance ``1 / (n sigma^2)``, so betting
    ``c`` times it earns ``c S^2 - c^2 (S^2 + 1/n) / 2`` per period in
    expectation (``S^2`` = squared per-period Sharpe).  ``S^2`` is estimated
    as ``max(S_hat^2 - 1/n, 0)`` to remove its upward bias.

    Returns ``c_star`` (0 when no edge is detectable), ``sharpe2`` (unbiased),
    ``sharpe2_naive``, ``n`` and a ``table`` with naive (no estimation error)
    and expected growth for each multiple.
    """
    s = _as_series(returns)
    x = s.to_numpy() - rf
    n = len(x)
    s2_naive = float(x.mean() ** 2 / x.var(ddof=1))
    s2 = max(s2_naive - 1 / n, 0.0)
    c_star = s2 / (s2 + 1 / n) if s2 > 0 else 0.0
    if multiples is None:
        multiples = np.round(np.linspace(0, 2, 21), 2)
    c = np.asarray(multiples, dtype=float)
    table = pd.DataFrame(
        {
            "naive_growth": s2 * (c - c**2 / 2),
            "expected_growth": c * s2 - c**2 * (s2 + 1 / n) / 2,
        },
        index=pd.Index(c, name="kelly_multiple"),
    )
    return {
        "c_star": c_star,
        "sharpe2": s2,
        "sharpe2_naive": s2_naive,
        "n": n,
        "table": table,
    }


# -------------------------------------------------------- drawdown risk
def prob_ever_below(x, kelly_multiple):
    """Probability that wealth ever falls to ``x`` times its start.

    Continuous-time lognormal result for betting ``c`` times the Kelly
    fraction: ``x ** (2 / c - 1)``; it is 1 for ``c >= 2`` (growth <= 0).
    Broadcasts over ``x`` in (0, 1) and ``kelly_multiple`` > 0.
    """
    x = np.asarray(x, dtype=float)
    c = np.asarray(kelly_multiple, dtype=float)
    if np.any((x <= 0) | (x >= 1)):
        raise ValueError("x must be in (0, 1)")
    if np.any(c <= 0):
        raise ValueError("kelly_multiple must be positive")
    expo = 2 / c - 1
    out = np.where(expo <= 0, 1.0, np.power(x, np.maximum(expo, 0)))
    return float(out) if out.ndim == 0 else out


def simulate_wealth(
    returns,
    multiples=(0.25, 0.5, 1.0, 1.5, 2.0),
    horizon: int = 252,
    n_paths: int = 2000,
    block: int = 20,
    rf: float = 0.0,
    f_star: float | None = None,
    drawdown: float = 0.5,
    floor: float = 0.5,
    seed: int | None = 0,
    keep_paths: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict]:
    """Block-bootstrap wealth paths for several Kelly multiples.

    Each path resamples ``horizon`` returns in blocks; every multiple ``c``
    stakes ``c * f_star`` on the same resampled path, so results are directly
    comparable.  Returns one row per multiple with the median per-period log
    growth, terminal wealth quantiles (5/50/95%), ``p_loss`` (terminal wealth
    < 1), ``p_drawdown`` (peak-to-trough drop of at least ``drawdown``),
    ``p_below_floor`` (wealth ever <= ``floor``) and ``p_ruin`` (a step that
    wipes out wealth).  With ``keep_paths`` the log-wealth paths are also
    returned (dict multiple -> array ``n_paths x (horizon + 1)``).
    """
    s = _as_series(returns)
    x = s.to_numpy() - rf
    if f_star is None:
        f_star = kelly_fraction(s, rf=rf, n_boot=0).f_star
    rng = np.random.default_rng(seed)
    idx = np.stack(
        [_block_indices(len(x), block, rng, horizon) for _ in range(n_paths)]
    )
    xs = x[idx]
    rows, paths = [], {}
    for c in multiples:
        gross = 1 + rf + c * f_star * xs
        ruined = (gross <= 0).any(axis=1)
        logw = _ruin_paths(gross)
        terminal = np.exp(logw[:, -1])
        peak = np.maximum.accumulate(logw, axis=1)
        with np.errstate(invalid="ignore"):
            gap = logw - peak
        gap[~np.isfinite(gap)] = -np.inf
        max_dd = 1 - np.exp(np.min(gap, axis=1))
        rows.append(
            {
                "kelly_multiple": c,
                "fraction": c * f_star,
                "median_growth": float(np.median(logw[:, -1]) / horizon),
                "wealth_p05": float(np.quantile(terminal, 0.05)),
                "wealth_p50": float(np.quantile(terminal, 0.50)),
                "wealth_p95": float(np.quantile(terminal, 0.95)),
                "p_loss": float(np.mean(terminal < 1)),
                "p_drawdown": float(np.mean(max_dd >= drawdown)),
                "p_below_floor": float(
                    np.mean(np.min(logw, axis=1) <= math.log(floor))
                ),
                "p_ruin": float(np.mean(ruined)),
            }
        )
        if keep_paths:
            paths[c] = logw
    table = pd.DataFrame(rows).set_index("kelly_multiple")
    table.attrs.update(f_star=f_star, horizon=horizon, drawdown=drawdown, floor=floor)
    return (table, paths) if keep_paths else table


def _ruin_paths(gross: np.ndarray) -> np.ndarray:
    """Log-wealth rows (with leading 0) for paths that hit zero wealth."""
    dead = np.cumsum(gross <= 0, axis=1) > 0
    lw = np.cumsum(np.log(np.where(dead, 1.0, gross)), axis=1)
    lw[dead] = -np.inf
    return np.concatenate([np.zeros((len(gross), 1)), lw], axis=1)


# ------------------------------------------------------- point in time
def rolling_kelly(
    returns,
    window: int = 252,
    fraction: float = 0.5,
    lag: int = 1,
    rf: float = 0.0,
    max_leverage: float = 3.0,
    min_leverage: float = 0.0,
    shrink: bool = False,
    cost_bps: float = 0.0,
    expanding: bool = False,
) -> pd.DataFrame:
    """Point-in-time Kelly leverage and the strategy it implies.

    The leverage applied to return ``t`` is ``fraction * mu / sigma^2``
    estimated on the ``window`` rows ending ``lag`` rows before ``t`` (all
    earlier rows when ``expanding``), multiplied by the estimation-error
    factor ``S^2 / (S^2 + 1/n)`` when ``shrink``, and clipped to
    ``[min_leverage, max_leverage]``.  Costs are ``cost_bps`` per unit of
    leverage traded.  Columns: ``ret``, ``leverage``, ``turnover``,
    ``strategy`` (net), ``log_wealth`` and ``log_wealth_hold`` (buy-and-hold).
    The frame's ``attrs['summary']`` compares per-period log growth of the rule,
    buy-and-hold and a fixed ``fraction`` of the Kelly fraction fitted on the
    whole live sample (same leverage clip; ``look_ahead`` flagged).
    """
    if lag < 1:
        raise ValueError("lag must be >= 1 (lag 0 would use the return being sized)")
    s = _as_series(returns)
    x = s - rf
    roll = x.expanding(min_periods=window) if expanding else x.rolling(window)
    mu = roll.mean().shift(lag)
    var = roll.var(ddof=1).shift(lag)
    n = (
        x.expanding().count() if expanding else pd.Series(window, index=x.index)
    ).shift(lag)
    raw = mu / var
    if shrink:
        s2 = (mu**2 / var - 1 / n).clip(lower=0)
        raw = raw * (s2 / (s2 + 1 / n)).fillna(0)
    lev = (fraction * raw).clip(lower=min_leverage, upper=max_leverage)
    lev = lev.where(mu.notna())
    turnover = lev.diff().abs().fillna(lev.abs())
    strat = rf + lev * x - turnover * cost_bps / 1e4
    out = pd.DataFrame(
        {"ret": s, "leverage": lev, "turnover": turnover, "strategy": strat}
    ).dropna(subset=["leverage"])
    if out.empty:
        raise ValueError("window + lag leaves no out-of-sample rows")
    gross = 1 + out["strategy"]
    out["log_wealth"] = np.log(gross.clip(lower=1e-300)).cumsum()
    out["log_wealth_hold"] = np.log1p(out["ret"]).cumsum()
    live = s.loc[out.index]
    cap = max_leverage / fraction if fraction > 0 else None
    try:
        f_full = _empirical_f(live.to_numpy() - rf, rf, cap)[0]
        fixed_lev = float(np.clip(fraction * f_full, min_leverage, max_leverage))
    except ValueError:
        fixed_lev = np.nan
    fixed = rf + fixed_lev * (live - rf)
    m = len(out)
    summary = pd.DataFrame(
        {
            "growth": [
                out["log_wealth"].iloc[-1] / m,
                out["log_wealth_hold"].iloc[-1] / m,
                float(np.log1p(fixed).sum()) / m if np.isfinite(fixed_lev) else np.nan,
            ],
            "mean_leverage": [out["leverage"].mean(), 1.0, fixed_lev],
            "volatility": [out["strategy"].std(), out["ret"].std(), fixed.std()],
            "max_drawdown": [
                _max_dd(out["log_wealth"]),
                _max_dd(out["log_wealth_hold"]),
                _max_dd(np.log1p(fixed).cumsum()),
            ],
            "look_ahead": [False, False, True],
        },
        index=["rolling_kelly", "buy_and_hold", "full_sample_kelly"],
    )
    out.attrs["summary"] = summary
    out.attrs["params"] = dict(
        window=window, fraction=fraction, lag=lag, shrink=shrink, expanding=expanding
    )
    return out


def _max_dd(logw) -> float:
    lw = np.concatenate([[0.0], np.asarray(logw, dtype=float)])
    return float(1 - np.exp(np.min(lw - np.maximum.accumulate(lw))))


# ------------------------------------------------------------------ plots
def _ax(ax):
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4.5))
    return ax.figure, ax


def growth_curve_plot(returns, result: KellyResult | None = None, rf=0.0, ax=None):
    """Growth vs fraction: empirical and Gaussian curves, f*, half Kelly, CI band."""
    fig, ax = _ax(ax)
    if result is None:
        result = kelly_fraction(returns, rf=rf, n_boot=300)
    curve = growth_curve(returns, rf=rf)
    emp = curve["empirical"].replace(-np.inf, np.nan)
    ax.plot(curve.index, emp, color="#1f4e79", lw=2, label="empirical g(f)")
    ax.plot(curve.index, curve["gaussian"], color="#c55a11", ls="--", label="gaussian")
    if result.ci is not None:
        ax.axvspan(*result.ci, color="#1f4e79", alpha=0.12, label="f* bootstrap CI")
    ax.axvline(result.f_star, color="#1f4e79", lw=1)
    ax.axvline(result.f_star / 2, color="#548235", ls=":", label="half Kelly")
    ax.axhline(rf, color="grey", lw=0.8)
    ax.set_xlabel("fraction of wealth (leverage)")
    ax.set_ylabel("log growth per period")
    ax.set_title(f"Kelly growth curve (f* = {result.f_star:.2f})")
    ax.legend(fontsize=8)
    return fig, ax


def drawdown_risk_plot(multiples=(0.25, 0.5, 0.75, 1.0, 1.5), ax=None):
    """P(wealth ever falls to x of start) vs x for several Kelly multiples."""
    fig, ax = _ax(ax)
    xs = np.linspace(0.05, 0.95, 91)
    for c in multiples:
        g = c * (2 - c)
        ax.plot(
            1 - xs,
            prob_ever_below(xs, c),
            label=f"{c:g}x Kelly (growth {g:.0%} of max)",
        )
    ax.set_xlabel("loss from starting wealth")
    ax.set_ylabel("probability ever reached")
    ax.set_ylim(0, 1.02)
    ax.set_title("Fractional Kelly drawdown risk (continuous-time)")
    ax.legend(fontsize=8)
    return fig, ax


def wealth_fan_plot(returns, multiples=(0.5, 1.0, 2.0), horizon=252, ax=None, **kw):
    """Median and 5-95% bootstrap wealth paths for several Kelly multiples."""
    fig, ax = _ax(ax)
    table, paths = simulate_wealth(
        returns, multiples=multiples, horizon=horizon, keep_paths=True, **kw
    )
    t = np.arange(horizon + 1)
    for c, lw in paths.items():
        w = np.exp(lw)
        (line,) = ax.plot(t, np.median(w, axis=0), label=f"{c:g}x Kelly")
        ax.fill_between(
            t,
            np.quantile(w, 0.05, axis=0),
            np.quantile(w, 0.95, axis=0),
            color=line.get_color(),
            alpha=0.12,
        )
    ax.set_yscale("log")
    ax.axhline(1, color="grey", lw=0.8)
    ax.set_xlabel("periods")
    ax.set_ylabel("wealth (log scale)")
    ax.set_title("Bootstrap wealth paths: median and 5-95%")
    ax.legend(fontsize=8)
    return fig, ax


def rolling_kelly_plot(result: pd.DataFrame, axes=None):
    """Leverage path (top) and log wealth vs buy-and-hold (bottom)."""
    if axes is None:
        fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    else:
        fig = axes[0].figure
    axes[0].plot(result.index, result["leverage"], color="#1f4e79", lw=1)
    axes[0].set_ylabel("leverage")
    p = result.attrs.get("params", {})
    axes[0].set_title(
        f"Point-in-time Kelly ({p.get('fraction', '?')}x, window {p.get('window', '?')})"
    )
    axes[1].plot(result.index, result["log_wealth"], label="rolling Kelly")
    axes[1].plot(result.index, result["log_wealth_hold"], label="buy and hold")
    axes[1].set_ylabel("log wealth")
    axes[1].legend(fontsize=8)
    return fig, axes


def kelly_dashboard(returns, window: int = 252, fraction: float = 0.5, rf=0.0):
    """Growth curve, drawdown risk, wealth fan and point-in-time backtest."""
    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(3, 2)
    res = kelly_fraction(returns, rf=rf, n_boot=300)
    growth_curve_plot(returns, res, rf=rf, ax=fig.add_subplot(gs[0, 0]))
    drawdown_risk_plot(ax=fig.add_subplot(gs[0, 1]))
    wealth_fan_plot(returns, rf=rf, ax=fig.add_subplot(gs[1, 0]), n_paths=500)
    adj = estimation_adjusted(returns, rf=rf)
    ax = fig.add_subplot(gs[1, 1])
    adj["table"].plot(ax=ax)
    ax.axvline(adj["c_star"], color="k", ls=":", lw=1)
    ax.set_title(
        f"Growth vs Kelly multiple with estimation error (c* = {adj['c_star']:.2f})"
    )
    ax.set_ylabel("expected log growth per period")
    roll = rolling_kelly(returns, window=window, fraction=fraction, rf=rf)
    rolling_kelly_plot(
        roll, axes=[fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])]
    )
    fig.tight_layout()
    return fig
