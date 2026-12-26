"""Pairs trading and cointegration spread risk.

A pairs (statistical-arbitrage) position is long one asset and short a
hedge-ratio multiple of another.  Its risk is not the volatility of either leg
but whether the spread keeps mean-reverting: how fast it reverts, whether the
cointegrating relation is stable, how far the spread can run against an open
position, and how much of a backtest's edge survives point-in-time estimation.

Everything here is numpy/scipy only.

Estimation
    * :func:`engle_granger` -- two-step Engle-Granger cointegration test.
      OLS hedge ratio with intercept, ADF on the residuals (lag order by
      AIC/BIC or fixed), MacKinnon (2010) response-surface critical values for
      the two-variable case and an optional simulated p-value.
    * :func:`eg_null_distribution` -- simulated null distribution of the EG
      statistic for independent random walks of a given length (one draw
      serves every pair of that length, so screening is cheap).
    * :func:`half_life` -- AR(1)/Ornstein-Uhlenbeck fit of a spread: mean
      reversion speed, half-life with a confidence interval, long-run mean and
      equilibrium volatility.
    * :func:`rolling_hedge_ratio` -- trailing-window OLS hedge ratios.
    * :func:`kalman_hedge_ratio` -- time-varying hedge ratio and intercept by
      Kalman filter with one-step-ahead (point-in-time) spread z-scores.
    * :func:`cointegration_stability` -- rolling EG statistics against the
      window-length critical value: does the relation hold through time?
    * :func:`screen_pairs` -- test every pair in a price panel, both
      regression directions, with simulated p-values and Benjamini-Hochberg
      q-values (the multiple-testing problem is the main way pairs screens
      lie).

Trading and risk
    * :func:`zscore_positions` -- entry/exit/stop band state machine on a
      z-score series.
    * :func:`backtest_pairs` -- point-in-time pairs backtest: hedge ratio and
      z-score bands estimated only from data before each decision, hedge ratio
      frozen while a trade is open, one-bar execution lag, transaction costs,
      optional time stop as a multiple of the half-life.  Returns daily P&L,
      a trade blotter (reason, holding, P&L, maximum adverse excursion) and a
      summary.

Plots
    :func:`spread_plot`, :func:`hedge_ratio_plot`, :func:`stability_plot`,
    :func:`pairs_pnl_plot`, :func:`trade_distribution_plot` and
    :func:`pairs_dashboard`.

Example
-------
>>> from riskplot.charts import pairs as pr
>>> eg = pr.engle_granger(prices["KO"], prices["PEP"])          # doctest: +SKIP
>>> eg.cointegrated, eg.hedge_ratio, eg.half_life.half_life     # doctest: +SKIP
>>> bt = pr.backtest_pairs(prices["KO"], prices["PEP"], lookback=250)  # doctest: +SKIP
>>> fig = pr.pairs_dashboard(bt)                               # doctest: +SKIP
"""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "mackinnon_critical_values",
    "adf_test",
    "ADFResult",
    "engle_granger",
    "EngleGrangerResult",
    "eg_null_distribution",
    "half_life",
    "HalfLifeResult",
    "rolling_hedge_ratio",
    "kalman_hedge_ratio",
    "cointegration_stability",
    "screen_pairs",
    "zscore_positions",
    "backtest_pairs",
    "PairsBacktest",
    "spread_plot",
    "hedge_ratio_plot",
    "stability_plot",
    "pairs_pnl_plot",
    "trade_distribution_plot",
    "pairs_dashboard",
]

# MacKinnon (2010), "Critical Values for Cointegration Tests", Table 2:
# response surface coefficients for N = 2 variables with a constant in the
# cointegrating regression.  cv(T) = b0 + b1 / T + b2 / T**2.
_MACKINNON_N2_C = {
    0.01: (-3.89644, -10.9519, -22.527),
    0.05: (-3.33613, -6.1101, -6.823),
    0.10: (-3.04445, -4.2412, -2.720),
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _as_series(x, name: str) -> pd.Series:
    if isinstance(x, pd.Series):
        s = x.astype(float)
    else:
        arr = np.asarray(x, dtype=float)
        if arr.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        s = pd.Series(arr)
    if s.name is None:
        s = s.rename(name)
    return s


def _align(y, x, log: bool = False) -> tuple[pd.Series, pd.Series]:
    ys = _as_series(y, "y")
    xs = _as_series(x, "x")
    if not isinstance(y, pd.Series) and not isinstance(x, pd.Series):
        if len(ys) != len(xs):
            raise ValueError("y and x must have the same length")
        xs.index = ys.index
    df = pd.concat([ys.rename("y"), xs.rename("x")], axis=1, join="inner")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    if log:
        if (df <= 0).any().any():
            raise ValueError("log=True requires strictly positive prices")
        df = np.log(df)
    if len(df) < 20:
        raise ValueError("need at least 20 overlapping observations")
    return df["y"].rename(ys.name), df["x"].rename(xs.name)


def _ols(X: np.ndarray, y: np.ndarray):
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    n, k = X.shape
    dof = max(n - k, 1)
    s2 = float(resid @ resid) / dof
    xtx_inv = np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(xtx_inv) * s2, 0.0))
    return coef, se, resid, s2


def _bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def mackinnon_critical_values(nobs: int) -> dict[float, float]:
    """Engle-Granger critical values for two variables (constant, no trend).

    MacKinnon (2010) response surface evaluated at ``nobs`` observations.
    Returns ``{0.01: cv, 0.05: cv, 0.10: cv}``.
    """
    if nobs < 10:
        raise ValueError("nobs must be at least 10")
    return {
        lvl: b0 + b1 / nobs + b2 / nobs**2
        for lvl, (b0, b1, b2) in _MACKINNON_N2_C.items()
    }


# ---------------------------------------------------------------------------
# ADF / Engle-Granger
# ---------------------------------------------------------------------------


@dataclass
class ADFResult:
    """Augmented Dickey-Fuller regression on a (residual) series."""

    stat: float
    lags: int
    nobs: int
    rho: float
    ic: float


def _adf_design(e: np.ndarray, lags: int, maxlag: int, constant: bool):
    de = np.diff(e)
    # common sample so information criteria are comparable across lag orders
    start = maxlag
    yv = de[start:]
    cols = [e[start:-1]]
    for i in range(1, lags + 1):
        cols.append(de[start - i : len(de) - i])
    X = np.column_stack(cols)
    if constant:
        X = np.column_stack([X, np.ones(len(yv))])
    return X, yv


def adf_test(
    series,
    lags: int | None = None,
    maxlag: int | None = None,
    autolag: str | None = "aic",
    constant: bool = False,
) -> ADFResult:
    """ADF t-statistic on ``series``.

    With ``lags=None`` the lag order is chosen by ``autolag`` ("aic", "bic")
    over ``0..maxlag`` on a common sample (default
    ``maxlag = floor(12 * (T/100) ** 0.25)``).  ``constant=False`` is the
    Engle-Granger convention for OLS residuals, which already have mean zero.
    """
    e = np.asarray(series, dtype=float)
    e = e[np.isfinite(e)]
    T = len(e)
    if T < 12:
        raise ValueError("need at least 12 observations for an ADF test")
    if maxlag is None:
        maxlag = int(np.floor(12 * (T / 100.0) ** 0.25))
    maxlag = int(max(0, min(maxlag, T // 3 - 2)))
    if lags is not None:
        lags = int(lags)
        if lags < 0:
            raise ValueError("lags must be >= 0")
        maxlag = max(maxlag, lags)
        candidates = [lags]
    elif autolag is None:
        candidates = [maxlag]
    else:
        if autolag not in ("aic", "bic"):
            raise ValueError("autolag must be 'aic', 'bic' or None")
        candidates = list(range(maxlag + 1))

    best = None
    for p in candidates:
        X, yv = _adf_design(e, p, maxlag, constant)
        coef, _, resid, _ = _ols(X, yv)
        n = len(yv)
        k = X.shape[1]
        sigma2 = float(resid @ resid) / n
        llf = -0.5 * n * (np.log(2 * np.pi * max(sigma2, 1e-300)) + 1)
        pen = 2 * k if autolag != "bic" else k * np.log(n)
        ic = -2 * llf + pen
        if best is None or ic < best[0] - 1e-12:
            best = (ic, p)
    p = best[1]
    # refit the chosen order on the longest available sample
    X, yv = _adf_design(e, p, p, constant)
    coef, se, _, _ = _ols(X, yv)
    stat = float(coef[0] / se[0]) if se[0] > 0 else -np.inf
    return ADFResult(stat=stat, lags=p, nobs=len(yv), rho=float(coef[0]), ic=best[0])


@dataclass
class HalfLifeResult:
    """AR(1) / Ornstein-Uhlenbeck description of a spread."""

    phi: float
    half_life: float
    half_life_ci: tuple[float, float]
    kappa: float
    mean: float
    sigma: float
    sigma_eq: float
    nobs: int

    @property
    def mean_reverting(self) -> bool:
        return bool(np.isfinite(self.half_life))


def half_life(spread, confidence: float = 0.95) -> HalfLifeResult:
    """Fit ``s_t = c + phi * s_{t-1} + e_t`` and translate to OU terms.

    ``half_life = ln(0.5) / ln(phi)`` in bars (``inf`` when ``phi >= 1``,
    i.e. no mean reversion; ``phi <= 0`` gives oscillation and a half-life
    under one bar is reported as ``nan``).  The interval maps the normal CI on
    ``phi`` through the (monotone) half-life function.  ``kappa = -ln(phi)``
    is the OU reversion speed per bar, ``mean = c / (1 - phi)`` the long-run
    level and ``sigma_eq = sigma / sqrt(1 - phi**2)`` the stationary
    volatility.
    """
    s = np.asarray(spread, dtype=float)
    s = s[np.isfinite(s)]
    if len(s) < 10:
        raise ValueError("need at least 10 observations")
    X = np.column_stack([np.ones(len(s) - 1), s[:-1]])
    coef, se, resid, s2 = _ols(X, s[1:])
    c, phi = float(coef[0]), float(coef[1])
    z = stats.norm.ppf(0.5 + confidence / 2)

    def hl(p):
        if not np.isfinite(p):
            return np.nan
        if p >= 1:
            return np.inf
        if p <= 0:
            return np.nan
        return float(np.log(0.5) / np.log(p))

    lo_phi, hi_phi = phi - z * se[1], phi + z * se[1]
    ci = (hl(lo_phi) if lo_phi > 0 else 0.0, hl(hi_phi))
    sigma = float(np.sqrt(s2))
    if 0 < phi < 1:
        kappa = float(-np.log(phi))
        mean = c / (1 - phi)
        sigma_eq = sigma / np.sqrt(1 - phi**2)
    else:
        kappa, mean, sigma_eq = (0.0 if phi >= 1 else np.nan), np.nan, np.inf
    return HalfLifeResult(
        phi=phi,
        half_life=hl(phi),
        half_life_ci=ci,
        kappa=kappa,
        mean=float(mean),
        sigma=sigma,
        sigma_eq=float(sigma_eq),
        nobs=len(s) - 1,
    )


@dataclass
class EngleGrangerResult:
    """Two-step Engle-Granger cointegration test of ``y`` on ``x``."""

    hedge_ratio: float
    intercept: float
    stat: float
    lags: int
    nobs: int
    critical_values: dict
    pvalue: float
    spread: pd.Series
    half_life: HalfLifeResult
    r_squared: float
    y_name: str = "y"
    x_name: str = "x"
    log: bool = False

    @property
    def cointegrated(self) -> bool:
        """Reject no-cointegration at 5% (simulated p-value if available)."""
        if np.isfinite(self.pvalue):
            return bool(self.pvalue < 0.05)
        return bool(self.stat < self.critical_values[0.05])

    @property
    def zscore(self) -> pd.Series:
        """In-sample z-score (uses the full sample: not point in time)."""
        return (self.spread - self.spread.mean()) / self.spread.std(ddof=1)

    def summary(self) -> pd.Series:
        return pd.Series(
            {
                "y": self.y_name,
                "x": self.x_name,
                "hedge_ratio": self.hedge_ratio,
                "intercept": self.intercept,
                "eg_stat": self.stat,
                "cv_5pct": self.critical_values[0.05],
                "pvalue": self.pvalue,
                "lags": self.lags,
                "half_life": self.half_life.half_life,
                "spread_sigma_eq": self.half_life.sigma_eq,
                "r_squared": self.r_squared,
                "nobs": self.nobs,
                "cointegrated": self.cointegrated,
            }
        )


def _eg_core(yv: np.ndarray, xv: np.ndarray):
    X = np.column_stack([np.ones(len(xv)), xv])
    coef, _, resid, _ = _ols(X, yv)
    tss = float(((yv - yv.mean()) ** 2).sum())
    r2 = 1 - float(resid @ resid) / tss if tss > 0 else np.nan
    return float(coef[0]), float(coef[1]), resid, r2


def eg_null_distribution(
    nobs: int,
    n_sim: int = 2000,
    both_directions: bool = False,
    seed=None,
) -> np.ndarray:
    """Simulated Engle-Granger statistics for independent random walks.

    Each draw regresses one Gaussian random walk of length ``nobs`` on
    another (with intercept) and computes the Dickey-Fuller t-statistic
    (no augmentation; the augmented statistic has the same limit) on the
    residuals.  With ``both_directions=True`` each draw keeps the more
    negative of the y-on-x and x-on-y statistics, which is the right null for
    :func:`screen_pairs` (which tests both directions).  Fully vectorised.
    """
    if nobs < 12:
        raise ValueError("nobs must be at least 12")
    rng = np.random.default_rng(seed)
    a = np.cumsum(rng.standard_normal((n_sim, nobs)), axis=1)
    b = np.cumsum(rng.standard_normal((n_sim, nobs)), axis=1)

    def df_stat(yv, xv):
        xm = xv - xv.mean(axis=1, keepdims=True)
        ym = yv - yv.mean(axis=1, keepdims=True)
        beta = (xm * ym).sum(axis=1) / (xm * xm).sum(axis=1)
        e = ym - beta[:, None] * xm
        lag = e[:, :-1]
        de = np.diff(e, axis=1)
        sxx = (lag * lag).sum(axis=1)
        rho = (lag * de).sum(axis=1) / sxx
        u = de - rho[:, None] * lag
        s2 = (u * u).sum(axis=1) / (de.shape[1] - 1)
        return rho / np.sqrt(s2 / sxx)

    out = df_stat(a, b)
    if both_directions:
        out = np.minimum(out, df_stat(b, a))
    return np.sort(out)


def _sim_pvalue(stat: float, null: np.ndarray | None) -> float:
    if null is None or not np.isfinite(stat):
        return np.nan
    return float((np.sum(null <= stat) + 1) / (len(null) + 1))


def engle_granger(
    y,
    x,
    log: bool = False,
    lags: int | None = None,
    autolag: str | None = "aic",
    n_sim: int = 0,
    null: np.ndarray | None = None,
    seed=None,
) -> EngleGrangerResult:
    """Engle-Granger test: regress ``y`` on ``x`` and ADF-test the spread.

    The spread is ``y - intercept - hedge_ratio * x`` (on log prices with
    ``log=True``, so the hedge ratio is a dollar ratio).  Critical values are
    MacKinnon's for the two-variable case; ``n_sim > 0`` (or a precomputed
    ``null`` from :func:`eg_null_distribution`) adds a simulated p-value.

    The estimate uses the whole sample, so its spread and z-score are *not*
    point in time.  Use :func:`backtest_pairs` to trade it.
    """
    ys, xs = _align(y, x, log=log)
    a, b, resid, r2 = _eg_core(ys.to_numpy(), xs.to_numpy())
    adf = adf_test(resid, lags=lags, autolag=autolag, constant=False)
    if null is None and n_sim > 0:
        null = eg_null_distribution(len(ys), n_sim=n_sim, seed=seed)
    spread = pd.Series(resid, index=ys.index, name="spread")
    return EngleGrangerResult(
        hedge_ratio=b,
        intercept=a,
        stat=adf.stat,
        lags=adf.lags,
        nobs=len(ys),
        critical_values=mackinnon_critical_values(len(ys)),
        pvalue=_sim_pvalue(adf.stat, null),
        spread=spread,
        half_life=half_life(resid),
        r_squared=r2,
        y_name=str(ys.name),
        x_name=str(xs.name),
        log=log,
    )


# ---------------------------------------------------------------------------
# time-varying hedge ratios and stability
# ---------------------------------------------------------------------------


def rolling_hedge_ratio(y, x, window: int = 120, log: bool = False) -> pd.DataFrame:
    """Trailing-window OLS ``alpha``/``beta`` using bars ``t-window+1..t``.

    Shift by one bar before using these to trade bar ``t``.
    """
    ys, xs = _align(y, x, log=log)
    if window < 10:
        raise ValueError("window must be >= 10")
    mx = xs.rolling(window).mean()
    my = ys.rolling(window).mean()
    cov = (xs * ys).rolling(window).mean() - mx * my
    var = (xs * xs).rolling(window).mean() - mx * mx
    beta = cov / var.where(var > 0)
    alpha = my - beta * mx
    return pd.DataFrame({"alpha": alpha, "beta": beta})


def kalman_hedge_ratio(
    y,
    x,
    delta: float = 1e-7,
    obs_var: float | None = None,
    log: bool = False,
    burn_in: int = 20,
) -> pd.DataFrame:
    """Kalman-filter hedge ratio with random-walk ``[beta, alpha]`` states.

    ``y_t = beta_t x_t + alpha_t + e_t``, states drift with covariance
    ``delta / (1 - delta) * I``.  ``obs_var`` defaults to the variance of the
    first-``burn_in``-bar OLS residuals.  Columns: ``beta`` and ``alpha``
    (filtered through ``t``), ``beta_prior`` (the estimate used to predict bar
    ``t``), ``error`` (one-step-ahead forecast error -- the point-in-time
    spread), ``error_sd`` and ``zscore = error / error_sd``.

    ``delta`` sets how fast the states may drift.  Keep the per-bar state
    drift, roughly ``sqrt(delta) * |x|``, well below the spread's own
    volatility: otherwise the random-walk intercept absorbs the spread, the
    forecast error collapses to its innovation and nothing ever reaches an
    entry band.  The default ``1e-7`` suits daily log prices; price levels
    usually need a value scaled by ``1 / x**2``.  The first
    ``burn_in`` z-scores are set to NaN while the filter settles.
    """
    ys, xs = _align(y, x, log=log)
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0, 1)")
    yv, xv = ys.to_numpy(), xs.to_numpy()
    n = len(yv)
    burn_in = int(max(2, min(burn_in, n - 1)))
    a0, b0, r0, _ = _eg_core(yv[:burn_in], xv[:burn_in])
    if obs_var is None:
        obs_var = float(np.var(r0, ddof=2)) if burn_in > 3 else float(np.var(yv))
        obs_var = max(obs_var, 1e-12)
    Vw = delta / (1 - delta) * np.eye(2)
    theta = np.array([b0, a0])
    # prior state covariance: OLS covariance of the burn-in fit ([beta, alpha])
    X0 = np.column_stack([xv[:burn_in], np.ones(burn_in)])
    P = np.linalg.pinv(X0.T @ X0) * obs_var
    out = np.full((n, 6), np.nan)
    for t in range(n):
        F = np.array([xv[t], 1.0])
        R = P + Vw
        yhat = F @ theta
        Q = float(F @ R @ F + obs_var)
        e = yv[t] - yhat
        K = R @ F / Q
        out[t, 2] = theta[0]
        theta = theta + K * e
        P = R - np.outer(K, F) @ R
        out[t, 0], out[t, 1] = theta
        out[t, 3], out[t, 4] = e, np.sqrt(Q)
        out[t, 5] = e / np.sqrt(Q)
    out[:burn_in, 5] = np.nan
    return pd.DataFrame(
        out,
        index=ys.index,
        columns=["beta", "alpha", "beta_prior", "error", "error_sd", "zscore"],
    )


def cointegration_stability(
    y,
    x,
    window: int = 250,
    step: int = 20,
    log: bool = False,
    lags: int | None = None,
    autolag: str | None = "aic",
) -> pd.DataFrame:
    """Engle-Granger on trailing windows ending every ``step`` bars.

    Columns: ``stat``, ``cv_5pct`` (MacKinnon at the window length),
    ``cointegrated``, ``hedge_ratio``, ``half_life`` and ``r_squared``,
    indexed by the window's last date.  ``.attrs['share_cointegrated']``
    gives the fraction of windows that reject.
    """
    ys, xs = _align(y, x, log=log)
    n = len(ys)
    if window < 30 or window > n:
        raise ValueError("window must be between 30 and the series length")
    cv = mackinnon_critical_values(window)[0.05]
    rows = []
    ends = list(range(window, n + 1, max(1, int(step))))
    if ends[-1] != n:
        ends.append(n)
    yv, xv = ys.to_numpy(), xs.to_numpy()
    for end in ends:
        sl = slice(end - window, end)
        a, b, resid, r2 = _eg_core(yv[sl], xv[sl])
        adf = adf_test(resid, lags=lags, autolag=autolag)
        hl = half_life(resid)
        rows.append(
            {
                "date": ys.index[end - 1],
                "stat": adf.stat,
                "cv_5pct": cv,
                "cointegrated": adf.stat < cv,
                "hedge_ratio": b,
                "half_life": hl.half_life,
                "r_squared": r2,
            }
        )
    df = pd.DataFrame(rows).set_index("date")
    df.attrs["share_cointegrated"] = float(df["cointegrated"].mean())
    df.attrs["window"] = window
    return df


def screen_pairs(
    prices: pd.DataFrame,
    log: bool = True,
    n_sim: int = 2000,
    lags: int | None = None,
    autolag: str | None = "aic",
    alpha: float = 0.05,
    min_obs: int = 100,
    seed=None,
) -> pd.DataFrame:
    """Engle-Granger screen of every column pair in ``prices``.

    Both directions are tested and the more negative statistic kept; its
    p-value comes from a simulated null of the *minimum* of the two
    directions (one null per sample length).  ``qvalue`` applies
    Benjamini-Hochberg across all pairs -- with ``k`` assets there are
    ``k (k - 1) / 2`` tests, so raw p-values below 5% are expected by
    chance.  Sorted by p-value then statistic.
    """
    if not isinstance(prices, pd.DataFrame) or prices.shape[1] < 2:
        raise ValueError("prices must be a DataFrame with at least two columns")
    cols = list(prices.columns)
    nulls: dict[int, np.ndarray] = {}
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pair = prices[[cols[i], cols[j]]].dropna()
            if len(pair) < min_obs:
                continue
            a, b = pair[cols[i]], pair[cols[j]]
            r1 = engle_granger(a, b, log=log, lags=lags, autolag=autolag)
            r2 = engle_granger(b, a, log=log, lags=lags, autolag=autolag)
            best = r1 if r1.stat <= r2.stat else r2
            n = len(pair)
            if n_sim > 0 and n not in nulls:
                nulls[n] = eg_null_distribution(
                    n, n_sim=n_sim, both_directions=True, seed=rng
                )
            rows.append(
                {
                    "y": best.y_name,
                    "x": best.x_name,
                    "stat": best.stat,
                    "stat_reverse": (r2 if best is r1 else r1).stat,
                    "pvalue": _sim_pvalue(best.stat, nulls.get(n)),
                    "hedge_ratio": best.hedge_ratio,
                    "half_life": best.half_life.half_life,
                    "correlation": float(np.corrcoef(a, b)[0, 1]),
                    "nobs": n,
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    if df["pvalue"].notna().all():
        df["qvalue"] = _bh(df["pvalue"].to_numpy())
        df["significant"] = df["qvalue"] < alpha
    else:
        df["qvalue"] = np.nan
        cv = df["nobs"].map(lambda n: mackinnon_critical_values(n)[0.05])
        df["significant"] = df["stat"] < cv
    df.attrs["n_tests"] = len(df)
    return df.sort_values(["pvalue", "stat"], na_position="last").reset_index(drop=True)


# ---------------------------------------------------------------------------
# trading rules and backtest
# ---------------------------------------------------------------------------


def zscore_positions(
    z,
    entry: float = 2.0,
    exit: float = 0.5,
    stop: float | None = 4.0,
) -> pd.Series:
    """Band rule: short the spread above ``+entry``, long below ``-entry``.

    Exit when ``|z| <= exit`` (reversion) or, if set, ``|z| >= stop``.
    After a stop the rule stays flat until ``|z|`` falls back inside
    ``entry`` (no immediate re-entry into a breaking spread).  The position
    at ``t`` is decided with ``z_t``; apply it from ``t + 1``.
    """
    if not 0 <= exit < entry:
        raise ValueError("need 0 <= exit < entry")
    if stop is not None and stop <= entry:
        raise ValueError("stop must exceed entry")
    zs = _as_series(z, "z")
    pos = np.zeros(len(zs))
    cur, locked = 0, False
    for t, v in enumerate(zs.to_numpy()):
        if not np.isfinite(v):
            pos[t] = cur
            continue
        if locked and abs(v) < entry:
            locked = False
        if cur != 0:
            if abs(v) <= exit or np.sign(v) == cur:
                cur = 0
            elif stop is not None and abs(v) >= stop:
                cur, locked = 0, True
        if cur == 0 and not locked:
            if stop is not None and abs(v) >= stop:
                pass
            elif v >= entry:
                cur = -1
            elif v <= -entry:
                cur = 1
        pos[t] = cur
    return pd.Series(pos, index=zs.index, name="position")


@dataclass
class PairsBacktest:
    """Result of :func:`backtest_pairs`."""

    daily: pd.DataFrame
    trades: pd.DataFrame
    summary: pd.Series
    params: dict = field(default_factory=dict)

    @property
    def equity(self) -> pd.Series:
        return self.daily["cum_pnl"]


def backtest_pairs(
    y,
    x,
    lookback: int = 250,
    entry: float = 2.0,
    exit: float = 0.5,
    stop: float | None = 4.0,
    max_holding: float | None = None,
    cost_bps: float = 0.0,
    log: bool = True,
    hedge: str = "rolling",
    kalman_delta: float = 1e-7,
    refit: int = 1,
) -> PairsBacktest:
    """Point-in-time pairs backtest on one spread.

    At each close ``t >= lookback`` the hedge ratio comes from bars
    ``t-lookback..t-1`` (``hedge="rolling"``, refit every ``refit`` bars) or
    the Kalman filter's prior (``hedge="kalman"``), and today's spread is
    standardised by the in-window residual mean and standard deviation --
    no bar after ``t`` is ever used.  Trades open and close at the close
    of the signal bar; P&L accrues from the next bar (one-bar lag).  The
    hedge ratio is frozen at entry for the life of the trade.

    Position size is one unit of the spread: long/short ``1`` of ``y`` and
    ``-/+ beta`` of ``x`` (with ``log=True`` that is $1 of ``y`` against
    $``beta`` of ``x``, P&L in return units; otherwise price units).
    ``cost_bps`` is charged on gross notional ``(1 + |beta|)`` (log) or
    ``(y + |beta| x)`` (price) on every entry and exit.  ``max_holding`` is a
    time stop in bars; pass e.g. ``2 * eg.half_life.half_life``.
    """
    if hedge not in ("rolling", "kalman"):
        raise ValueError("hedge must be 'rolling' or 'kalman'")
    if lookback < 20:
        raise ValueError("lookback must be >= 20")
    if not 0 <= exit < entry:
        raise ValueError("need 0 <= exit < entry")
    if stop is not None and stop <= entry:
        raise ValueError("stop must exceed entry")
    ys, xs = _align(y, x, log=log)
    n = len(ys)
    if n <= lookback + 5:
        raise ValueError("series too short for the lookback")
    yv, xv = ys.to_numpy(), xs.to_numpy()
    if log:
        py, px = np.exp(yv), np.exp(xv)
    else:
        py, px = yv, xv

    z = np.full(n, np.nan)
    beta_t = np.full(n, np.nan)
    alpha_t = np.full(n, np.nan)
    if hedge == "kalman":
        kf = kalman_hedge_ratio(ys, xs, delta=kalman_delta, burn_in=lookback)
        beta_t[:] = kf["beta_prior"].to_numpy()
        z[:] = kf["zscore"].to_numpy()
        alpha_t[:] = np.r_[np.nan, kf["alpha"].to_numpy()[:-1]]
        z[:lookback] = np.nan
    else:
        refit = max(1, int(refit))
        a = b = mu = sd = np.nan
        for t in range(lookback, n):
            if (t - lookback) % refit == 0:
                sl = slice(t - lookback, t)
                a, b, resid, _ = _eg_core(yv[sl], xv[sl])
                mu, sd = float(resid.mean()), float(resid.std(ddof=1))
            beta_t[t], alpha_t[t] = b, a
            if sd > 0:
                z[t] = (yv[t] - a - b * xv[t] - mu) / sd

    pos = np.zeros(n)
    pnl = np.zeros(n)
    cost = np.zeros(n)
    trade_beta = np.full(n, np.nan)
    trades = []
    cur, locked, beta_e, t_open = 0, False, np.nan, -1
    cum_trade, worst = 0.0, 0.0
    c = cost_bps / 1e4

    def notional(t, b):
        return (1 + abs(b)) if log else (py[t] + abs(b) * px[t])

    def close(t, reason):
        nonlocal cur, beta_e, t_open, cum_trade, worst
        cost[t] += c * notional(t, beta_e)
        gross = notional(t_open, beta_e)
        net = cum_trade - c * notional(t_open, beta_e) - c * notional(t, beta_e)
        trades.append(
            {
                "entry_date": ys.index[t_open],
                "exit_date": ys.index[t],
                "side": "long" if cur > 0 else "short",
                "entry_z": z[t_open],
                "exit_z": z[t],
                "hedge_ratio": beta_e,
                "holding": t - t_open,
                "pnl": net,
                "return": net / gross if gross else np.nan,
                "mae": worst,
                "reason": reason,
            }
        )
        cur, beta_e, t_open, cum_trade, worst = 0, np.nan, -1, 0.0, 0.0

    for t in range(n):
        # 1) accrue P&L of the position held over (t-1, t]
        if t > 0 and cur != 0:
            d = cur * ((yv[t] - yv[t - 1]) - beta_e * (xv[t] - xv[t - 1]))
            if log:
                # $1 of y vs $beta of x: simple returns, not log differences
                d = cur * ((py[t] / py[t - 1] - 1) - beta_e * (px[t] / px[t - 1] - 1))
            pnl[t] = d
            cum_trade += d
            worst = min(worst, cum_trade)
        # 2) decide at the close of t
        v = z[t]
        if np.isfinite(v):
            if locked and abs(v) < entry:
                locked = False
            if cur != 0:
                if abs(v) <= exit or np.sign(v) == cur:
                    close(t, "revert")
                elif stop is not None and abs(v) >= stop:
                    close(t, "stop")
                    locked = True
                elif max_holding is not None and t - t_open >= max_holding:
                    close(t, "time")
                    locked = True
            if cur == 0 and not locked and np.isfinite(beta_t[t]):
                if stop is not None and abs(v) >= stop:
                    pass
                elif v >= entry or v <= -entry:
                    cur = -1 if v >= entry else 1
                    beta_e, t_open = beta_t[t], t
                    cost[t] += c * notional(t, beta_e)
        pos[t] = cur
        trade_beta[t] = beta_e
    if cur != 0:
        close(n - 1, "end")
        pos[n - 1] = 0

    net = pnl - cost
    daily = pd.DataFrame(
        {
            "y": yv,
            "x": xv,
            "zscore": z,
            "hedge_ratio": beta_t,
            "position": pos,
            "trade_hedge_ratio": trade_beta,
            "gross_pnl": pnl,
            "cost": cost,
            "pnl": net,
        },
        index=ys.index,
    )
    daily["cum_pnl"] = daily["pnl"].cumsum()
    daily["drawdown"] = daily["cum_pnl"] - daily["cum_pnl"].cummax().clip(lower=0)
    tdf = pd.DataFrame(
        trades,
        columns=[
            "entry_date",
            "exit_date",
            "side",
            "entry_z",
            "exit_z",
            "hedge_ratio",
            "holding",
            "pnl",
            "return",
            "mae",
            "reason",
        ],
    )
    live = daily.iloc[lookback:]
    sd = live["pnl"].std(ddof=1)
    hl = half_life(
        yv[lookback:] - np.nanmedian(beta_t[lookback:]) * xv[lookback:]
    ).half_life
    summary = pd.Series(
        {
            "n_trades": len(tdf),
            "hit_rate": float((tdf["pnl"] > 0).mean()) if len(tdf) else np.nan,
            "total_pnl": float(net.sum()),
            "total_cost": float(cost.sum()),
            "mean_trade_return": float(tdf["return"].mean()) if len(tdf) else np.nan,
            "sharpe_annual": (
                float(live["pnl"].mean() / sd * np.sqrt(252)) if sd > 0 else np.nan
            ),
            "max_drawdown": float(daily["drawdown"].min()),
            "worst_mae": float(tdf["mae"].min()) if len(tdf) else np.nan,
            "mean_holding": float(tdf["holding"].mean()) if len(tdf) else np.nan,
            "spread_half_life": hl,
            "stop_rate": (
                float((tdf["reason"] == "stop").mean()) if len(tdf) else np.nan
            ),
            "time_in_market": float((live["position"] != 0).mean()),
        }
    )
    params = dict(
        lookback=lookback,
        entry=entry,
        exit=exit,
        stop=stop,
        max_holding=max_holding,
        cost_bps=cost_bps,
        log=log,
        hedge=hedge,
        y_name=str(ys.name),
        x_name=str(xs.name),
    )
    return PairsBacktest(daily=daily, trades=tdf, summary=summary, params=params)


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------


def _get_ax(ax, figsize=(9, 4.5)):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def spread_plot(bt: PairsBacktest, ax=None, title=None):
    """Point-in-time z-score with entry/exit/stop bands and trade markers."""
    fig, ax = _get_ax(ax)
    d, p = bt.daily, bt.params
    ax.plot(d.index, d["zscore"], color="#4c72b0", lw=1, label="z-score")
    for lvl, ls, lab in [
        (p["entry"], "--", "entry"),
        (p["exit"], ":", "exit"),
        (p["stop"], "-", "stop"),
    ]:
        if lvl is None:
            continue
        for sgn in (1, -1):
            ax.axhline(
                sgn * lvl,
                color="#c44e52" if lab == "stop" else "#555555",
                ls=ls,
                lw=0.8,
                label=lab if sgn == 1 else None,
            )
    ax.axhline(0, color="black", lw=0.5)
    tr = bt.trades
    if len(tr):
        long_ = tr[tr["side"] == "long"]
        short = tr[tr["side"] == "short"]
        ax.scatter(
            long_["entry_date"],
            long_["entry_z"],
            marker="^",
            color="#55a868",
            zorder=3,
            label="long entry",
        )
        ax.scatter(
            short["entry_date"],
            short["entry_z"],
            marker="v",
            color="#dd8452",
            zorder=3,
            label="short entry",
        )
        stops = tr[tr["reason"] == "stop"]
        ax.scatter(
            stops["exit_date"],
            stops["exit_z"],
            marker="x",
            color="#c44e52",
            zorder=3,
            label="stop",
        )
    ax.set_ylabel("spread z-score (point in time)")
    ax.set_title(title or f"{p['y_name']} vs {p['x_name']}: spread")
    ax.legend(loc="upper left", fontsize=8, ncol=3)
    return fig, ax


def hedge_ratio_plot(
    y, x, window: int = 120, log: bool = True, delta: float = 1e-7, ax=None
):
    """Static (full-sample) vs rolling-OLS vs Kalman hedge ratios."""
    fig, ax = _get_ax(ax)
    ys, xs = _align(y, x, log=log)
    eg = engle_granger(ys, xs)
    roll = rolling_hedge_ratio(ys, xs, window=window)
    kf = kalman_hedge_ratio(ys, xs, delta=delta, burn_in=min(window, len(ys) - 1))
    ax.plot(roll.index, roll["beta"], color="#4c72b0", lw=1, label=f"rolling {window}")
    ax.plot(
        kf.index[window:],
        kf["beta"].iloc[window:],
        color="#dd8452",
        lw=1,
        label="Kalman",
    )
    ax.axhline(
        eg.hedge_ratio,
        color="black",
        ls="--",
        lw=0.8,
        label=f"full sample {eg.hedge_ratio:.2f}",
    )
    ax.set_ylabel("hedge ratio")
    ax.set_title(f"Hedge ratio: {ys.name} on {xs.name}")
    ax.legend(fontsize=8)
    return fig, ax


def stability_plot(stab: pd.DataFrame, ax=None, title=None):
    """Rolling Engle-Granger statistic against its 5% critical value."""
    fig, ax = _get_ax(ax)
    ax.plot(
        stab.index,
        stab["stat"],
        color="#4c72b0",
        marker=".",
        lw=1,
        label="EG statistic",
    )
    ax.plot(
        stab.index,
        stab["cv_5pct"],
        color="#c44e52",
        ls="--",
        lw=1,
        label="5% critical value",
    )
    ok = stab["cointegrated"].to_numpy()
    ax.fill_between(
        stab.index,
        stab["stat"],
        stab["cv_5pct"],
        where=ok,
        color="#55a868",
        alpha=0.2,
        label="cointegrated",
    )
    share = stab.attrs.get("share_cointegrated", float(np.mean(ok)))
    ax.set_title(title or f"Cointegration stability ({share:.0%} of windows reject)")
    ax.set_ylabel("ADF t-stat on residuals")
    ax.legend(fontsize=8)
    return fig, ax


def pairs_pnl_plot(bt: PairsBacktest, ax=None, title=None):
    """Cumulative net P&L with drawdown shading."""
    fig, ax = _get_ax(ax)
    d = bt.daily
    ax.plot(d.index, d["cum_pnl"], color="#4c72b0", lw=1.2, label="cumulative P&L")
    peak = d["cum_pnl"].cummax().clip(lower=0)
    ax.fill_between(
        d.index, d["cum_pnl"], peak, color="#c44e52", alpha=0.2, label="drawdown"
    )
    s = bt.summary
    ax.set_title(
        title
        or f"P&L: {int(s['n_trades'])} trades, hit {s['hit_rate']:.0%}, "
        f"Sharpe {s['sharpe_annual']:.2f}"
    )
    ax.set_ylabel("return units" if bt.params["log"] else "price units")
    ax.legend(fontsize=8)
    return fig, ax


def trade_distribution_plot(bt: PairsBacktest, ax=None, title=None):
    """Trade P&L vs holding period, coloured by exit reason, MAE as whiskers."""
    fig, ax = _get_ax(ax)
    tr = bt.trades
    colors = {
        "revert": "#55a868",
        "stop": "#c44e52",
        "time": "#dd8452",
        "end": "#8172b2",
    }
    for reason, g in tr.groupby("reason"):
        ax.vlines(
            g["holding"],
            g["mae"],
            g["pnl"].clip(lower=g["mae"]),
            color=colors.get(reason, "grey"),
            alpha=0.3,
        )
        ax.scatter(
            g["holding"],
            g["pnl"],
            color=colors.get(reason, "grey"),
            label=f"{reason} ({len(g)})",
            zorder=3,
        )
    hl = bt.summary.get("spread_half_life", np.nan)
    if np.isfinite(hl):
        ax.axvline(hl, color="black", ls=":", lw=0.8, label=f"half-life {hl:.0f}")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel("holding period (bars)")
    ax.set_ylabel("net trade P&L (whisker: max adverse excursion)")
    ax.set_title(title or "Trades")
    if len(tr):
        ax.legend(fontsize=8)
    return fig, ax


def pairs_dashboard(
    bt: PairsBacktest, stab: pd.DataFrame | None = None, figsize=(13, 9)
):
    """Spread, P&L, trades and (optionally) stability in one figure."""
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    spread_plot(bt, ax=axes[0, 0])
    pairs_pnl_plot(bt, ax=axes[0, 1])
    trade_distribution_plot(bt, ax=axes[1, 0])
    if stab is not None:
        stability_plot(stab, ax=axes[1, 1])
    else:
        ax = axes[1, 1]
        ax.axis("off")
        txt = "\n".join(f"{k}: {v:.3g}" for k, v in bt.summary.items())
        ax.text(0.02, 0.98, txt, va="top", family="monospace", fontsize=9)
    fig.tight_layout()
    return fig
