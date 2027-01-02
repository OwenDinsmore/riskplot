"""Realized volatility from intraday data: jump-robust measures, jump tests and HAR forecasts.

Daily volatility measured from intraday returns is far more precise than one
built from daily closes, and it separates the smooth diffusive part of the
price path from jumps.  This module turns intraday prices into daily realized
measures, tests each day (and each bar) for jumps, and fits and backtests the
heterogeneous autoregressive (HAR) forecasting family point in time.

Input is a ``pd.Series`` of intraday prices with a ``DatetimeIndex``.  Returns
are log differences *within* each calendar day; the overnight return is never
used.  Daily measures are variances per day (multiply by 252 and take the
square root for annualised vol).

Measures
    :func:`intraday_returns` - within-day log returns.
    :func:`daily_measures` - per day: realized variance ``RV = sum r^2``,
    bipower variation ``BV`` (jump-robust), ``MedRV`` (Andersen, Dobrev and
    Schaumburg 2012), tripower quarticity ``TQ``, realized quarticity ``RQ``,
    positive/negative semivariances ``RS+``/``RS-`` and the
    Barndorff-Nielsen-Shephard ratio jump statistic (Huang and Tauchen 2005)
    ``z = ((RV - BV)/RV) / sqrt((pi^2/4 + pi - 5) max(1, TQ/BV^2) / n)``,
    N(0, 1) under no jumps.  Significant days get jump variation
    ``J = max(RV - BV, 0)``; the continuous part is ``C = RV - J``.
    :func:`jump_summary` - share of jump days, jump share of total variance,
    signed jump variation.
    :func:`intraday_jumps` - Lee and Mykland (2008) bar-level jump flags with
    Gumbel critical values (local vol from the preceding ``K`` bars' bipower
    variation; no intraday-periodicity adjustment).
    :func:`signature` - volatility signature: mean subsampled RV by sampling
    step, to pick a frequency free of microstructure-noise bias.

Forecasting
    :func:`har_design` - HAR regressors for horizon ``h`` (average RV over the
    next ``h`` days): ``har`` (Corsi 2009), ``har_cj`` (continuous/jump split,
    Andersen, Bollerslev and Diebold 2007), ``har_rs`` (semivariances, Patton
    and Sheppard 2015) and ``harq`` (RQ-scaled daily coefficient, Bollerslev,
    Patton and Quaedvlieg 2016); optional logs.
    :func:`fit_har` - OLS with Newey-West standard errors.
    :func:`forecast_backtest` - point-in-time rolling/expanding refits: at day
    ``t`` only targets fully observed by ``t`` are used; forecasts outside
    the training range are clipped to it (or replaced by the training mean).
    :func:`evaluate_forecasts` - MSE and QLIKE losses, Diebold-Mariano tests
    against a benchmark model (Newey-West, HLN small-sample correction) and
    Mincer-Zarnowitz regressions with a Wald test of ``a=0, b=1``.

Simulation
    :func:`simulate_intraday` - log-vol AR(1) stochastic volatility with
    Poisson jumps and i.i.d. microstructure noise; returns the truth
    (integrated variance, jump variation, jump bars).
    :func:`simulate_har` - a daily RV series whose conditional mean is an
    exact HAR, for coefficient-recovery checks.

Plots
    :func:`measures_plot`, :func:`signature_plot`, :func:`forecast_plot`,
    :func:`loss_plot`, :func:`realizedvol_dashboard`.
"""

from __future__ import annotations

import math

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import special, stats

__all__ = [
    "intraday_returns",
    "daily_measures",
    "jump_summary",
    "intraday_jumps",
    "signature",
    "har_design",
    "fit_har",
    "forecast_backtest",
    "evaluate_forecasts",
    "simulate_intraday",
    "simulate_har",
    "measures_plot",
    "signature_plot",
    "forecast_plot",
    "loss_plot",
    "realizedvol_dashboard",
    "MODELS",
]

MU1 = math.sqrt(2 / math.pi)  # E|Z|
MU43 = 2 ** (2 / 3) * special.gamma(7 / 6) / special.gamma(0.5)  # E|Z|^{4/3}
THETA = math.pi**2 / 4 + math.pi - 5  # BNS asymptotic variance constant
MEDRV_C = math.pi / (6 - 4 * math.sqrt(3) + math.pi)

MODELS = ("har", "har_cj", "har_rs", "harq")


# --------------------------------------------------------------------------- #
# Measures
# --------------------------------------------------------------------------- #


def _day_key(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return index.normalize()


def intraday_returns(prices: pd.Series) -> pd.Series:
    """Within-day log returns (the first bar of each day, i.e. overnight, is dropped)."""
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise TypeError("prices must have a DatetimeIndex")
    p = prices.sort_index().astype(float)
    if (p <= 0).any():
        raise ValueError("prices must be positive")
    lp = np.log(p)
    r = lp.groupby(_day_key(lp.index)).diff()
    return r.dropna().rename("r")


def _day_stats(r: np.ndarray) -> dict:
    n = len(r)
    a = np.abs(r)
    rv = float(r @ r)
    out = {"n": n, "rv": rv}
    out["bv"] = float(MU1**-2 * n / (n - 1) * (a[1:] @ a[:-1])) if n >= 2 else np.nan
    if n >= 3:
        a43 = a ** (4 / 3)
        out["tq"] = float(
            n * MU43**-3 * n / (n - 2) * np.sum(a43[2:] * a43[1:-1] * a43[:-2])
        )
        med = np.median(np.vstack([a[:-2], a[1:-1], a[2:]]), axis=0)
        out["medrv"] = float(MEDRV_C * n / (n - 2) * (med @ med))
    else:
        out["tq"] = out["medrv"] = np.nan
    out["rq"] = float(n / 3 * np.sum(r**4))
    out["rs_pos"] = float(np.sum(r[r > 0] ** 2))
    out["rs_neg"] = float(np.sum(r[r < 0] ** 2))
    return out


def daily_measures(
    returns: pd.Series,
    alpha: float = 0.001,
    min_obs: int = 10,
) -> pd.DataFrame:
    """Daily realized measures and the BNS ratio jump test.

    ``returns`` are within-day log returns (see :func:`intraday_returns`).
    Days with fewer than ``min_obs`` returns are dropped.  ``alpha`` is the
    one-sided size of the daily jump test.
    """
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise TypeError("returns must have a DatetimeIndex")
    r = returns.dropna().sort_index().astype(float)
    rows, idx = [], []
    for day, g in r.groupby(_day_key(r.index)):
        if len(g) < min_obs:
            continue
        rows.append(_day_stats(g.to_numpy()))
        idx.append(day)
    df = pd.DataFrame(rows, index=pd.DatetimeIndex(idx, name="date"))
    if df.empty:
        return df
    ratio = (df["rv"] - df["bv"]) / df["rv"]
    scale = np.maximum(1.0, df["tq"] / df["bv"] ** 2)
    df["z"] = ratio / np.sqrt(THETA * scale / df["n"])
    df["p_value"] = stats.norm.sf(df["z"])
    df["jump"] = df["z"] > stats.norm.isf(alpha)
    df["j"] = np.where(df["jump"], np.maximum(df["rv"] - df["bv"], 0.0), 0.0)
    df["c"] = df["rv"] - df["j"]
    df["signed_jump"] = df["rs_pos"] - df["rs_neg"]
    return df


def jump_summary(measures: pd.DataFrame, periods_per_year: float = 252) -> dict:
    """Headline jump statistics from :func:`daily_measures` output."""
    m = measures
    n = len(m)
    if n == 0:
        raise ValueError("no days")
    jd = int(m["jump"].sum())
    ci = stats.binomtest(jd, n).proportion_ci(method="wilson")
    return {
        "days": n,
        "jump_days": jd,
        "jump_day_share": jd / n,
        "jump_day_share_ci": (float(ci.low), float(ci.high)),
        "jump_variance_share": float(m["j"].sum() / m["rv"].sum()),
        "ann_vol_rv": float(np.sqrt(periods_per_year * m["rv"].mean())),
        "ann_vol_bv": float(np.sqrt(periods_per_year * m["bv"].mean())),
        "mean_signed_jump": float(m["signed_jump"].mean()),
        "negative_semivariance_share": float(
            m["rs_neg"].sum() / (m["rs_pos"].sum() + m["rs_neg"].sum())
        ),
    }


def intraday_jumps(
    returns: pd.Series, window: int | None = None, alpha: float = 0.01
) -> pd.DataFrame:
    """Lee-Mykland (2008) bar-level jump test.

    ``L_i = r_i / sigma_i`` with ``sigma_i^2`` the mean of
    ``|r_j||r_{j-1}|`` over the ``window`` preceding returns (same-day and
    earlier days, overnight excluded).  ``(|L| - C_n) / S_n`` is compared with
    the Gumbel quantile ``-log(-log(1 - alpha))``; ``n`` is the number of bars
    tested, so ``alpha`` controls the chance of *any* false flag.
    """
    r = returns.dropna().sort_index().astype(float)
    x = r.to_numpy()
    n_all = len(x)
    if window is None:
        bars = r.groupby(_day_key(r.index)).size().median()
        window = int(math.ceil(math.sqrt(252 * bars)))
    if n_all <= window + 1:
        raise ValueError("not enough returns for the window")
    prod = np.abs(x[1:]) * np.abs(x[:-1])  # prod[k] pairs x[k+1], x[k]
    cs = np.concatenate([[0.0], np.cumsum(prod)])
    i = np.arange(window, n_all)
    # pairs inside x[i-window .. i-1]: prod indices i-window .. i-2
    sums = cs[i - 1] - cs[i - window]
    sigma = np.sqrt(sums / (window - 2))
    L = x[i] / sigma
    n = len(i)
    c = MU1
    ln = math.sqrt(2 * math.log(n))
    cn = ln / c - (math.log(math.pi) + math.log(math.log(n))) / (2 * c * ln)
    sn = 1 / (c * ln)
    xi = (np.abs(L) - cn) / sn
    crit = -math.log(-math.log(1 - alpha))
    return pd.DataFrame(
        {"r": x[i], "sigma": sigma, "L": L, "stat": xi, "jump": xi > crit},
        index=r.index[i],
    )


def signature(prices: pd.Series, steps=(1, 2, 3, 4, 6, 8, 12, 16, 26)) -> pd.DataFrame:
    """Volatility signature: mean daily RV when sampling every ``k`` bars.

    For each step ``k`` the RV is averaged over the ``k`` possible starting
    offsets (subsampling) after rescaling each sparse grid to the full day's
    span, then over days.  With i.i.d. noise of variance
    ``w^2`` the bias is about ``2 (n/k) w^2`` per day, so the curve falls with
    ``k`` and flattens once noise is negligible.
    """
    p = np.log(prices.sort_index().astype(float))
    groups = [g.to_numpy() for _, g in p.groupby(_day_key(p.index))]
    rows = []
    for k in steps:
        vals = []
        for g in groups:
            if len(g) <= k:
                continue
            n_ret = len(g) - 1
            sub = []
            for o in range(k):
                d = np.diff(g[o::k])
                if len(d):
                    # rescale to the full day: the grid covers k * len(d) bars
                    sub.append(np.sum(d**2) * n_ret / (k * len(d)))
            vals.append(np.mean(sub))
        if vals:
            v = np.asarray(vals)
            rows.append(
                {
                    "step": k,
                    "mean_rv": v.mean(),
                    "se": v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan,
                    "ann_vol": float(np.sqrt(252 * v.mean())),
                    "days": len(v),
                }
            )
    return pd.DataFrame(rows).set_index("step")


# --------------------------------------------------------------------------- #
# HAR models
# --------------------------------------------------------------------------- #


def _trail(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=w).mean()


def har_design(
    measures: pd.DataFrame,
    model: str = "har",
    horizon: int = 1,
    log: bool = False,
    target: str = "rv",
) -> tuple[pd.DataFrame, pd.Series]:
    """HAR regressors ``X_t`` and target ``y_t = mean(target_{t+1..t+h})``.

    Rows are indexed by the forecast origin ``t``.  ``y`` is NaN for the last
    ``horizon`` origins.  ``log=True`` takes logs of the variance measures
    (jumps, often zero, enter as ``log(1 + J)``) and of the target.
    """
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    m = measures.sort_index()
    f = np.log if log else (lambda s: s)
    rv = f(m["rv"])
    X = pd.DataFrame(index=m.index)
    X["const"] = 1.0
    if model == "har":
        X["d"], X["w"], X["m"] = rv, _trail(rv, 5), _trail(rv, 22)
    elif model == "har_cj":
        c = f(m["c"])
        j = np.log1p(m["j"]) if log else m["j"]
        X["c_d"], X["c_w"], X["c_m"] = c, _trail(c, 5), _trail(c, 22)
        X["j_d"], X["j_w"], X["j_m"] = j, _trail(j, 5), _trail(j, 22)
    elif model == "har_rs":
        pos = f(m["rs_pos"].clip(lower=1e-300))
        neg = f(m["rs_neg"].clip(lower=1e-300))
        X["rs_pos"], X["rs_neg"] = pos, neg
        X["w"], X["m"] = _trail(rv, 5), _trail(rv, 22)
    else:  # harq
        if log:
            raise ValueError("harq is defined for levels only")
        X["d"] = rv
        X["d_rq"] = rv * np.sqrt(m["rq"])
        X["w"], X["m"] = _trail(rv, 5), _trail(rv, 22)
    tgt = f(m[target])
    y = sum(tgt.shift(-k) for k in range(1, horizon + 1)) / horizon
    return X, y.rename("y")


def _nw_cov(X: np.ndarray, e: np.ndarray, lags: int) -> np.ndarray:
    n = len(e)
    xe = X * e[:, None]
    s = xe.T @ xe
    for k in range(1, lags + 1):
        g = xe[k:].T @ xe[:-k]
        s += (1 - k / (lags + 1)) * (g + g.T)
    xtx_inv = np.linalg.pinv(X.T @ X)
    return n / (n - X.shape[1]) * xtx_inv @ s @ xtx_inv


def fit_har(
    measures: pd.DataFrame,
    model: str = "har",
    horizon: int = 1,
    log: bool = False,
    lags: int | None = None,
) -> dict:
    """In-sample OLS fit with Newey-West (Bartlett) standard errors.

    ``lags`` defaults to ``max(5, 2 * horizon)`` to cover the overlap of
    multi-day targets.
    """
    X, y = har_design(measures, model, horizon, log)
    d = pd.concat([X, y], axis=1).dropna()
    if len(d) <= X.shape[1] + 5:
        raise ValueError("not enough observations")
    Xa, ya = d[X.columns].to_numpy(), d["y"].to_numpy()
    beta, *_ = np.linalg.lstsq(Xa, ya, rcond=None)
    e = ya - Xa @ beta
    lags = max(5, 2 * horizon) if lags is None else lags
    cov = _nw_cov(Xa, e, lags)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    tss = np.sum((ya - ya.mean()) ** 2)
    params = pd.Series(beta, index=X.columns)
    return {
        "model": model,
        "horizon": horizon,
        "log": log,
        "params": params,
        "se": pd.Series(se, index=X.columns),
        "t": params / se,
        "cov": pd.DataFrame(cov, index=X.columns, columns=X.columns),
        "r2": float(1 - e @ e / tss),
        "n": len(d),
        "resid_var": float(e @ e / (len(d) - X.shape[1])),
        "fitted": pd.Series(Xa @ beta, index=d.index),
    }


def forecast_backtest(
    measures: pd.DataFrame,
    models=MODELS,
    horizon: int = 1,
    min_train: int = 250,
    window: int | None = None,
    log: bool = False,
    refit_every: int = 1,
    insanity: str = "clip",
) -> pd.DataFrame:
    """Point-in-time out-of-sample forecasts of mean RV over the next ``horizon`` days.

    At origin ``t`` the model is fitted on origins ``s <= t - horizon`` (whose
    targets are known by ``t``), ``window`` most recent if given (rolling),
    otherwise all (expanding).  Level forecasts from ``log=True`` fits are
    bias-corrected with ``exp(f + s^2/2)``.  Forecasts outside the training
    target range are clipped to it (``insanity="clip"``) or replaced by the
    training mean (``insanity="mean"``, the Swanson-White / Bollerslev-Patton-
    Quaedvlieg insanity filter, which hurts badly when vol breaks to new
    highs).
    Returns one column per model plus ``realized`` (the level target).
    """
    if insanity not in ("clip", "mean"):
        raise ValueError("insanity must be 'clip' or 'mean'")
    m = measures.sort_index()
    _, y_level = har_design(m, "har", horizon, log=False)
    designs = {mod: har_design(m, mod, horizon, log) for mod in models}
    n = len(m)
    out = {mod: np.full(n, np.nan) for mod in models}
    for mod, (X, y) in designs.items():
        Xa, ya = X.to_numpy(), y.to_numpy()
        ok = np.isfinite(Xa).all(axis=1)
        okxy = ok & np.isfinite(ya)
        beta = lo = hi = mu = s2 = None
        for t in range(n):
            if not ok[t]:
                continue
            last = t - horizon  # last origin whose target is observed at t
            if last < 0:
                continue
            if beta is None or (t % refit_every == 0):
                start = 0 if window is None else max(0, last + 1 - window)
                sel = np.flatnonzero(okxy[start : last + 1]) + start
                if len(sel) < max(min_train, Xa.shape[1] + 5):
                    beta = None
                    continue
                Xt, yt = Xa[sel], ya[sel]
                beta, *_ = np.linalg.lstsq(Xt, yt, rcond=None)
                e = yt - Xt @ beta
                s2 = float(e @ e / max(len(yt) - Xt.shape[1], 1))
                lo, hi, mu = yt.min(), yt.max(), yt.mean()
            fc = float(Xa[t] @ beta)
            if not (lo <= fc <= hi):
                fc = mu if insanity == "mean" else min(max(fc, lo), hi)
            out[mod][t] = math.exp(fc + s2 / 2) if log else fc
    df = pd.DataFrame(out, index=m.index)
    df["realized"] = y_level
    return df.dropna()


def _dm(d: np.ndarray, h: int) -> tuple[float, float]:
    n = len(d)
    e = d - d.mean()
    lrv = e @ e / n
    for k in range(1, h):
        lrv += 2 * (e[k:] @ e[:-k]) / n
    if lrv <= 0:
        lrv = e @ e / n
    stat = d.mean() / math.sqrt(lrv / n)
    hln = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat *= hln
    p = 2 * stats.t.sf(abs(stat), n - 1)
    return float(stat), float(p)


def evaluate_forecasts(
    fc: pd.DataFrame, benchmark: str | None = None, horizon: int = 1
) -> pd.DataFrame:
    """Loss table for :func:`forecast_backtest` output.

    ``qlike = y/f - log(y/f) - 1`` (robust to noise in the RV proxy, Patton
    2011).  ``dm_*`` are Diebold-Mariano statistics of ``loss(model) -
    loss(benchmark)`` (negative = model better) with the Harvey-Leybourne-
    Newbold correction.  ``mz_a``/``mz_b`` are the Mincer-Zarnowitz intercept
    and slope; ``mz_p`` is the Newey-West Wald p-value of ``a=0, b=1``.
    """
    models = [c for c in fc.columns if c != "realized"]
    benchmark = benchmark or models[0]
    y = fc["realized"].to_numpy()
    losses = {}
    for mod in models:
        f = np.maximum(fc[mod].to_numpy(), 1e-300)
        losses[mod] = {"mse": (y - f) ** 2, "qlike": y / f - np.log(y / f) - 1}
    rows = []
    for mod in models:
        f = fc[mod].to_numpy()
        row = {
            "model": mod,
            "mse": losses[mod]["mse"].mean(),
            "qlike": losses[mod]["qlike"].mean(),
        }
        for loss in ("mse", "qlike"):
            if mod == benchmark:
                row[f"dm_{loss}"], row[f"p_{loss}"] = np.nan, np.nan
            else:
                d = losses[mod][loss] - losses[benchmark][loss]
                row[f"dm_{loss}"], row[f"p_{loss}"] = _dm(d, horizon)
        X = np.column_stack([np.ones_like(f), f])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        cov = _nw_cov(X, y - X @ b, max(5, 2 * horizon))
        diff = b - np.array([0.0, 1.0])
        w = float(diff @ np.linalg.pinv(cov) @ diff)
        row.update(mz_a=b[0], mz_b=b[1], mz_wald=w, mz_p=float(stats.chi2.sf(w, 2)))
        rows.append(row)
    t = pd.DataFrame(rows).set_index("model")
    t["mse_ratio"] = t["mse"] / t.loc[benchmark, "mse"]
    t["qlike_ratio"] = t["qlike"] / t.loc[benchmark, "qlike"]
    return t


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #


def simulate_intraday(
    n_days: int = 500,
    bars: int = 78,
    annual_vol: float = 0.20,
    persistence: float = 0.97,
    vol_of_vol: float = 0.15,
    jump_rate: float = 0.0,
    jump_size: float = 0.01,
    noise_std: float = 0.0,
    start: str = "2022-01-03",
    seed: int | None = None,
) -> dict:
    """Simulated intraday prices with stochastic volatility, jumps and noise.

    Daily log vol follows an AR(1) with the given persistence and innovation
    s.d. ``vol_of_vol``, centred so the average daily variance matches
    ``annual_vol``; within a day the diffusive vol is constant.  Jumps arrive
    as Poisson(``jump_rate``) per day at uniform bars with N(0,
    ``jump_size``^2) sizes.  ``noise_std`` adds i.i.d. noise to log prices.
    Bars are 5 minutes from 09:30; each day has ``bars + 1`` prices.

    Returns ``prices`` (Series), ``iv`` (integrated variance per day), ``jv``
    (sum of squared jumps per day) and ``jumps`` (timestamp, size).
    """
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, periods=n_days)
    s2 = vol_of_vol**2 / (1 - persistence**2)
    mu = math.log(annual_vol / math.sqrt(252)) - s2  # E[sigma^2] = target
    h = np.empty(n_days)
    h[0] = mu + math.sqrt(s2) * rng.standard_normal()
    for t in range(1, n_days):
        h[t] = mu + persistence * (h[t - 1] - mu) + vol_of_vol * rng.standard_normal()
    sig = np.exp(h)
    offs = pd.to_timedelta(np.arange(bars + 1) * 5, unit="min") + pd.Timedelta(
        hours=9, minutes=30
    )
    level = math.log(100.0)
    idx, vals, jumps = [], [], []
    jv = np.zeros(n_days)
    for t, day in enumerate(days):
        inc = sig[t] / math.sqrt(bars) * rng.standard_normal(bars)
        k = rng.poisson(jump_rate)
        if k:
            where = rng.integers(0, bars, size=k)
            size = jump_size * rng.standard_normal(k)
            np.add.at(inc, where, size)
            jv[t] = float(size @ size)
            for w, s in zip(where, size, strict=True):
                jumps.append((day + offs[w + 1], s))
        path = level + np.concatenate([[0.0], np.cumsum(inc)])
        level = path[-1]
        noisy = path + (noise_std * rng.standard_normal(bars + 1) if noise_std else 0)
        idx.append(day + offs)
        vals.append(noisy)
    index = pd.DatetimeIndex(np.concatenate([i.to_numpy() for i in idx]))
    prices = pd.Series(np.exp(np.concatenate(vals)), index=index, name="price")
    jumps_df = pd.DataFrame(jumps, columns=["time", "size"])
    return {
        "prices": prices,
        "iv": pd.Series(sig**2, index=days, name="iv"),
        "jv": pd.Series(jv, index=days, name="jv"),
        "jumps": jumps_df,
    }


def simulate_har(
    n_days: int = 2000,
    beta=(2e-6, 0.35, 0.35, 0.2),
    noise: float = 0.5,
    start: str = "2015-01-01",
    seed: int | None = None,
) -> pd.DataFrame:
    """Daily ``rv`` with ``E[rv_t | past] = b0 + bd rv_{t-1} + bw rv^(5) + bm rv^(22)``.

    Multiplicative lognormal noise with mean one keeps ``rv`` positive.  Also
    fills ``c = rv``, ``j = 0``, equal semivariances and ``rq = rv^2`` so the
    frame works with every model in :func:`har_design`.
    """
    b0, bd, bw, bm = beta
    if bd + bw + bm >= 1:
        raise ValueError("HAR coefficients must sum to < 1 for stationarity")
    rng = np.random.default_rng(seed)
    burn = 200
    n = n_days + burn
    mean = b0 / (1 - bd - bw - bm)
    rv = np.full(n, mean)
    eps = np.exp(noise * rng.standard_normal(n) - noise**2 / 2)
    for t in range(22, n):
        cond = (
            b0 + bd * rv[t - 1] + bw * rv[t - 5 : t].mean() + bm * rv[t - 22 : t].mean()
        )
        rv[t] = cond * eps[t]
    rv = rv[burn:]
    idx = pd.bdate_range(start, periods=n_days)
    return pd.DataFrame(
        {
            "rv": rv,
            "bv": rv,
            "c": rv,
            "j": 0.0,
            "rs_pos": rv / 2,
            "rs_neg": rv / 2,
            "rq": rv**2,
            "jump": False,
        },
        index=pd.DatetimeIndex(idx, name="date"),
    )


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #


def _ax(ax):
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    return ax


def _date_axis(ax):
    loc = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))


def measures_plot(measures: pd.DataFrame, periods_per_year: float = 252, ax=None):
    """Annualised RV and BV vol with significant jump days marked."""
    ax = _ax(ax)
    m = measures
    ax.plot(m.index, np.sqrt(periods_per_year * m["rv"]), lw=0.8, label="RV vol")
    ax.plot(m.index, np.sqrt(periods_per_year * m["bv"]), lw=0.8, label="BV vol")
    jd = m[m["jump"]]
    if len(jd):
        ax.scatter(
            jd.index,
            np.sqrt(periods_per_year * jd["rv"]),
            s=12,
            color="crimson",
            zorder=3,
            label=f"jump day ({len(jd)})",
        )
    ax.set_ylabel("annualised vol")
    ax.set_title("Realized vs bipower volatility")
    ax.legend(fontsize=8)
    _date_axis(ax)
    return ax


def signature_plot(sig: pd.DataFrame, bar_minutes: float = 5, ax=None):
    """Annualised vol by sampling interval with 95% bands."""
    ax = _ax(ax)
    x = sig.index.to_numpy() * bar_minutes
    vol = sig["ann_vol"].to_numpy()
    band = 1.96 * sig["se"].to_numpy() / (2 * sig["mean_rv"].to_numpy()) * vol
    ax.errorbar(x, vol, yerr=band, marker="o", capsize=3)
    ax.set_xscale("log")
    ax.set_xlabel("sampling interval (minutes)")
    ax.set_ylabel("annualised vol")
    ax.set_title("Volatility signature")
    return ax


def forecast_plot(fc: pd.DataFrame, models=None, periods_per_year=252, ax=None):
    """Out-of-sample forecasts vs realized (annualised vol)."""
    ax = _ax(ax)
    ax.plot(
        fc.index,
        np.sqrt(periods_per_year * fc["realized"]),
        color="0.6",
        lw=0.7,
        label="realized",
    )
    models = models or [c for c in fc.columns if c != "realized"]
    for mod in models:
        ax.plot(fc.index, np.sqrt(periods_per_year * fc[mod]), lw=0.9, label=mod)
    ax.set_ylabel("annualised vol")
    ax.set_title("HAR forecasts (point in time)")
    ax.legend(fontsize=8)
    _date_axis(ax)
    return ax


def loss_plot(table: pd.DataFrame, loss: str = "qlike", ax=None):
    """Loss ratio vs the benchmark with DM p-values annotated."""
    ax = _ax(ax)
    r = table[f"{loss}_ratio"]
    colors = [
        "0.6" if np.isnan(p) else ("C2" if v < 1 else "C3")
        for v, p in zip(r, table[f"p_{loss}"], strict=True)
    ]
    ax.bar(r.index, r.to_numpy(), color=colors)
    ax.axhline(1, color="k", lw=0.8)
    for i, (v, p) in enumerate(zip(r, table[f"p_{loss}"], strict=True)):
        lab = "bench" if np.isnan(p) else f"p={p:.3f}"
        ax.text(i, v, lab, ha="center", va="bottom", fontsize=8)
    ax.set_ylabel(f"{loss.upper()} / benchmark")
    ax.set_title(f"Out-of-sample {loss.upper()} loss")
    return ax


def realizedvol_dashboard(
    prices: pd.Series,
    horizon: int = 1,
    min_train: int = 250,
    alpha: float = 0.001,
):
    """Measures, signature, forecasts, loss ratios and a jump summary."""
    r = intraday_returns(prices)
    m = daily_measures(r, alpha=alpha)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    measures_plot(m, ax=axes[0, 0])
    signature_plot(signature(prices), ax=axes[0, 1])
    fc = forecast_backtest(m, horizon=horizon, min_train=min_train)
    forecast_plot(fc, models=["har", "harq"], ax=axes[0, 2])
    table = evaluate_forecasts(fc, horizon=horizon)
    loss_plot(table, "qlike", ax=axes[1, 0])
    loss_plot(table, "mse", ax=axes[1, 1])
    ax = axes[1, 2]
    ax.axis("off")
    js = jump_summary(m)
    fit = fit_har(m, "har", horizon)
    lines = [
        f"days {js['days']}  jump days {js['jump_days']} ({js['jump_day_share']:.1%})",
        f"jump share of variance {js['jump_variance_share']:.1%}",
        f"ann vol RV {js['ann_vol_rv']:.1%}  BV {js['ann_vol_bv']:.1%}",
        "",
        f"HAR (h={horizon})  coef   t(NW)",
    ]
    for k in fit["params"].index[1:]:
        lines.append(f"  {k:<6} {fit['params'][k]:>7.3f} {fit['t'][k]:>6.1f}")
    lines.append(f"  R2 {fit['r2']:.2f}")
    ax.text(0.02, 0.95, "\n".join(lines), family="monospace", va="top", fontsize=10)
    fig.tight_layout()
    return fig
