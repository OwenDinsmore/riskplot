"""Systemic-risk monitors: financial turbulence and the absorption ratio.

Two widely used, model-free gauges of market-wide stress computed from a panel
of asset returns:

**Financial turbulence** (Chow et al. 1999; Kritzman & Li 2010) is the squared
Mahalanobis distance of today's return vector from its historical mean,

    d_t = (y_t - mu)' Sigma^-1 (y_t - mu),

where ``mu`` and ``Sigma`` are estimated *only from returns before t* (a
trailing or expanding window), so the index is point-in-time and can be
backtested.  Under multivariate normality ``d_t / n`` has mean 1 and ``d_t``
follows a chi-square distribution with ``n`` degrees of freedom.

Kinlaw & Turkington (2014) split turbulence into a **magnitude surprise** —
the same distance with the correlations switched off (``Sigma`` replaced by
its diagonal) — and a **correlation surprise**, the ratio of the two.  A
correlation surprise above 1 means assets moved in a combination that is
unusual given how they normally co-move (e.g. stocks and bonds falling
together), even when no single move is extreme.

**Absorption ratio** (Kritzman, Li, Page & Rigobon 2011) is the fraction of
total variance explained by the first ``k`` eigenvectors of the covariance
(or correlation) matrix over a rolling window.  A high ratio means markets are
tightly coupled, so shocks propagate more broadly.  The **standardised shift**
compares the short-run average ratio with its long-run average, in long-run
standard deviations; spikes above one have historically preceded drawdowns.

Functions
---------
turbulence_index
    Point-in-time turbulence with magnitude/correlation decomposition,
    chi-square p-values and optional Ledoit-Wolf or fixed shrinkage.
absorption_ratio
    Rolling absorption ratio and its standardised shift.
turbulent_periods
    Flag turbulent days (expanding/full-sample quantile or chi-square
    threshold) and list contiguous episodes.
regime_performance
    Annualised return, volatility and Sharpe of each asset in quiet vs
    turbulent regimes.
ledoit_wolf_shrinkage
    Ledoit-Wolf (2004) shrinkage towards a scaled identity, numpy only.
turbulence_plot, correlation_surprise_plot, absorption_ratio_plot,
regime_performance_plot, systemic_risk_dashboard
    Charts.

All computations use numpy/scipy only.
"""

from __future__ import annotations

from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "ledoit_wolf_shrinkage",
    "turbulence_index",
    "absorption_ratio",
    "turbulent_periods",
    "regime_performance",
    "turbulence_plot",
    "correlation_surprise_plot",
    "absorption_ratio_plot",
    "regime_performance_plot",
    "systemic_risk_dashboard",
]

_COND_LIMIT = 1e12


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------


def _as_returns(returns) -> pd.DataFrame:
    if isinstance(returns, pd.Series):
        returns = returns.to_frame()
    if not isinstance(returns, pd.DataFrame):
        returns = pd.DataFrame(np.asarray(returns, dtype=float))
    if returns.shape[1] < 1:
        raise ValueError("returns must have at least one column")
    if returns.columns.duplicated().any():
        raise ValueError("returns has duplicate column names")
    try:
        out = returns.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("returns must be numeric") from exc
    values = out.to_numpy()
    if np.isinf(values).any():
        raise ValueError("returns contains infinite values")
    return out


def _check_int(name: str, value, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return int(value)


# ---------------------------------------------------------------------------
# Covariance estimation
# ---------------------------------------------------------------------------


def ledoit_wolf_shrinkage(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf (2004) shrinkage of the covariance of ``x`` to ``mu * I``.

    Parameters
    ----------
    x : ndarray of shape (n_obs, n_assets)
        Observations (rows) of the assets (columns).  Must not contain NaN.

    Returns
    -------
    cov : ndarray of shape (n_assets, n_assets)
        ``delta * mu * I + (1 - delta) * S`` with ``S`` the maximum-likelihood
        covariance and ``mu = trace(S) / n_assets``.
    delta : float
        Estimated optimal shrinkage intensity in ``[0, 1]``.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError("x must be 2-D with at least two rows")
    if np.isnan(x).any():
        raise ValueError("x must not contain NaN")
    k, p = x.shape
    z = x - x.mean(axis=0)
    s = z.T @ z / k
    mu = np.trace(s) / p
    target = mu * np.eye(p)
    d2 = float(np.sum((s - target) ** 2))
    if d2 <= 0.0:
        return s, 1.0 if p > 1 else 0.0
    # b_bar^2 = (1/k^2) sum_k ||z_k z_k' - S||_F^2
    #         = (1/k^2) [sum_k ||z_k||^4 - k ||S||_F^2]
    sq = np.sum(z**2, axis=1)
    b_bar2 = (np.sum(sq**2) / k - float(np.sum(s**2))) / k
    b2 = min(max(b_bar2, 0.0), d2)
    delta = b2 / d2
    return delta * target + (1.0 - delta) * s, float(delta)


def _estimate_cov(window: np.ndarray, shrinkage) -> tuple[np.ndarray, float]:
    if isinstance(shrinkage, str):
        cov, delta = ledoit_wolf_shrinkage(window)
        # Rescale the MLE-based estimate to the unbiased convention.
        k = window.shape[0]
        return cov * k / (k - 1), delta
    cov = np.atleast_2d(np.cov(window, rowvar=False, ddof=1))
    if shrinkage:
        p = cov.shape[0]
        target = np.trace(cov) / p * np.eye(p)
        cov = shrinkage * target + (1.0 - shrinkage) * cov
    return cov, float(shrinkage)


def _quad_form(dev: np.ndarray, cov: np.ndarray) -> tuple[float, bool]:
    """Return ``dev' cov^-1 dev`` and whether a pseudo-inverse was needed."""
    try:
        cond = np.linalg.cond(cov)
    except np.linalg.LinAlgError:
        cond = np.inf
    if np.isfinite(cond) and cond < _COND_LIMIT:
        return float(dev @ np.linalg.solve(cov, dev)), False
    return float(dev @ np.linalg.pinv(cov, hermitian=True) @ dev), True


# ---------------------------------------------------------------------------
# Turbulence
# ---------------------------------------------------------------------------


def turbulence_index(
    returns,
    window: int | None = 250,
    *,
    min_periods: int | None = None,
    shrinkage: float | Literal["ledoit-wolf"] = 0.0,
) -> pd.DataFrame:
    """Point-in-time financial turbulence with Kinlaw-Turkington decomposition.

    Parameters
    ----------
    returns : DataFrame of shape (n_periods, n_assets)
        Periodic asset returns, oldest first.  Rows with any missing value are
        skipped both as estimation data and as evaluation dates (their output
        is NaN).
    window : int or None, default 250
        Number of complete prior rows used to estimate the mean and
        covariance.  ``None`` uses an expanding window over all prior rows.
    min_periods : int, optional
        Minimum number of prior rows before the index is reported.  Defaults
        to ``window`` (or ``max(2 * n_assets, 20)`` for an expanding window)
        and must exceed ``n_assets`` unless shrinkage is used.
    shrinkage : float in [0, 1] or "ledoit-wolf", default 0.0
        Shrink the window covariance towards ``trace / n * I``.  A float fixes
        the intensity; ``"ledoit-wolf"`` estimates it from each window.
        Shrinkage stabilises the inverse when the window is short relative to
        the number of assets.

    Returns
    -------
    DataFrame indexed like ``returns`` with columns

    ``turbulence``
        Squared Mahalanobis distance ``d_t``.
    ``turbulence_norm``
        ``d_t / n_assets`` (mean about 1 under normality).
    ``magnitude``
        Magnitude surprise ``d_t`` with correlations set to zero, divided by
        ``n_assets``.
    ``correlation_surprise``
        ``turbulence / (magnitude * n_assets)``; above 1 when the co-movement
        itself was unusual.
    ``p_value``
        Upper-tail chi-square(n_assets) probability of ``d_t``.
    ``percentile``
        Point-in-time percentile of ``d_t`` among all earlier reported values
        (NaN for the first).
    ``n_obs``
        Number of rows used to estimate the moments.
    ``shrinkage``
        Shrinkage intensity applied.
    ``singular``
        True when the covariance was ill-conditioned and a pseudo-inverse was
        used.
    """
    df = _as_returns(returns)
    n = df.shape[1]
    lw = False
    if isinstance(shrinkage, str):
        if shrinkage.lower().replace("_", "-") not in ("ledoit-wolf", "lw"):
            raise ValueError("shrinkage must be a float in [0, 1] or 'ledoit-wolf'")
        lw = True
    else:
        shrinkage = float(shrinkage)
        if not 0.0 <= shrinkage <= 1.0:
            raise ValueError("shrinkage must be in [0, 1]")
    if window is not None:
        window = _check_int("window", window, 2)
    if min_periods is None:
        min_periods = window if window is not None else max(2 * n, 20)
    min_periods = _check_int("min_periods", min_periods, 2)
    if window is not None and min_periods > window:
        raise ValueError("min_periods cannot exceed window")
    if not lw and shrinkage == 0.0 and min_periods <= n:
        raise ValueError(
            f"min_periods ({min_periods}) must exceed the number of assets ({n}) "
            "for an invertible covariance; use shrinkage or a longer window"
        )

    complete = df.notna().all(axis=1).to_numpy()
    x = df.to_numpy()[complete]
    pos = np.flatnonzero(complete)
    m = x.shape[0]

    cols = {
        "turbulence": np.full(m, np.nan),
        "magnitude": np.full(m, np.nan),
        "n_obs": np.zeros(m, dtype=int),
        "shrinkage": np.full(m, np.nan),
        "singular": np.zeros(m, dtype=bool),
    }
    shrink_arg = "ledoit-wolf" if lw else shrinkage
    for t in range(m):
        start = 0 if window is None else max(0, t - window)
        k = t - start
        if k < min_periods:
            continue
        hist = x[start:t]
        mu = hist.mean(axis=0)
        cov, delta = _estimate_cov(hist, shrink_arg)
        dev = x[t] - mu
        d, singular = _quad_form(dev, cov)
        var = np.diag(cov)
        with np.errstate(divide="ignore", invalid="ignore"):
            mag = float(np.sum(np.where(var > 0, dev**2 / var, 0.0)))
        cols["turbulence"][t] = d
        cols["magnitude"][t] = mag
        cols["n_obs"][t] = k
        cols["shrinkage"][t] = delta
        cols["singular"][t] = singular

    turb = cols["turbulence"]

    def _place(values, fill=np.nan, dtype=float):
        arr = np.full(len(df), fill, dtype=dtype)
        arr[pos] = values
        return arr

    out = pd.DataFrame(index=df.index)
    out["turbulence"] = _place(turb)
    out["turbulence_norm"] = out["turbulence"] / n
    out["magnitude"] = _place(cols["magnitude"] / n)
    with np.errstate(divide="ignore", invalid="ignore"):
        cs = np.where(cols["magnitude"] > 0, turb / cols["magnitude"], np.nan)
    out["correlation_surprise"] = _place(cs)
    out["p_value"] = stats.chi2.sf(out["turbulence"].to_numpy(), df=n)

    pct = np.full(m, np.nan)
    seen: list[float] = []
    for t in range(m):
        if np.isnan(turb[t]):
            continue
        if seen:
            past = np.asarray(seen)
            below = np.sum(past < turb[t]) + 0.5 * np.sum(past == turb[t])
            pct[t] = below / len(past)
        seen.append(turb[t])
    out["percentile"] = _place(pct)
    out["n_obs"] = _place(cols["n_obs"], fill=0, dtype=int)
    out["shrinkage"] = _place(cols["shrinkage"])
    out["singular"] = _place(cols["singular"], fill=False, dtype=bool)
    out.attrs["n_assets"] = n
    out.attrs["window"] = window
    return out


def turbulent_periods(
    turbulence: pd.DataFrame | pd.Series,
    *,
    quantile: float = 0.9,
    method: Literal["expanding", "full", "chi2"] = "expanding",
    n_assets: int | None = None,
    min_history: int = 20,
) -> tuple[pd.Series, pd.DataFrame]:
    """Flag turbulent periods and list contiguous episodes.

    Parameters
    ----------
    turbulence : DataFrame from :func:`turbulence_index`, or a Series of ``d_t``
    quantile : float, default 0.9
        Threshold quantile.
    method : {"expanding", "full", "chi2"}, default "expanding"
        ``"expanding"`` compares each value with the quantile of all *earlier*
        values (point-in-time, at least ``min_history`` of them);
        ``"full"`` uses the full-sample quantile (Kritzman-Li's original
        in-sample definition, look-ahead); ``"chi2"`` uses the chi-square
        quantile with ``n_assets`` degrees of freedom (ignores fat tails).
    n_assets : int, optional
        Needed for ``"chi2"`` when a Series is passed.
    min_history : int, default 20
        Minimum earlier observations for the expanding threshold.

    Returns
    -------
    flags : Series of bool (False where turbulence is missing)
    episodes : DataFrame with ``start``, ``end``, ``length``, ``peak_date``
        and ``peak`` (maximum ``d_t``) per contiguous run of flags.
    """
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be in (0, 1)")
    if isinstance(turbulence, pd.DataFrame):
        if n_assets is None:
            n_assets = turbulence.attrs.get("n_assets")
        d = turbulence["turbulence"]
    else:
        d = turbulence
    d = d.astype(float)
    values = d.to_numpy()
    if method == "full":
        threshold = pd.Series(np.nanquantile(values, quantile), index=d.index)
    elif method == "chi2":
        if n_assets is None:
            raise ValueError("n_assets is required for method='chi2'")
        threshold = pd.Series(stats.chi2.ppf(quantile, df=n_assets), index=d.index)
    elif method == "expanding":
        min_history = _check_int("min_history", min_history, 1)
        threshold = d.expanding(min_periods=min_history).quantile(quantile).shift(1)
        # shift(1) above shifts by row, so rows with NaN turbulence in between
        # would carry the previous threshold; that is still point-in-time.
        threshold = threshold.ffill()
    else:
        raise ValueError("method must be 'expanding', 'full' or 'chi2'")
    flags = (d > threshold).fillna(False).astype(bool)
    flags.name = "turbulent"

    rows = []
    run_start = None
    idx = d.index
    flag_arr = flags.to_numpy()
    for i, f in enumerate(np.append(flag_arr, False)):
        if f and run_start is None:
            run_start = i
        elif not f and run_start is not None:
            seg = d.iloc[run_start:i]
            rows.append(
                {
                    "start": idx[run_start],
                    "end": idx[i - 1],
                    "length": i - run_start,
                    "peak_date": seg.idxmax(),
                    "peak": float(seg.max()),
                }
            )
            run_start = None
    episodes = pd.DataFrame(
        rows, columns=["start", "end", "length", "peak_date", "peak"]
    )
    return flags, episodes


def regime_performance(
    returns,
    flags: pd.Series,
    *,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """Annualised return, volatility and Sharpe of each asset by regime.

    Parameters
    ----------
    returns : DataFrame or Series of periodic returns (assets or portfolios)
    flags : boolean Series aligned to ``returns`` (True = turbulent), e.g.
        from :func:`turbulent_periods`.  Flag a regime point-in-time if the
        result is used to evaluate a strategy.
    periods_per_year : int, default 252

    Returns
    -------
    DataFrame with a (``asset``, ``regime``) MultiIndex and columns
    ``ann_return``, ``ann_vol``, ``sharpe``, ``n`` and ``share``.
    """
    df = _as_returns(returns)
    periods_per_year = _check_int("periods_per_year", periods_per_year, 1)
    f = pd.Series(flags).reindex(df.index)
    if f.isna().any():
        raise ValueError("flags must cover every row of returns")
    f = f.astype(bool)
    rows = []
    for col in df.columns:
        s = df[col]
        for regime, mask in (("quiet", ~f), ("turbulent", f)):
            r = s[mask].dropna()
            n_obs = len(r)
            mean = r.mean() * periods_per_year if n_obs else np.nan
            vol = r.std(ddof=1) * np.sqrt(periods_per_year) if n_obs > 1 else np.nan
            sharpe = mean / vol if vol and np.isfinite(vol) and vol > 0 else np.nan
            rows.append(
                {
                    "asset": col,
                    "regime": regime,
                    "ann_return": mean,
                    "ann_vol": vol,
                    "sharpe": sharpe,
                    "n": n_obs,
                    "share": n_obs / max(int(s.notna().sum()), 1),
                }
            )
    return pd.DataFrame(rows).set_index(["asset", "regime"])


# ---------------------------------------------------------------------------
# Absorption ratio
# ---------------------------------------------------------------------------


def absorption_ratio(
    returns,
    window: int = 500,
    *,
    n_components: int | None = None,
    halflife: float | None = None,
    method: Literal["covariance", "correlation"] = "covariance",
    min_periods: int | None = None,
    short: int = 15,
    long: int = 252,
) -> pd.DataFrame:
    """Rolling absorption ratio and its standardised shift.

    Parameters
    ----------
    returns : DataFrame of shape (n_periods, n_assets)
        Rows with any missing value are skipped.
    window : int, default 500
        Rows (complete, up to and including ``t``) in each estimation window.
    n_components : int, optional
        Number of eigenvectors ``k``.  Defaults to ``ceil(n_assets / 5)``, as in
        Kritzman et al. (2011).  Must be smaller than ``n_assets``.
    halflife : float, optional
        Exponentially weight the window (Kritzman et al. use 250 days).
    method : {"covariance", "correlation"}, default "covariance"
        ``"correlation"`` removes the effect of assets with large variances
        dominating the first eigenvector.
    min_periods : int, optional
        Minimum rows in the window (default ``window``).
    short, long : int, default 15 and 252
        Averaging horizons (in reported rows) for the standardised shift
        ``(mean_short(AR) - mean_long(AR)) / std_long(AR)``.

    Returns
    -------
    DataFrame indexed like ``returns`` with ``absorption_ratio``, ``shift``,
    ``n_obs`` and ``first_eigen_share`` (variance share of the first
    eigenvector alone).
    """
    df = _as_returns(returns)
    n = df.shape[1]
    if n < 2:
        raise ValueError("absorption_ratio needs at least two assets")
    window = _check_int("window", window, 2)
    if n_components is None:
        n_components = max(1, int(np.ceil(n / 5)))
    n_components = _check_int("n_components", n_components, 1)
    if n_components >= n:
        raise ValueError("n_components must be smaller than the number of assets")
    if min_periods is None:
        min_periods = window
    min_periods = _check_int("min_periods", min_periods, 2)
    if min_periods > window:
        raise ValueError("min_periods cannot exceed window")
    if halflife is not None and not halflife > 0:
        raise ValueError("halflife must be positive")
    if method not in ("covariance", "correlation"):
        raise ValueError("method must be 'covariance' or 'correlation'")
    short = _check_int("short", short, 1)
    long = _check_int("long", long, 2)
    if short >= long:
        raise ValueError("short must be smaller than long")

    complete = df.notna().all(axis=1).to_numpy()
    x = df.to_numpy()[complete]
    pos = np.flatnonzero(complete)
    m = x.shape[0]
    ar = np.full(m, np.nan)
    first = np.full(m, np.nan)
    nobs = np.zeros(m, dtype=int)
    for t in range(m):
        start = max(0, t + 1 - window)
        w = x[start : t + 1]
        k = w.shape[0]
        if k < min_periods:
            continue
        if halflife is None:
            wts = np.full(k, 1.0 / k)
        else:
            age = np.arange(k - 1, -1, -1, dtype=float)
            wts = 0.5 ** (age / halflife)
            wts /= wts.sum()
        mu = wts @ w
        z = w - mu
        cov = (z * wts[:, None]).T @ z / (1.0 - np.sum(wts**2))
        if method == "correlation":
            sd = np.sqrt(np.diag(cov))
            if np.any(sd <= 0):
                continue
            cov = cov / np.outer(sd, sd)
        eig = np.clip(np.linalg.eigvalsh(cov)[::-1], 0.0, None)
        total = eig.sum()
        if total <= 0:
            continue
        ar[t] = eig[:n_components].sum() / total
        first[t] = eig[0] / total
        nobs[t] = k

    s = pd.Series(ar)
    valid = s.dropna()
    mean_s = valid.rolling(short, min_periods=short).mean()
    mean_l = valid.rolling(long, min_periods=long).mean()
    std_l = valid.rolling(long, min_periods=long).std(ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        shift_valid = (mean_s - mean_l) / std_l.where(std_l > 0)
    shift = shift_valid.reindex(s.index).to_numpy()

    out = pd.DataFrame(index=df.index)
    for name, vals in (
        ("absorption_ratio", ar),
        ("shift", shift),
        ("first_eigen_share", first),
    ):
        arr = np.full(len(df), np.nan)
        arr[pos] = vals
        out[name] = arr
    counts = np.zeros(len(df), dtype=int)
    counts[pos] = nobs
    out["n_obs"] = counts
    out.attrs["n_components"] = n_components
    out.attrs["n_assets"] = n
    return out


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


def _get_ax(ax, figsize):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    return fig, ax


def _shade_runs(ax, index, mask, color, alpha, label=None):
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return
    first = True
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(int)))
    for start, stop in zip(edges[::2], edges[1::2]):
        right = index[stop] if stop < len(index) else index[stop - 1]
        ax.axvspan(
            index[start],
            right,
            color=color,
            alpha=alpha,
            lw=0,
            label=label if first else None,
        )
        first = False


def turbulence_plot(
    turbulence: pd.DataFrame,
    *,
    quantile: float = 0.9,
    method: Literal["expanding", "full", "chi2"] = "expanding",
    smooth: int | None = None,
    log: bool = False,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (11, 4),
    title: str | None = "Financial turbulence",
):
    """Plot normalised turbulence with the threshold and turbulent episodes.

    ``turbulence`` is the output of :func:`turbulence_index`.  The y-axis shows
    ``d_t / n_assets`` (1 = typical under normality).  ``smooth`` overlays a
    trailing moving average.  Returns ``(fig, ax)``.
    """
    fig, ax = _get_ax(ax, figsize)
    n = turbulence.attrs.get("n_assets") or 1
    norm = turbulence["turbulence"] / n
    flags, _ = turbulent_periods(turbulence, quantile=quantile, method=method)
    x = turbulence.index
    ax.plot(x, norm, color="#4c72b0", lw=0.8, label="turbulence / n")
    if smooth:
        smooth = _check_int("smooth", smooth, 2)
        ax.plot(
            x,
            norm.rolling(smooth, min_periods=1).mean(),
            color="#1f2d4d",
            lw=1.6,
            label=f"{smooth}-period mean",
        )
    if method == "expanding":
        thr = turbulence["turbulence"].expanding(min_periods=20).quantile(quantile)
        ax.plot(
            x,
            thr.shift(1).ffill() / n,
            color="#c44e52",
            lw=1.0,
            ls="--",
            label=f"expanding {quantile:.0%} quantile",
        )
    elif method == "full":
        ax.axhline(
            np.nanquantile(turbulence["turbulence"], quantile) / n,
            color="#c44e52",
            ls="--",
            lw=1.0,
            label=f"full-sample {quantile:.0%} quantile",
        )
    else:
        ax.axhline(
            stats.chi2.ppf(quantile, df=n) / n,
            color="#c44e52",
            ls="--",
            lw=1.0,
            label=f"chi-square {quantile:.0%} quantile",
        )
    _shade_runs(ax, x, flags.to_numpy(), "#c44e52", 0.15, label="turbulent")
    ax.axhline(1.0, color="0.5", lw=0.6, ls=":")
    if log:
        ax.set_yscale("log")
    ax.set_ylabel("turbulence / n assets")
    if title:
        ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    return fig, ax


def correlation_surprise_plot(
    turbulence: pd.DataFrame,
    *,
    highlight: int = 5,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (6, 5),
    title: str | None = "Magnitude vs correlation surprise",
):
    """Scatter magnitude surprise against correlation surprise.

    Quadrant lines sit at 1 on both axes.  Points are coloured by time; the
    ``highlight`` most turbulent dates are labelled.  Returns ``(fig, ax)``.
    """
    fig, ax = _get_ax(ax, figsize)
    data = turbulence[["magnitude", "correlation_surprise", "turbulence"]].dropna()
    if data.empty:
        ax.text(0.5, 0.5, "no turbulence values", ha="center", transform=ax.transAxes)
        return fig, ax
    sc = ax.scatter(
        data["magnitude"],
        data["correlation_surprise"],
        c=np.arange(len(data)),
        cmap="viridis",
        s=8,
        alpha=0.7,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.01)
    cbar.set_label("time (older → newer)")
    cbar.set_ticks([])
    ax.axvline(1.0, color="0.4", lw=0.8, ls="--")
    ax.axhline(1.0, color="0.4", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    if highlight:
        top = data["turbulence"].nlargest(int(highlight))
        for label in top.index:
            ax.annotate(
                str(label.date()) if hasattr(label, "date") else str(label),
                (data.at[label, "magnitude"], data.at[label, "correlation_surprise"]),
                fontsize=7,
                xytext=(-3, 3),
                textcoords="offset points",
                ha="right",
            )
    ax.set_xlabel("magnitude surprise (per asset)")
    ax.set_ylabel("correlation surprise")
    if title:
        ax.set_title(title)
    return fig, ax


def absorption_ratio_plot(
    ar: pd.DataFrame,
    *,
    shift_threshold: float = 1.0,
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (11, 4),
    title: str | None = "Absorption ratio",
):
    """Plot the absorption ratio, its standardised shift and shift spikes.

    ``ar`` is the output of :func:`absorption_ratio`.  The shift is drawn on a
    twin axis; periods where it exceeds ``shift_threshold`` are shaded.
    Returns ``(fig, (ax, ax_shift))``.
    """
    fig, ax = _get_ax(ax, figsize)
    x = ar.index
    k = ar.attrs.get("n_components")
    label = f"absorption ratio (k={k})" if k else "absorption ratio"
    ax.plot(x, ar["absorption_ratio"], color="#4c72b0", lw=1.2, label=label)
    ax.set_ylabel("share of variance")
    ax2 = ax.twinx()
    ax2.plot(x, ar["shift"], color="#dd8452", lw=0.8, alpha=0.9, label="std. shift")
    ax2.axhline(shift_threshold, color="#c44e52", ls="--", lw=0.8)
    ax2.axhline(0.0, color="0.6", lw=0.5)
    ax2.set_ylabel("standardised shift")
    _shade_runs(
        ax,
        x,
        (ar["shift"] > shift_threshold).to_numpy(),
        "#c44e52",
        0.12,
        label=f"shift > {shift_threshold:g}",
    )
    handles, labels = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(handles + h2, labels + l2, loc="upper left", fontsize=8, frameon=False)
    if title:
        ax.set_title(title)
    return fig, (ax, ax2)


def regime_performance_plot(
    perf: pd.DataFrame,
    *,
    metric: str = "ann_return",
    ax: plt.Axes | None = None,
    figsize: tuple[float, float] = (8, 4),
    title: str | None = None,
):
    """Grouped bars of a :func:`regime_performance` metric, quiet vs turbulent.

    Returns ``(fig, ax)``.
    """
    if metric not in perf.columns:
        raise ValueError(f"metric must be one of {list(perf.columns)}")
    fig, ax = _get_ax(ax, figsize)
    order = list(dict.fromkeys(perf.index.get_level_values("asset")))
    table = (
        perf[metric]
        .unstack("regime")
        .reindex(index=order, columns=["quiet", "turbulent"])
    )
    pos = np.arange(len(table))
    width = 0.38
    ax.bar(pos - width / 2, table["quiet"], width, color="#4c72b0", label="quiet")
    ax.bar(
        pos + width / 2, table["turbulent"], width, color="#c44e52", label="turbulent"
    )
    ax.axhline(0, color="0.3", lw=0.6)
    ax.set_xticks(pos)
    ax.set_xticklabels([str(c) for c in table.index], rotation=30, ha="right")
    ax.set_ylabel(metric.replace("_", " "))
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(title or f"{metric.replace('_', ' ')} by turbulence regime")
    return fig, ax


def systemic_risk_dashboard(
    returns,
    *,
    turbulence_window: int | None = 250,
    shrinkage: float | Literal["ledoit-wolf"] = "ledoit-wolf",
    ar_window: int = 250,
    n_components: int | None = None,
    quantile: float = 0.9,
    figsize: tuple[float, float] = (13, 9),
):
    """Three-panel overview: turbulence, absorption ratio, correlation surprise.

    Returns ``(fig, axes, results)`` where ``results`` holds the
    ``"turbulence"`` and ``"absorption"`` frames.
    """
    df = _as_returns(returns)
    turb = turbulence_index(df, window=turbulence_window, shrinkage=shrinkage)
    ar = absorption_ratio(
        df,
        window=ar_window,
        n_components=n_components,
        long=min(252, max(2, ar_window)),
    )
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 3)
    ax_t = fig.add_subplot(gs[0, :2])
    ax_cs = fig.add_subplot(gs[0, 2])
    ax_ar = fig.add_subplot(gs[1, :2], sharex=ax_t)
    ax_bar = fig.add_subplot(gs[1, 2])
    turbulence_plot(turb, quantile=quantile, ax=ax_t, smooth=20)
    correlation_surprise_plot(turb, ax=ax_cs)
    _, (_, ax_shift) = absorption_ratio_plot(ar, ax=ax_ar)
    flags, _ = turbulent_periods(turb, quantile=quantile)
    perf = regime_performance(df, flags)
    regime_performance_plot(perf, metric="ann_vol", ax=ax_bar)
    fig.tight_layout()
    axes = {
        "turbulence": ax_t,
        "correlation_surprise": ax_cs,
        "absorption": ax_ar,
        "absorption_shift": ax_shift,
        "regimes": ax_bar,
    }
    return fig, axes, {"turbulence": turb, "absorption": ar, "regimes": perf}
