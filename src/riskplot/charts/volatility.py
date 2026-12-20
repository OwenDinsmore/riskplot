"""Realised volatility estimators and volatility cones.

A volatility cone (Burghardt & Lane, 1990) answers "is volatility high or low
right now, for this horizon?". For each look-back window (10, 21, 63 ... days)
it takes every historical realised-volatility reading of that length and shows
their distribution (min, quartiles, max), then marks where the latest reading
sits. Short windows swing much more than long ones, so the cone narrows with
the horizon. Overlaying implied volatilities shows whether options price a
given horizon rich or cheap against its own history.

Estimators
----------
``close``
    Close-to-close standard deviation of log returns (the default; needs only
    returns or closing prices).
``parkinson``
    High/low range, ``ln(H/L)^2 / (4 ln 2)``. About 5x more efficient than
    close-to-close for a driftless diffusion; ignores overnight gaps.
``garman_klass``
    ``0.5 ln(H/L)^2 - (2 ln 2 - 1) ln(C/O)^2``. Uses open and close too.
``rogers_satchell``
    ``ln(H/C) ln(H/O) + ln(L/C) ln(L/O)``. Unbiased under a non-zero drift.
``yang_zhang``
    Overnight variance + k * open-to-close variance + (1 - k) * Rogers-Satchell,
    with ``k = 0.34 / (1.34 + (n + 1) / (n - 1))``. Handles both drift and
    overnight jumps.

All estimators return annualised volatility (``sqrt(periods_per_year)``
scaling) as a fraction, e.g. 0.2 for 20%.

Overlapping windows
-------------------
Cone quantiles are computed from overlapping windows, which makes the sample
much less informative than its length suggests (``n_independent`` reports how
many non-overlapping windows the history holds) and biases the variance down.
``hodges_tompkins=True`` applies the Hodges & Tompkins (2002) correction
``1 / sqrt(1 - h/n + (h^2 - 1) / (3 n^2))`` to every reading of window ``h``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

__all__ = [
    "ESTIMATORS",
    "realized_volatility",
    "volatility_cone",
    "volatility_cone_plot",
    "hodges_tompkins_factor",
]

ESTIMATORS = ("close", "parkinson", "garman_klass", "rogers_satchell", "yang_zhang")
_OHLC_ESTIMATORS = ESTIMATORS[1:]
DEFAULT_WINDOWS = (10, 21, 42, 63, 126, 252)
DEFAULT_QUANTILES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)


def _check_window(window: int, min_window: int = 2) -> int:
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)):
        raise TypeError(f"window must be an integer, got {window!r}")
    if window < min_window:
        raise ValueError(f"window must be >= {min_window}, got {window}")
    return int(window)


def _log_returns(data, kind: str) -> pd.Series:
    if isinstance(data, pd.DataFrame):
        if data.shape[1] != 1:
            raise ValueError(
                "pass a single return/price series for the 'close' estimator, "
                "or an OHLC DataFrame with estimator='parkinson' etc."
            )
        data = data.iloc[:, 0]
    s = pd.Series(data, dtype=float) if not isinstance(data, pd.Series) else data
    s = pd.to_numeric(s, errors="coerce").astype(float)
    if np.isinf(s.to_numpy()).any():
        raise ValueError("returns/prices contain infinite values")
    if kind == "returns":
        return s
    if kind == "log_returns":
        return s
    if kind == "prices":
        if (s.dropna() <= 0).any():
            raise ValueError("prices must be strictly positive")
        return np.log(s).diff().iloc[1:]
    raise ValueError("kind must be 'returns', 'log_returns' or 'prices'")


def _ohlc(data) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "range-based estimators need a DataFrame with open/high/low/close columns"
        )
    cols = {str(c).lower(): c for c in data.columns}
    missing = [c for c in ("open", "high", "low", "close") if c not in cols]
    if missing:
        raise ValueError(f"OHLC data is missing column(s): {', '.join(missing)}")
    df = data[[cols["open"], cols["high"], cols["low"], cols["close"]]].astype(float)
    df.columns = ["open", "high", "low", "close"]
    vals = df.to_numpy()
    finite = np.isfinite(vals)
    if (vals[finite] <= 0).any():
        raise ValueError("OHLC prices must be strictly positive")
    ok = finite.all(axis=1)
    bad = ok & (
        (df["high"] < df[["open", "close", "low"]].max(axis=1))
        | (df["low"] > df[["open", "close", "high"]].min(axis=1))
    )
    if bad.any():
        first = df.index[bad.to_numpy()][0]
        raise ValueError(
            f"inconsistent OHLC bar at {first!r}: high/low do not bracket open/close"
        )
    return df


def realized_volatility(
    data,
    window: int = 21,
    estimator: str = "close",
    periods_per_year: float = 252,
    kind: str = "returns",
    demean: bool = True,
    min_periods: int | None = None,
) -> pd.Series:
    """Rolling annualised realised volatility.

    Parameters
    ----------
    data : Series, array-like or DataFrame
        For ``estimator='close'``: periodic returns (``kind='returns'``, treated
        as log returns; simple and log returns are nearly equal at daily
        frequency) or prices (``kind='prices'``). For the range estimators: a
        DataFrame with ``open``, ``high``, ``low`` and ``close`` columns
        (case-insensitive).
    window : int
        Look-back length in periods.
    estimator : str
        One of :data:`ESTIMATORS`.
    periods_per_year : float
        Annualisation factor (252 trading days, 52 weeks, 12 months ...).
    demean : bool
        Close-to-close only: subtract the window mean (sample standard
        deviation, ddof=1). ``False`` uses the zero-mean estimator
        ``sqrt(mean(r^2))``, common for daily data.
    min_periods : int, optional
        Minimum valid observations inside a window; defaults to ``window``
        (windows touching a missing value are NaN).

    Returns
    -------
    pd.Series
        Annualised volatility, NaN until the first full window. Index follows
        the input (for prices, the first price has no return and is dropped).
    """
    window = _check_window(window)
    if estimator not in ESTIMATORS:
        raise ValueError(f"estimator must be one of {ESTIMATORS}, got {estimator!r}")
    if not periods_per_year or periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    mp = window if min_periods is None else int(min_periods)
    if not 2 <= mp <= window:
        raise ValueError("min_periods must be between 2 and window")
    scale = float(periods_per_year)

    if estimator == "close":
        r = _log_returns(data, kind)
        if demean:
            var = r.rolling(window, min_periods=mp).var(ddof=1)
        else:
            var = (r**2).rolling(window, min_periods=mp).mean()
        out = np.sqrt(var * scale)
        out.name = f"vol_{estimator}_{window}"
        return out

    df = _ohlc(data)
    hl = np.log(df["high"] / df["low"])
    co = np.log(df["close"] / df["open"])
    hc = np.log(df["high"] / df["close"])
    ho = np.log(df["high"] / df["open"])
    lc = np.log(df["low"] / df["close"])
    lo = np.log(df["low"] / df["open"])
    rs = hc * ho + lc * lo

    if estimator == "parkinson":
        var = (hl**2).rolling(window, min_periods=mp).mean() / (4 * math.log(2))
    elif estimator == "garman_klass":
        term = 0.5 * hl**2 - (2 * math.log(2) - 1) * co**2
        var = term.rolling(window, min_periods=mp).mean()
    elif estimator == "rogers_satchell":
        var = rs.rolling(window, min_periods=mp).mean()
    else:  # yang_zhang
        overnight = np.log(df["open"] / df["close"].shift(1))
        k = 0.34 / (1.34 + (window + 1) / (window - 1))
        var_o = overnight.rolling(window, min_periods=mp).var(ddof=1)
        var_c = co.rolling(window, min_periods=mp).var(ddof=1)
        var_rs = rs.rolling(window, min_periods=mp).mean()
        var = var_o + k * var_c + (1 - k) * var_rs
    out = np.sqrt(var.clip(lower=0) * scale)
    out.name = f"vol_{estimator}_{window}"
    return out


def hodges_tompkins_factor(window: int, n_obs: int) -> float:
    """Hodges-Tompkins multiplier for volatility from overlapping windows.

    With ``n`` overlapping windows of length ``h`` drawn from ``n + h - 1``
    observations, the average sample variance is biased low by roughly
    ``1 - h/n + (h^2 - 1)/(3 n^2)``. The returned factor is
    ``1 / sqrt(that)``, to multiply volatilities by. The approximation is
    meant for ``h`` well below ``n`` (roughly ``h < n / 2``); raises when
    ``h >= n``.
    """
    window = _check_window(window, 1)
    n = int(n_obs)
    if n < 1:
        raise ValueError("n_obs must be >= 1")
    m = 1 - window / n + (window**2 - 1) / (3 * n**2)
    if window >= n or m <= 0:
        raise ValueError(
            f"window {window} too long for {n} overlapping readings to correct"
        )
    return 1 / math.sqrt(m)


def volatility_cone(
    data,
    windows: Sequence[int] = DEFAULT_WINDOWS,
    quantiles: Sequence[float] = DEFAULT_QUANTILES,
    estimator: str = "close",
    periods_per_year: float = 252,
    kind: str = "returns",
    demean: bool = True,
    hodges_tompkins: bool = False,
    implied: Mapping[int, float] | None = None,
) -> pd.DataFrame:
    """Distribution of historical realised volatility by look-back window.

    Parameters
    ----------
    data, estimator, periods_per_year, kind, demean
        As for :func:`realized_volatility`.
    windows : sequence of int
        Look-back windows (periods). Windows longer than the history are
        skipped with ``n_windows = 0`` and NaN quantiles.
    quantiles : sequence of float
        Quantiles in [0, 1] to report as columns ``q0``, ``q10`` ... ``q100``.
    hodges_tompkins : bool
        Scale each window's readings by :func:`hodges_tompkins_factor`.
    implied : mapping window -> vol, optional
        Implied (or forecast) volatilities to rank against each window's
        history; adds ``implied`` and ``implied_percentile`` columns.

    Returns
    -------
    pd.DataFrame
        Indexed by window. Columns: the quantile columns, ``mean``,
        ``current`` (latest reading), ``current_percentile`` (share of
        historical readings <= current, 0-100), ``current_z`` (``current``
        vs mean / std of the readings), ``n_windows`` (overlapping readings),
        ``n_independent`` (non-overlapping windows in the history), and
        optionally ``implied`` / ``implied_percentile``. ``attrs`` records the
        estimator, annualisation and whether the HT correction was applied.
    """
    if isinstance(windows, (int, np.integer)):
        windows = [windows]
    windows = sorted({_check_window(w) for w in windows})
    if not windows:
        raise ValueError("windows is empty")
    qs = [float(q) for q in quantiles]
    if not qs or any(not 0 <= q <= 1 for q in qs):
        raise ValueError("quantiles must be in [0, 1]")
    if implied is not None:
        unknown = set(implied) - set(windows)
        if unknown:
            raise ValueError(
                f"implied vols given for windows not in the cone: {sorted(unknown)}"
            )

    # Number of usable periods (returns, or OHLC bars) for n_independent.
    if estimator == "close":
        n_periods = int(_log_returns(data, kind).notna().sum())
    else:
        n_periods = int(_ohlc(data).notna().all(axis=1).sum())

    qcols = [f"q{round(q * 100):g}" for q in qs]
    rows = []
    for w in windows:
        vol = realized_volatility(
            data,
            window=w,
            estimator=estimator,
            periods_per_year=periods_per_year,
            kind=kind,
            demean=demean,
        ).dropna()
        row: dict[str, float] = {"window": w}
        n = len(vol)
        if n and hodges_tompkins:
            try:
                vol = vol * hodges_tompkins_factor(w, n)
            except ValueError:
                vol = vol * np.nan
                n = 0
        if n:
            vals = vol.to_numpy()
            for col, q in zip(qcols, qs):
                row[col] = float(np.quantile(vals, q))
            current = float(vals[-1])
            sd = float(vals.std(ddof=1)) if n > 1 else float("nan")
            row["mean"] = float(vals.mean())
            row["current"] = current
            row["current_percentile"] = float((vals <= current).mean() * 100)
            row["current_z"] = (
                (current - row["mean"]) / sd if sd and sd > 0 else float("nan")
            )
            if implied is not None and w in implied:
                iv = float(implied[w])
                row["implied"] = iv
                row["implied_percentile"] = float((vals <= iv).mean() * 100)
        else:
            for col in qcols + ["mean", "current", "current_percentile", "current_z"]:
                row[col] = float("nan")
            if implied is not None and w in implied:
                row["implied"] = float(implied[w])
                row["implied_percentile"] = float("nan")
        row["n_windows"] = n
        row["n_independent"] = n_periods // w
        rows.append(row)

    cone = pd.DataFrame(rows).set_index("window")
    ordered = qcols + ["mean", "current", "current_percentile", "current_z"]
    if implied is not None:
        ordered += ["implied", "implied_percentile"]
    cone = cone.reindex(columns=ordered + ["n_windows", "n_independent"])
    cone["n_windows"] = cone["n_windows"].astype(int)
    cone["n_independent"] = cone["n_independent"].astype(int)
    cone.attrs.update(
        estimator=estimator,
        periods_per_year=periods_per_year,
        hodges_tompkins=hodges_tompkins,
        quantiles=qs,
    )
    return cone


def volatility_cone_plot(
    cone: pd.DataFrame,
    ax: plt.Axes | None = None,
    percent: bool = True,
    title: str | None = "Volatility cone",
    band_color: str = "#4C72B0",
    current_color: str = "#C44E52",
    implied_color: str = "#2CA02C",
    figsize: tuple[float, float] = (9, 5.5),
) -> tuple[plt.Figure, plt.Axes]:
    """Draw a cone from :func:`volatility_cone`.

    Symmetric quantile pairs (q0/q100, q10/q90, q25/q75) are shaded as nested
    bands, the median is a dashed line, the current reading is a solid line
    with markers, and ``implied`` (if present) is drawn as diamonds. Windows
    with no readings are left out.
    """
    if not isinstance(cone, pd.DataFrame) or cone.empty:
        raise ValueError("cone must be a non-empty DataFrame from volatility_cone()")
    data = cone.dropna(subset=["current"]) if "current" in cone else cone
    if data.empty:
        raise ValueError("no window in the cone has any readings (history too short)")
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    x = data.index.to_numpy(dtype=float)
    k = 100.0 if percent else 1.0

    qcols = [
        c
        for c in data.columns
        if c.startswith("q") and c[1:].replace(".", "").isdigit()
    ]
    levels = sorted(float(c[1:]) for c in qcols)
    pairs = [(lo, 100 - lo) for lo in levels if lo < 50 and (100 - lo) in levels]
    for i, (lo, hi) in enumerate(pairs):
        alpha = 0.12 + 0.14 * i
        ax.fill_between(
            x,
            data[f"q{lo:g}"] * k,
            data[f"q{hi:g}"] * k,
            color=band_color,
            alpha=min(alpha, 0.6),
            linewidth=0,
            label="min-max" if (lo, hi) == (0, 100) else f"{lo:g}-{hi:g}th pct",
        )
    if 50.0 in levels:
        ax.plot(
            x, data["q50"] * k, "--", color=band_color, linewidth=1.5, label="median"
        )
    if "current" in data:
        ax.plot(
            x,
            data["current"] * k,
            "-o",
            color=current_color,
            linewidth=2,
            label="current",
        )
    if "implied" in data and data["implied"].notna().any():
        iv = data["implied"].dropna()
        ax.plot(
            iv.index.to_numpy(dtype=float),
            iv * k,
            "D",
            color=implied_color,
            markersize=7,
            label="implied",
        )
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(w)}" for w in x])
    ax.minorticks_off()
    ax.set_xlabel("Look-back window (periods)")
    ax.set_ylabel("Annualised volatility" + (" (%)" if percent else ""))
    if title:
        est = cone.attrs.get("estimator")
        ax.set_title(f"{title} ({est.replace('_', '-')})" if est else title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    return fig, ax
