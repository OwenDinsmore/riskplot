"""Value-at-Risk backtesting: exception tests, Basel traffic light and plots.

A VaR model is only as good as its exceptions (days on which the realised loss
exceeded the forecast VaR).  This module provides the standard regulatory and
academic tests for a series of out-of-sample VaR forecasts, plus a chart that
shows returns against the VaR line with every exception marked.

``var_exceptions``
    Boolean exception indicator for aligned return / VaR series.
``kupiec_pof``
    Kupiec (1995) proportion-of-failures likelihood-ratio test: is the
    exception *rate* consistent with ``1 - confidence``?
``christoffersen_independence``
    Christoffersen (1998) Markov test: do exceptions *cluster* (an exception
    today making one tomorrow more likely)?
``basel_traffic_light``
    Basel Committee (1996) green / yellow / red zone from the cumulative
    binomial probability of the exception count, with the capital
    plus-factor for the standard 250-day, 99% setting.
``var_backtest``
    One-row-per-model summary combining all of the above (unconditional,
    independence and conditional-coverage tests, zone, exception severity and
    the longest run of consecutive exceptions).
``var_backtest_plot``
    Returns vs ``-VaR`` for one or several models, exceptions highlighted, with
    the summary table attached as ``ax.backtest``.

Sign convention: returns are profits (negative = loss) and VaR is quoted as a
positive loss amount, so an exception is ``return < -VaR``.  VaR series quoted
as a (negative) return quantile are detected and flipped automatically
(``var_sign="auto"``), or the convention can be stated explicitly.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "var_exceptions",
    "kupiec_pof",
    "christoffersen_independence",
    "basel_traffic_light",
    "var_backtest",
    "var_backtest_plot",
]

# Basel Committee (1996), Table 2: plus-factor added to the capital multiplier
# for 5..9 exceptions in 250 days at 99% (0 in the green zone, 1 in the red).
_BASEL_PLUS_FACTOR = {5: 0.40, 6: 0.50, 7: 0.65, 8: 0.75, 9: 0.85}
_YELLOW_CUM = 0.95
_RED_CUM = 0.9999


# -- input handling -------------------------------------------------------------


def _check_confidence(confidence: float) -> float:
    confidence = float(confidence)
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1 (e.g. 0.99)")
    return confidence


def _as_series(values: Any, name: str) -> pd.Series:
    if isinstance(values, pd.Series):
        s = values
    elif isinstance(values, pd.DataFrame):
        if values.shape[1] != 1:
            raise ValueError(f"{name} must be one-dimensional")
        s = values.iloc[:, 0]
    else:
        arr = np.asarray(values)
        if arr.ndim != 1:
            arr = arr.ravel()
        s = pd.Series(arr)
    try:
        return s.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc


def _align(returns: Any, var: Any) -> tuple[pd.Series, pd.Series]:
    """Align returns and VaR, dropping rows where either is missing."""
    r = _as_series(returns, "returns")
    v = _as_series(var, "var")
    if isinstance(returns, pd.Series) and isinstance(var, pd.Series):
        if not r.index.equals(v.index):
            if r.index.has_duplicates or v.index.has_duplicates:
                raise ValueError("returns and var have different, non-unique indexes")
            r, v = r.align(v, join="inner")
    else:
        if len(r) != len(v):
            raise ValueError(
                f"returns has {len(r)} values but var has {len(v)}; they must be the same length"
            )
        v = pd.Series(v.to_numpy(), index=r.index)
    if np.isinf(r.to_numpy()).any() or np.isinf(v.to_numpy()).any():
        raise ValueError("returns and var must not contain infinite values")
    missing = r.isna() | v.isna()
    if missing.any():
        warnings.warn(
            f"Dropping {int(missing.sum())} row(s) where the return or VaR is missing",
            UserWarning,
            stacklevel=4,
        )
        r, v = r[~missing], v[~missing]
    if r.empty:
        raise ValueError("no rows with both a return and a VaR forecast")
    return r, v


def _loss_var(v: pd.Series, var_sign: str) -> pd.Series:
    """Express VaR as a positive loss amount."""
    if var_sign == "loss":
        return v
    if var_sign == "return":
        return -v
    if var_sign != "auto":
        raise ValueError("var_sign must be 'auto', 'loss' or 'return'")
    arr = v.to_numpy()
    if (arr <= 0).all() and (arr < 0).any():
        return -v  # quoted as a (negative) return quantile
    if (arr < 0).any() and (arr > 0).any():
        raise ValueError(
            "var has both positive and negative values; pass var_sign='loss' or 'return'"
        )
    return v


def _var_models(var: Any) -> dict[str, Any]:
    if isinstance(var, pd.DataFrame):
        return {str(c): var[c] for c in var.columns}
    if isinstance(var, Mapping):
        return {str(k): v for k, v in var.items()}
    name = getattr(var, "name", None)
    return {str(name) if name is not None else "VaR": var}


# -- statistics -------------------------------------------------------------------


def var_exceptions(returns: Any, var: Any, *, var_sign: str = "auto") -> pd.Series:
    """Boolean exception indicator (``return < -VaR``).

    Parameters
    ----------
    returns : array-like or pandas.Series
        Realised returns or P&L (negative = loss).
    var : array-like or pandas.Series
        VaR forecast for the same periods, made *before* the return was
        observed.  Two Series are aligned on their index; arrays must have the
        same length.  Rows where either value is missing are dropped with a
        warning (e.g. a rolling-VaR warm-up period).
    var_sign : {"auto", "loss", "return"}
        ``"loss"``: VaR is a positive loss amount; ``"return"``: VaR is the
        (negative) return quantile; ``"auto"`` infers it from the signs.

    Returns
    -------
    pandas.Series of bool
        ``True`` on exception days, indexed like the aligned input.
    """
    r, v = _align(returns, var)
    loss_var = _loss_var(v, var_sign)
    return (r < -loss_var).rename("exception")


def _xlogy(x: float, y: float) -> float:
    return 0.0 if x == 0 else float(x * np.log(y))


def kupiec_pof(
    n_exceptions: int, n_obs: int, confidence: float = 0.99
) -> dict[str, float]:
    """Kupiec proportion-of-failures (unconditional coverage) test.

    ``LR = -2 log[(1-p)^(n-x) p^x / ((1-x/n)^(n-x) (x/n)^x)]`` with
    ``p = 1 - confidence``, asymptotically chi-square with 1 degree of freedom.

    Parameters
    ----------
    n_exceptions : int
        Number of exceptions ``x``.
    n_obs : int
        Number of backtest periods ``n``.
    confidence : float
        VaR confidence level, e.g. ``0.99``.

    Returns
    -------
    dict
        ``lr`` (likelihood-ratio statistic), ``p_value``, ``expected``
        (``n * p``) and ``rate`` (``x / n``).
    """
    confidence = _check_confidence(confidence)
    x, n = int(n_exceptions), int(n_obs)
    if n <= 0 or not 0 <= x <= n:
        raise ValueError("need n_obs > 0 and 0 <= n_exceptions <= n_obs")
    p = 1.0 - confidence
    phat = x / n
    ll_null = _xlogy(n - x, 1 - p) + _xlogy(x, p)
    ll_alt = _xlogy(n - x, 1 - phat) + _xlogy(x, phat)
    lr = max(-2.0 * (ll_null - ll_alt), 0.0)
    return {
        "lr": lr,
        "p_value": float(stats.chi2.sf(lr, 1)),
        "expected": n * p,
        "rate": phat,
    }


def christoffersen_independence(exceptions: Any) -> dict[str, float]:
    """Christoffersen Markov independence test for exception clustering.

    Fits a first-order Markov chain to the exception indicator and compares it
    with an independent Bernoulli sequence; ``LR`` is asymptotically chi-square
    with 1 degree of freedom.

    Parameters
    ----------
    exceptions : array-like of bool
        Exception indicator in time order (see :func:`var_exceptions`).

    Returns
    -------
    dict
        ``lr``, ``p_value``, the transition counts ``n00, n01, n10, n11`` and
        the conditional exception probabilities ``pi01`` (after a quiet day) and
        ``pi11`` (after an exception; NaN when there was no exception before the
        last period).
    """
    e = np.asarray(exceptions, dtype=bool).ravel()
    if e.size < 2:
        raise ValueError("need at least two periods to test independence")
    prev, cur = e[:-1], e[1:]
    n00 = int(np.sum(~prev & ~cur))
    n01 = int(np.sum(~prev & cur))
    n10 = int(np.sum(prev & ~cur))
    n11 = int(np.sum(prev & cur))
    pi01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi11 = n11 / (n10 + n11) if n10 + n11 else float("nan")
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll_null = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
    ll_alt = _xlogy(n00, 1 - pi01) + _xlogy(n01, pi01)
    if n10 + n11:
        ll_alt += _xlogy(n10, 1 - pi11) + _xlogy(n11, pi11)
    lr = max(-2.0 * (ll_null - ll_alt), 0.0)
    return {
        "lr": lr,
        "p_value": float(stats.chi2.sf(lr, 1)),
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,
        "pi01": float(pi01),
        "pi11": float(pi11),
    }


def basel_traffic_light(
    n_exceptions: int, n_obs: int = 250, confidence: float = 0.99
) -> dict[str, Any]:
    """Basel traffic-light zone for an exception count.

    The zone is set by the cumulative binomial probability
    ``P(X <= n_exceptions)`` under a correct model: green below 95%, yellow from
    95% and red from 99.99%.  For the regulatory 250 days at 99% this gives the
    familiar green 0-4, yellow 5-9 and red 10+.

    Parameters
    ----------
    n_exceptions : int
        Observed exception count.
    n_obs : int
        Backtest window length (Basel uses the last 250 trading days).
    confidence : float
        VaR confidence level.

    Returns
    -------
    dict
        ``zone`` (``"green"``, ``"yellow"`` or ``"red"``),
        ``cumulative_probability`` and ``plus_factor`` (the Basel capital
        multiplier add-on; only defined for 250 observations at 99%, otherwise
        NaN).
    """
    confidence = _check_confidence(confidence)
    x, n = int(n_exceptions), int(n_obs)
    if n <= 0 or not 0 <= x <= n:
        raise ValueError("need n_obs > 0 and 0 <= n_exceptions <= n_obs")
    cum = float(stats.binom.cdf(x, n, 1.0 - confidence))
    # Small tolerance so exact table boundaries are not lost to rounding.
    if cum >= _RED_CUM - 1e-12:
        zone = "red"
    elif cum >= _YELLOW_CUM - 1e-12:
        zone = "yellow"
    else:
        zone = "green"
    if n == 250 and abs(confidence - 0.99) < 1e-12:
        plus = 0.0 if zone == "green" else _BASEL_PLUS_FACTOR.get(x, 1.0)
    else:
        plus = float("nan")
    return {"zone": zone, "cumulative_probability": cum, "plus_factor": plus}


def _longest_run(e: np.ndarray) -> int:
    best = run = 0
    for flag in e:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def _summarise(r: pd.Series, loss_var: pd.Series, confidence: float) -> dict[str, Any]:
    exc = (r < -loss_var).to_numpy()
    n, x = int(exc.size), int(exc.sum())
    pof = kupiec_pof(x, n, confidence)
    if n >= 2:
        ind = christoffersen_independence(exc)
        lr_ind, p_ind = ind["lr"], ind["p_value"]
    else:
        lr_ind, p_ind = float("nan"), float("nan")
    lr_cc = pof["lr"] + lr_ind
    p_cc = float(stats.chi2.sf(lr_cc, 2)) if np.isfinite(lr_cc) else float("nan")
    tl = basel_traffic_light(x, n, confidence)
    shortfall = (-r[exc] - loss_var[exc]).to_numpy()
    return {
        "n_obs": n,
        "n_exceptions": x,
        "expected_exceptions": pof["expected"],
        "exception_rate": pof["rate"],
        "kupiec_lr": pof["lr"],
        "kupiec_p": pof["p_value"],
        "independence_lr": lr_ind,
        "independence_p": p_ind,
        "cc_lr": lr_cc,
        "cc_p": p_cc,
        "zone": tl["zone"],
        "plus_factor": tl["plus_factor"],
        "mean_excess_loss": float(shortfall.mean()) if x else float("nan"),
        "max_excess_loss": float(shortfall.max()) if x else float("nan"),
        "max_consecutive": _longest_run(exc),
    }


def var_backtest(
    returns: Any,
    var: Any,
    *,
    confidence: float = 0.99,
    var_sign: str = "auto",
) -> pd.DataFrame:
    """Backtest one or several VaR forecast series against realised returns.

    Parameters
    ----------
    returns : array-like or pandas.Series
        Realised returns / P&L (negative = loss).
    var : array-like, pandas.Series, pandas.DataFrame or mapping
        VaR forecasts.  A DataFrame (one column per model) or a
        ``{name: series}`` mapping backtests several models at once.
    confidence : float
        VaR confidence level, e.g. ``0.99`` (expected exception rate 1%).
    var_sign : {"auto", "loss", "return"}
        Sign convention of ``var``; see :func:`var_exceptions`.

    Returns
    -------
    pandas.DataFrame
        One row per model (indexed by name) with ``n_obs``, ``n_exceptions``,
        ``expected_exceptions``, ``exception_rate``, Kupiec ``kupiec_lr`` /
        ``kupiec_p``, Christoffersen ``independence_lr`` / ``independence_p``,
        conditional coverage ``cc_lr`` / ``cc_p`` (chi-square, 2 df), Basel
        ``zone`` and ``plus_factor``, ``mean_excess_loss`` /
        ``max_excess_loss`` (how far losses overshot VaR on exception days) and
        ``max_consecutive`` exceptions.

    Notes
    -----
    The traffic-light zone is computed for the whole sample length.  For the
    regulatory view pass only the last 250 observations.
    """
    confidence = _check_confidence(confidence)
    rows = {}
    for name, series in _var_models(var).items():
        r, v = _align(returns, series)
        rows[name] = _summarise(r, _loss_var(v, var_sign), confidence)
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "model"
    return out


# -- plotting ---------------------------------------------------------------------


_ZONE_COLOURS = {"green": "#2e7d32", "yellow": "#f9a825", "red": "#c62828"}


def var_backtest_plot(
    returns: Any,
    var: Any,
    *,
    confidence: float = 0.99,
    var_sign: str = "auto",
    ax: Any = None,
    title: str | None = None,
    show_returns: str = "bar",
):
    """Plot returns against ``-VaR`` with exceptions marked.

    Parameters
    ----------
    returns, var, confidence, var_sign
        As for :func:`var_backtest`.  Several models (DataFrame / mapping) are
        drawn as separate lines with their own exception markers.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created when omitted.
    title : str, optional
        Plot title.  Defaults to a one-line summary (exceptions vs expected and
        the traffic-light zone) when a single model is plotted.
    show_returns : {"bar", "line"}
        How to draw the return series.

    Returns
    -------
    matplotlib.axes.Axes
        The axes, with the :func:`var_backtest` summary attached as
        ``ax.backtest`` and the exception indicators (one column per model) as
        ``ax.exceptions``.
    """
    import matplotlib.pyplot as plt

    confidence = _check_confidence(confidence)
    if show_returns not in ("bar", "line"):
        raise ValueError("show_returns must be 'bar' or 'line'")
    models = _var_models(var)
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 5))

    r_all = _as_series(returns, "returns")
    if not isinstance(returns, pd.Series):
        r_all = r_all.reset_index(drop=True)
    plot_r = r_all.dropna()
    x = plot_r.index
    if show_returns == "bar":
        width = 1.0
        if isinstance(x, pd.DatetimeIndex) and len(x) > 1:
            width = float(
                np.median(np.diff(x.values).astype("timedelta64[s]").astype(float))
            )
            width = width / 86400.0
        ax.bar(
            x,
            plot_r.to_numpy(),
            width=width,
            color="#9e9e9e",
            alpha=0.6,
            label="Return",
        )
    else:
        ax.plot(x, plot_r.to_numpy(), color="#757575", lw=0.8, label="Return")

    palette = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0", "C1", "C2"])
    summary_rows = {}
    exc_cols = {}
    for i, (name, series) in enumerate(models.items()):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            r, v = _align(returns, series)
        loss_var = _loss_var(v, var_sign)
        colour = palette[i % len(palette)]
        summary = _summarise(r, loss_var, confidence)
        summary_rows[name] = summary
        exc = r < -loss_var
        exc_cols[name] = exc
        label = f"-{name}" if len(models) > 1 else f"-VaR ({confidence:.0%})"
        ax.plot(loss_var.index, -loss_var.to_numpy(), color=colour, lw=1.4, label=label)
        ax.scatter(
            r.index[exc.to_numpy()],
            r[exc].to_numpy(),
            color=colour,
            edgecolor="black",
            zorder=3,
            s=28,
            marker="v",
            label=f"{name} exceptions ({summary['n_exceptions']})",
        )

    summary_df = pd.DataFrame.from_dict(summary_rows, orient="index")
    summary_df.index.name = "model"
    ax.axhline(0.0, color="black", lw=0.6)
    if title is None and len(models) == 1:
        s = next(iter(summary_rows.values()))
        title = (
            f"VaR backtest: {s['n_exceptions']} exceptions vs {s['expected_exceptions']:.1f} "
            f"expected in {s['n_obs']} periods, Kupiec p={s['kupiec_p']:.3f}, "
            f"zone {s['zone']}"
        )
        ax.set_title(title, color=_ZONE_COLOURS.get(s["zone"], "black"))
    elif title is not None:
        ax.set_title(title)
    else:
        ax.set_title(f"VaR backtest ({confidence:.0%})")
    ax.set_ylabel("Return")
    ax.legend(loc="best", fontsize="small")
    ax.backtest = summary_df
    ax.exceptions = pd.DataFrame(exc_cols)
    return ax
