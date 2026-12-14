"""Loss exceedance curves and tail-risk measures.

A loss exceedance curve (LEC, or EP curve in catastrophe modelling) shows how
likely a loss of at least a given size is.  It is the standard way to present
simulated or historical loss distributions in insurance, operational risk and
quantitative cyber-risk (FAIR) work, and to compare them with a risk-tolerance
curve.

The helpers here work on plain arrays of losses (one value per simulated
scenario, trial or year) with optional sample weights:

``exceedance_probabilities``
    Empirical ``P(L >= x)`` and return period for every distinct loss.
``loss_quantiles``
    Value-at-Risk and Tail Value-at-Risk (expected shortfall) at confidence
    levels or return periods.  TVaR uses the Rockafellar-Uryasev form
    ``VaR + E[(L - VaR)+] / (1 - level)``, which stays coherent when the loss
    distribution has atoms (e.g. many zero-loss years).
``annual_losses``
    Collapse an event-loss table into per-year aggregate (AEP) or largest-event
    (OEP) losses, counting simulated years that had no events as zero-loss
    years.
``exceedance_curve``
    Plot one or several curves against return period or exceedance
    probability, with optional bootstrap confidence bands, VaR markers and a
    risk-tolerance curve whose breaches are reported.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "exceedance_probabilities",
    "loss_quantiles",
    "annual_losses",
    "exceedance_curve",
]

_DEFAULT_LEVELS = (0.9, 0.95, 0.99, 0.995, 0.999)
# Relative tolerance used when comparing cumulative probabilities with levels so
# that e.g. level 0.95 on 100 equally weighted rows hits the 95th order
# statistic despite floating-point summation error.
_EPS = 1e-12


# -- input handling -----------------------------------------------------------


def _clean_losses(
    losses: Any, weights: Any = None, *, name: str = "losses"
) -> tuple[np.ndarray, np.ndarray]:
    """Return finite losses and matching non-negative weights.

    NaN losses are dropped with a warning; infinite losses and invalid weights
    raise ``ValueError``.
    """
    try:
        x = np.asarray(losses, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if x.ndim != 1:
        x = x.ravel()
    if weights is None:
        w = np.ones_like(x)
    else:
        try:
            w = np.asarray(weights, dtype=float).ravel()
        except (TypeError, ValueError) as exc:
            raise ValueError("weights must be numeric") from exc
        if w.shape != x.shape:
            raise ValueError(
                f"weights has {w.size} values but {name} has {x.size}; "
                "they must be the same length"
            )
        if not np.all(np.isfinite(w)) or np.any(w < 0):
            raise ValueError("weights must be finite and non-negative")

    if np.any(np.isinf(x)):
        raise ValueError(f"{name} contains infinite values")
    nan = np.isnan(x)
    if nan.any():
        warnings.warn(
            f"Dropping {int(nan.sum())} NaN value(s) from {name}",
            UserWarning,
            stacklevel=3,
        )
        x, w = x[~nan], w[~nan]
    if x.size == 0:
        raise ValueError(f"{name} has no finite values")
    if w.sum() <= 0:
        raise ValueError("weights must not all be zero")
    return x, w


def _resolve_levels(
    levels: Sequence[float] | None, return_periods: Sequence[float] | None
) -> np.ndarray:
    if levels is not None and return_periods is not None:
        raise ValueError("Pass levels or return_periods, not both")
    if return_periods is not None:
        rp = np.atleast_1d(np.asarray(return_periods, dtype=float))
        if np.any(~np.isfinite(rp)) or np.any(rp <= 1):
            raise ValueError("return_periods must be finite and greater than 1")
        return 1.0 - 1.0 / rp
    lv = np.atleast_1d(
        np.asarray(_DEFAULT_LEVELS if levels is None else levels, dtype=float)
    )
    if np.any(~np.isfinite(lv)) or np.any(lv <= 0) or np.any(lv >= 1):
        raise ValueError("levels must lie strictly between 0 and 1")
    return lv


def _sorted_cdf(x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ascending losses and their cumulative probability ``F(x_i)``."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    cdf = np.cumsum(w[order]) / w.sum()
    return xs, cdf


def _var(xs: np.ndarray, cdf: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Lower quantile ``inf{x : F(x) >= level}`` on a sorted sample."""
    idx = np.searchsorted(cdf, levels - _EPS, side="left")
    return xs[np.minimum(idx, xs.size - 1)]


# -- tabular API ----------------------------------------------------------------


def exceedance_probabilities(losses: Any, weights: Any = None) -> pd.DataFrame:
    """Empirical exceedance probability for every distinct loss.

    Parameters
    ----------
    losses : array-like
        One loss per scenario, trial or simulated year.  NaNs are dropped with
        a warning.
    weights : array-like, optional
        Non-negative scenario weights (e.g. importance-sampling weights).
        Integer weights are equivalent to repeating rows.

    Returns
    -------
    pandas.DataFrame
        Columns ``loss``, ``exceedance_probability`` (``P(L >= loss)``) and
        ``return_period`` (``1 / exceedance_probability``), sorted from the
        largest loss down.
    """
    x, w = _clean_losses(losses, weights)
    keep = w > 0
    x, w = x[keep], w[keep]
    uniq, inverse = np.unique(x, return_inverse=True)
    mass = np.bincount(inverse, weights=w) / w.sum()
    # P(L >= u_k) = sum of mass at u_j for j >= k.
    exceed = np.cumsum(mass[::-1])[::-1]
    exceed = np.minimum(exceed, 1.0)
    out = pd.DataFrame(
        {
            "loss": uniq[::-1],
            "exceedance_probability": exceed[::-1],
        }
    )
    out["return_period"] = 1.0 / out["exceedance_probability"]
    return out


def loss_quantiles(
    losses: Any,
    levels: Sequence[float] | None = None,
    *,
    return_periods: Sequence[float] | None = None,
    weights: Any = None,
) -> pd.DataFrame:
    """Value-at-Risk and Tail Value-at-Risk of a loss sample.

    Parameters
    ----------
    losses : array-like
        Loss sample (larger = worse).
    levels : sequence of float, optional
        Confidence levels in ``(0, 1)``.  Defaults to
        ``(0.9, 0.95, 0.99, 0.995, 0.999)``.
    return_periods : sequence of float, optional
        Alternative to ``levels``: return periods ``T > 1`` (level
        ``1 - 1/T``), e.g. ``(100, 250)`` for 1-in-100 and 1-in-250.
    weights : array-like, optional
        Non-negative scenario weights.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``level`` with columns ``return_period``, ``var`` (the lower
        quantile ``inf{x : P(L <= x) >= level}``, equal to
        ``numpy.quantile(..., method="inverted_cdf")`` without weights),
        ``tvar`` (expected loss in the worst ``1 - level`` of outcomes, never
        below ``var``) and ``exceedance_probability`` (``P(L >= var)``, which
        exceeds ``1 - level`` when the quantile falls on an atom).

    Notes
    -----
    ``tvar = var + E[max(L - var, 0)] / (1 - level)``.  For a continuous sample
    this is the mean of the losses beyond the quantile; with ties or atoms
    (e.g. most years losing nothing) it correctly blends in the part of the
    atom that falls inside the tail instead of averaging whole tied blocks.
    """
    lv = _resolve_levels(levels, return_periods)
    x, w = _clean_losses(losses, weights)
    xs, cdf = _sorted_cdf(x, w)
    p = w / w.sum()
    var = _var(xs, cdf, lv)
    excess = np.array([np.sum(p * np.maximum(x - v, 0.0)) for v in var])
    tvar = var + excess / (1.0 - lv)
    exceed = np.array([p[x >= v].sum() for v in var])
    out = pd.DataFrame(
        {
            "return_period": 1.0 / (1.0 - lv),
            "var": var,
            "tvar": tvar,
            "exceedance_probability": np.minimum(exceed, 1.0),
        },
        index=pd.Index(lv, name="level"),
    )
    return out


def annual_losses(
    events: pd.DataFrame,
    *,
    n_years: int,
    year_col: str = "year",
    loss_col: str = "loss",
    kind: str = "aep",
) -> np.ndarray:
    """Per-year losses from an event-loss table.

    Parameters
    ----------
    events : pandas.DataFrame
        One row per simulated event with a year identifier and a loss.
    n_years : int
        Number of simulated years.  Years with no rows are zero-loss years;
        omitting them would overstate every exceedance probability.
    year_col, loss_col : str
        Column names.
    kind : {"aep", "oep"}
        ``"aep"`` sums each year's event losses (aggregate exceedance);
        ``"oep"`` keeps the largest single event (occurrence exceedance).

    Returns
    -------
    numpy.ndarray
        ``n_years`` annual losses: the years present in ``events`` (in sorted
        year order) followed by zeros for event-free years.
    """
    kind = str(kind).lower()
    if kind not in {"aep", "oep"}:
        raise ValueError("kind must be 'aep' or 'oep'")
    missing = [c for c in (year_col, loss_col) if c not in events.columns]
    if missing:
        raise KeyError(f"events is missing column(s): {missing}")
    if isinstance(n_years, bool) or int(n_years) != n_years or n_years < 1:
        raise ValueError("n_years must be a positive integer")
    n_years = int(n_years)

    frame = events[[year_col, loss_col]]
    if frame[year_col].isna().any():
        raise ValueError(f"{year_col} contains missing year identifiers")
    loss = pd.to_numeric(frame[loss_col], errors="raise").astype(float)
    if np.isinf(loss).any():
        raise ValueError(f"{loss_col} contains infinite values")
    if loss.isna().any():
        warnings.warn(
            f"Dropping {int(loss.isna().sum())} event(s) with NaN {loss_col}",
            UserWarning,
            stacklevel=2,
        )
    grouped = loss.groupby(frame[year_col], sort=True)
    per_year = grouped.sum() if kind == "aep" else grouped.max()
    # A year whose only events had NaN losses still happened; treat as zero.
    per_year = per_year.fillna(0.0)
    if len(per_year) > n_years:
        raise ValueError(
            f"events contains {len(per_year)} distinct years but n_years is "
            f"{n_years}"
        )
    out = np.zeros(n_years)
    out[: len(per_year)] = per_year.to_numpy()
    return out


# -- plotting -------------------------------------------------------------------


def _as_curves(data: Any) -> dict[str, Any]:
    if isinstance(data, pd.DataFrame):
        return {str(c): data[c].to_numpy() for c in data.columns}
    if isinstance(data, Mapping):
        if not data:
            raise ValueError("data mapping is empty")
        return {str(k): v for k, v in data.items()}
    if isinstance(data, pd.Series):
        return {str(data.name) if data.name is not None else "losses": data}
    return {"losses": data}


def _tolerance_frame(tolerance: Any) -> pd.DataFrame:
    if isinstance(tolerance, pd.DataFrame):
        cols = {c.lower(): c for c in tolerance.columns}
        if "loss" in cols and "probability" in cols:
            tol = tolerance[[cols["loss"], cols["probability"]]].copy()
        elif tolerance.shape[1] == 2:
            tol = tolerance.copy()
        else:
            raise ValueError(
                "tolerance DataFrame needs 'loss' and 'probability' columns"
            )
        tol.columns = ["loss", "probability"]
    elif isinstance(tolerance, Mapping):
        tol = pd.DataFrame(
            {"loss": list(tolerance.keys()), "probability": list(tolerance.values())}
        )
    else:
        raise TypeError(
            "tolerance must be a mapping {loss: probability} or a DataFrame"
        )
    tol = tol.astype(float)
    if not np.all(np.isfinite(tol.to_numpy())):
        raise ValueError("tolerance values must be finite")
    if ((tol["probability"] <= 0) | (tol["probability"] > 1)).any():
        raise ValueError("tolerance probabilities must lie in (0, 1]")
    return tol.sort_values("loss").reset_index(drop=True)


def _prob_at(x: np.ndarray, w: np.ndarray, points: np.ndarray) -> np.ndarray:
    p = w / w.sum()
    return np.array([p[x >= v].sum() for v in points])


def _bootstrap_band(
    x: np.ndarray,
    w: np.ndarray,
    probs: np.ndarray,
    ci: float,
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Percentile bootstrap band for the loss at each exceedance probability."""
    levels = 1.0 - probs
    n = x.size
    p = w / w.sum()
    draws = np.empty((n_boot, probs.size))
    for b in range(n_boot):
        idx = rng.choice(n, size=n, replace=True, p=p)
        xs = np.sort(x[idx])
        cdf = np.arange(1, n + 1) / n
        draws[b] = _var(xs, cdf, levels)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(draws, [alpha, 1.0 - alpha], axis=0)
    return lo, hi


def exceedance_curve(
    data: Any,
    *,
    weights: Any = None,
    axis: str = "return_period",
    return_periods: Sequence[float] | None = None,
    tolerance: Any = None,
    ci: float | None = None,
    n_boot: int = 500,
    random_state: int | np.random.Generator | None = None,
    log: bool = True,
    value_fmt: str = "{:,.4g}",
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    ax: Any = None,
):
    """Plot loss exceedance (EP) curves.

    Parameters
    ----------
    data : array-like, Series, DataFrame or mapping
        A single loss sample, or several named samples (DataFrame columns or
        ``{name: losses}``) drawn as separate curves, e.g. gross vs net.
    weights : array-like, optional
        Scenario weights; only allowed with a single sample.
    axis : {"return_period", "probability"}
        ``"return_period"`` (catastrophe-modelling convention) draws loss on
        the y-axis against return period ``1/P(L >= x)``; ``"probability"``
        (FAIR / operational-risk convention) draws exceedance probability on
        the y-axis against loss.
    return_periods : sequence of float, optional
        Return periods to mark on each curve with their VaR, e.g.
        ``(100, 250)``.
    tolerance : mapping or DataFrame, optional
        Risk-tolerance (appetite) curve as ``{loss: max acceptable P(L >=
        loss)}`` or a DataFrame with ``loss`` and ``probability`` columns.
        Drawn dashed; points where a curve's exceedance probability is above
        tolerance are reported in ``ax.tolerance_breaches``.
    ci : float, optional
        Confidence level (e.g. ``0.9``) of a percentile-bootstrap band around
        each curve, reflecting sampling error in the tail.
    n_boot : int
        Bootstrap resamples for ``ci``.
    random_state : int or numpy.random.Generator, optional
        Seed for the bootstrap.
    log : bool
        Log-scale the return-period / probability axis.
    value_fmt : str
        Format for loss values in marker annotations.
    title, xlabel, ylabel : str, optional
        Override the default labels.
    ax : matplotlib.axes.Axes, optional
        Existing axes.

    Returns
    -------
    matplotlib.axes.Axes
        With attributes ``exceedance_table`` (``{name: loss_quantiles
        frame}`` for the marked return periods, or the default levels when
        none are given) and ``tolerance_breaches`` (DataFrame, empty when
        there is no tolerance or no breach).
    """
    import matplotlib.pyplot as plt

    axis = str(axis).lower().replace("-", "_")
    if axis not in {"return_period", "probability"}:
        raise ValueError("axis must be 'return_period' or 'probability'")
    if ci is not None and not 0 < ci < 1:
        raise ValueError("ci must lie strictly between 0 and 1")
    if ci is not None and (int(n_boot) != n_boot or n_boot < 10):
        raise ValueError("n_boot must be an integer of at least 10")

    curves = _as_curves(data)
    if weights is not None and len(curves) > 1:
        raise ValueError("weights are only supported for a single loss sample")
    marks = None
    if return_periods is not None:
        marks = _resolve_levels(None, return_periods)
    tol = _tolerance_frame(tolerance) if tolerance is not None else None
    rng = (
        random_state
        if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(random_state)
    )

    if ax is None:
        _, ax = plt.subplots(figsize=(7.0, 5.0))

    colors = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0"])
    tables: dict[str, pd.DataFrame] = {}
    breaches: list[pd.DataFrame] = []
    by_rp = axis == "return_period"

    for i, (name, losses) in enumerate(curves.items()):
        color = colors[i % len(colors)]
        x, w = _clean_losses(losses, weights, name=f"losses ({name})")
        ep = exceedance_probabilities(x, w)
        loss = ep["loss"].to_numpy()
        prob = ep["exceedance_probability"].to_numpy()
        label = name if len(curves) > 1 or name != "losses" else "Loss exceedance"

        if by_rp:
            # Loss at return period T is a step function, constant between the
            # return periods of consecutive distinct losses.
            rp = 1.0 / prob[::-1]
            ax.step(rp, loss[::-1], where="post", color=color, lw=2, label=label)
        else:
            ax.step(loss, prob, where="pre", color=color, lw=2, label=label)

        if ci is not None:
            grid = np.unique(prob)
            lo, hi = _bootstrap_band(x, w, grid, ci, int(n_boot), rng)
            if by_rp:
                ax.fill_between(
                    1.0 / grid[::-1],
                    lo[::-1],
                    hi[::-1],
                    step="post",
                    color=color,
                    alpha=0.2,
                    lw=0,
                )
            else:
                ax.fill_betweenx(grid, lo, hi, color=color, alpha=0.2, lw=0)

        table = loss_quantiles(x, None if marks is None else list(marks), weights=w)
        tables[name] = table
        if marks is not None:
            for level, row in table.iterrows():
                rp_mark, v = row["return_period"], row["var"]
                xy = (rp_mark, v) if by_rp else (v, 1.0 - level)
                ax.plot(*xy, "o", color=color, ms=6, zorder=3)
                ax.annotate(
                    f"1-in-{rp_mark:,.4g}: {value_fmt.format(v)}",
                    xy,
                    xytext=(6, 6 - 14 * i),
                    textcoords="offset points",
                    fontsize=8,
                    color=color,
                )

        if tol is not None:
            actual = _prob_at(x, w, tol["loss"].to_numpy())
            frame = tol.assign(curve=name, exceedance_probability=actual)
            frame["breach"] = frame["exceedance_probability"] > frame["probability"]
            breaches.append(frame[frame["breach"]])

    if tol is not None:
        tx, ty = tol["loss"].to_numpy(), tol["probability"].to_numpy()
        if by_rp:
            ax.plot(1.0 / ty, tx, ls="--", color="0.3", lw=1.5, label="Tolerance")
        else:
            ax.plot(tx, ty, ls="--", color="0.3", lw=1.5, label="Tolerance")

    if log:
        if by_rp:
            ax.set_xscale("log")
        else:
            ax.set_yscale("log")
    ax.set_xlabel(xlabel or ("Return period" if by_rp else "Loss"))
    ax.set_ylabel(ylabel or ("Loss" if by_rp else "Exceedance probability"))
    ax.set_title(title or "Loss exceedance curve")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(frameon=False)

    columns = ["curve", "loss", "probability", "exceedance_probability", "breach"]
    ax.exceedance_table = tables
    ax.tolerance_breaches = (
        pd.concat(breaches, ignore_index=True)[columns]
        if breaches and any(len(b) for b in breaches)
        else pd.DataFrame(columns=columns)
    )
    return ax
