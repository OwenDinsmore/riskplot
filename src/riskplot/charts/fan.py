"""Fan charts for simulated paths (Monte Carlo, scenario or bootstrap output).

A fan chart summarises many simulated trajectories of one quantity (portfolio
value, a funding ratio, a price, a loss reserve) as nested central quantile
bands around the median, which is how central banks publish forecast
uncertainty and how risk teams show Monte Carlo output.

Paths are accepted in either common layout:

* a 2-D array of shape ``(n_paths, n_steps)`` (one simulated path per row), or
* a :class:`pandas.DataFrame` with time on the index and one column per path
  (the usual output of a vectorised simulation written to a frame).

Missing values (paths that stop early, e.g. after default or knock-out) are
ignored step by step: quantiles at a step use only the paths with a finite
value there.

Functions
---------
path_quantiles
    Per-step quantiles of the paths as a DataFrame.
breach_probability
    Per-step probability that paths are beyond a threshold: either at that
    step (marginal) or at any step so far (first passage / "touch").
fan_chart
    Nested quantile bands, median, optional history, sample paths and a
    threshold line annotated with its breach probability.
"""

from __future__ import annotations

import warnings
from typing import Any, Sequence

import numpy as np
import pandas as pd

__all__ = ["path_quantiles", "breach_probability", "fan_chart"]

_DEFAULT_BANDS = (0.5, 0.8, 0.95)


def _coerce_paths(paths: Any, index: Any = None) -> tuple[np.ndarray, pd.Index]:
    """Return ``(values, steps)`` with values shaped ``(n_paths, n_steps)``."""
    if isinstance(paths, pd.DataFrame):
        values = paths.to_numpy(dtype=float).T
        steps = paths.index
    elif isinstance(paths, pd.Series):
        raise ValueError(
            "paths must be 2-D: pass a DataFrame (time x paths) or an array "
            "(n_paths x n_steps), not a single Series"
        )
    else:
        values = np.asarray(paths, dtype=float)
        if values.ndim != 2:
            raise ValueError(
                f"paths must be a 2-D array of shape (n_paths, n_steps); got "
                f"{values.ndim}-D"
            )
        steps = pd.RangeIndex(values.shape[1], name="step")
    if values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("paths is empty")
    if index is not None:
        steps = pd.Index(index)
        if len(steps) != values.shape[1]:
            raise ValueError(
                f"index has {len(steps)} entries but paths have "
                f"{values.shape[1]} steps"
            )
    values = np.where(np.isfinite(values), values, np.nan)
    return values, steps


def _check_quantiles(quantiles: Sequence[float]) -> list[float]:
    # round so e.g. (1 - 0.9) / 2 is labelled 0.05, not 0.04999999999999999
    qs = [round(float(q), 12) for q in quantiles]
    if not qs:
        raise ValueError("quantiles must not be empty")
    for q in qs:
        if not 0.0 <= q <= 1.0 or np.isnan(q):
            raise ValueError(f"quantiles must lie in [0, 1]; got {q}")
    return sorted(set(qs))


def _check_bands(bands: Sequence[float]) -> list[float]:
    levels = [float(b) for b in bands]
    for b in levels:
        if not 0.0 < b < 1.0:
            raise ValueError(f"band coverage levels must lie in (0, 1); got {b}")
    # widest first so narrower bands are drawn on top
    return sorted(set(levels), reverse=True)


def path_quantiles(
    paths: Any,
    quantiles: Sequence[float] = (0.05, 0.25, 0.5, 0.75, 0.95),
    *,
    index: Any = None,
) -> pd.DataFrame:
    """Per-step quantiles of simulated paths.

    Parameters
    ----------
    paths:
        ``(n_paths, n_steps)`` array or a time x paths DataFrame.
    quantiles:
        Quantile levels in ``[0, 1]``; duplicates are removed and the
        columns are sorted ascending.
    index:
        Optional labels for the steps (dates, horizons). Defaults to the
        DataFrame index, or ``0..n_steps-1`` for arrays.

    Returns
    -------
    DataFrame
        One row per step, one column per quantile level (float column
        labels), plus ``n_paths`` -- the number of finite values used at that
        step. Steps with no finite value have NaN quantiles.
    """
    values, steps = _coerce_paths(paths, index)
    qs = _check_quantiles(quantiles)
    n_valid = np.isfinite(values).sum(axis=0)
    out = np.full((values.shape[1], len(qs)), np.nan)
    has = n_valid > 0
    if has.any():
        out[has] = np.nanquantile(values[:, has], qs, axis=0).T
    frame = pd.DataFrame(out, index=steps, columns=qs)
    frame["n_paths"] = n_valid
    return frame


def breach_probability(
    paths: Any,
    threshold: float,
    *,
    direction: str = "below",
    cumulative: bool = True,
    inclusive: bool = True,
    index: Any = None,
) -> pd.Series:
    """Probability that paths are beyond ``threshold`` at each step.

    Parameters
    ----------
    paths:
        ``(n_paths, n_steps)`` array or a time x paths DataFrame.
    threshold:
        Barrier level (e.g. a funding floor, a stop-loss, a capital minimum).
    direction:
        ``"below"`` (breach means value < threshold) or ``"above"``.
    cumulative:
        If True (default), the first-passage probability: the share of paths
        that have breached at *any* step up to and including this one. This
        is never below the marginal probability and is non-decreasing.
        Paths that end early (trailing NaN) keep their breach status, and
        the denominator is all paths. If False, the marginal probability at
        each step, over the paths with a finite value at that step.
    inclusive:
        Whether touching the threshold exactly counts as a breach.

    Returns
    -------
    Series
        Probabilities in ``[0, 1]`` indexed by step (NaN at a step with no
        finite value when ``cumulative=False``).
    """
    if direction not in ("below", "above"):
        raise ValueError(f"direction must be 'below' or 'above'; got {direction!r}")
    threshold = float(threshold)
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    values, steps = _coerce_paths(paths, index)
    finite = np.isfinite(values)
    with np.errstate(invalid="ignore"):
        if direction == "below":
            hit = values <= threshold if inclusive else values < threshold
        else:
            hit = values >= threshold if inclusive else values > threshold
    hit &= finite
    if cumulative:
        ever = np.logical_or.accumulate(hit, axis=1)
        prob = ever.mean(axis=0)
    else:
        n = finite.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            prob = np.where(n > 0, hit.sum(axis=0) / np.maximum(n, 1), np.nan)
    name = f"P({'cum ' if cumulative else ''}{direction} {threshold:g})"
    return pd.Series(prob, index=steps, name=name)


def fan_chart(
    paths: Any,
    *,
    bands: Sequence[float] = _DEFAULT_BANDS,
    index: Any = None,
    history: Any = None,
    threshold: float | None = None,
    direction: str = "below",
    n_sample_paths: int = 0,
    seed: int | None = 0,
    color: str = "#1f4e79",
    show_median: bool = True,
    show_mean: bool = False,
    ax: Any = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
):
    """Draw a fan chart of simulated paths.

    Parameters
    ----------
    paths:
        ``(n_paths, n_steps)`` array or a time x paths DataFrame.
    bands:
        Central coverage levels to shade, e.g. ``(0.5, 0.8, 0.95)`` draws
        the 2.5-97.5%, 10-90% and 25-75% bands. Wider bands are lighter.
    index:
        Step labels for the x-axis (see :func:`path_quantiles`).
    history:
        Optional observed series (Series or array) drawn before the fan. A
        Series is plotted on its own index; an array is placed on the
        integer steps just before step 0, which only makes sense for
        integer step labels.
    threshold:
        Optional barrier drawn as a dashed line; its legend entry carries
        the first-passage probability by the final step
        (:func:`breach_probability`).
    direction:
        Breach direction for ``threshold``: ``"below"`` or ``"above"``.
    n_sample_paths:
        Number of individual paths to overlay (drawn thin), chosen at random
        with ``seed`` so the figure is reproducible.
    show_median, show_mean:
        Draw the median and/or the per-step mean line.

    Returns
    -------
    matplotlib.axes.Axes
        The axes, with ``ax.fan_quantiles`` (the :func:`path_quantiles`
        frame used) and, if a threshold is given, ``ax.breach_probability``
        (the cumulative breach Series) attached for inspection.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba

    values, steps = _coerce_paths(paths, index)
    levels = _check_bands(bands)
    n_sample_paths = int(n_sample_paths)
    if n_sample_paths < 0:
        raise ValueError("n_sample_paths must be >= 0")

    qs = [0.5]
    for b in levels:
        qs += [round((1 - b) / 2, 12), round((1 + b) / 2, 12)]
    quant = path_quantiles(values, qs, index=steps)
    x = np.asarray(steps)

    if ax is None:
        _, ax = plt.subplots(figsize=(9, 5))

    base = to_rgba(color)
    n_lv = len(levels)
    for i, b in enumerate(levels):
        lo, hi = round((1 - b) / 2, 12), round((1 + b) / 2, 12)
        alpha = 0.15 + 0.45 * (i + 1) / n_lv if n_lv > 1 else 0.35
        ax.fill_between(
            x,
            quant[lo].to_numpy(),
            quant[hi].to_numpy(),
            color=base[:3],
            alpha=alpha,
            linewidth=0,
            label=f"{b:.0%} band",
        )

    if n_sample_paths:
        rng = np.random.default_rng(seed)
        k = min(n_sample_paths, values.shape[0])
        pick = rng.choice(values.shape[0], size=k, replace=False)
        for j, row in enumerate(np.sort(pick)):
            ax.plot(
                x,
                values[row],
                color="0.35",
                linewidth=0.6,
                alpha=0.6,
                label="sample paths" if j == 0 else None,
            )

    if show_median:
        ax.plot(x, quant[0.5].to_numpy(), color=base[:3], linewidth=2, label="median")
    if show_mean:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN steps
            mean = np.nanmean(values, axis=0)
        ax.plot(x, mean, color=base[:3], linewidth=1.5, linestyle=":", label="mean")

    if history is not None:
        if isinstance(history, pd.Series):
            hx, hy = np.asarray(history.index), history.to_numpy(dtype=float)
        else:
            hy = np.asarray(history, dtype=float).ravel()
            if not np.issubdtype(np.asarray(x).dtype, np.number):
                raise ValueError(
                    "history given as an array needs integer step labels; pass "
                    "a Series indexed like the paths instead"
                )
            start = x[0] if len(x) else 0
            hx = np.arange(start - len(hy), start)
        ax.plot(hx, hy, color="black", linewidth=1.5, label="history")

    if threshold is not None:
        breach = breach_probability(
            values, threshold, direction=direction, cumulative=True, index=steps
        )
        final = float(breach.iloc[-1])
        ax.axhline(
            float(threshold),
            color="#b22222",
            linestyle="--",
            linewidth=1.2,
            label=f"threshold {threshold:g} (P(breach by end) = {final:.1%})",
        )
        ax.breach_probability = breach

    ax.fan_quantiles = quant
    ax.set_title(title or f"Fan chart ({values.shape[0]:,} paths)")
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.legend(loc="best", fontsize=8)
    return ax
