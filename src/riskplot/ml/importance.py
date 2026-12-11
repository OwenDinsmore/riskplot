"""Feature-importance plots.

Framework-agnostic importance plots.  Inputs are arrays of importance values
and feature names; the permutation helper additionally accepts a scikit-learn
``permutation_importance`` result object for convenience.

Both plotters:

* rank features stably (ties keep their input order) and draw the most
  important feature at the top;
* drop non-finite importances (``NaN``/``inf``) with a warning instead of
  letting ``NaN`` sort to the top of the ranking;
* draw a zero reference line whenever a negative importance is shown, since a
  negative (permutation) importance means the feature looks like noise.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._common import ensure_ax

__all__ = ["feature_importance", "permutation_importance_plot"]

_POSITIVE_COLOR = "#4c72b0"
_NEGATIVE_COLOR = "#c44e52"
_PERMUTATION_COLOR = "#55a868"


def feature_importance(
    importances: Any,
    feature_names: Sequence[str] | None = None,
    *,
    top_n: int | None = 20,
    sort_by: str = "abs",
    ax: Any = None,
):
    """Plot ranked feature importances as a horizontal bar chart.

    Parameters
    ----------
    importances : array-like, pandas.Series or mapping
        Importance value per feature.  A ``Series`` (index = names) or a
        ``{name: value}`` mapping supplies the feature names itself.
    feature_names : sequence of str, optional
        Feature names aligned to ``importances``.  Without it, a plain array
        gets generic ``feature 0``, ``feature 1``, ... labels.  When given
        together with a ``Series``/mapping, it overrides their names.
    top_n : int or None, default 20
        Number of top features to display; ``None`` shows all of them.
    sort_by : {"abs", "value"}, default "abs"
        Rank by absolute importance (useful for signed values such as linear
        coefficients) or by the signed value itself.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes

    Notes
    -----
    Negative bars are drawn in a contrasting colour.  Non-finite importances
    are excluded from the ranking with a ``RuntimeWarning``.
    """
    if sort_by not in ("abs", "value"):
        raise ValueError(f"sort_by must be 'abs' or 'value', got {sort_by!r}")
    values, names = _values_and_names(importances, feature_names)
    _check_top_n(top_n)

    keep = np.isfinite(values)
    if not keep.all():
        _warn_dropped(names, keep, "importances")
    idx = np.flatnonzero(keep)
    key = np.abs(values[idx]) if sort_by == "abs" else values[idx]
    order = idx[_rank(key, top_n)][::-1]
    top_values = values[order]
    top_names = [names[i] for i in order]

    ax = ensure_ax(ax, figsize=(7.0, max(3.0, 0.35 * len(top_names) + 1)))
    colors = [_NEGATIVE_COLOR if v < 0 else _POSITIVE_COLOR for v in top_values]
    ax.barh(range(len(top_names)), top_values, color=colors)
    _finish(ax, top_names, top_values, "Importance", "Feature importance")
    return ax


def permutation_importance_plot(
    result: Any,
    feature_names: Sequence[str] | None = None,
    *,
    top_n: int | None = 20,
    kind: str = "bar",
    ax: Any = None,
):
    """Plot permutation importances with variability.

    Parameters
    ----------
    result : object or mapping
        A scikit-learn ``permutation_importance`` result, or a mapping with the
        same keys.  It must provide either ``importances_mean`` (with an
        optional ``importances_std``) or the raw per-repeat ``importances``
        array of shape ``(n_features, n_repeats)``, from which mean and
        standard deviation are derived.
    feature_names : sequence of str, optional
        Feature names aligned to the result.  Defaults to ``feature 0``,
        ``feature 1``, ...
    top_n : int or None, default 20
        Number of top features (by mean importance) to display; ``None`` shows
        all of them.
    kind : {"bar", "box"}, default "bar"
        ``"bar"`` draws mean importance with +/- one standard deviation error
        bars (omitted when no std is available).  ``"box"`` draws the
        distribution over permutation repeats and needs ``importances``.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes
    """
    if kind not in ("bar", "box"):
        raise ValueError(f"kind must be 'bar' or 'box', got {kind!r}")
    _check_top_n(top_n)

    raw = _get(result, "importances", default=None)
    if raw is not None:
        raw = np.asarray(raw, dtype=float)
        if raw.ndim == 1:
            raw = raw[:, None]
        if raw.ndim != 2:
            raise ValueError(
                "importances must have shape (n_features, n_repeats); "
                f"got {raw.shape}"
            )
    if kind == "box" and raw is None:
        raise ValueError(
            "kind='box' needs the per-repeat 'importances' array "
            "(n_features, n_repeats) on the result"
        )

    means = _get(result, "importances_mean", default=None)
    if means is None:
        if raw is None:
            raise AttributeError(
                "result has neither 'importances_mean' nor 'importances'; "
                "expected a scikit-learn permutation_importance result or a "
                "mapping with those keys"
            )
        means = _nan_reduce(np.nanmean, raw)
    means = np.asarray(means, dtype=float).ravel()
    n = means.size
    if raw is not None and raw.shape[0] != n:
        raise ValueError(
            f"importances has {raw.shape[0]} rows but there are {n} features"
        )

    stds = _get(result, "importances_std", default=None)
    if stds is None and raw is not None:
        stds = _nan_reduce(np.nanstd, raw)
    if stds is not None:
        stds = np.asarray(stds, dtype=float).ravel()

    names = _default_names(feature_names, n)
    if len(names) != n or (stds is not None and stds.size != n):
        raise ValueError("feature_names, means and stds must have equal length")

    keep = np.isfinite(means)
    if not keep.all():
        _warn_dropped(names, keep, "permutation importances")
    idx = np.flatnonzero(keep)
    order = idx[_rank(means[idx], top_n)][::-1]
    top_names = [names[i] for i in order]
    top_means = means[order]

    ax = ensure_ax(ax, figsize=(7.0, max(3.0, 0.35 * len(top_names) + 1)))
    positions = np.arange(len(top_names))
    if kind == "box":
        data = [row[np.isfinite(row)] for row in raw[order]]
        _horizontal_boxplot(
            ax,
            data,
            positions=positions,
            widths=0.6,
            patch_artist=True,
            boxprops={"facecolor": _PERMUTATION_COLOR, "alpha": 0.7},
            medianprops={"color": "0.2"},
        )
        extent = np.concatenate([d for d in data if d.size] or [top_means])
    else:
        xerr = None
        if stds is not None:
            top_stds = stds[order]
            xerr = np.where(np.isfinite(top_stds), np.abs(top_stds), 0.0)
        ax.barh(
            positions,
            top_means,
            xerr=xerr,
            color=_PERMUTATION_COLOR,
            ecolor="0.4",
            capsize=3,
        )
        extent = top_means if xerr is None else top_means - xerr
    _finish(ax, top_names, extent, "Permutation importance", "Permutation importance")
    return ax


# -- helpers ----------------------------------------------------------------


def _values_and_names(importances: Any, feature_names: Sequence[str] | None):
    """Split importances into a float array and a list of names."""
    inferred: list[str] | None = None
    if isinstance(importances, Mapping):
        inferred = [str(k) for k in importances.keys()]
        importances = list(importances.values())
    elif hasattr(importances, "index") and hasattr(importances, "to_numpy"):
        inferred = [str(k) for k in importances.index]
        importances = importances.to_numpy()

    values = np.asarray(importances, dtype=float)
    if sum(d > 1 for d in values.shape) > 1:
        raise ValueError(
            f"importances must be one-dimensional; got shape {values.shape}"
        )
    values = values.ravel()

    if feature_names is not None:
        names = [str(n) for n in feature_names]
    elif inferred is not None:
        names = inferred
    else:
        names = _default_names(None, values.size)
    if len(names) != values.size:
        raise ValueError(
            f"feature_names ({len(names)}) and importances ({values.size}) "
            "must have the same length"
        )
    return values, names


def _default_names(feature_names: Sequence[str] | None, n: int) -> list[str]:
    if feature_names is None:
        return [f"feature {i}" for i in range(n)]
    return [str(name) for name in feature_names]


def _check_top_n(top_n: int | None) -> None:
    if top_n is None:
        return
    if isinstance(top_n, bool) or not isinstance(top_n, (int, np.integer)):
        raise TypeError(f"top_n must be a positive int or None, got {top_n!r}")
    if top_n < 1:
        raise ValueError(f"top_n must be >= 1, got {top_n}")


def _warn_dropped(names: list[str], keep: np.ndarray, what: str) -> None:
    dropped = [n for n, k in zip(names, keep) if not k]
    shown = ", ".join(dropped[:5]) + (", ..." if len(dropped) > 5 else "")
    warnings.warn(
        f"Dropped {len(dropped)} feature(s) with non-finite {what}: {shown}",
        RuntimeWarning,
        stacklevel=3,
    )


def _rank(key: np.ndarray, top_n: int | None) -> np.ndarray:
    """Indices of ``key`` in descending order; ties keep input order."""
    order = np.argsort(-key, kind="stable")
    return order if top_n is None else order[:top_n]


def _nan_reduce(func, raw: np.ndarray) -> np.ndarray:
    """Row-wise nan-aware reduction; all-NaN rows quietly become NaN."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return func(raw, axis=1)


def _horizontal_boxplot(ax, data, **kwargs):
    """Horizontal boxplot across matplotlib versions.

    ``orientation=`` arrived in matplotlib 3.10 and ``vert=`` is deprecated
    from then on, so prefer the new keyword and fall back for older releases.
    """
    try:
        return ax.boxplot(data, orientation="horizontal", **kwargs)
    except TypeError:
        return ax.boxplot(data, vert=False, **kwargs)


def _finish(ax, names: list[str], extent, xlabel: str, title: str) -> None:
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel(xlabel)
    ax.set_title(f"{title} (top {len(names)})")
    ax.margins(y=0.01)
    extent = np.asarray(extent, dtype=float)
    if extent.size and np.nanmin(extent) < 0:
        ax.axvline(0.0, color="0.3", linewidth=0.8, zorder=0)


_MISSING = object()


def _get(result: Any, key: str, default: Any = _MISSING):
    if not isinstance(result, Mapping) and hasattr(result, key):
        return getattr(result, key)
    try:
        return result[key]
    except (TypeError, KeyError, IndexError) as exc:
        if default is not _MISSING:
            return default
        raise AttributeError(
            f"result has no attribute or key {key!r}; expected a scikit-learn "
            "permutation_importance result or a mapping with that key"
        ) from exc
