"""Feature-importance plots.

Framework-agnostic importance plots.  Inputs are arrays of importance values
and feature names; the permutation helper additionally accepts a scikit-learn
``permutation_importance`` result object for convenience.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ._common import ensure_ax

__all__ = ["feature_importance", "permutation_importance_plot"]


def feature_importance(
    importances: np.ndarray,
    feature_names: Sequence[str],
    *,
    top_n: int = 20,
    ax: Any = None,
):
    """Plot ranked feature importances as a horizontal bar chart.

    Parameters
    ----------
    importances : array-like
        Importance value per feature.
    feature_names : sequence of str
        Feature names aligned to ``importances``.
    top_n : int, default 20
        Number of top features (by absolute importance) to display.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes
    """
    values = np.asarray(importances, dtype=float).ravel()
    names = list(feature_names)
    if len(names) != values.size:
        raise ValueError(
            f"feature_names ({len(names)}) and importances ({values.size}) "
            "must have the same length"
        )
    order = np.argsort(np.abs(values))[::-1][:top_n]
    top_values = values[order][::-1]
    top_names = [names[i] for i in order][::-1]

    ax = ensure_ax(ax, figsize=(7.0, max(3.0, 0.35 * len(top_names) + 1)))
    ax.barh(range(len(top_names)), top_values, color="#4c72b0")
    ax.set_yticks(range(len(top_names)))
    ax.set_yticklabels(top_names)
    ax.set_xlabel("Importance")
    ax.set_title(f"Feature importance (top {len(top_names)})")
    ax.margins(y=0.01)
    return ax


def permutation_importance_plot(
    result: Any,
    feature_names: Sequence[str],
    *,
    top_n: int = 20,
    ax: Any = None,
):
    """Plot permutation importances with variability.

    Parameters
    ----------
    result : object or mapping
        A scikit-learn ``permutation_importance`` result exposing
        ``importances_mean`` / ``importances_std``, or a mapping with those keys.
    feature_names : sequence of str
        Feature names aligned to the result.
    top_n : int, default 20
        Number of top features to display.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes
    """
    means = np.asarray(_get(result, "importances_mean"), dtype=float).ravel()
    stds = np.asarray(_get(result, "importances_std"), dtype=float).ravel()
    names = list(feature_names)
    if not (len(names) == means.size == stds.size):
        raise ValueError("feature_names, means and stds must have equal length")

    order = np.argsort(means)[::-1][:top_n]
    top_means = means[order][::-1]
    top_stds = stds[order][::-1]
    top_names = [names[i] for i in order][::-1]

    ax = ensure_ax(ax, figsize=(7.0, max(3.0, 0.35 * len(top_names) + 1)))
    ax.barh(
        range(len(top_names)),
        top_means,
        xerr=top_stds,
        color="#55a868",
        ecolor="0.4",
        capsize=3,
    )
    ax.set_yticks(range(len(top_names)))
    ax.set_yticklabels(top_names)
    ax.set_xlabel("Permutation importance")
    ax.set_title(f"Permutation importance (top {len(top_names)})")
    ax.margins(y=0.01)
    return ax


def _get(result: Any, key: str):
    if hasattr(result, key):
        return getattr(result, key)
    try:
        return result[key]
    except (TypeError, KeyError) as exc:
        raise AttributeError(
            f"result has no attribute or key {key!r}; expected a scikit-learn "
            "permutation_importance result or a mapping with that key"
        ) from exc
