"""Regression diagnostic plots.

Framework-agnostic regression evaluation plots.  Inputs are arrays of true and
predicted values.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._common import as_1d_float, ensure_ax

__all__ = ["residual_plot", "pred_vs_actual", "qq_residuals"]


def residual_plot(y_true: np.ndarray, y_pred: np.ndarray, *, ax: Any = None):
    """Plot residuals against predicted values.

    Parameters
    ----------
    y_true, y_pred : array-like
        Ground-truth and predicted values.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.

    Pairs where either value is NaN or infinite are dropped.

    Returns
    -------
    matplotlib.axes.Axes
    """
    true, pred = _paired_finite(y_true, y_pred)
    residuals = true - pred

    ax = ensure_ax(ax, figsize=(6.5, 4.5))
    ax.scatter(pred, residuals, s=18, alpha=0.7, edgecolor="none")
    ax.axhline(0.0, color="0.4", lw=1)
    ax.set_xlabel("Predicted value")
    ax.set_ylabel("Residual (actual - predicted)")
    ax.set_title("Residuals vs predicted")
    return ax


def pred_vs_actual(y_true: np.ndarray, y_pred: np.ndarray, *, ax: Any = None):
    """Plot predicted against actual values with the ``y = x`` reference.

    Parameters
    ----------
    y_true, y_pred : array-like
        Ground-truth and predicted values.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes
        The axes, with ``r_squared``, ``rmse`` and ``mae`` set as attributes.
    """
    true, pred = _paired_finite(y_true, y_pred)
    r2 = _r_squared(true, pred)
    err = true - pred

    lo = float(min(true.min(), pred.min()))
    hi = float(max(true.max(), pred.max()))
    pad = 0.05 * (hi - lo or 1.0)

    ax = ensure_ax(ax, figsize=(5.5, 5.0))
    ax.scatter(true, pred, s=18, alpha=0.7, edgecolor="none")
    ax.plot(
        [lo - pad, hi + pad],
        [lo - pad, hi + pad],
        ls="--",
        color="0.5",
        lw=1,
        label="y = x",
    )
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Actual value")
    ax.set_ylabel("Predicted value")
    ax.set_title(f"Predicted vs actual (R² = {r2:.3f})")
    ax.legend(loc="upper left", frameon=False)
    ax.r_squared = r2
    ax.rmse = float(np.sqrt(np.mean(err**2)))
    ax.mae = float(np.mean(np.abs(err)))
    return ax


def qq_residuals(y_true: np.ndarray, y_pred: np.ndarray, *, ax: Any = None):
    """Plot a normal Q-Q plot of the residuals.

    Parameters
    ----------
    y_true, y_pred : array-like
        Ground-truth and predicted values.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes
    """
    from scipy import stats

    true, pred = _paired_finite(y_true, y_pred, min_size=2)
    residuals = true - pred
    ax = ensure_ax(ax, figsize=(5.5, 5.0))
    # osm: theoretical quantiles, osr: ordered residuals; (slope, intercept, r).
    (osm, osr), (slope, intercept, _) = stats.probplot(residuals, dist="norm")
    ax.scatter(osm, osr, s=16, alpha=0.7, edgecolor="none")
    ax.plot(
        osm,
        slope * osm + intercept,
        color="0.5",
        ls="--",
        lw=1,
        label="normal reference",
    )
    ax.set_xlabel("Theoretical quantiles")
    ax.set_ylabel("Ordered residuals")
    ax.set_title("Normal Q-Q of residuals")
    ax.legend(loc="upper left", frameon=False)
    return ax


def _paired_finite(y_true, y_pred, *, min_size: int = 1):
    """Coerce, length-check and drop pairs where either value is non-finite.

    Raises
    ------
    ValueError
        If the inputs differ in length or fewer than ``min_size`` finite pairs
        remain.
    """
    true = as_1d_float(y_true)
    pred = as_1d_float(y_pred)
    if true.shape != pred.shape:
        raise ValueError(
            "y_true and y_pred must have the same length; "
            f"got {true.size} and {pred.size}"
        )
    keep = np.isfinite(true) & np.isfinite(pred)
    true, pred = true[keep], pred[keep]
    if true.size < min_size:
        raise ValueError(
            f"Need at least {min_size} finite (y_true, y_pred) pair(s); got {true.size}"
        )
    return true, pred


def _r_squared(true: np.ndarray, pred: np.ndarray) -> float:
    ss_res = float(np.sum((true - pred) ** 2))
    ss_tot = float(np.sum((true - true.mean()) ** 2))
    if ss_tot == 0:
        # Constant target: R² is undefined.  Follow scikit-learn's
        # ``force_finite`` convention -- perfect predictions score 1, else 0.
        return 1.0 if ss_res == 0 else 0.0
    return 1.0 - ss_res / ss_tot
