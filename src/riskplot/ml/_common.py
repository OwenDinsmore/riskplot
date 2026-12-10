"""Shared helpers for the riskplot.ml plotters.

These utilities keep the plotting functions free of boilerplate: axis creation,
input coercion, and a couple of small metric primitives implemented in numpy so
the core install needs no scikit-learn.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def ensure_ax(ax: Any = None, figsize: tuple[float, float] = (6.0, 5.0)):
    """Return ``ax`` or create a new figure/axes if ``ax`` is ``None``."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def as_1d_float(values: Any) -> np.ndarray:
    """Coerce input to a 1-D float array."""
    arr = np.asarray(values, dtype=float).ravel()
    return arr


def check_binary_targets(y_true: np.ndarray) -> np.ndarray:
    """Validate that ``y_true`` holds two classes encoded as 0/1.

    Accepts boolean arrays and any two-value integer encoding, mapping the
    larger value to the positive class.

    Raises
    ------
    ValueError
        If ``y_true`` does not contain exactly one or two unique values.
    """
    y = np.asarray(y_true).ravel()
    unique = np.unique(y[~_isnan(y)])
    if unique.size > 2:
        raise ValueError(f"Binary targets expected; found {unique.size} unique values")
    if unique.size == 2:
        positive = unique.max()
        return (y == positive).astype(float)
    return (y == unique.max()).astype(float) if unique.size else y.astype(float)


def _isnan(y: np.ndarray) -> np.ndarray:
    try:
        return np.isnan(y.astype(float))
    except (TypeError, ValueError):
        # Object / string labels: only None and float NaN count as missing.
        return np.array(
            [v is None or (isinstance(v, float) and np.isnan(v)) for v in y.ravel()],
            dtype=bool,
        ).reshape(y.shape)


def paired_binary(
    y_true: Any, y_score: Any, *, score_name: str = "y_score"
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and align binary labels with per-sample scores.

    Both inputs are flattened to 1-D and must have the same length. Rows where
    either the label or the score is missing (NaN / None) are dropped together,
    so a missing label is never silently counted as the negative class and a
    NaN score never corrupts the threshold sweep.

    Returns
    -------
    y, score : numpy.ndarray
        0/1 float labels (larger original value = positive) and float scores.

    Raises
    ------
    ValueError
        On a length mismatch, more than two label values, or no complete rows.
    """
    y = np.asarray(y_true).ravel()
    score = as_1d_float(y_score)
    if y.size != score.size:
        raise ValueError(
            f"y_true and {score_name} must have the same length; got {y.size} and {score.size}"
        )
    keep = ~_isnan(y) & ~np.isnan(score)
    if not keep.any():
        raise ValueError(f"No rows with both a label and a finite {score_name}")
    return check_binary_targets(y[keep]), score[keep]


def binary_roc(y_true: np.ndarray, y_score: np.ndarray):
    """Compute an ROC curve in numpy.

    Returns
    -------
    fpr, tpr, thresholds : numpy.ndarray
        False-positive rate, true-positive rate, and the score thresholds, with
        a leading ``(0, 0)`` point.
    """
    y, score = paired_binary(y_true, y_score)
    order = np.argsort(-score, kind="mergesort")
    y = y[order]
    score = score[order]

    distinct = np.where(np.diff(score))[0]
    threshold_idx = np.r_[distinct, y.size - 1]

    tps = np.cumsum(y)[threshold_idx]
    fps = 1 + threshold_idx - tps

    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    thresholds = np.r_[score[0] + 1, score[threshold_idx]]

    total_pos = tps[-1]
    total_neg = fps[-1]
    if total_pos == 0 or total_neg == 0:
        raise ValueError("ROC needs both positive and negative samples")
    return fps / total_neg, tps / total_pos, thresholds


def binary_pr(y_true: np.ndarray, y_score: np.ndarray):
    """Compute a precision-recall curve in numpy.

    Returns
    -------
    precision, recall, thresholds : numpy.ndarray
    """
    y, score = paired_binary(y_true, y_score)
    order = np.argsort(-score, kind="mergesort")
    y = y[order]
    score = score[order]

    distinct = np.where(np.diff(score))[0]
    threshold_idx = np.r_[distinct, y.size - 1]

    tps = np.cumsum(y)[threshold_idx]
    fps = 1 + threshold_idx - tps
    total_pos = tps[-1]
    if total_pos == 0:
        raise ValueError("Precision-recall needs at least one positive sample")

    precision = tps / (tps + fps)
    recall = tps / total_pos
    thresholds = score[threshold_idx]

    # Prepend the (recall=0, precision=1) endpoint for a well-formed curve.
    precision = np.r_[1, precision]
    recall = np.r_[0, recall]
    return precision, recall, thresholds


def auc(x: np.ndarray, y: np.ndarray) -> float:
    """Area under a curve via the trapezoidal rule, x need not be sorted.

    The sort is stable: points that share an ``x`` (the vertical steps of an
    ROC curve) keep their input order. An unstable sort may reorder them and
    integrate the wrong ``y`` on the next segment, which skewed ROC-AUC by
    ~1e-4 on continuous scores and differed across numpy versions.
    """
    order = np.argsort(x, kind="stable")
    return float(np.trapezoid(np.asarray(y)[order], np.asarray(x)[order]))
