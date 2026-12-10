"""Classification diagnostic plots.

Framework-agnostic classifier evaluation plots.  Inputs are arrays of labels
and scores -- never model objects.  Metrics are computed in numpy, so the core
install needs no scikit-learn.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ._common import (
    auc,
    binary_pr,
    binary_roc,
    ensure_ax,
    paired_binary,
)

__all__ = [
    "roc_curve",
    "pr_curve",
    "confusion_matrix",
    "calibration_plot",
    "threshold_analysis",
]


def roc_curve(y_true: np.ndarray, y_score: np.ndarray, *, ax: Any = None):
    """Plot a receiver-operating-characteristic curve.

    Parameters
    ----------
    y_true : array-like
        Binary ground-truth labels.
    y_score : array-like
        Predicted scores or probabilities for the positive class.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes
        The axes, with ``roc_auc`` set as an attribute for convenience.
    """
    fpr, tpr, _ = binary_roc(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    ax = ensure_ax(ax)
    ax.plot(fpr, tpr, lw=2, label=f"ROC (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="0.6", lw=1, label="chance")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve")
    ax.legend(loc="lower right", frameon=False)
    ax.roc_auc = roc_auc
    return ax


def pr_curve(y_true: np.ndarray, y_score: np.ndarray, *, ax: Any = None):
    """Plot a precision-recall curve.

    Parameters
    ----------
    y_true : array-like
        Binary ground-truth labels.
    y_score : array-like
        Predicted scores or probabilities for the positive class.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes
        The axes, with ``average_precision`` set as an attribute.
    """
    precision, recall, _ = binary_pr(y_true, y_score)
    # Average precision as the step-wise area under the PR curve.
    ap = float(np.sum(np.diff(recall) * precision[1:]))
    # Prevalence over the same complete rows the curve was computed on.
    baseline = float(paired_binary(y_true, y_score)[0].mean())

    ax = ensure_ax(ax)
    ax.plot(recall, precision, lw=2, label=f"PR (AP = {ap:.3f})")
    ax.axhline(baseline, ls="--", color="0.6", lw=1, label=f"baseline = {baseline:.3f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curve")
    ax.legend(loc="lower left", frameon=False)
    ax.average_precision = ap
    return ax


def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    normalize: str | None = None,
    labels: Sequence[Any] | None = None,
    ax: Any = None,
):
    """Plot a confusion-matrix heatmap.

    Parameters
    ----------
    y_true : array-like
        Ground-truth labels.
    y_pred : array-like
        Predicted labels.
    normalize : {"true", "pred", "all"}, optional
        Normalise counts over rows (``"true"``), columns (``"pred"``) or the
        whole matrix (``"all"``) before plotting.
    labels : sequence, optional
        Ordered class labels. Defaults to the sorted unique labels present.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes
        The axes, with ``confusion`` (the raw count matrix) set as an attribute.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    labels = list(labels)
    index = {label: i for i, label in enumerate(labels)}
    n = len(labels)

    counts = np.zeros((n, n), dtype=float)
    for actual, predicted in zip(y_true, y_pred):
        if actual in index and predicted in index:
            counts[index[actual], index[predicted]] += 1

    matrix = _normalize_confusion(counts, normalize)

    ax = ensure_ax(ax, figsize=(5.5, 5.0))
    image = ax.imshow(matrix, cmap="Blues", vmin=0)
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    fmt = ".2f" if normalize else ".0f"
    threshold = matrix.max() / 2.0 if matrix.size else 0
    for i in range(n):
        for j in range(n):
            ax.text(
                j,
                i,
                format(matrix[i, j], fmt),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > threshold else "black",
                fontsize=9,
            )
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion matrix")
    ax.confusion = counts
    return ax


def calibration_plot(
    y_true: np.ndarray, y_prob: np.ndarray, *, n_bins: int = 10, ax: Any = None
):
    """Plot a reliability / calibration curve.

    Parameters
    ----------
    y_true : array-like
        Binary ground-truth labels.
    y_prob : array-like
        Predicted probabilities for the positive class, in ``[0, 1]``.
    n_bins : int, default 10
        Number of equal-width probability bins.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes
        The axes, with ``calibration`` set to a dict of per-bin arrays
        (``mean_predicted``, ``fraction_positive``, ``count``) for the
        non-empty bins.

    Raises
    ------
    ValueError
        If ``n_bins < 1``, the lengths differ, or a probability lies outside
        ``[0, 1]`` (beyond float rounding).
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1; got {n_bins}")
    y, prob = paired_binary(y_true, y_prob, score_name="y_prob")
    if prob.min() < -1e-9 or prob.max() > 1 + 1e-9:
        raise ValueError(
            "calibration_plot expects probabilities in [0, 1]; got values in "
            f"[{prob.min():.4g}, {prob.max():.4g}]. Pass predict_proba output, not "
            "raw scores or logits."
        )
    prob = np.clip(prob, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(prob, edges[1:-1]), 0, n_bins - 1)

    mean_pred = []
    frac_pos = []
    counts = []
    for b in range(n_bins):
        mask = bin_ids == b
        if mask.any():
            mean_pred.append(prob[mask].mean())
            frac_pos.append(y[mask].mean())
            counts.append(int(mask.sum()))

    ax = ensure_ax(ax)
    ax.plot([0, 1], [0, 1], ls="--", color="0.6", lw=1, label="perfectly calibrated")
    ax.plot(mean_pred, frac_pos, marker="o", lw=2, label="model")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Calibration")
    ax.legend(loc="upper left", frameon=False)
    ax.calibration = {
        "mean_predicted": np.asarray(mean_pred),
        "fraction_positive": np.asarray(frac_pos),
        "count": np.asarray(counts),
    }
    return ax


def threshold_analysis(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    metrics: Sequence[str] = ("precision", "recall", "f1"),
    n_thresholds: int = 100,
    ax: Any = None,
):
    """Plot classification metrics as a function of the decision threshold.

    Parameters
    ----------
    y_true : array-like
        Binary ground-truth labels.
    y_score : array-like
        Predicted scores or probabilities for the positive class.
    metrics : sequence of str, default ("precision", "recall", "f1")
        Any of ``"precision"``, ``"recall"``, ``"f1"``, ``"accuracy"``.
    n_thresholds : int, default 100
        Number of thresholds sampled across the score range.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.

    Returns
    -------
    matplotlib.axes.Axes
    """
    y, score = paired_binary(y_true, y_score)
    thresholds = np.linspace(score.min(), score.max(), n_thresholds)

    curves: dict[str, list[float]] = {m: [] for m in metrics}
    positives = y.sum()
    for t in thresholds:
        predicted = (score >= t).astype(float)
        tp = float(((predicted == 1) & (y == 1)).sum())
        fp = float(((predicted == 1) & (y == 0)).sum())
        tn = float(((predicted == 0) & (y == 0)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / positives if positives else 0.0
        for m in metrics:
            if m == "precision":
                curves[m].append(precision)
            elif m == "recall":
                curves[m].append(recall)
            elif m == "f1":
                denom = precision + recall
                curves[m].append(2 * precision * recall / denom if denom else 0.0)
            elif m == "accuracy":
                curves[m].append((tp + tn) / y.size)
            else:
                raise ValueError(f"Unknown metric {m!r}")

    ax = ensure_ax(ax, figsize=(7.0, 4.5))
    for m in metrics:
        ax.plot(thresholds, curves[m], lw=2, label=m)
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.02)
    ax.set_title("Threshold analysis")
    ax.legend(loc="best", frameon=False)
    return ax


def _normalize_confusion(counts: np.ndarray, normalize: str | None) -> np.ndarray:
    if normalize is None:
        return counts
    with np.errstate(all="ignore"):
        if normalize == "true":
            result = counts / counts.sum(axis=1, keepdims=True)
        elif normalize == "pred":
            result = counts / counts.sum(axis=0, keepdims=True)
        elif normalize == "all":
            result = counts / counts.sum()
        else:
            raise ValueError(
                f"normalize must be 'true', 'pred', 'all' or None; got {normalize!r}"
            )
    return np.nan_to_num(result)
