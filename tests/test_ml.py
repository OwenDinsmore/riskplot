"""Tests for the riskplot.ml diagnostic plots (Phase 2)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from riskplot import ml


@pytest.fixture
def binary_scores():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    score = 0.35 * y + rng.random(400)
    return y, score


@pytest.fixture
def regression_pair():
    rng = np.random.default_rng(1)
    true = rng.normal(0, 1, 300)
    pred = true + rng.normal(0, 0.3, 300)
    return true, pred


# -- classification ---------------------------------------------------------


def test_roc_auc_matches_reference(binary_scores):
    y, score = binary_scores
    ax = ml.roc_curve(y, score)
    # Reference AUC via the Mann-Whitney U relation.
    pos = score[y == 1]
    neg = score[y == 0]
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (
        pos[:, None] == neg[None, :]
    ).sum()
    expected = wins / (pos.size * neg.size)
    # The trapezoidal AUC equals the Mann-Whitney statistic mathematically;
    # allow slack for cross-platform / numpy-version floating-point differences.
    assert ax.roc_auc == pytest.approx(expected, abs=3e-3)
    assert 0.0 <= ax.roc_auc <= 1.0
    plt.close(ax.get_figure())


def test_roc_requires_both_classes():
    with pytest.raises(ValueError):
        ml.roc_curve(np.ones(10), np.linspace(0, 1, 10))


def test_pr_curve_average_precision_in_range(binary_scores):
    y, score = binary_scores
    ax = ml.pr_curve(y, score)
    assert 0.0 <= ax.average_precision <= 1.0
    assert ax.average_precision > y.mean()  # better than the baseline
    plt.close(ax.get_figure())


def test_confusion_matrix_counts(binary_scores):
    y, score = binary_scores
    pred = (score >= 0.5).astype(int)
    ax = ml.confusion_matrix(y, pred)
    assert ax.confusion.sum() == y.size
    # Diagonal equals correct predictions.
    assert ax.confusion[0, 0] == int(((y == 0) & (pred == 0)).sum())
    plt.close(ax.get_figure())


@pytest.mark.parametrize("normalize", [None, "true", "pred", "all"])
def test_confusion_matrix_normalize(binary_scores, normalize):
    y, score = binary_scores
    pred = (score >= 0.5).astype(int)
    ax = ml.confusion_matrix(y, pred, normalize=normalize)
    assert ax.images  # heatmap drawn
    plt.close(ax.get_figure())


def test_calibration_plot_runs(binary_scores):
    y, score = binary_scores
    ax = ml.calibration_plot(y, np.clip(score, 0, 1), n_bins=8)
    assert len(ax.lines) >= 2
    plt.close(ax.get_figure())


def test_threshold_analysis_metrics(binary_scores):
    y, score = binary_scores
    ax = ml.threshold_analysis(
        y, score, metrics=("precision", "recall", "f1", "accuracy")
    )
    assert len(ax.lines) == 4
    plt.close(ax.get_figure())


def test_threshold_analysis_unknown_metric(binary_scores):
    y, score = binary_scores
    with pytest.raises(ValueError):
        ml.threshold_analysis(y, score, metrics=("bogus",))


# -- regression -------------------------------------------------------------


def test_residual_plot_runs(regression_pair):
    true, pred = regression_pair
    ax = ml.residual_plot(true, pred)
    assert ax.collections  # scatter drawn
    plt.close(ax.get_figure())


def test_pred_vs_actual_r_squared(regression_pair):
    true, pred = regression_pair
    ax = ml.pred_vs_actual(true, pred)
    ss_res = np.sum((true - pred) ** 2)
    ss_tot = np.sum((true - true.mean()) ** 2)
    assert ax.r_squared == pytest.approx(1 - ss_res / ss_tot, abs=1e-9)
    plt.close(ax.get_figure())


def test_qq_residuals_runs(regression_pair):
    true, pred = regression_pair
    ax = ml.qq_residuals(true, pred)
    assert ax.collections
    plt.close(ax.get_figure())


# -- importance -------------------------------------------------------------


def test_feature_importance_top_n():
    values = np.array([0.1, 0.5, 0.2, 0.05, 0.4])
    names = ["a", "b", "c", "d", "e"]
    ax = ml.feature_importance(values, names, top_n=3)
    assert len(ax.get_yticklabels()) == 3
    # Most important feature is at the top of the horizontal bar chart.
    assert ax.get_yticklabels()[-1].get_text() == "b"
    plt.close(ax.get_figure())


def test_feature_importance_length_mismatch():
    with pytest.raises(ValueError):
        ml.feature_importance([0.1, 0.2], ["only-one"])


def test_permutation_importance_from_mapping():
    result = {
        "importances_mean": np.array([0.3, 0.1, 0.2]),
        "importances_std": np.array([0.02, 0.01, 0.03]),
    }
    ax = ml.permutation_importance_plot(result, ["x", "y", "z"], top_n=2)
    assert len(ax.get_yticklabels()) == 2
    plt.close(ax.get_figure())


def test_permutation_importance_from_object():
    class Result:
        importances_mean = np.array([0.4, 0.2])
        importances_std = np.array([0.01, 0.02])

    ax = ml.permutation_importance_plot(Result(), ["p", "q"])
    assert ax.patches
    plt.close(ax.get_figure())


# -- learning ---------------------------------------------------------------


def test_learning_curve_bands():
    sizes = np.array([10, 50, 100, 200])
    train = np.random.default_rng(2).random((4, 5)) * 0.1 + 0.9
    val = np.random.default_rng(3).random((4, 5)) * 0.2 + 0.7
    ax = ml.learning_curve(sizes, train, val)
    assert len(ax.lines) >= 2
    assert ax.collections  # fill_between bands
    plt.close(ax.get_figure())


def test_validation_curve_1d_scores():
    params = np.array([0.01, 0.1, 1.0, 10.0])
    train = np.array([0.8, 0.85, 0.9, 0.88])
    val = np.array([0.7, 0.78, 0.82, 0.8])
    ax = ml.validation_curve(params, train, val)
    assert len(ax.lines) >= 2
    plt.close(ax.get_figure())
