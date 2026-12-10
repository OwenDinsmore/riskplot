"""Input validation and exactness for the riskplot.ml classification plots."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from riskplot import ml
from riskplot.ml._common import auc, paired_binary


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _mann_whitney_auc(y, score):
    pos, neg = score[y == 1], score[y == 0]
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (
        pos[:, None] == neg[None, :]
    ).sum()
    return wins / (pos.size * neg.size)


@pytest.mark.parametrize("seed", range(10))
def test_roc_auc_exact_on_continuous_scores(seed):
    rng = np.random.default_rng(seed)
    score = rng.random(500)
    y = (rng.random(500) < 0.3 + 0.4 * score).astype(int)
    assert ml.roc_curve(y, score).roc_auc == pytest.approx(
        _mann_whitney_auc(y, score), abs=1e-12
    )


def test_roc_auc_exact_with_tied_scores():
    rng = np.random.default_rng(3)
    score = rng.integers(0, 5, 400) / 4
    y = (rng.random(400) < 0.2 + 0.5 * score).astype(int)
    assert ml.roc_curve(y, score).roc_auc == pytest.approx(
        _mann_whitney_auc(y, score), abs=1e-12
    )


def test_auc_keeps_order_of_tied_x():
    # A vertical step at x=0.5: the area depends on integrating from the top of
    # the step (y=1.0) to x=1, not from an arbitrary point inside it.
    x = np.array([0.0, 0.5, 0.5, 0.5, 1.0])
    y = np.array([0.0, 0.0, 0.4, 1.0, 1.0])
    assert auc(x, y) == pytest.approx(0.5)


def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="same length"):
        ml.roc_curve([0, 1, 0, 1], [0.1, 0.9, 0.3])
    with pytest.raises(ValueError, match="same length"):
        ml.calibration_plot([0, 1, 0], [0.2, 0.8])


def test_missing_labels_are_dropped_not_negatives():
    y = np.array([0, 1, np.nan, 1, 0, np.nan])
    score = np.array([0.1, 0.9, 0.95, 0.8, 0.2, 0.99])
    ref = ml.roc_curve(y[~np.isnan(y)], score[~np.isnan(y)]).roc_auc
    assert ml.roc_curve(y, score).roc_auc == ref == 1.0
    # pr baseline is the prevalence over complete rows only (2 of 4)
    assert ml.pr_curve(y, score).get_lines()[1].get_ydata()[0] == pytest.approx(0.5)


def test_none_labels_in_object_array_are_dropped():
    y = np.array(["neg", "pos", None, "pos", "neg"], dtype=object)
    labels, score = paired_binary(y, [0.1, 0.9, 0.5, 0.7, 0.3])
    assert labels.tolist() == [0.0, 1.0, 1.0, 0.0]
    assert score.tolist() == [0.1, 0.9, 0.7, 0.3]


def test_nan_scores_are_dropped():
    y = np.array([0, 1, 1, 0, 1, 0])
    score = np.array([0.1, 0.8, np.nan, 0.3, 0.7, np.nan])
    keep = ~np.isnan(score)
    assert ml.roc_curve(y, score).roc_auc == ml.roc_curve(y[keep], score[keep]).roc_auc
    assert ml.pr_curve(y, score).average_precision == pytest.approx(1.0)
    ml.threshold_analysis(y, score)  # no NaN in the threshold range


def test_all_missing_raises():
    with pytest.raises(ValueError, match="No rows"):
        paired_binary([np.nan, np.nan], [0.1, 0.2])


def test_calibration_exposes_bins():
    rng = np.random.default_rng(0)
    prob = rng.random(1000)
    y = (rng.random(1000) < prob).astype(int)
    cal = ml.calibration_plot(y, prob, n_bins=5).calibration
    assert cal["count"].sum() == 1000 and len(cal["count"]) == 5
    assert np.all(np.diff(cal["mean_predicted"]) > 0)
    assert np.allclose(cal["fraction_positive"], cal["mean_predicted"], atol=0.08)


def test_calibration_rejects_non_probabilities():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        ml.calibration_plot([0, 1, 1, 0], [-2.0, 1.5, 3.0, -0.5])
    with pytest.raises(ValueError, match="n_bins"):
        ml.calibration_plot([0, 1], [0.2, 0.8], n_bins=0)


def test_calibration_tolerates_float_rounding_and_nan():
    cal = ml.calibration_plot(
        [0, 1, 1, 0, 1], [0.0, 1.0 + 1e-12, 0.9, -1e-12, np.nan], n_bins=2
    ).calibration
    assert cal["count"].sum() == 4
