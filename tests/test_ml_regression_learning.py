"""Input handling for riskplot.ml regression and learning-curve plots."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from riskplot import ml


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def pair():
    rng = np.random.default_rng(7)
    true = rng.normal(0, 1, 200)
    pred = true + rng.normal(0, 0.4, 200)
    return true, pred


# -- regression: length / finiteness -----------------------------------------


@pytest.mark.parametrize("fn", [ml.residual_plot, ml.pred_vs_actual, ml.qq_residuals])
def test_length_mismatch_raises(fn):
    with pytest.raises(ValueError, match="same length"):
        fn([1.0, 2.0, 3.0], [1.0, 2.0])


@pytest.mark.parametrize("fn", [ml.residual_plot, ml.pred_vs_actual, ml.qq_residuals])
def test_all_nan_raises(fn):
    with pytest.raises(ValueError, match="finite"):
        fn([np.nan, np.nan], [1.0, 2.0])


def test_pred_vs_actual_drops_nonfinite_pairs(pair):
    true, pred = pair
    dirty_true = np.r_[true, np.nan, 1.0, np.inf]
    dirty_pred = np.r_[pred, 0.0, np.nan, 2.0]
    clean = ml.pred_vs_actual(true, pred)
    dirty = ml.pred_vs_actual(dirty_true, dirty_pred)
    assert dirty.r_squared == pytest.approx(clean.r_squared)
    lo, hi = dirty.get_xlim()
    assert np.isfinite(lo) and np.isfinite(hi)
    assert dirty.collections[0].get_offsets().shape[0] == true.size


def test_residual_plot_drops_nonfinite_pairs(pair):
    true, pred = pair
    ax = ml.residual_plot(np.r_[true, np.nan], np.r_[pred, 1.0])
    offsets = ax.collections[0].get_offsets()
    assert offsets.shape[0] == true.size
    assert np.isfinite(np.asarray(offsets)).all()


def test_qq_residuals_ignores_nan(pair):
    true, pred = pair
    ax = ml.qq_residuals(np.r_[true, np.nan], np.r_[pred, 0.5])
    offsets = np.asarray(ax.collections[0].get_offsets())
    assert offsets.shape[0] == true.size
    assert np.isfinite(offsets).all()


def test_qq_residuals_needs_two_points():
    with pytest.raises(ValueError, match="at least 2"):
        ml.qq_residuals([1.0], [0.5])


def test_pandas_series_inputs(pair):
    pd = pytest.importorskip("pandas")
    true, pred = pair
    ax = ml.pred_vs_actual(pd.Series(true), pd.Series(pred))
    assert 0.0 < ax.r_squared < 1.0


# -- regression: metrics -----------------------------------------------------


def test_pred_vs_actual_rmse_mae(pair):
    true, pred = pair
    ax = ml.pred_vs_actual(true, pred)
    err = true - pred
    assert ax.rmse == pytest.approx(np.sqrt(np.mean(err**2)))
    assert ax.mae == pytest.approx(np.mean(np.abs(err)))
    assert ax.r_squared == pytest.approx(
        1 - np.sum(err**2) / np.sum((true - true.mean()) ** 2)
    )


def test_r_squared_constant_target_perfect_prediction():
    ax = ml.pred_vs_actual([3.0, 3.0, 3.0], [3.0, 3.0, 3.0])
    assert ax.r_squared == 1.0
    assert ax.rmse == 0.0


def test_r_squared_constant_target_imperfect_prediction():
    ax = ml.pred_vs_actual([3.0, 3.0, 3.0], [2.0, 3.0, 4.0])
    assert ax.r_squared == 0.0


def test_r_squared_matches_sklearn(pair):
    metrics = pytest.importorskip("sklearn.metrics")
    true, pred = pair
    ax = ml.pred_vs_actual(true, pred)
    assert ax.r_squared == pytest.approx(metrics.r2_score(true, pred), abs=1e-12)


# -- learning curves: shapes -------------------------------------------------


@pytest.mark.parametrize("fn", [ml.learning_curve, ml.validation_curve])
def test_transposed_scores_raise_with_hint(fn):
    x = np.array([1.0, 2.0, 3.0, 4.0])
    good = np.full((4, 5), 0.8)
    with pytest.raises(ValueError, match="transposed"):
        fn(x, good.T, good)
    with pytest.raises(ValueError, match="val_scores"):
        fn(x, good, good.T)


def test_row_count_mismatch_raises():
    with pytest.raises(ValueError, match="3 rows but there are 4"):
        ml.learning_curve([1, 2, 3, 4], np.ones((3, 2)), np.ones((4, 2)))


def test_3d_scores_raise():
    with pytest.raises(ValueError, match="1-D or 2-D"):
        ml.learning_curve([1, 2], np.ones((2, 2, 2)), np.ones((2, 2)))


# -- learning curves: NaN folds ----------------------------------------------


def test_nan_fold_is_ignored_not_propagated():
    x = np.array([10, 20, 30])
    train = np.array([[0.9, 0.92, 0.94], [0.95, np.nan, 0.97], [0.98, 0.99, 1.0]])
    val = np.array([[0.7, 0.72, 0.74], [0.8, 0.82, np.nan], [0.85, 0.86, 0.87]])
    ax = ml.learning_curve(x, train, val)
    train_line, val_line = ax.lines[0], ax.lines[1]
    np.testing.assert_allclose(
        train_line.get_ydata(), np.nanmean(train, axis=1), rtol=1e-12
    )
    np.testing.assert_allclose(val_line.get_ydata(), np.nanmean(val, axis=1))
    assert np.isfinite(train_line.get_ydata()).all()


def test_band_matches_population_std():
    x = np.array([1, 2])
    train = np.array([[0.5, 0.7, np.nan], [0.6, 0.8, 1.0]])
    val = np.array([[0.4, 0.5, 0.6], [0.5, 0.6, 0.7]])
    ax = ml.learning_curve(x, train, val, log_x=False)
    band = ax.collections[0]
    verts = band.get_paths()[0].vertices
    expected_std = np.nanstd(train, axis=1)
    expected_mean = np.nanmean(train, axis=1)
    ys = verts[:, 1]
    for m, s in zip(expected_mean, expected_std):
        assert np.isclose(ys, m + s).any()
        assert np.isclose(ys, m - s).any()


def test_all_nan_point_leaves_gap_without_warning():
    x = np.array([1, 2, 3])
    train = np.array([[0.9, 0.9], [np.nan, np.nan], [0.95, 0.97]])
    val = np.full((3, 2), 0.8)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        ax = ml.learning_curve(x, train, val)
    y = ax.lines[0].get_ydata()
    assert np.isnan(y[1]) and np.isfinite(y[[0, 2]]).all()


# -- learning curves: log x ---------------------------------------------------


def test_validation_curve_auto_log_for_logspace():
    params = np.logspace(-3, 2, 6)
    scores = np.linspace(0.6, 0.9, 6)
    ax = ml.validation_curve(params, scores, scores)
    assert ax.get_xscale() == "log"


def test_validation_curve_linear_for_narrow_range():
    params = np.array([1.0, 2.0, 3.0, 4.0])
    scores = np.linspace(0.6, 0.9, 4)
    ax = ml.validation_curve(params, scores, scores)
    assert ax.get_xscale() == "linear"


def test_auto_log_skipped_with_nonpositive_values():
    params = np.array([0.0, 0.1, 10.0, 100.0])
    scores = np.linspace(0.6, 0.9, 4)
    ax = ml.validation_curve(params, scores, scores)
    assert ax.get_xscale() == "linear"


def test_log_x_override():
    sizes = np.array([10, 20, 40])
    scores = np.full((3, 2), 0.8)
    assert ml.learning_curve(sizes, scores, scores, log_x=True).get_xscale() == "log"
    wide = np.logspace(-3, 2, 3)
    assert (
        ml.validation_curve(wide, scores, scores, log_x=False).get_xscale() == "linear"
    )


def test_log_x_true_rejects_nonpositive():
    scores = np.full((3, 2), 0.8)
    with pytest.raises(ValueError, match="positive"):
        ml.validation_curve([0.0, 1.0, 2.0], scores, scores, log_x=True)
