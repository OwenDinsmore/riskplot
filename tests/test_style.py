"""Tests for riskplot.charts.style (returns-based style analysis)."""

import math
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from riskplot.charts.style import (  # noqa: E402
    RollingStyle,
    StyleResult,
    rolling_style,
    rolling_style_plot,
    solve_style_weights,
    style_analysis,
    style_fit_plot,
    style_weights_plot,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _styles(n=120, k=4, seed=0, freq="ME"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2010-01-31", periods=n, freq=freq)
    cols = ["large value", "large growth", "small cap", "t-bills"][:k]
    if k > 4:
        cols = [f"s{i}" for i in range(k)]
    return pd.DataFrame(rng.normal(0.006, 0.04, (n, k)), index=idx, columns=cols)


def _fund(styles, w, alpha=0.0, noise=0.004, seed=1, name="fund"):
    rng = np.random.default_rng(seed)
    f = styles.to_numpy() @ np.asarray(w) + alpha
    f = f + rng.normal(0, noise, len(styles))
    return pd.Series(f, index=styles.index, name=name)


def _slsqp(y, X, long_only=True):
    Xc = X - X.mean(0)
    yc = y - y.mean()
    k = X.shape[1]

    def obj(v):
        return float(np.sum((yc - Xc @ v) ** 2))

    res = minimize(
        obj,
        np.full(k, 1 / k),
        method="SLSQP",
        bounds=[(0, None)] * k if long_only else None,
        constraints=[{"type": "eq", "fun": lambda v: v.sum() - 1}],
        options={"ftol": 1e-15, "maxiter": 1000},
    )
    return res.x, obj


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(25))
def test_long_only_matches_generic_qp(seed):
    rng = np.random.default_rng(seed)
    n, k = int(rng.integers(15, 150)), int(rng.integers(1, 9))
    X = rng.normal(0, 0.04, (n, k)) @ rng.normal(0, 1, (k, k)) * 0.5
    X += rng.normal(0, 0.01, (n, k))
    y = X @ rng.normal(0.2, 0.6, k) + rng.normal(0, 0.01, n)
    w, _ = solve_style_weights(y, X)
    ref, obj = _slsqp(y, X)
    assert w.min() >= 0
    assert w.sum() == pytest.approx(1.0, abs=1e-12)
    assert obj(w) <= obj(ref) * (1 + 1e-9) + 1e-15


def test_long_only_kkt_conditions():
    rng = np.random.default_rng(3)
    X = rng.normal(0, 0.03, (80, 6))
    y = X @ np.array([0.7, -0.4, 0.5, 0.0, 0.3, -0.1]) + rng.normal(0, 0.003, 80)
    w, _ = solve_style_weights(y, X)
    Xc, yc = X - X.mean(0), y - y.mean()
    grad = Xc.T @ (Xc @ w - yc)
    active = w > 1e-10
    nu = -grad[active].mean()
    # Equal gradient on the active set, non-negative multipliers at zero.
    assert np.allclose(grad[active] + nu, 0, atol=1e-10)
    assert (grad[~active] + nu >= -1e-10).all()
    assert (~active).sum() >= 1  # the negative true weights were clipped


def test_recovers_true_long_only_mix():
    S = _styles()
    true = np.array([0.5, 0.3, 0.2, 0.0])
    r = style_analysis(_fund(S, true, noise=0.0005), S)
    assert np.allclose(r.weights.to_numpy(), true, atol=0.01)
    assert r.r_squared > 0.99
    assert r.selection_share == pytest.approx(1 - r.r_squared)


def test_sum_to_one_allows_shorts_and_none_is_ols():
    S = _styles()
    true = np.array([1.2, -0.5, 0.3, 0.0])
    f = _fund(S, true, noise=0.0005)
    s2o = style_analysis(f, S, constraint="sum_to_one")
    assert s2o.weights.sum() == pytest.approx(1.0)
    assert np.allclose(s2o.weights, true, atol=0.02)
    lo = style_analysis(f, S)
    assert lo.weights.min() >= 0
    assert lo.r_squared < s2o.r_squared
    # Unconstrained = OLS with intercept.
    f2 = _fund(S, [0.4, 0.4, 0.1, 0.0], noise=0.004)
    X = np.column_stack([np.ones(len(S)), S.to_numpy()])
    beta = np.linalg.lstsq(X, f2.to_numpy(), rcond=None)[0]
    un = style_analysis(f2, S, constraint="none")
    assert np.allclose(un.weights.to_numpy(), beta[1:], atol=1e-8)


def test_constant_alpha_does_not_distort_weights():
    S = _styles()
    w = [0.6, 0.0, 0.4, 0.0]
    a = style_analysis(_fund(S, w, alpha=0.0), S)
    b = style_analysis(_fund(S, w, alpha=0.01), S)
    assert np.allclose(a.weights, b.weights, atol=1e-10)
    # +1%/month of alpha shows up as +12%/yr of selection return.
    assert b.selection_return - a.selection_return == pytest.approx(0.12, abs=1e-9)
    assert b.tracking_error == pytest.approx(a.tracking_error, rel=1e-9)


def test_single_style_is_fully_allocated():
    S = _styles(k=1)
    r = style_analysis(_fund(S, [0.8]), S)
    assert r.weights.iloc[0] == pytest.approx(1.0)


def test_identical_fund_and_style():
    S = _styles()
    f = S["small cap"].rename("clone")
    r = style_analysis(f, S)
    assert r.weights["small cap"] == pytest.approx(1.0, abs=1e-8)
    assert r.r_squared == pytest.approx(1.0, abs=1e-8)
    assert r.tracking_error == pytest.approx(0.0, abs=1e-8)
    assert math.isnan(r.information_ratio) or abs(r.information_ratio) < 1e6


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def test_statistics_definitions():
    S = _styles()
    f = _fund(S, [0.3, 0.3, 0.2, 0.2], alpha=0.002, noise=0.01)
    r = style_analysis(f, S)
    sel = f - S @ r.weights
    assert np.allclose(r.selection, sel)
    assert np.allclose(r.style_portfolio + r.selection, f)
    assert r.r_squared == pytest.approx(1 - sel.var() / f.var())
    assert r.selection_return == pytest.approx(sel.mean() * 12)
    assert r.tracking_error == pytest.approx(sel.std() * math.sqrt(12))
    assert r.selection_t == pytest.approx(sel.mean() / (sel.std() / math.sqrt(120)))
    assert r.information_ratio == pytest.approx(r.selection_return / r.tracking_error)
    assert r.periods_per_year == 12
    assert r.n_obs == 120


@pytest.mark.parametrize("freq,ppy", [("B", 252), ("W-FRI", 52), ("ME", 12), ("QE", 4)])
def test_periods_per_year_inferred(freq, ppy):
    S = _styles(n=60, freq=freq)
    r = style_analysis(_fund(S, [0.25] * 4), S)
    assert r.periods_per_year == ppy


def test_periods_per_year_required_without_dates():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 0.02, (50, 3))
    y = X @ [0.5, 0.5, 0] + rng.normal(0, 0.002, 50)
    with pytest.raises(ValueError, match="periods_per_year"):
        style_analysis(y, X)
    r = style_analysis(y, X, periods_per_year=12)
    assert list(r.weights.index) == ["style_0", "style_1", "style_2"]
    assert r.fund.name == "fund"


def test_bootstrap_intervals():
    S = _styles()
    f = _fund(S, [0.5, 0.3, 0.2, 0.0], noise=0.006)
    r = style_analysis(f, S, bootstrap=200, seed=7, confidence=0.9)
    ci = r.weights_ci
    assert list(ci.columns) == ["lower", "upper", "std"]
    assert (ci["lower"] <= r.weights + 1e-12).all()
    assert (ci["upper"] >= r.weights - 1e-12).all()
    assert (ci["lower"] >= 0).all()
    assert r.bootstrap_weights.shape == (200, 4)
    assert np.allclose(r.bootstrap_weights.sum(axis=1), 1.0)
    lo, hi = r.r_squared_ci
    assert 0 <= lo <= hi <= 1
    # Bootstrap spread is consistent with the estimation error.
    true = pd.Series([0.5, 0.3, 0.2, 0.0], index=S.columns)
    assert ((r.weights - true).abs() <= 4 * ci["std"] + 1e-3).all()
    # Deterministic with a seed.
    r2 = style_analysis(f, S, bootstrap=200, seed=7, confidence=0.9)
    pd.testing.assert_frame_equal(r.weights_ci, r2.weights_ci)
    # Noisier fund -> wider intervals.
    wide = style_analysis(
        _fund(S, [0.5, 0.3, 0.2, 0.0], noise=0.03), S, bootstrap=200, seed=7
    )
    assert wide.weights_ci["std"].mean() > ci["std"].mean()


def test_bootstrap_validation():
    S = _styles(n=30)
    f = _fund(S, [0.25] * 4)
    with pytest.raises(ValueError, match="block_size"):
        style_analysis(f, S, bootstrap=10, block_size=31)
    with pytest.raises(ValueError, match="bootstrap"):
        style_analysis(f, S, bootstrap=-1)
    with pytest.raises(ValueError, match="confidence"):
        style_analysis(f, S, confidence=1.0)


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------


def test_alignment_and_missing_values():
    S = _styles()
    f = _fund(S, [0.5, 0.5, 0, 0])
    f2 = f.iloc[5:].copy()
    f2.iloc[10] = np.nan
    S2 = S.copy()
    S2.iloc[20, 1] = np.inf
    r = style_analysis(f2, S2)
    assert r.n_obs == 120 - 5 - 2
    assert not r.fund.isna().any()


def test_input_errors():
    S = _styles(n=40)
    f = _fund(S, [0.25] * 4)
    with pytest.raises(ValueError, match="constraint"):
        style_analysis(f, S, constraint="short")
    with pytest.raises(ValueError, match="at least 6"):
        style_analysis(f.iloc[:5], S)
    with pytest.raises(ValueError, match="unique"):
        style_analysis(f, S.rename(columns={"t-bills": "small cap"}))
    with pytest.raises(ValueError, match="-100%"):
        style_analysis(f * 100, S)
    with pytest.raises(ValueError, match="constant"):
        style_analysis(pd.Series(0.01, index=S.index), S)
    with pytest.raises(ValueError, match="numeric"):
        style_analysis(f, S.astype(str).assign(x="a"))
    with pytest.raises(ValueError, match="positive"):
        style_analysis(f, S, periods_per_year=0)


def test_collinear_styles_warn():
    S = _styles()
    S["copy"] = S["large value"]
    f = _fund(S[["large value", "small cap"]], [0.5, 0.5])
    with pytest.warns(UserWarning, match="collinear"):
        r = style_analysis(f, S)
    assert r.weights.sum() == pytest.approx(1.0)
    # The duplicated style's total weight is still identified.
    assert r.weights["large value"] + r.weights["copy"] == pytest.approx(0.5, abs=0.02)


def test_no_warning_for_well_conditioned_styles():
    S = _styles()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        style_analysis(_fund(S, [0.25] * 4), S)


def test_summary_and_frame():
    S = _styles()
    r = style_analysis(_fund(S, [0.5, 0.3, 0.2, 0]), S, bootstrap=50)
    text = r.summary()
    assert "large value" in text and "R²" in text and "tracking error" in text
    frame = r.to_frame()
    assert list(frame.columns) == ["weight", "lower", "upper", "std"]
    assert "[" not in style_analysis(_fund(S, [0.5, 0.5, 0, 0]), S).summary()


# ---------------------------------------------------------------------------
# Rolling
# ---------------------------------------------------------------------------


def _drifting():
    S = _styles(n=150)
    n = len(S)
    t = np.linspace(0, 1, n)[:, None]
    w = (1 - t) * np.array([0.8, 0.2, 0, 0]) + t * np.array([0.1, 0.1, 0.8, 0])
    rng = np.random.default_rng(5)
    f = (S.to_numpy() * w).sum(1) + rng.normal(0, 0.002, n)
    return pd.Series(f, index=S.index, name="drifter"), S


def test_rolling_tracks_style_drift():
    f, S = _drifting()
    rs = rolling_style(f, S, window=36)
    assert isinstance(rs, RollingStyle)
    assert len(rs.weights) == 150 - 36 + 1
    assert rs.weights.index[0] == S.index[35]
    assert rs.weights.index[-1] == S.index[-1]
    assert np.allclose(rs.weights.sum(axis=1), 1.0)
    assert rs.weights["large value"].iloc[0] > 0.6
    assert rs.weights["small cap"].iloc[-1] > 0.6
    assert (rs.r_squared > 0.9).all()
    assert (rs.turnover >= 0).all() and len(rs.turnover) == len(rs.weights) - 1


def test_rolling_window_matches_single_fit():
    f, S = _drifting()
    rs = rolling_style(f, S, window=48, step=12)
    end = 48 + 12  # second window covers rows 12..59
    single = style_analysis(f.iloc[12:end], S.iloc[12:end])
    assert np.allclose(rs.weights.iloc[1], single.weights, atol=1e-10)
    assert rs.r_squared.iloc[1] == pytest.approx(single.r_squared)
    assert rs.tracking_error.iloc[1] == pytest.approx(single.tracking_error)


def test_rolling_out_of_sample_has_no_lookahead():
    f, S = _drifting()
    rs = rolling_style(f, S, window=36, step=6)
    oos = rs.oos_selection
    assert oos.index[0] == S.index[36]
    assert oos.notna().all() and len(oos) == 150 - 36
    # Period 40 uses the mix from the window ending at row 35 (rows 0..35).
    w = solve_style_weights(f.iloc[:36].to_numpy(), S.iloc[:36].to_numpy())[0]
    expected = f.iloc[40] - S.iloc[40].to_numpy() @ w
    assert oos.iloc[4] == pytest.approx(expected)
    # Changing a future return never changes earlier OOS values.
    f2 = f.copy()
    f2.iloc[100] += 0.05
    oos2 = rolling_style(f2, S, window=36, step=6).oos_selection
    pd.testing.assert_series_equal(oos.iloc[: 100 - 36], oos2.iloc[: 100 - 36])
    summ = rs.oos_summary()
    assert summ["n"] == len(oos)
    assert summ["mean"] == pytest.approx(oos.mean() * 12)


def test_rolling_detects_out_of_sample_skill():
    S = _styles(n=200)
    f = _fund(S, [0.4, 0.4, 0.2, 0], alpha=0.004, noise=0.004)
    rs = rolling_style(f, S, window=36)
    assert rs.oos_summary()["t"] > 3


def test_rolling_validation():
    f, S = _drifting()
    with pytest.raises(ValueError, match="longer than the data"):
        rolling_style(f, S, window=151)
    with pytest.raises(ValueError, match="per window"):
        rolling_style(f, S, window=4)
    with pytest.raises(ValueError, match="step"):
        rolling_style(f, S, window=36, step=0)
    with pytest.raises(ValueError, match="constraint"):
        rolling_style(f, S, window=36, constraint="x")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def test_style_weights_plot():
    S = _styles()
    r = style_analysis(_fund(S, [0.5, 0.3, 0.2, 0]), S, bootstrap=50)
    fig, ax = style_weights_plot(r)
    assert len(ax.patches) == 4
    # First style drawn at the top.
    pos = {t.get_text(): y for t, y in zip(ax.get_yticklabels(), ax.get_yticks())}
    assert pos["large value"] > pos["large growth"] > pos["small cap"] > pos["t-bills"]
    assert any("R²" in t.get_text() for t in ax.texts)
    assert any("bootstrap" in t.get_text() for t in ax.texts)
    # Existing axes, no bootstrap, shorts.
    _, ax0 = plt.subplots()
    r2 = style_analysis(_fund(S, [1.2, -0.4, 0.2, 0]), S, constraint="sum_to_one")
    fig2, ax2 = style_weights_plot(r2, ax=ax0, title="t")
    assert ax2 is ax0 and ax2.get_title() == "t"
    assert ax2.get_xlim()[0] < 0
    with pytest.raises(TypeError):
        style_weights_plot({"a": 1})


def test_rolling_style_plot_stacked_and_lines():
    f, S = _drifting()
    rs = rolling_style(f, S, window=36)
    fig, (ax, ax2) = rolling_style_plot(rs)
    assert len(ax.collections) == 4  # one stacked band per style
    assert ax2.get_ylim() == (0, 1)
    rs2 = rolling_style(f, S, window=36, constraint="sum_to_one")
    if (rs2.weights < 0).any().any():
        _, (axl, _) = rolling_style_plot(rs2)
        assert len(axl.lines) >= 4
    with pytest.raises(TypeError):
        rolling_style_plot(rs.weights)


def test_style_fit_plot():
    S = _styles()
    r = style_analysis(_fund(S, [0.5, 0.3, 0.2, 0], alpha=0.002), S)
    fig, (ax, ax2) = style_fit_plot(r)
    assert len(ax.lines) == 2
    growth = ax.lines[0].get_ydata()
    assert growth[-1] == pytest.approx(float((1 + r.fund).prod()))
    sel = ax2.lines[0].get_ydata()
    assert sel[-1] == pytest.approx(float((1 + r.selection).prod() - 1))
    with pytest.raises(TypeError):
        style_fit_plot(None)


def test_result_types():
    S = _styles()
    assert isinstance(style_analysis(_fund(S, [0.25] * 4), S), StyleResult)
