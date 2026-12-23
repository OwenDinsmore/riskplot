"""Tests for riskplot.charts.blacklitterman."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from riskplot.charts import blacklitterman as blm  # noqa: E402
from riskplot.charts.blacklitterman import (  # noqa: E402
    BlackLittermanResult,
    bl_returns_plot,
    bl_view_contribution_plot,
    bl_views_plot,
    bl_weights_plot,
    black_litterman,
    black_litterman_dashboard,
    implied_returns,
    implied_risk_aversion,
)

NAMES = ["US", "EU", "JP", "EM", "UK"]


@pytest.fixture
def market():
    vols = np.array([0.16, 0.18, 0.17, 0.24, 0.17])
    corr = np.array(
        [
            [1.0, 0.75, 0.55, 0.65, 0.70],
            [0.75, 1.0, 0.55, 0.65, 0.80],
            [0.55, 0.55, 1.0, 0.55, 0.50],
            [0.65, 0.65, 0.55, 1.0, 0.60],
            [0.70, 0.80, 0.50, 0.60, 1.0],
        ]
    )
    cov = pd.DataFrame(np.outer(vols, vols) * corr, index=NAMES, columns=NAMES)
    caps = pd.Series([45.0, 15.0, 7.0, 12.0, 4.0], index=NAMES)
    return cov, caps


def _views():
    return [
        {"assets": "JP", "return": 0.08, "confidence": 0.5},
        {"assets": {"EM": 1, "EU": -1}, "return": 0.03, "confidence": 0.25},
    ]


# ---------------------------------------------------------------------------
# prior
# ---------------------------------------------------------------------------


def test_implied_returns_reverse_optimisation(market):
    cov, caps = market
    pi = implied_returns(cov, caps, delta=3.0)
    w = caps / caps.sum()
    np.testing.assert_allclose(pi.to_numpy(), 3.0 * cov.to_numpy() @ w.to_numpy())
    # mean-variance optimum on Pi with the same delta is the market portfolio
    w_opt = np.linalg.solve(3.0 * cov.to_numpy(), pi.to_numpy())
    np.testing.assert_allclose(w_opt, w.to_numpy(), atol=1e-12)


def test_implied_risk_aversion_sharpe_and_excess(market):
    cov, caps = market
    w = (caps / caps.sum()).to_numpy()
    var = w @ cov.to_numpy() @ w
    d1 = implied_risk_aversion(cov, caps, sharpe=0.4)
    assert d1 == pytest.approx(0.4 / np.sqrt(var))
    d2 = implied_risk_aversion(cov, caps, market_excess_return=0.06)
    assert d2 == pytest.approx(0.06 / var)
    # the implied market excess return equals the input
    pi = implied_returns(cov, caps, delta=d2)
    assert float(pi.to_numpy() @ w) == pytest.approx(0.06)
    # and the market Sharpe at d1 equals the input
    pi1 = implied_returns(cov, caps, delta=d1)
    assert float(pi1.to_numpy() @ w) / np.sqrt(var) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        implied_risk_aversion(cov, caps)
    with pytest.raises(ValueError):
        implied_risk_aversion(cov, caps, sharpe=0.4, market_excess_return=0.05)
    with pytest.raises(ValueError):
        implied_risk_aversion(cov, caps, sharpe=-1)


def test_delta_from_sharpe_in_black_litterman(market):
    cov, caps = market
    r = black_litterman(cov, caps, sharpe=0.5)
    assert r.delta == pytest.approx(implied_risk_aversion(cov, caps, sharpe=0.5))
    with pytest.raises(ValueError):
        black_litterman(cov, caps, delta=2.0, sharpe=0.5)


# ---------------------------------------------------------------------------
# no views
# ---------------------------------------------------------------------------


def test_no_views_returns_prior_and_market_weights(market):
    cov, caps = market
    r = black_litterman(cov, caps, delta=2.5, tau=0.05)
    assert isinstance(r, BlackLittermanResult)
    assert r.n_views == 0
    np.testing.assert_allclose(r.posterior, r.prior)
    np.testing.assert_allclose(r.mean_cov, 0.05 * cov.to_numpy())
    np.testing.assert_allclose(r.posterior_cov, 1.05 * cov.to_numpy())
    np.testing.assert_allclose(r.weights, caps / caps.sum(), atol=1e-12)
    assert np.isnan(r.formula_agreement)


def test_no_views_posterior_cov_weights_shrink_by_one_plus_tau(market):
    cov, caps = market
    r = black_litterman(cov, caps, tau=0.1, weights_cov="posterior")
    np.testing.assert_allclose(r.weights, (caps / caps.sum()) / 1.1, atol=1e-12)
    np.testing.assert_allclose(r.base_weights, r.weights, atol=1e-12)


# ---------------------------------------------------------------------------
# posterior
# ---------------------------------------------------------------------------


def _theil_mixed_estimate(pi, S, tau, P, Q, Om):
    """Independent check: GLS on the stacked system [I; P] mu = [Pi; Q]."""
    n = len(pi)
    X = np.vstack([np.eye(n), P])
    y = np.concatenate([pi, Q])
    V = np.zeros((n + len(Q), n + len(Q)))
    V[:n, :n] = tau * S
    V[n:, n:] = Om
    Vi = np.linalg.inv(V)
    cov_b = np.linalg.inv(X.T @ Vi @ X)
    return cov_b @ X.T @ Vi @ y, cov_b


@pytest.mark.parametrize("omega", ["he_litterman", "idzorek", "explicit"])
def test_posterior_matches_mixed_estimation(market, omega):
    cov, caps = market
    views = _views()
    kwargs = {}
    if omega == "he_litterman":
        views = [{k: v for k, v in d.items() if k != "confidence"} for d in views]
    elif omega == "explicit":
        views = [{k: v for k, v in d.items() if k != "confidence"} for d in views]
        kwargs["omega"] = np.array([[0.002, 0.0005], [0.0005, 0.003]])
    r = black_litterman(cov, caps, views, tau=0.05, **kwargs)
    mu, M = _theil_mixed_estimate(
        r.prior.to_numpy(),
        cov.to_numpy(),
        0.05,
        r.P.to_numpy(),
        r.Q.to_numpy(),
        r.omega.to_numpy(),
    )
    np.testing.assert_allclose(r.posterior, mu, atol=1e-12)
    np.testing.assert_allclose(r.mean_cov, M, atol=1e-12)
    assert r.formula_agreement < 1e-9
    assert r.omega_method == omega


def test_he_litterman_single_view_closes_half_the_gap(market):
    cov, caps = market
    r = black_litterman(cov, caps, [{"assets": "EM", "return": 0.15}])
    assert r.omega_method == "he_litterman"
    assert r.views["gap_closed"].iloc[0] == pytest.approx(0.5)


def test_certain_view_is_held_exactly(market):
    cov, caps = market
    views = [
        {"assets": "JP", "return": 0.08, "confidence": 1.0},
        {"assets": {"EM": 1, "EU": -1}, "return": 0.03, "confidence": 1.0},
    ]
    r = black_litterman(cov, caps, views)
    np.testing.assert_allclose(r.P.to_numpy() @ r.posterior, [0.08, 0.03], atol=1e-12)
    np.testing.assert_allclose(r.views["gap_closed"], 1.0)
    # Omega is singular, so the precision form is skipped
    assert np.isnan(r.formula_agreement)
    # posterior covariance of the mean has no variance along certain views
    P = r.P.to_numpy()
    np.testing.assert_allclose(P @ r.mean_cov.to_numpy() @ P.T, 0.0, atol=1e-14)


def test_zero_confidence_view_is_ignored(market):
    cov, caps = market
    views = _views()
    views[1]["confidence"] = 0.0
    r = black_litterman(cov, caps, views)
    only = black_litterman(cov, caps, views[:1])
    np.testing.assert_allclose(r.posterior, only.posterior, atol=1e-14)
    assert not r.views["active"].iloc[1]
    assert r.views["lambda"].iloc[1] == 0.0
    np.testing.assert_allclose(r.return_contributions.iloc[:, 1], 0.0)


def _tilt(cov, caps, view, **kw):
    r = black_litterman(cov, caps, [view], **kw)
    return (r.weights - r.market_weights).to_numpy()


@pytest.mark.parametrize("weights_cov", ["prior", "posterior"])
@pytest.mark.parametrize("c", [0.1, 0.35, 0.8])
def test_idzorek_confidence_scales_the_weight_tilt(market, c, weights_cov):
    """Idzorek's definition: confidence c moves the weights a fraction c of the
    way from the market portfolio to the 100%-confidence portfolio."""
    cov, caps = market
    view = {"assets": {"EM": 1, "US": -1}, "return": 0.04}
    full = black_litterman(
        cov, caps, [{**view, "confidence": 1.0}], weights_cov=weights_cov
    )
    part = black_litterman(
        cov, caps, [{**view, "confidence": c}], weights_cov=weights_cov
    )
    full_tilt = (full.weights - full.base_weights).to_numpy()
    part_tilt = (part.weights - part.base_weights).to_numpy()
    if weights_cov == "prior":
        np.testing.assert_allclose(part_tilt, c * full_tilt, atol=1e-12)
    # in return space the share of the gap closed is c for either covariance
    assert part.views["gap_closed"].iloc[0] == pytest.approx(c)


def test_idzorek_matches_numerical_calibration(market):
    """Brute-force Idzorek: search omega so the tilt is c x the certain tilt."""
    cov, caps = market
    view = {"assets": "JP", "return": 0.09}
    c = 0.4
    target = c * _tilt(cov, caps, {**view, "confidence": 1.0})
    lo, hi = 1e-8, 1.0
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        t = _tilt(cov, caps, view, omega=[mid])
        if np.abs(t).sum() > np.abs(target).sum():
            lo = mid
        else:
            hi = mid
    r = black_litterman(cov, caps, [{**view, "confidence": c}])
    assert r.omega.iloc[0, 0] == pytest.approx(np.sqrt(lo * hi), rel=1e-6)


# ---------------------------------------------------------------------------
# decompositions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("weights_cov", ["prior", "posterior"])
@pytest.mark.parametrize("custom_prior", [False, True])
def test_tilts_and_contributions_are_exact(market, weights_cov, custom_prior):
    cov, caps = market
    prior = (
        pd.Series([0.05, 0.04, 0.02, 0.07, 0.03], index=NAMES) if custom_prior else None
    )
    r = black_litterman(cov, caps, _views(), weights_cov=weights_cov, prior=prior)
    np.testing.assert_allclose(
        r.base_weights + r.view_tilts.sum(axis=1), r.weights, atol=1e-12
    )
    np.testing.assert_allclose(
        r.return_contributions.sum(axis=1), r.posterior - r.prior, atol=1e-14
    )
    # each view's tilt is a multiple of its own view portfolio
    for j, col in enumerate(r.view_tilts.columns):
        np.testing.assert_allclose(
            r.view_tilts[col], r.P.iloc[j] * r.views["lambda"].iloc[j], atol=1e-14
        )
    if not custom_prior:
        scale = 1.0 if weights_cov == "prior" else 1.0 / 1.05
        np.testing.assert_allclose(r.base_weights, scale * r.market_weights)


def test_bullish_absolute_view_raises_weight(market):
    cov, caps = market
    r = black_litterman(cov, caps, [{"assets": "JP", "return": 0.20}])
    assert r.weight_change["JP"] > 0
    assert r.posterior["JP"] > r.prior["JP"]
    # weights move only in the view direction (prior cov): other assets fixed
    np.testing.assert_allclose(r.weight_change.drop("JP"), 0.0, atol=1e-12)


def test_relative_view_is_dollar_neutral_tilt(market):
    cov, caps = market
    r = black_litterman(cov, caps, [{"assets": {"EM": 1, "EU": -1}, "return": 0.05}])
    assert r.weight_change.sum() == pytest.approx(0.0, abs=1e-12)
    assert r.weight_change["EM"] > 0 > r.weight_change["EU"]


def test_p_q_interface_matches_view_dicts(market):
    cov, caps = market
    P = pd.DataFrame(
        [[0, 0, 1, 0, 0], [0, -1, 0, 1, 0]],
        columns=NAMES,
        index=["jp", "em-eu"],
    )
    r1 = black_litterman(cov, caps, P=P, Q=[0.08, 0.03])
    views = [{k: v for k, v in d.items() if k != "confidence"} for d in _views()]
    r2 = black_litterman(cov, caps, views)
    np.testing.assert_allclose(r1.posterior, r2.posterior)
    assert list(r1.views.index) == ["jp", "em-eu"]
    # P as a DataFrame may omit columns
    r3 = black_litterman(cov, caps, P=P[["JP", "EM", "EU"]], Q=[0.08, 0.03])
    np.testing.assert_allclose(r3.posterior, r1.posterior)
    # array P
    r4 = black_litterman(
        cov.to_numpy(), caps.to_numpy(), P=P.to_numpy(), Q=[0.08, 0.03]
    )
    np.testing.assert_allclose(r4.posterior.to_numpy(), r1.posterior.to_numpy())


def test_summary_and_labels(market):
    cov, caps = market
    r = black_litterman(cov, caps, _views())
    s = r.summary()
    assert list(s.index) == NAMES
    assert {"prior_return", "posterior_return", "bl_weight"} <= set(s.columns)
    assert list(r.views.index) == ["JP", "EM vs EU"]
    np.testing.assert_allclose(r.views["confidence"], [0.5, 0.25])
    dup = black_litterman(
        cov, caps, [{"assets": "JP", "return": 0.1}, {"assets": "JP", "return": 0.05}]
    )
    assert list(dup.views.index) == ["JP", "JP (2)"]


def test_market_caps_are_normalised(market):
    cov, caps = market
    r1 = black_litterman(cov, caps)
    r2 = black_litterman(cov, caps / caps.sum())
    np.testing.assert_allclose(r1.prior, r2.prior)
    assert r1.market_weights.sum() == pytest.approx(1.0)
    r3 = black_litterman(cov, dict(caps))
    np.testing.assert_allclose(r3.prior, r1.prior)


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------


def test_validation_errors(market):
    cov, caps = market
    with pytest.raises(ValueError, match="positive definite"):
        black_litterman(np.ones((2, 2)), [1, 1])
    with pytest.raises(ValueError, match="symmetric"):
        black_litterman(np.array([[1.0, 0.2], [0.1, 1.0]]), [1, 1])
    with pytest.raises(ValueError, match="differ"):
        black_litterman(cov, caps.drop("UK"))
    with pytest.raises(ValueError, match="non-negative"):
        black_litterman(cov, caps * -1)
    with pytest.raises(ValueError, match="unknown asset"):
        black_litterman(cov, caps, [{"assets": "XX", "return": 0.1}])
    with pytest.raises(ValueError, match="all-zero"):
        black_litterman(cov, caps, [{"assets": {"US": 0}, "return": 0.1}])
    with pytest.raises(ValueError, match="every view"):
        black_litterman(
            cov,
            caps,
            [
                {"assets": "US", "return": 0.1, "confidence": 0.5},
                {"assets": "EU", "return": 0.1},
            ],
        )
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        black_litterman(cov, caps, [{"assets": "US", "return": 0.1, "confidence": 2}])
    with pytest.raises(ValueError, match="needs a 'confidence'"):
        black_litterman(cov, caps, [{"assets": "US", "return": 0.1}], omega="idzorek")
    with pytest.raises(ValueError, match="he_litterman ignores"):
        black_litterman(cov, caps, _views(), omega="he_litterman")
    with pytest.raises(ValueError, match="not both"):
        black_litterman(cov, caps, _views(), omega=[0.1, 0.1])
    with pytest.raises(ValueError, match="semi-definite"):
        black_litterman(cov, caps, [{"assets": "US", "return": 0.1}], omega=[-1.0])
    with pytest.raises(ValueError, match="one of"):
        black_litterman(cov, caps, [{"assets": "US", "return": 0.1}], omega="bogus")
    with pytest.raises(ValueError, match="not both"):
        black_litterman(cov, caps, _views(), P=np.eye(5), Q=np.zeros(5))
    with pytest.raises(ValueError, match="singular"):
        black_litterman(
            cov,
            caps,
            [
                {"assets": "US", "return": 0.1, "confidence": 1},
                {"assets": "US", "return": 0.05, "confidence": 1},
            ],
        )
    with pytest.raises(ValueError, match="tau"):
        black_litterman(cov, caps, tau=0)
    with pytest.raises(ValueError, match="weights_cov"):
        black_litterman(cov, caps, weights_cov="nope")


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------


@pytest.fixture
def result(market):
    cov, caps = market
    return black_litterman(cov, caps, _views())


def test_plots_draw(result):
    for fn in (
        bl_returns_plot,
        bl_weights_plot,
        bl_view_contribution_plot,
        bl_views_plot,
    ):
        fig, ax = fn(result)
        assert ax.get_title()
        plt.close(fig)
    fig, ax = bl_view_contribution_plot(result, kind="weights", pct=False)
    assert "tilt" in ax.get_title().lower()
    plt.close(fig)
    with pytest.raises(ValueError):
        bl_view_contribution_plot(result, kind="bad")
    with pytest.raises(TypeError):
        bl_returns_plot("not a result")


def test_returns_plot_marks_absolute_views_only(result):
    fig, ax = bl_returns_plot(result)
    marks = [c for c in ax.collections if c.get_label() == "absolute view"]
    assert len(marks) == 1
    np.testing.assert_allclose(marks[0].get_offsets()[:, 1], [8.0])
    plt.close(fig)


def test_dashboard(result, market):
    fig, axes = black_litterman_dashboard(result)
    assert set(axes) == {"returns", "weights", "contributions", "views"}
    plt.close(fig)
    cov, caps = market
    fig, axes = black_litterman_dashboard(black_litterman(cov, caps))
    assert not axes["views"].get_visible()
    plt.close(fig)


def test_exported_from_charts():
    import riskplot.charts as charts

    for name in blm.__all__:
        assert hasattr(charts, name)
