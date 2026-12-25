"""Tests for riskplot.charts.factorrisk."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from riskplot.charts import factorrisk as fr  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figs():
    yield
    plt.close("all")


def _panel(t=1000, n=30, k=3, seed=0, spec_vol=0.01, vol_mult=None):
    """Returns with a known k-factor structure."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=t)
    fvol = np.array([0.012, 0.007, 0.005])[:k]
    f = rng.standard_normal((t, k)) * fvol
    b = rng.normal(0.0, 1.0, (n, k))
    b[:, 0] = rng.uniform(0.6, 1.4, n)  # a market factor
    sv = rng.uniform(0.5, 1.5, n) * spec_vol
    e = rng.standard_normal((t, n)) * sv
    r = f @ b.T + e
    if vol_mult is not None:
        r[t // 2 :] *= vol_mult
    assets = [f"A{i:02d}" for i in range(n)]
    names = [f"F{j}" for j in range(k)]
    return (
        pd.DataFrame(r, index=idx, columns=assets),
        pd.DataFrame(f, index=idx, columns=names),
        pd.DataFrame(b, index=assets, columns=names),
        pd.Series(sv**2, index=assets),
    )


# --------------------------------------------------------------------- fit


def test_regression_recovers_betas_and_specific_risk():
    r, f, b, sv = _panel()
    m = fr.fit_factor_model(r, factors=f)
    assert m.method == "regression"
    assert m.factors == ["F0", "F1", "F2"]
    assert np.abs(m.exposures - b).to_numpy().max() < 0.15
    ratio = (m.specific_var / sv).to_numpy()
    assert np.all((ratio > 0.85) & (ratio < 1.15))
    assert (m.n_obs == len(r)).all()
    assert ((m.r_squared > 0) & (m.r_squared < 1)).all()


@pytest.mark.parametrize("halflife", [None, 120])
def test_regression_model_reproduces_sample_variances(halflife):
    r, f, _, _ = _panel(t=400, n=8)
    m = fr.fit_factor_model(r, factors=f, halflife=halflife)
    w = fr._decay_weights(len(r), halflife)
    s = fr._wcov(r.to_numpy(), w)
    np.testing.assert_allclose(np.diag(m.covariance()), np.diag(s), rtol=1e-9)
    if halflife is None:
        np.testing.assert_allclose(np.diag(s), r.var(ddof=1), rtol=1e-12)


def test_regression_residuals_and_alpha():
    r, f, _, _ = _panel(t=300, n=5)
    r = r + 0.001
    m = fr.fit_factor_model(r, factors=f)
    np.testing.assert_allclose(m.alpha, 0.001, atol=0.002)
    fitted = m.alpha.to_numpy() + f.to_numpy() @ m.exposures.to_numpy().T
    np.testing.assert_allclose(
        r.to_numpy() - fitted, m.residuals.to_numpy(), atol=1e-12
    )


def test_regression_handles_gaps_and_short_assets():
    r, f, _, _ = _panel(t=200, n=4)
    r.iloc[:50, 0] = np.nan
    f.iloc[100, 1] = np.nan
    m = fr.fit_factor_model(r, factors=f)
    assert m.n_obs["A00"] == 149
    assert m.n_obs["A01"] == 199
    assert m.residuals["A00"].iloc[:50].isna().all()
    r.iloc[:197, 2] = np.nan
    with pytest.raises(ValueError, match="A02"):
        fr.fit_factor_model(r, factors=f)


def test_regression_inner_joins_index():
    r, f, _, _ = _panel(t=200, n=4)
    m = fr.fit_factor_model(r.iloc[20:], factors=f.iloc[:150])
    assert len(m.factor_returns) == 130
    with pytest.raises(ValueError, match="share no index"):
        fr.fit_factor_model(r.iloc[:50], factors=f.iloc[100:])


def test_pca_selects_true_number_of_factors():
    r, _, _, _ = _panel(t=800, n=40, seed=2)
    m = fr.fit_factor_model(r)
    assert m.method == "pca"
    assert m.n_factors == 3
    assert m.information_criterion.idxmin() == 3
    assert m.explained_variance.sum() == pytest.approx(1.0)
    # orthonormal loadings, diagonal factor covariance = eigenvalues
    v = m.exposures.to_numpy()
    np.testing.assert_allclose(v.T @ v, np.eye(3), atol=1e-10)
    fc = m.factor_cov.to_numpy()
    np.testing.assert_allclose(fc, np.diag(np.diag(fc)))
    np.testing.assert_allclose(m.factor_returns.var(ddof=1), np.diag(fc), rtol=1e-9)
    # first component is a positive "market" factor
    assert m.exposures["PC1"].sum() > 0


@pytest.mark.parametrize("halflife", [None, 60])
def test_pca_reproduces_sample_variances(halflife):
    r, _, _, _ = _panel(t=300, n=10)
    m = fr.fit_factor_model(r, n_factors=2, halflife=halflife)
    s = fr._wcov(r.to_numpy(), fr._decay_weights(len(r), halflife))
    np.testing.assert_allclose(np.diag(m.covariance()), np.diag(s), rtol=1e-9)
    np.testing.assert_allclose(
        m.specific_var,
        np.diag(fr._wcov(m.residuals.to_numpy(), fr._decay_weights(len(r), halflife))),
        rtol=1e-7,
    )


def test_pca_sign_is_deterministic():
    r, _, _, _ = _panel(t=300, n=10)
    m1 = fr.fit_factor_model(r, n_factors=2)
    m2 = fr.fit_factor_model(r.copy(), n_factors=2)
    pd.testing.assert_frame_equal(m1.exposures, m2.exposures)
    assert (m1.exposures.sum() > 0).all()


def test_pca_drops_incomplete_rows_and_validates():
    r, _, _, _ = _panel(t=100, n=5)
    r.iloc[3, 2] = np.nan
    m = fr.fit_factor_model(r, n_factors=1)
    assert len(m.factor_returns) == 99
    with pytest.raises(ValueError, match="n_factors"):
        fr.fit_factor_model(r, n_factors=5)
    with pytest.raises(ValueError, match="two assets"):
        fr.fit_factor_model(r[["A00"]])
    with pytest.raises(ValueError, match="PCA only"):
        fr.fit_factor_model(r, factors=r[["A00"]], n_factors=1)
    with pytest.raises(ValueError, match="halflife"):
        fr.fit_factor_model(r, n_factors=1, halflife=0)
    with pytest.raises(ValueError, match="duplicate"):
        fr.fit_factor_model(r.rename(columns={"A01": "A00"}), n_factors=1)


def test_array_inputs():
    r, f, _, _ = _panel(t=200, n=4)
    m = fr.fit_factor_model(r.to_numpy(), factors=f.to_numpy())
    assert m.assets == ["asset0", "asset1", "asset2", "asset3"]
    assert m.factors == ["factor0", "factor1", "factor2"]


def test_summary_and_correlation():
    r, _, _, _ = _panel(t=300, n=10)
    m = fr.fit_factor_model(r)
    s = m.summary()
    assert s["n_factors"] == m.n_factors and s["n_assets"] == 10
    c = m.correlation().to_numpy()
    np.testing.assert_allclose(np.diag(c), 1.0)
    np.testing.assert_allclose(m.covariance(annualize=True), m.covariance() * 252)


# --------------------------------------------------------------- decompose


def _model_and_weights(seed=0):
    r, f, _, _ = _panel(t=600, n=12, seed=seed)
    m = fr.fit_factor_model(r, factors=f)
    rng = np.random.default_rng(seed + 10)
    w = pd.Series(rng.dirichlet(np.ones(12)), index=m.assets)
    return r, f, m, w


def test_decomposition_sums_exactly():
    _, _, m, w = _model_and_weights()
    d = fr.decompose_risk(m, w)
    cov = m.covariance(annualize=True).to_numpy()
    var = float(w @ cov @ w)
    assert d.total_risk == pytest.approx(np.sqrt(var), rel=1e-12)
    assert d.factors["contribution"].sum() == pytest.approx(
        float(d.summary["factor_risk"]) ** 2, rel=1e-10
    )
    assert d.assets["contribution"].sum() == pytest.approx(var, rel=1e-10)
    assert d.factors["pct_of_variance"].sum() == pytest.approx(d.factor_share)
    assert float(d.summary["factor_risk"]) ** 2 + float(
        d.summary["specific_risk"]
    ) ** 2 == pytest.approx(var)
    assert not d.active and "tracking_error" not in d.summary


def test_marginal_risk_matches_finite_difference():
    _, _, m, w = _model_and_weights(seed=3)
    d = fr.decompose_risk(m, w, annualize=False)
    cov = m.covariance().to_numpy()
    h = 1e-6
    for i in [0, 5]:
        wp = w.to_numpy().copy()
        wp[i] += h
        num = (np.sqrt(wp @ cov @ wp) - np.sqrt(w @ cov @ w)) / h
        assert d.assets["marginal_risk"].iloc[i] == pytest.approx(num, rel=1e-4)
    # factor marginal: d sigma / d x_k with specific fixed
    fcov = m.factor_cov.to_numpy()
    x = d.factors["exposure"].to_numpy()
    spec = float(d.summary["specific_risk"]) ** 2
    xp = x.copy()
    xp[1] += h
    num = (np.sqrt(xp @ fcov @ xp + spec) - np.sqrt(x @ fcov @ x + spec)) / h
    assert d.factors["marginal_risk"].iloc[1] == pytest.approx(num, rel=1e-4)


def test_active_risk_against_benchmark():
    _, _, m, w = _model_and_weights()
    wb = pd.Series(1 / 12, index=m.assets)
    d = fr.decompose_risk(m, w, benchmark=wb)
    a = (w - wb).to_numpy()
    cov = m.covariance(annualize=True).to_numpy()
    assert d.active
    assert float(d.summary["tracking_error"]) == pytest.approx(np.sqrt(a @ cov @ a))
    assert float(d.summary["beta_to_benchmark"]) == pytest.approx(
        (w @ cov @ wb) / (wb @ cov @ wb)
    )
    np.testing.assert_allclose(d.assets["active_weight"], a)
    np.testing.assert_allclose(d.factors["exposure"], m.exposures.to_numpy().T @ a)


def test_zero_active_risk_is_safe():
    _, _, m, w = _model_and_weights()
    d = fr.decompose_risk(m, w, benchmark=w)
    assert d.total_risk == 0.0
    assert d.assets["marginal_risk"].isna().all()
    assert np.isnan(d.factor_share)


def test_weights_validation_and_dict_input():
    _, _, m, _ = _model_and_weights()
    d = fr.decompose_risk(m, {"A00": 0.5, "A01": 0.5})
    assert d.assets["weight"].sum() == pytest.approx(1.0)
    assert d.assets.loc["A05", "contribution"] == 0.0
    with pytest.raises(ValueError, match="not in the model"):
        fr.decompose_risk(m, {"ZZZ": 1.0})
    with pytest.raises(ValueError, match="entries"):
        fr.decompose_risk(m, np.ones(3))
    with pytest.raises(ValueError, match="NaN"):
        fr.decompose_risk(m, np.full(12, np.nan))


def test_market_neutral_book_has_low_factor_share():
    r, f, b, _ = _panel(t=800, n=20, seed=5)
    m = fr.fit_factor_model(r, factors=f)
    long_only = fr.decompose_risk(m, np.full(20, 1 / 20))
    # long/short book hedged to zero estimated exposures
    rng = np.random.default_rng(1)
    raw = rng.standard_normal(20)
    bx = m.exposures.to_numpy()
    hedged = raw - bx @ np.linalg.lstsq(bx, raw, rcond=None)[0]
    ls = fr.decompose_risk(m, hedged)
    assert long_only.factor_share > 0.8
    assert ls.factor_share < 1e-10


# -------------------------------------------------------------- attribution


def test_return_attribution_sums():
    r, f, m, w = _model_and_weights()
    att = fr.return_attribution(m, r, w)
    np.testing.assert_allclose(
        att.drop(columns="total").sum(axis=1), att["total"], atol=1e-14
    )
    np.testing.assert_allclose(att["total"], r.to_numpy() @ w.to_numpy())
    x = m.exposures.to_numpy().T @ w.to_numpy()
    np.testing.assert_allclose(att["F1"], f["F1"] * x[1])


def test_return_attribution_drops_missing_held_rows():
    r, _, m, _ = _model_and_weights()
    r.iloc[5, 0] = np.nan
    r.iloc[6, 3] = np.nan
    att = fr.return_attribution(m, r, {"A00": 1.0})
    assert r.index[5] not in att.index
    assert r.index[6] in att.index
    with pytest.raises(ValueError, match="lacks model assets"):
        fr.return_attribution(m, r.drop(columns="A02"), {"A00": 1.0})


# ----------------------------------------------------------------- backtest


def test_backtest_unbiased_on_stationary_data():
    r, f, _, _ = _panel(t=1300, n=15, seed=7)
    w = np.full(15, 1 / 15)
    bt = fr.risk_forecast_backtest(r, w, factors=f, window=250, refit_every=25)
    s = bt.summary
    assert s["n_forecasts"] == 1050
    assert s["band_low"] < s["bias_model"] < s["band_high"]
    assert s["verdict_model"] == "unbiased"
    assert "dm_stat" in s and np.isfinite(s["dm_pvalue"])
    # no look-ahead: first forecast date is the first out-of-sample row
    assert bt.forecasts.index[0] == r.index[250]


def test_backtest_flags_volatility_jump():
    r, _, _, _ = _panel(t=1000, n=12, seed=8, vol_mult=2.0)
    bt = fr.risk_forecast_backtest(r, np.full(12, 1 / 12), window=400, refit_every=50)
    assert bt.summary["verdict_model"] == "under-forecasts risk"
    rb = bt.rolling_bias()
    assert list(rb.columns) == ["z_model", "z_sample"]


def test_factor_model_beats_sample_cov_when_window_is_short():
    r, f, _, _ = _panel(t=900, n=60, seed=9)
    rng = np.random.default_rng(0)
    w = rng.standard_normal(60) / 60
    bt = fr.risk_forecast_backtest(
        r, w, factors=f, window=70, refit_every=10, compare_sample=True
    )
    s = bt.summary
    assert s["qlike_model"] < s["qlike_sample"]
    assert s["dm_stat"] < 0


def test_backtest_validation():
    r, _, _, _ = _panel(t=100, n=4)
    with pytest.raises(ValueError, match="more than window"):
        fr.risk_forecast_backtest(r, np.ones(4), window=100)
    with pytest.raises(ValueError, match="zero"):
        fr.risk_forecast_backtest(r, np.zeros(4), window=50)
    with pytest.raises(ValueError, match="at least 10"):
        fr.risk_forecast_backtest(r, np.ones(4), window=5)
    bt = fr.risk_forecast_backtest(
        r, np.ones(4), benchmark=np.full(4, 0.5), window=50, compare_sample=False
    )
    assert "sigma_sample" not in bt.forecasts and "bias_sample" not in bt.summary


# -------------------------------------------------------------------- plots


def test_plots_render():
    r, f, m, w = _model_and_weights()
    d = fr.decompose_risk(m, w, benchmark=np.full(12, 1 / 12))
    for fn in (
        fr.risk_decomposition_plot,
        fr.exposure_plot,
        fr.asset_contribution_plot,
    ):
        fig, ax = fn(d)
        assert ax.get_title()
    fr.r_squared_plot(m)
    fr.return_attribution_plot(fr.return_attribution(m, r, w))
    pca = fr.fit_factor_model(r)
    fig, ax = fr.scree_plot(pca)
    assert "explain" in ax.get_title()
    with pytest.raises(ValueError, match="PCA"):
        fr.scree_plot(m)
    bt = fr.risk_forecast_backtest(r, w, window=200, refit_every=50)
    fig, ax = fr.bias_plot(bt)
    assert "bias" in ax.get_title().lower()


@pytest.mark.parametrize("use_factors", [True, False])
def test_dashboard(use_factors):
    r, f, _, _ = _panel(t=300, n=10)
    fig, (m, d) = fr.factor_risk_dashboard(
        r, np.full(10, 0.1), factors=f if use_factors else None
    )
    assert len(fig.axes) >= 4
    assert d.total_risk > 0
