"""Tests for riskplot.charts.dcc."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from riskplot.charts import dcc  # noqa: E402

RBAR = np.array([[1.0, 0.5, 0.2], [0.5, 1.0, 0.3], [0.2, 0.3, 1.0]])


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def sim():
    df, R = dcc.simulate_dcc(3000, RBAR, a=0.05, b=0.9, seed=1, columns=["x", "y", "w"])
    df.index = pd.bdate_range("2014-01-01", periods=len(df))
    return df, R


@pytest.fixture(scope="module")
def fit(sim):
    return dcc.dcc_fit(sim[0])


@pytest.fixture(scope="module")
def pit(sim):
    return dcc.dcc_point_in_time(sim[0], min_train=1000, refit_every=500)


# ---------------------------------------------------------------- GARCH step


def test_garch_recovers_parameters():
    rng = np.random.default_rng(3)
    n, om, al, be = 5000, 0.05, 0.1, 0.85
    s2, e = om / (1 - al - be), np.empty(n)
    for t in range(n):
        e[t] = np.sqrt(s2) * rng.standard_normal()
        s2 = om + al * e[t] ** 2 + be * s2
    g = dcc.garch11_fit(e)
    assert abs(g["alpha"] - al) < 0.03
    assert abs(g["beta"] - be) < 0.05
    assert g["persistence"] < 1
    assert len(g["variance"]) == n + 1
    assert g["uncond_vol"] == pytest.approx(1.0, rel=0.15)


def test_garch_scale_invariant():
    rng = np.random.default_rng(0)
    e = rng.standard_normal(800)
    g1, g2 = dcc.garch11_fit(e), dcc.garch11_fit(e * 100)
    assert g2["alpha"] == pytest.approx(g1["alpha"], abs=1e-4)
    assert g2["beta"] == pytest.approx(g1["beta"], abs=1e-3)
    assert g2["omega"] == pytest.approx(g1["omega"] * 1e4, rel=1e-2)


def test_garch_input_validation():
    with pytest.raises(ValueError):
        dcc.garch11_fit(np.ones(100))
    with pytest.raises(ValueError):
        dcc.garch11_fit(np.arange(5.0))


# ---------------------------------------------------------------- DCC fit


def test_dcc_recovers_parameters(fit):
    assert abs(fit.a - 0.05) < 0.015
    assert abs(fit.b - 0.9) < 0.04
    assert fit.se_a > 0 and fit.se_b > 0
    assert fit.persistence < 1
    assert fit.half_life > 0


def test_dcc_tracks_true_correlation(fit, sim):
    _, R = sim
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        assert np.corrcoef(fit.R[:, i, j], R[:, i, j])[0, 1] > 0.95


def test_correlation_matrices_valid(fit):
    R = fit.R
    assert np.allclose(R, np.swapaxes(R, 1, 2))
    assert np.allclose(np.einsum("tii->ti", R), 1.0)
    assert np.all(np.linalg.eigvalsh(R) > 0)
    assert np.all(np.abs(R) <= 1 + 1e-12)
    assert np.allclose(np.diag(fit.R_next), 1.0)


def test_ccc_rejected_on_dcc_data(fit):
    assert fit.loglik_corr > fit.loglik_ccc
    assert fit.ccc_test["p"] < 1e-6
    assert fit.summary()["ccc_rejected"]


def test_ccc_not_rejected_on_constant_correlation():
    df, _ = dcc.simulate_dcc(1500, RBAR, a=0.0, b=0.0, seed=7)
    r = dcc.dcc_fit(df, n_boot=19, seed=0)
    assert r.ccc_test["p"] > 0.05
    assert r.ccc_test["p_boot"] > 0.05
    assert r.ccc_test["n_boot"] == 19
    assert r.a < 0.02


def test_filter_is_one_step_ahead(sim):
    """R_t depends on returns up to t-1 only (given the parameters)."""
    df = sim[0].iloc[:600]
    r = dcc.dcc_fit(df)
    z = r.z.to_numpy().copy()
    S = r.Rbar.to_numpy()
    base = dcc._normalize(dcc._q_path(z, S, r.a, r.b))
    z[300] += 5.0
    bumped = dcc._normalize(dcc._q_path(z, S, r.a, r.b))
    assert np.allclose(base[:301], bumped[:301])
    assert not np.allclose(base[301], bumped[301])
    assert np.allclose(base[:-1], r.R)


def test_scale_invariance(sim):
    df = sim[0].iloc[:1000]
    r1, r2 = dcc.dcc_fit(df), dcc.dcc_fit(df * 100)
    assert r2.a == pytest.approx(r1.a, abs=2e-3)
    assert r2.b == pytest.approx(r1.b, abs=1e-2)
    assert np.max(np.abs(r2.R - r1.R)) < 0.02


def test_zero_mean_and_arrays(sim):
    arr = sim[0].to_numpy()[:500]
    r = dcc.dcc_fit(arr, mean="zero")
    assert np.allclose(r.mu, 0)
    assert r.assets == ["asset_0", "asset_1", "asset_2"]
    with pytest.raises(ValueError):
        dcc.dcc_fit(arr, mean="ar1")


def test_nan_rows_dropped(sim):
    df = sim[0].iloc[:400].copy()
    df.iloc[10, 1] = np.nan
    df.iloc[20, 0] = np.inf
    r = dcc.dcc_fit(df)
    assert len(r.returns) == 398


@pytest.mark.parametrize(
    "bad",
    [
        pd.DataFrame({"a": np.random.default_rng(0).standard_normal(200)}),
        pd.DataFrame(np.random.default_rng(0).standard_normal((30, 2))),
        pd.DataFrame({"a": np.random.default_rng(0).standard_normal(200), "b": 1.0}),
        np.zeros(100),
    ],
)
def test_bad_inputs(bad):
    with pytest.raises(ValueError):
        dcc.dcc_fit(bad)


def test_duplicate_columns_rejected(sim):
    df = sim[0].iloc[:200, :2].copy()
    df.columns = ["a", "a"]
    with pytest.raises(ValueError):
        dcc.dcc_fit(df)


def test_accessors(fit):
    pairs = fit.correlations()
    assert list(pairs.columns) == ["x~y", "x~w", "y~w"]
    assert pairs["x~y"].equals(fit.correlation("x", "y").rename("x~y"))
    H = fit.covariance()
    s = fit.sigma.to_numpy()
    assert np.allclose(np.einsum("tii->ti", H), s**2)
    pv = fit.portfolio_vol({"x": 1, "y": 0, "w": 0})
    assert np.allclose(pv, fit.sigma["x"])
    md = fit.to_markdown()
    assert "constant correlation rejected" in md and "x~y" in md


def test_weights_validation(fit):
    with pytest.raises(ValueError):
        fit.portfolio_vol([0.5, 0.5])
    with pytest.raises(ValueError):
        fit.portfolio_vol({"x": 1.0})


# ---------------------------------------------------------------- forecast


def test_forecast(fit):
    f = fit.forecast(horizon=500)
    assert np.allclose(f["correlation"][0], fit.R_next)
    assert np.allclose(f["variance"].iloc[0], fit.sigma_next**2)
    # long horizon: correlation and variance revert to the targets
    assert np.allclose(f["correlation"][-1], fit.Rbar.to_numpy(), atol=1e-3)
    uncond = (fit.garch["omega"] / (1 - fit.garch["persistence"])).to_numpy()
    assert np.allclose(f["variance"].iloc[-1], uncond, rtol=1e-3)
    assert np.allclose(f["horizon_covariance"], f["covariance"].sum(axis=0))
    assert f["horizon_portfolio_vol"] == pytest.approx(
        np.sqrt((f["portfolio_vol"] ** 2).sum())
    )
    with pytest.raises(ValueError):
        fit.forecast(0)


# ---------------------------------------------------------------- point in time


def test_point_in_time_shapes(pit, sim):
    df = sim[0]
    assert len(pit.index) == len(df) - 1000
    assert pit.R.shape == (len(df) - 1000, 3, 3)
    assert list(pit.params["train_rows"]) == [1000, 1500, 2000, 2500]
    assert abs(pit.params["a"].iloc[-1] - 0.05) < 0.02
    assert pit.correlations().shape == (len(df) - 1000, 3)


def test_point_in_time_has_no_lookahead(sim):
    df = sim[0].iloc[:900]
    p1 = dcc.dcc_point_in_time(df, min_train=500, refit_every=200)
    shocked = df.copy()
    shocked.iloc[750:] *= 3.0
    p2 = dcc.dcc_point_in_time(shocked, min_train=500, refit_every=200)
    # rows up to and including 750 only use data through row 749
    upto = 750 - 500 + 1
    assert np.allclose(p1.R[:upto], p2.R[:upto])
    assert np.allclose(p1.sigma.iloc[:upto], p2.sigma.iloc[:upto])
    assert not np.allclose(p1.R[upto:], p2.R[upto:])


def test_point_in_time_validation(sim):
    with pytest.raises(ValueError):
        dcc.dcc_point_in_time(sim[0].iloc[:300], min_train=300)
    with pytest.raises(ValueError):
        dcc.dcc_point_in_time(sim[0].iloc[:300], min_train=100, refit_every=0)


# ---------------------------------------------------------------- comparison


def test_compare_models(fit, pit):
    t = dcc.compare_correlation_models(fit, pit=pit, window=60)
    assert set(t.index) == {
        "dcc",
        "dcc_point_in_time",
        "ccc",
        "ewma_0.94",
        "rolling_60",
    }
    assert t.loc["ccc", "gain_vs_ccc"] == 0
    assert t.loc["dcc", "mean_loglik"] > t.loc["ccc", "mean_loglik"]
    assert t.loc["dcc_point_in_time", "t_vs_ccc"] > 3
    assert t.loc["dcc", "qlike"] < t.loc["ccc", "qlike"]
    assert t.loc["ccc", "mean_abs_corr_change"] == 0
    assert (t["n_rows"] == 2000).all()


def test_rolling_and_ewma_helpers():
    rng = np.random.default_rng(0)
    z = rng.standard_normal((300, 2)) @ np.linalg.cholesky([[1, 0.6], [0.6, 1]]).T
    R = dcc._rolling_R(z, 50)
    assert np.isnan(R[49]).all()
    assert R[50, 0, 1] == pytest.approx(np.corrcoef(z[:50].T)[0, 1])
    E = dcc._ewma_R(z, 0.94, np.eye(2))
    assert np.allclose(E[0], np.eye(2))
    assert abs(E[-1, 0, 1] - 0.6) < 0.35


def test_compare_validation(fit):
    with pytest.raises(ValueError):
        dcc.compare_correlation_models(fit, lam=1.0)
    with pytest.raises(ValueError):
        dcc.compare_correlation_models(fit, window=len(fit.returns))


# ---------------------------------------------------------------- simulate


def test_simulate_validation():
    with pytest.raises(ValueError):
        dcc.simulate_dcc(10, RBAR, a=0.5, b=0.6)
    with pytest.raises(ValueError):
        dcc.simulate_dcc(10, RBAR[:2])
    with pytest.raises(ValueError):
        dcc.simulate_dcc(10, RBAR, alpha=0.2, beta=0.85)
    df, R = dcc.simulate_dcc(50, RBAR, seed=0)
    assert df.shape == (50, 3) and R.shape == (50, 3, 3)


# ---------------------------------------------------------------- plots


def test_plots_smoke(fit, pit):
    fig, ax = dcc.correlation_path_plot(fit, pit=pit)
    assert len(ax.lines) > 3
    dcc.correlation_matrix_plot(fit)
    dcc.correlation_matrix_plot(fit, at=fit.returns.index[100])
    dcc.correlation_matrix_plot(fit, at=5)
    dcc.portfolio_vol_plot(fit, [0.5, 0.3, 0.2])
    fig, axes = dcc.dcc_dashboard(fit, pit=pit)
    assert axes.shape == (2, 2)
    with pytest.raises(ValueError):
        dcc.correlation_path_plot(fit, pairs=[("x", "nope")])
