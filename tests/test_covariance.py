"""Tests for riskplot.charts.covariance."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import integrate  # noqa: E402

from riskplot.charts import covariance as cv  # noqa: E402


def _factor_returns(t=500, n=30, seed=0, loadings=None, idio=0.01):
    rng = np.random.default_rng(seed)
    f = rng.standard_normal(t) * 0.01
    b = np.ones(n) if loadings is None else loadings
    x = np.outer(f, b) + rng.standard_normal((t, n)) * idio
    idx = pd.bdate_range("2020-01-01", periods=t)
    return pd.DataFrame(x, index=idx, columns=[f"A{i}" for i in range(n)])


@pytest.fixture(autouse=True)
def _close_figs():
    yield
    plt.close("all")


# --- reference implementations (written independently, loop form) ----------


def _lw_reference(x):
    x = x - x.mean(axis=0)
    t, n = x.shape
    s = x.T @ x / t
    mu = np.trace(s) / n
    f = mu * np.eye(n)
    d2 = np.linalg.norm(s - f, "fro") ** 2
    b2 = (
        sum(np.linalg.norm(np.outer(x[k], x[k]) - s, "fro") ** 2 for k in range(t))
        / t**2
    )
    delta = min(b2, d2) / d2
    return delta, delta * f + (1 - delta) * s


def _cc_reference(x):
    """Port of Ledoit & Wolf's published covCor routine."""
    x = x - x.mean(axis=0)
    t, n = x.shape
    s = x.T @ x / t
    var = np.diag(s)
    sd = np.sqrt(var)
    rbar = (np.sum(s / np.outer(sd, sd)) - n) / n / (n - 1)
    prior = rbar * np.outer(sd, sd)
    np.fill_diagonal(prior, var)
    y = x**2
    phi_mat = y.T @ y / t - 2 * (x.T @ x) * s / t + s**2
    phi = phi_mat.sum()
    help_ = x.T @ x / t
    theta = (x**3).T @ x / t - np.diag(help_)[:, None] * s - help_ * var[:, None]
    theta = theta + var[:, None] * s
    np.fill_diagonal(theta, 0)
    rho = np.trace(phi_mat) + rbar * np.sum(np.outer(1 / sd, sd) * theta)
    gamma = np.linalg.norm(s - prior, "fro") ** 2
    delta = max(0.0, min(1.0, (phi - rho) / gamma / t))
    return delta, delta * prior + (1 - delta) * s


# --- estimators ---------------------------------------------------------------


def test_sample_covariance_matches_numpy():
    df = _factor_returns(t=80, n=6)
    assert np.allclose(cv.sample_covariance(df, ddof=1).values, np.cov(df.to_numpy().T))
    assert np.allclose(cv.sample_covariance(df).values, np.cov(df.to_numpy().T, ddof=0))
    with pytest.raises(ValueError):
        cv.sample_covariance(df, ddof=2)


def test_ledoit_wolf_matches_reference():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((40, 12)) @ rng.standard_normal((12, 12)) * 0.01
    delta, ref = _lw_reference(x)
    est = cv.ledoit_wolf(x)
    assert est.shrinkage == pytest.approx(delta, rel=1e-10)
    assert np.allclose(est.values, ref, atol=1e-15)
    assert np.allclose(est.target.to_numpy(), np.eye(12) * np.trace(est.target) / 12)


def test_constant_correlation_matches_reference():
    rng = np.random.default_rng(4)
    x = rng.standard_normal((60, 10)) @ rng.standard_normal((10, 10)) * 0.02
    delta, ref = _cc_reference(x)
    est = cv.constant_correlation_shrinkage(x)
    assert 0 < est.shrinkage < 1
    assert est.shrinkage == pytest.approx(delta, rel=1e-10)
    assert np.allclose(est.values, ref, atol=1e-15)
    # target keeps sample variances on the diagonal
    assert np.allclose(np.diag(est.target), np.diag(cv.sample_covariance(x).values))


def test_oas_formula_and_bounds():
    rng = np.random.default_rng(5)
    x = rng.standard_normal((50, 8))
    est = cv.oas(x)
    xc = x - x.mean(axis=0)
    s = xc.T @ xc / 50
    tr, tr2, p, n = np.trace(s), np.sum(s**2), 8, 50
    rho = min(1.0, ((1 - 2 / p) * tr2 + tr**2) / ((n + 1 - 2 / p) * (tr2 - tr**2 / p)))
    assert est.shrinkage == pytest.approx(rho)
    assert 0 <= est.shrinkage <= 1


def test_shrinkage_intensity_responds_to_sample_size():
    rng = np.random.default_rng(6)
    small = rng.standard_normal((15, 20))
    large = rng.standard_normal((20000, 5)) @ np.diag([1, 2, 3, 4, 5])
    for f in (cv.ledoit_wolf, cv.oas):
        assert f(small).shrinkage > 0.6  # identity truth, N > T: shrink hard
        assert f(large).shrinkage < 0.02  # long sample, unequal variances
    # constant-correlation target: true when loadings are equal, false when they differ
    equal = _factor_returns(t=60, n=20, seed=2).to_numpy()
    mixed = _factor_returns(
        t=20000, n=20, seed=2, loadings=np.linspace(-1.5, 1.5, 20)
    ).to_numpy()
    assert cv.constant_correlation_shrinkage(equal).shrinkage > 0.5
    assert cv.constant_correlation_shrinkage(mixed).shrinkage < 0.02


def test_shrinkage_estimates_are_positive_definite_when_sample_is_singular():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((20, 40))
    assert np.linalg.eigvalsh(cv.sample_covariance(x).values).min() < 1e-12
    for name in ("ledoit_wolf", "oas", "constant_correlation"):
        est = cv.estimate_covariance(x, name)
        assert np.linalg.eigvalsh(est.values).min() > 0, name


def test_shrinkage_beats_sample_in_frobenius_loss():
    rng = np.random.default_rng(8)
    n = 25
    a = rng.standard_normal((n, n))
    true = a @ a.T / n + np.eye(n)
    chol = np.linalg.cholesky(true)
    losses = {k: [] for k in ("sample", "ledoit_wolf", "oas", "constant_correlation")}
    for _ in range(30):
        x = rng.standard_normal((40, n)) @ chol.T
        for k in losses:
            losses[k].append(np.linalg.norm(cv.estimate_covariance(x, k).values - true))
    for k in ("ledoit_wolf", "oas"):
        assert np.mean(losses[k]) < np.mean(losses["sample"])


def test_input_handling():
    df = _factor_returns(t=50, n=4)
    df.iloc[3, 1] = np.nan
    assert cv.sample_covariance(df).n_obs == 49
    assert list(cv.ledoit_wolf(df).covariance.index) == list(df.columns)
    with pytest.raises(ValueError):
        cv.ledoit_wolf(np.ones((10, 1)))
    with pytest.raises(ValueError):
        cv.ledoit_wolf(np.ones((1, 3)))
    with pytest.raises(ValueError):
        cv.estimate_covariance(df, "nope")
    with pytest.raises(ValueError):
        cv.ledoit_wolf(np.ones((3, 3, 3)))


def test_correlation_property():
    est = cv.ledoit_wolf(_factor_returns(t=100, n=5))
    c = est.correlation.to_numpy()
    assert np.allclose(np.diag(c), 1)
    assert np.all(np.abs(c) <= 1 + 1e-12)


# --- random-matrix theory -------------------------------------------------------


@pytest.mark.parametrize("q", [0.1, 0.5, 0.9])
def test_mp_pdf_integrates_to_one(q):
    lo, hi = cv.marchenko_pastur_bounds(q, 2.0)
    area, _ = integrate.quad(
        lambda v: cv.marchenko_pastur_pdf(np.array([v]), q, 2.0)[0], lo, hi
    )
    assert area == pytest.approx(1.0, abs=1e-4)


def test_mp_pdf_mass_for_q_above_one():
    lo, hi = cv.marchenko_pastur_bounds(2.0)
    area, _ = integrate.quad(
        lambda v: cv.marchenko_pastur_pdf(np.array([v]), 2.0)[0], lo, hi
    )
    assert area == pytest.approx(0.5, abs=1e-4)
    with pytest.raises(ValueError):
        cv.marchenko_pastur_bounds(0)
    with pytest.raises(ValueError):
        cv.marchenko_pastur_bounds(0.5, sigma2=-1)


def test_pure_noise_spectrum_stays_in_bulk():
    rng = np.random.default_rng(9)
    x = rng.standard_normal((2000, 100))
    spec = cv.eigen_spectrum(x)
    assert spec.n_signal == 0
    assert spec.sigma2 == pytest.approx(1.0)
    assert spec.eigenvalues.max() < spec.lambda_plus * 1.05
    assert spec.eigenvalues.min() > spec.lambda_minus * 0.9
    assert spec.eigenvalues.sum() == pytest.approx(100)


def test_planted_factor_is_detected_and_sigma_corrected():
    df = _factor_returns(t=1000, n=40, seed=10)
    spec = cv.eigen_spectrum(df)
    assert spec.n_signal == 1
    # one-factor model with equal loadings: corr = 0.5, lambda_max ~ 1 + 39*0.5
    assert spec.eigenvalues[0] == pytest.approx(20.5, rel=0.1)
    assert spec.sigma2 == pytest.approx(0.5, abs=0.05)
    assert spec.summary()["market_share"] == pytest.approx(spec.signal_share)
    loading = spec.eigenvectors["pc1"].abs()
    assert loading.min() > 0.1
    raw = cv.eigen_spectrum(df, fit_sigma=False)
    assert raw.sigma2 == 1.0 and raw.lambda_plus > spec.lambda_plus


def test_rmt_clip_properties():
    df = _factor_returns(t=300, n=30, seed=11)
    est = cv.rmt_clip(df)
    s = cv.sample_covariance(df).values
    c = est.values
    assert np.allclose(np.diag(c), np.diag(s))  # vols preserved
    assert np.linalg.eigvalsh(c).min() > 0
    assert est.info["n_signal"] == 1
    corr = est.correlation.to_numpy()
    off = ~np.eye(30, dtype=bool)
    # noise flattened: off-diagonal correlations much more uniform than the sample's
    sc = cv.sample_covariance(df).correlation.to_numpy()
    assert corr[off].std() < 0.5 * sc[off].std()


def test_rmt_clip_works_when_n_exceeds_t():
    rng = np.random.default_rng(12)
    x = rng.standard_normal((30, 60))
    est = cv.rmt_clip(x)
    assert np.linalg.eigvalsh(est.values).min() > 0


# --- min variance & diagnostics ---------------------------------------------------


def test_min_variance_two_asset_closed_form():
    s1, s2, rho = 0.1, 0.2, 0.3
    c = np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]])
    w = cv.min_variance_weights(c)
    w1 = (s2**2 - rho * s1 * s2) / (s1**2 + s2**2 - 2 * rho * s1 * s2)
    assert w[0] == pytest.approx(w1)
    assert w.sum() == pytest.approx(1)


def test_min_variance_labels_and_singular():
    df = _factor_returns(t=20, n=30, seed=13)
    est = cv.sample_covariance(df)
    w = cv.min_variance_weights(est)
    assert isinstance(w, pd.Series) and list(w.index) == list(df.columns)
    assert w.sum() == pytest.approx(1)
    assert isinstance(cv.min_variance_weights(est.covariance), pd.Series)
    with pytest.raises(ValueError):
        cv.min_variance_weights(np.ones((2, 3)))


def test_diagnostics_table():
    df = _factor_returns(t=40, n=30, seed=14)
    d = cv.covariance_diagnostics(df)
    assert list(d.index) == list(cv.DEFAULT_ESTIMATORS)
    assert (
        d.loc["sample", "condition_number"] > d.loc["ledoit_wolf", "condition_number"]
    )
    assert d.loc["sample", "minvar_vol"] <= d[["minvar_vol"]].min().iloc[0] + 1e-15
    assert d.loc["sample", "minvar_gross"] > d.loc["ledoit_wolf", "minvar_gross"]
    assert (d["effective_rank"] <= 30 + 1e-9).all()
    singular = cv.covariance_diagnostics(_factor_returns(t=10, n=30), ["sample"])
    assert bool(singular.loc["sample", "singular"])
    assert np.isinf(singular.loc["sample", "condition_number"])


def test_custom_estimators_mapping():
    df = _factor_returns(t=60, n=5, seed=15)
    d = cv.covariance_diagnostics(
        df,
        {"diag": lambda r: np.diag(np.var(np.asarray(r), axis=0)), "lw": "ledoit_wolf"},
    )
    assert set(d.index) == {"diag", "lw"}
    with pytest.raises(TypeError):
        cv.covariance_diagnostics(df, {"bad": 3})


# --- backtest -----------------------------------------------------------------


def test_backtest_is_out_of_sample_and_shapes():
    df = _factor_returns(t=300, n=10, seed=16)
    seen = []

    def spy(r):
        seen.append((r.index[0], r.index[-1]))
        return cv.sample_covariance(r)

    bt = cv.covariance_backtest(df, window=100, horizon=50, estimators={"spy": spy})
    assert len(bt.predicted_vol) == 4  # starts 100, 150, 200, 250
    assert len(bt.returns) == 200
    for (lo, hi), reb in zip(seen, bt.predicted_vol.index):
        assert hi < reb  # estimation window strictly before holding period
    assert bt.returns.index[0] == df.index[100]
    w = bt.weights["spy"]
    assert np.allclose(w.sum(axis=1), 1)
    # realised returns reproduce weights @ holding-period returns
    first = df.iloc[100:150].to_numpy() @ w.iloc[0].to_numpy()
    assert np.allclose(bt.returns["spy"].iloc[:50], first)


def test_backtest_shrinkage_beats_sample_when_q_is_high():
    loadings = np.random.default_rng(1).uniform(0.5, 1.5, 50)
    df = _factor_returns(t=800, n=50, seed=17, loadings=loadings)
    bt = cv.covariance_backtest(df, window=60, horizon=20, periods_per_year=252)
    s = bt.summary()
    assert s.loc["sample", "realised_vol"] > 1.5 * s.loc["ledoit_wolf", "realised_vol"]
    # sample matrix badly under-forecasts its own optimised portfolio's risk
    assert s.loc["sample", "bias_ratio"] > 3
    assert s.loc["ledoit_wolf", "var_reduction"] > 0.5
    assert s.loc["ledoit_wolf", "p_value"] < 0.01
    assert np.isnan(s.loc["sample", "p_value"])
    assert bt.best() != "sample"
    assert s.loc["sample", "mean_turnover"] > s.loc["ledoit_wolf", "mean_turnover"]


def test_backtest_validation():
    df = _factor_returns(t=50, n=4)
    with pytest.raises(ValueError):
        cv.covariance_backtest(df, window=45, horizon=10)
    with pytest.raises(ValueError):
        cv.covariance_backtest(df, window=1)
    with pytest.raises(ValueError):
        cv.covariance_backtest(df, window=10, horizon=0)
    bt = cv.covariance_backtest(df.to_numpy(), window=20, horizon=10, estimators="oas")
    assert list(bt.returns.columns) == ["oas"]
    assert "var_reduction" in bt.summary().columns


def test_newey_west_matches_ols_tstat_with_zero_lags():
    rng = np.random.default_rng(18)
    d = rng.standard_normal(200) + 0.3
    t, p = cv._newey_west_tstat(d, 0)
    ref = d.mean() / (d.std(ddof=0) / np.sqrt(200))
    assert t == pytest.approx(ref)
    assert 0 <= p < 0.05


# --- plots --------------------------------------------------------------------


def test_plots_render():
    df = _factor_returns(t=300, n=20, seed=19)
    fig, ax = cv.eigen_spectrum_plot(df)
    assert "signal" in ax.get_title()
    fig, ax = cv.eigen_spectrum_plot(
        cv.eigen_spectrum(np.random.default_rng(0).normal(size=(200, 20)))
    )
    fig, ax = cv.shrinkage_spectrum_plot(df)
    assert len(ax.get_lines()) == len(cv.DEFAULT_ESTIMATORS)
    bt = cv.covariance_backtest(df, window=60, horizon=20)
    fig, ax = cv.backtest_volatility_plot(bt)
    assert len(ax.patches) == 2 * len(cv.DEFAULT_ESTIMATORS)
    fig, bt2 = cv.covariance_dashboard(df, window=60, horizon=20, periods_per_year=252)
    assert isinstance(bt2, cv.CovarianceBacktest)
    fig, bt3 = cv.covariance_dashboard(df.iloc[:30], window=25, horizon=20)
    assert bt3 is None
