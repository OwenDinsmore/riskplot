"""Tests for riskplot.charts.systemic (turbulence and absorption ratio)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

from riskplot.charts import systemic as sy  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _gaussian_panel(T=800, n=5, seed=0, scale=0.01):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    cov = a @ a.T / n + 0.5 * np.eye(n)
    x = rng.multivariate_normal(np.zeros(n), cov * scale**2, size=T)
    idx = pd.bdate_range("2015-01-01", periods=T)
    return pd.DataFrame(x, index=idx, columns=[f"a{i}" for i in range(n)])


def _one_factor(T=600, n=8, loading=1.0, noise=0.3, seed=1):
    rng = np.random.default_rng(seed)
    f = rng.normal(size=(T, 1))
    x = loading * f + noise * rng.normal(size=(T, n))
    idx = pd.bdate_range("2016-01-01", periods=T)
    return pd.DataFrame(x, index=idx, columns=[f"s{i}" for i in range(n)])


# ---------------------------------------------------------------------------
# Ledoit-Wolf
# ---------------------------------------------------------------------------


def _lw_reference(x):
    k, p = x.shape
    z = x - x.mean(axis=0)
    s = z.T @ z / k
    mu = np.trace(s) / p
    f = mu * np.eye(p)
    d2 = np.sum((s - f) ** 2)
    b_bar2 = sum(np.sum((np.outer(r, r) - s) ** 2) for r in z) / k**2
    delta = min(b_bar2, d2) / d2
    return delta * f + (1 - delta) * s, delta


def test_ledoit_wolf_matches_reference_loop():
    x = _gaussian_panel(T=60, n=6).to_numpy()
    cov, delta = sy.ledoit_wolf_shrinkage(x)
    ref_cov, ref_delta = _lw_reference(x)
    assert delta == pytest.approx(ref_delta, rel=1e-10)
    np.testing.assert_allclose(cov, ref_cov, rtol=1e-10)


def test_ledoit_wolf_intensity_tracks_sample_size():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(5000, 10))
    _, d_iid_long = sy.ledoit_wolf_shrinkage(x[:5000])
    _, d_iid_short = sy.ledoit_wolf_shrinkage(x[:30])
    assert 0.0 <= d_iid_long <= 1.0
    # Identity is the truth here, so short samples should shrink heavily.
    assert d_iid_short > 0.5
    f = _one_factor(T=2000, n=10, noise=0.2).to_numpy()
    _, d_factor = sy.ledoit_wolf_shrinkage(f)
    assert d_factor < 0.05


def test_ledoit_wolf_rejects_bad_input():
    with pytest.raises(ValueError):
        sy.ledoit_wolf_shrinkage(np.ones(5))
    with pytest.raises(ValueError):
        sy.ledoit_wolf_shrinkage(np.array([[1.0, np.nan], [2.0, 3.0]]))


# ---------------------------------------------------------------------------
# Turbulence
# ---------------------------------------------------------------------------


def test_turbulence_matches_manual_mahalanobis():
    df = _gaussian_panel(T=300, n=4)
    out = sy.turbulence_index(df, window=100)
    t = 250
    hist = df.iloc[t - 100 : t].to_numpy()
    mu = hist.mean(axis=0)
    cov = np.cov(hist, rowvar=False)
    dev = df.iloc[t].to_numpy() - mu
    d = dev @ np.linalg.inv(cov) @ dev
    mag = np.sum(dev**2 / np.diag(cov))
    row = out.iloc[t]
    assert row["turbulence"] == pytest.approx(d, rel=1e-9)
    assert row["turbulence_norm"] == pytest.approx(d / 4, rel=1e-9)
    assert row["magnitude"] == pytest.approx(mag / 4, rel=1e-9)
    assert row["correlation_surprise"] == pytest.approx(d / mag, rel=1e-9)
    assert row["p_value"] == pytest.approx(stats.chi2.sf(d, 4), rel=1e-9)
    assert row["n_obs"] == 100
    assert not row["singular"]


def test_turbulence_is_point_in_time():
    df = _gaussian_panel(T=400, n=3)
    base = sy.turbulence_index(df, window=120)
    shocked = df.copy()
    shocked.iloc[300:] *= 50.0
    after = sy.turbulence_index(shocked, window=120)
    pd.testing.assert_frame_equal(base.iloc[:300], after.iloc[:300])
    assert after["turbulence"].iloc[300] > 100 * base["turbulence"].iloc[300]


def test_turbulence_warmup_and_expanding_window():
    df = _gaussian_panel(T=200, n=3)
    out = sy.turbulence_index(df, window=50)
    assert out["turbulence"].iloc[:50].isna().all()
    assert out["turbulence"].iloc[50:].notna().all()
    assert (out["n_obs"].iloc[50:] == 50).all()
    exp = sy.turbulence_index(df, window=None, min_periods=30)
    assert exp["turbulence"].iloc[:30].isna().all()
    assert exp["n_obs"].iloc[30] == 30
    assert exp["n_obs"].iloc[-1] == 199


def test_turbulence_normalised_mean_near_one_under_normality():
    df = _gaussian_panel(T=3000, n=5, seed=7)
    out = sy.turbulence_index(df, window=500)
    norm = out["turbulence_norm"].dropna()
    # With estimated moments E[d/n] is slightly above 1.
    assert 0.95 < norm.mean() < 1.1
    p = out["p_value"].dropna()
    assert ((p >= 0) & (p <= 1)).all()
    assert abs((p < 0.05).mean() - 0.05) < 0.02


def test_correlation_surprise_detects_unusual_comovement():
    rng = np.random.default_rng(11)
    f = rng.normal(size=500)
    x = np.column_stack(
        [f + 0.1 * rng.normal(size=500), f + 0.1 * rng.normal(size=500)]
    )
    df = pd.DataFrame(x, columns=["stocks", "credit"])
    df.iloc[-2] = [2.0, 2.0]  # big but normal co-movement
    df.iloc[-1] = [2.0, -2.0]  # same size, opposite directions
    out = sy.turbulence_index(df, window=300)
    together, apart = out.iloc[-2], out.iloc[-1]
    assert together["magnitude"] == pytest.approx(apart["magnitude"], rel=0.1)
    assert together["correlation_surprise"] < 1.0
    assert apart["correlation_surprise"] > 20.0


def test_turbulence_skips_missing_rows():
    df = _gaussian_panel(T=200, n=3)
    df.iloc[120, 1] = np.nan
    out = sy.turbulence_index(df, window=50)
    assert np.isnan(out["turbulence"].iloc[120])
    assert out["n_obs"].iloc[120] == 0
    # The missing row is not part of the next window's estimation data.
    clean = df.drop(df.index[120])
    ref = sy.turbulence_index(clean, window=50)
    np.testing.assert_allclose(
        out["turbulence"].drop(df.index[120]).to_numpy(),
        ref["turbulence"].to_numpy(),
        equal_nan=True,
    )


def test_turbulence_singular_covariance_uses_pseudo_inverse():
    df = _gaussian_panel(T=200, n=3)
    df["dup"] = df["a0"]
    out = sy.turbulence_index(df, window=60)
    assert out["singular"].iloc[60:].all()
    assert np.isfinite(out["turbulence"].iloc[60:]).all()
    shrunk = sy.turbulence_index(df, window=60, shrinkage=0.1)
    assert not shrunk["singular"].any()
    assert (shrunk["shrinkage"].dropna() == 0.1).all()


def test_turbulence_ledoit_wolf_allows_short_windows():
    df = _gaussian_panel(T=200, n=10)
    with pytest.raises(ValueError, match="exceed the number of assets"):
        sy.turbulence_index(df, window=8)
    out = sy.turbulence_index(df, window=8, shrinkage="ledoit-wolf")
    vals = out["turbulence"].dropna()
    assert len(vals) == 192 and np.isfinite(vals).all()
    s = out["shrinkage"].dropna()
    assert ((s >= 0) & (s <= 1)).all()


def test_turbulence_percentile_is_point_in_time():
    df = _gaussian_panel(T=150, n=2)
    out = sy.turbulence_index(df, window=30)
    d = out["turbulence"].dropna()
    pct = out["percentile"].dropna()
    assert np.isnan(out["percentile"].loc[d.index[0]])
    t = d.index[40]
    past = d.loc[: d.index[39]]
    expected = (np.sum(past < d[t]) + 0.5 * np.sum(past == d[t])) / len(past)
    assert pct[t] == pytest.approx(expected)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window": 1},
        {"window": 50, "min_periods": 60},
        {"shrinkage": 1.5},
        {"shrinkage": "oas"},
        {"window": 2.5},
    ],
)
def test_turbulence_rejects_bad_parameters(kwargs):
    df = _gaussian_panel(T=100, n=2)
    with pytest.raises((ValueError, TypeError)):
        sy.turbulence_index(df, **kwargs)


def test_turbulence_rejects_bad_returns():
    with pytest.raises(ValueError):
        sy.turbulence_index(pd.DataFrame({"a": [1.0, np.inf] * 50}), window=10)
    dup = pd.DataFrame(np.ones((5, 2)), columns=["a", "a"])
    with pytest.raises(ValueError):
        sy.turbulence_index(dup)


def test_turbulence_accepts_series_and_arrays():
    df = _gaussian_panel(T=120, n=2)
    s = sy.turbulence_index(df["a0"], window=30)
    z = (df["a0"] - df["a0"].iloc[90 - 30 : 90].mean()) / df["a0"].iloc[60:90].std()
    assert s["turbulence"].iloc[90] == pytest.approx(z.iloc[90] ** 2)
    np.testing.assert_allclose(s["correlation_surprise"].dropna(), 1.0, rtol=1e-12)
    arr = sy.turbulence_index(df.to_numpy(), window=30)
    assert len(arr) == 120


# ---------------------------------------------------------------------------
# Turbulent periods / regimes
# ---------------------------------------------------------------------------


def test_turbulent_periods_full_sample_share_and_episodes():
    df = _gaussian_panel(T=600, n=4)
    out = sy.turbulence_index(df, window=100)
    flags, ep = sy.turbulent_periods(out, quantile=0.8, method="full")
    valid = out["turbulence"].notna()
    assert flags[valid].mean() == pytest.approx(0.2, abs=0.01)
    assert not flags[~valid].any()
    assert ep["length"].sum() == flags.sum()
    for _, e in ep.iterrows():
        seg = flags.loc[e["start"] : e["end"]]
        assert seg.all() and len(seg) == e["length"]
        assert out.loc[e["peak_date"], "turbulence"] == e["peak"]


def test_turbulent_periods_expanding_has_no_lookahead():
    df = _gaussian_panel(T=500, n=3)
    out = sy.turbulence_index(df, window=100)
    flags, _ = sy.turbulent_periods(out, quantile=0.9)
    shocked = out.copy()
    shocked.loc[shocked.index[400:], "turbulence"] *= 100
    flags2, _ = sy.turbulent_periods(shocked, quantile=0.9)
    pd.testing.assert_series_equal(flags.iloc[:400], flags2.iloc[:400])
    # Manual check of one date.
    d = out["turbulence"]
    t = 300
    thr = d.iloc[:t].dropna().quantile(0.9)
    assert flags.iloc[t] == (d.iloc[t] > thr)


def test_turbulent_periods_chi2_threshold():
    df = _gaussian_panel(T=400, n=3)
    out = sy.turbulence_index(df, window=100)
    flags, _ = sy.turbulent_periods(out, quantile=0.95, method="chi2")
    thr = stats.chi2.ppf(0.95, 3)
    expected = out["turbulence"] > thr
    pd.testing.assert_series_equal(flags, expected.rename("turbulent"))
    with pytest.raises(ValueError, match="n_assets"):
        sy.turbulent_periods(out["turbulence"], method="chi2")
    with pytest.raises(ValueError):
        sy.turbulent_periods(out, method="bogus")
    with pytest.raises(ValueError):
        sy.turbulent_periods(out, quantile=1.0)


def test_turbulent_periods_no_flags_gives_empty_episodes():
    s = pd.Series(np.ones(50))
    flags, ep = sy.turbulent_periods(s, method="full")
    assert not flags.any()
    assert ep.empty and list(ep.columns) == [
        "start",
        "end",
        "length",
        "peak_date",
        "peak",
    ]


def test_regime_performance_matches_manual():
    df = _gaussian_panel(T=300, n=2)
    flags = pd.Series(np.arange(300) % 5 == 0, index=df.index)
    perf = sy.regime_performance(df, flags, periods_per_year=252)
    r = df["a1"][flags]
    row = perf.loc[("a1", "turbulent")]
    assert row["ann_return"] == pytest.approx(r.mean() * 252)
    assert row["ann_vol"] == pytest.approx(r.std() * np.sqrt(252))
    assert row["sharpe"] == pytest.approx(row["ann_return"] / row["ann_vol"])
    assert row["n"] == 60 and row["share"] == pytest.approx(0.2)
    with pytest.raises(ValueError, match="cover"):
        sy.regime_performance(df, flags.iloc[:100])


# ---------------------------------------------------------------------------
# Absorption ratio
# ---------------------------------------------------------------------------


def test_absorption_ratio_matches_manual_eigendecomposition():
    df = _gaussian_panel(T=300, n=6)
    out = sy.absorption_ratio(df, window=100, n_components=2, long=50, short=5)
    t = 250
    w = df.iloc[t - 99 : t + 1].to_numpy()
    eig = np.sort(np.linalg.eigvalsh(np.cov(w, rowvar=False)))[::-1]
    assert out["absorption_ratio"].iloc[t] == pytest.approx(eig[:2].sum() / eig.sum())
    assert out["first_eigen_share"].iloc[t] == pytest.approx(eig[0] / eig.sum())
    assert out["absorption_ratio"].iloc[:99].isna().all()
    assert out.attrs["n_components"] == 2


def test_absorption_ratio_high_for_one_factor_market():
    tight = sy.absorption_ratio(_one_factor(noise=0.2), window=200)
    loose = sy.absorption_ratio(
        pd.DataFrame(np.random.default_rng(0).normal(size=(600, 8))), window=200
    )
    # default k = ceil(8 / 5) = 2
    assert tight["absorption_ratio"].dropna().min() > 0.9
    assert loose["absorption_ratio"].dropna().mean() == pytest.approx(
        0.25 + 0.1, abs=0.1
    )


def test_absorption_ratio_correlation_method_is_scale_invariant():
    df = _gaussian_panel(T=300, n=5)
    scaled = df * np.array([1, 10, 100, 0.1, 5])
    a = sy.absorption_ratio(df, window=100, method="correlation", long=20)
    b = sy.absorption_ratio(scaled, window=100, method="correlation", long=20)
    np.testing.assert_allclose(a["absorption_ratio"], b["absorption_ratio"], rtol=1e-9)
    c = sy.absorption_ratio(scaled, window=100, long=20)
    assert c["absorption_ratio"].dropna().min() > 0.95


def test_absorption_ratio_halflife_weights_recent_data():
    rng = np.random.default_rng(5)
    calm = rng.normal(size=(400, 6))
    f = rng.normal(size=(100, 1))
    stressed = f + 0.2 * rng.normal(size=(100, 6))
    df = pd.DataFrame(np.vstack([calm, stressed]))
    flat = sy.absorption_ratio(df, window=400, long=20)
    ewma = sy.absorption_ratio(df, window=400, halflife=30, long=20)
    assert ewma["absorption_ratio"].iloc[-1] > flat["absorption_ratio"].iloc[-1] + 0.2


def test_absorption_ratio_shift_formula():
    df = _gaussian_panel(T=400, n=4)
    out = sy.absorption_ratio(df, window=100, n_components=1, short=5, long=40)
    a = out["absorption_ratio"].dropna()
    t = a.index[-1]
    expected = (a.iloc[-5:].mean() - a.iloc[-40:].mean()) / a.iloc[-40:].std()
    assert out.loc[t, "shift"] == pytest.approx(expected)
    assert out["shift"].notna().sum() == len(a) - 39


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_components": 4},
        {"window": 50, "min_periods": 60},
        {"halflife": 0},
        {"method": "spearman"},
        {"short": 20, "long": 20},
    ],
)
def test_absorption_ratio_rejects_bad_parameters(kwargs):
    df = _gaussian_panel(T=100, n=4)
    params = {"window": 50, **kwargs}
    with pytest.raises(ValueError):
        sy.absorption_ratio(df, **params)


def test_absorption_ratio_needs_two_assets():
    with pytest.raises(ValueError):
        sy.absorption_ratio(pd.DataFrame({"a": np.arange(10.0)}), window=5)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["expanding", "full", "chi2"])
def test_turbulence_plot(method):
    df = _gaussian_panel(T=300, n=3)
    out = sy.turbulence_index(df, window=60)
    fig, ax = sy.turbulence_plot(out, method=method, smooth=10, log=True)
    assert ax.get_yscale() == "log"
    assert len(ax.lines) >= 3
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "turbulence / n" in labels


def test_correlation_surprise_plot_labels_top_dates():
    df = _gaussian_panel(T=200, n=3)
    out = sy.turbulence_index(df, window=60)
    fig, ax = sy.correlation_surprise_plot(out, highlight=3)
    assert len(ax.texts) == 3
    empty = sy.turbulence_index(df.iloc[:50], window=60, min_periods=60)
    fig, ax = sy.correlation_surprise_plot(empty)
    assert "no turbulence" in ax.texts[0].get_text()


def test_absorption_ratio_plot_returns_twin_axes():
    out = sy.absorption_ratio(_one_factor(), window=100, long=50)
    fig, (ax, ax2) = sy.absorption_ratio_plot(out, shift_threshold=0.5)
    assert ax2 is not ax
    assert ax.get_ylabel() == "share of variance"


def test_regime_performance_plot_and_bad_metric():
    df = _gaussian_panel(T=200, n=3)
    flags = pd.Series(np.arange(200) % 4 == 0, index=df.index)
    perf = sy.regime_performance(df, flags)
    fig, ax = sy.regime_performance_plot(perf, metric="sharpe")
    assert len(ax.patches) == 6
    assert [t.get_text() for t in ax.get_xticklabels()] == list(df.columns)
    with pytest.raises(ValueError):
        sy.regime_performance_plot(perf, metric="nope")


def test_systemic_risk_dashboard():
    df = _gaussian_panel(T=500, n=5)
    fig, axes, res = sy.systemic_risk_dashboard(
        df, turbulence_window=100, ar_window=100
    )
    assert set(axes) == {
        "turbulence",
        "correlation_surprise",
        "absorption",
        "absorption_shift",
        "regimes",
    }
    assert set(res) == {"turbulence", "absorption", "regimes"}
    assert res["turbulence"]["shrinkage"].dropna().between(0, 1).all()


def test_exported_from_charts_package():
    import riskplot.charts as charts

    for name in sy.__all__:
        assert getattr(charts, name) is getattr(sy, name)
