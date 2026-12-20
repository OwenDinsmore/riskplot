"""Tests for riskplot.charts.dependence (tail dependence / empirical copula)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_normal, norm
from scipy.stats import t as student_t

import riskplot
from riskplot.charts.dependence import (
    copula_scatter,
    gaussian_tail_dependence,
    pseudo_observations,
    tail_dependence,
    tail_dependence_heatmap,
    tail_dependence_matrix,
    tail_dependence_plot,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _gaussian(n=4000, rho=0.5, seed=0):
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], n)


def _student(n=4000, rho=0.5, nu=3, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], n)
    return z * np.sqrt(nu / rng.chisquare(nu, n))[:, None]


# --------------------------------------------------------------------------
# Gaussian benchmark
# --------------------------------------------------------------------------


@pytest.mark.parametrize("rho", [-0.6, -0.2, 0.0, 0.3, 0.7, 0.95])
@pytest.mark.parametrize("q", [0.01, 0.05, 0.25, 0.5])
def test_gaussian_benchmark_matches_bivariate_normal_cdf(rho, q):
    z = norm.ppf(q)
    ref = multivariate_normal([0, 0], [[1, rho], [rho, 1]]).cdf([z, z]) / q
    assert gaussian_tail_dependence(rho, q)[0] == pytest.approx(ref, abs=2e-4)


def test_gaussian_benchmark_limits():
    q = np.array([0.01, 0.1, 0.4])
    np.testing.assert_allclose(gaussian_tail_dependence(0.0, q), q)
    np.testing.assert_allclose(gaussian_tail_dependence(1.0, q), 1.0)
    np.testing.assert_allclose(gaussian_tail_dependence(-1.0, q), 0.0)
    # vanishes in the far tail for any rho < 1
    assert gaussian_tail_dependence(0.5, 1e-6)[0] < 0.05
    with pytest.raises(ValueError):
        gaussian_tail_dependence(1.5, 0.1)
    with pytest.raises(ValueError):
        gaussian_tail_dependence(0.5, 0.0)


# --------------------------------------------------------------------------
# Estimators
# --------------------------------------------------------------------------


def test_pseudo_observations_are_ranks_in_unit_interval():
    x = np.array([3.0, 1.0, 2.0, 2.0, 10.0, -5.0, 0.0, 7.0, 8.0, 9.0])
    u, v = pseudo_observations(x, -x)
    assert np.all((u > 0) & (u < 1))
    assert u[5] == pytest.approx(1 / 11) and u[4] == pytest.approx(10 / 11)
    assert u[2] == u[3]  # ties share the average rank
    np.testing.assert_allclose(u + v, 1.0)


def test_lambda_matches_direct_count():
    xy = _gaussian(n=1000, seed=1)
    df = tail_dependence(xy[:, 0], xy[:, 1], [0.05, 0.1])
    u, v = pseudo_observations(xy[:, 0], xy[:, 1])
    for _, row in df.iterrows():
        q = row["q"]
        if row["tail"] == "lower":
            joint = np.sum((u <= q) & (v <= q))
        else:
            joint = np.sum((u > 1 - q) & (v > 1 - q))
        assert row["n_joint"] == joint
        assert row["lambda"] == pytest.approx(joint / (1000 * q))
        assert row["independence"] == q
        assert row["n_expected_indep"] == pytest.approx(1000 * q * q)


def test_comonotone_and_independent_extremes():
    rng = np.random.default_rng(2)
    x = rng.normal(size=2000)
    co = tail_dependence(x, np.exp(x), [0.05])
    assert (co["lambda"] == 1.0).all()  # monotone transform: perfect dependence
    anti = tail_dependence(x, -x, [0.05])
    assert (anti["lambda"] == 0.0).all()
    ind = tail_dependence(x, rng.normal(size=2000), [0.2])
    assert ind["lambda"].to_numpy() == pytest.approx([0.2, 0.2], abs=0.06)


def test_invariant_to_monotone_margins():
    xy = _student(n=1500, seed=3)
    a = tail_dependence(xy[:, 0], xy[:, 1], [0.05, 0.2])
    b = tail_dependence(np.exp(xy[:, 0]), xy[:, 1] ** 3, [0.05, 0.2])
    np.testing.assert_allclose(a["lambda"], b["lambda"])
    assert a.attrs["kendall_tau"] == pytest.approx(b.attrs["kendall_tau"])


def test_gaussian_data_tracks_benchmark_student_t_exceeds_it():
    gauss = tail_dependence(*_gaussian(n=20000, seed=4).T, [0.02], tail="lower")
    assert gauss["excess"].iat[0] == pytest.approx(0.0, abs=0.06)
    stud = tail_dependence(*_student(n=20000, seed=4).T, [0.02], tail="lower")
    assert stud["excess"].iat[0] > 0.08
    # t-copula asymptotic lambda = 2 t_{nu+1}(-sqrt((nu+1)(1-rho)/(1+rho)))
    lam_t = 2 * student_t.cdf(-np.sqrt(4 * 0.5 / 1.5), df=4)
    assert stud["lambda"].iat[0] == pytest.approx(lam_t, abs=0.08)


def test_kendall_rho_mapping():
    df = tail_dependence(*_gaussian(n=8000, rho=0.6, seed=5).T, [0.1])
    assert df.attrs["gaussian_rho"] == pytest.approx(0.6, abs=0.03)
    assert df.attrs["gaussian_rho"] == pytest.approx(
        np.sin(np.pi * df.attrs["kendall_tau"] / 2)
    )


def test_bootstrap_interval_is_seeded_and_brackets_estimate():
    x, y = _student(n=800, seed=6).T
    a = tail_dependence(x, y, [0.05, 0.1, 0.2], n_bootstrap=100, seed=7)
    b = tail_dependence(x, y, [0.05, 0.1, 0.2], n_bootstrap=100, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert (a["ci_low"] <= a["ci_high"]).all()
    assert (
        (a["ci_low"] <= a["lambda"] + 0.02) & (a["lambda"] - 0.02 <= a["ci_high"])
    ).all()
    assert "ci_low" not in tail_dependence(x, y, [0.1]).columns


def test_exceedance_correlation():
    x, y = _gaussian(n=6000, rho=0.8, seed=8).T
    df = tail_dependence(x, y, [0.25], tail="upper")
    # Inside the corner the conditional correlation is below the global 0.8
    assert 0.0 < df["exceedance_corr"].iat[0] < 0.8
    tiny = tail_dependence(x[:50], -y[:50], [0.02])
    assert tiny["exceedance_corr"].isna().all()  # too few joint points


def test_series_are_aligned_and_missing_pairs_dropped():
    idx = pd.date_range("2020-01-01", periods=300)
    x, y = _gaussian(n=300, seed=9).T
    sx = pd.Series(x, index=idx)
    sy = pd.Series(y, index=idx)[::-1]  # reversed order, same labels
    aligned = tail_dependence(sx, sy, [0.1])
    ref = tail_dependence(x, y, [0.1])
    np.testing.assert_allclose(aligned["lambda"], ref["lambda"])
    x2 = x.copy()
    x2[:5] = np.nan
    with pytest.warns(UserWarning, match="dropped 5 pair"):
        df = tail_dependence(x2, y, [0.1])
    assert df.attrs["n"] == 295


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"quantiles": [0.0]}, "quantiles"),
        ({"quantiles": [0.6]}, "quantiles"),
        ({"quantiles": []}, "quantiles"),
        ({"tail": "left"}, "tail"),
        ({"n_bootstrap": -1}, "n_bootstrap"),
        ({"confidence": 1.0}, "confidence"),
    ],
)
def test_bad_parameters(kwargs, match):
    x, y = _gaussian(n=100).T
    with pytest.raises(ValueError, match=match):
        tail_dependence(x, y, **kwargs)


def test_bad_inputs():
    with pytest.raises(ValueError, match="same length"):
        tail_dependence(np.arange(20), np.arange(21))
    with pytest.raises(ValueError, match="at least 10"):
        tail_dependence(np.arange(5), np.arange(5))
    with pytest.raises(ValueError, match="vary"):
        tail_dependence(np.ones(50), np.arange(50))


def test_default_quantile_grid():
    df = tail_dependence(*_gaussian(n=500).T)
    q = df.loc[df["tail"] == "lower", "q"].to_numpy()
    assert q.min() == pytest.approx(0.01) and q.max() == pytest.approx(0.5)
    assert set(df["tail"]) == {"lower", "upper"}


# --------------------------------------------------------------------------
# Matrix
# --------------------------------------------------------------------------


def _panel(n=1500, seed=10):
    rng = np.random.default_rng(seed)
    g = _gaussian(n=n, rho=0.5, seed=seed)
    t = _student(n=n, rho=0.5, seed=seed + 1)
    return pd.DataFrame(
        {
            "g1": g[:, 0],
            "g2": g[:, 1],
            "t1": t[:, 0],
            "t2": t[:, 1],
            "noise": rng.normal(size=n),
        }
    )


def test_matrix_is_symmetric_and_matches_pairwise():
    data = _panel()
    m = tail_dependence_matrix(data, 0.05)
    assert list(m.columns) == list(data.columns)
    np.testing.assert_allclose(m.to_numpy(), m.to_numpy().T)
    assert (np.diag(m) == 1).all()
    pair = tail_dependence(data["t1"], data["t2"], [0.05], tail="lower")
    assert m.loc["t1", "t2"] == pytest.approx(pair["lambda"].iat[0])
    ex = tail_dependence_matrix(data, 0.05, excess=True)
    assert (np.diag(ex) == 0).all()
    assert ex.loc["t1", "t2"] == pytest.approx(pair["excess"].iat[0])
    assert ex.loc["t1", "t2"] > ex.loc["g1", "g2"]


def test_matrix_pairwise_complete_and_min_periods():
    data = _panel(n=200)
    data.loc[:179, "noise"] = np.nan  # only 20 rows left for noise pairs
    m = tail_dependence_matrix(data, 0.1, min_periods=30)
    assert m["noise"].drop("noise").isna().all()
    assert np.isfinite(m.loc["g1", "t1"])


def test_matrix_validation():
    with pytest.raises(TypeError):
        tail_dependence_matrix(np.zeros((10, 2)))
    with pytest.raises(ValueError, match="two columns"):
        tail_dependence_matrix(pd.DataFrame({"a": range(50)}))
    dup = pd.DataFrame(np.zeros((40, 2)), columns=["a", "a"])
    with pytest.raises(ValueError, match="duplicate"):
        tail_dependence_matrix(dup)
    with pytest.raises(ValueError, match="single"):
        tail_dependence_matrix(_panel(), [0.05, 0.1])
    with pytest.raises(ValueError, match="tail"):
        tail_dependence_matrix(_panel(), tail="both")


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------


def test_copula_scatter():
    x, y = _student(n=1000, seed=11).T
    ax = copula_scatter(pd.Series(x, name="SPX"), pd.Series(y, name="HY"), q=0.05)
    assert ax.get_xlabel() == "SPX (rank)" and ax.get_ylabel() == "HY (rank)"
    assert len(ax.patches) == 2
    corner = ax.collections[1].get_offsets()
    stats = ax.tail_dependence
    assert len(corner) == stats["n_joint"].sum()
    assert any("lower:" in t.get_text() for t in ax.texts)


def test_tail_dependence_plot_lines_and_bands():
    x, y = _student(n=600, seed=12).T
    ax = tail_dependence_plot(x, y, n_bootstrap=30)
    labels = [line.get_label() for line in ax.get_lines()]
    assert "lower tail (empirical)" in labels and "upper tail (empirical)" in labels
    assert any(lbl.startswith("Gaussian copula") for lbl in labels)
    assert "independence" in labels
    assert len(ax.collections) == 2  # one band per tail
    one = tail_dependence_plot(x, y, tail="upper", n_bootstrap=0)
    assert len(one.collections) == 0
    assert set(one.tail_dependence["tail"]) == {"upper"}


def test_heatmap_and_excess_heatmap():
    data = _panel()
    ax = tail_dependence_heatmap(data, 0.05)
    assert [t.get_text() for t in ax.get_xticklabels()] == list(data.columns)
    assert len(ax.texts) == 5 * 4
    _, ax2 = plt.subplots()
    out = tail_dependence_heatmap(data, 0.05, excess=True, ax=ax2)
    assert out is ax2
    vmin, vmax = out.images[0].get_clim()
    assert vmin == pytest.approx(-vmax)
    assert "excess" in out.get_title()


def test_exported_at_top_level():
    for name in (
        "tail_dependence",
        "tail_dependence_matrix",
        "copula_scatter",
        "tail_dependence_plot",
        "tail_dependence_heatmap",
    ):
        assert name in riskplot.__all__
        assert getattr(riskplot, name) is getattr(riskplot.charts, name)
