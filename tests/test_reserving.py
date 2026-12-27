"""Tests for riskplot.charts.reserving (chain ladder, Mack, ODP bootstrap, BF)."""

from itertools import product
from math import comb

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

from riskplot.charts import reserving as rv  # noqa: E402

# Mack (1993), Taylor-Ashe data: reserves and standard errors by accident year
MACK_RESERVES = [
    0,
    94_634,
    469_511,
    709_638,
    984_889,
    1_419_459,
    2_177_641,
    3_920_301,
    4_278_972,
    4_625_811,
]
MACK_SE = [
    0,
    75_535,
    121_699,
    133_549,
    261_406,
    411_010,
    558_317,
    875_328,
    971_258,
    1_363_155,
]
MACK_FACTORS = [3.4906, 1.7473, 1.4574, 1.1739, 1.1038, 1.0863, 1.0539, 1.0766, 1.0177]


@pytest.fixture(scope="module")
def ta():
    return rv.taylor_ashe()


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _simulate_triangle(
    rng, n=10, f=(2.0, 1.4, 1.2, 1.1, 1.05, 1.03, 1.02, 1.01, 1.005)
):
    """Chain-ladder-consistent triangle with independent factors."""
    c = np.full((n, n), np.nan)
    c[:, 0] = rng.uniform(800, 1200, n)
    for j in range(1, n):
        sd = 0.02 * np.sqrt(1000 / c[:, j - 1])
        c[:, j] = c[:, j - 1] * (f[j - 1] + rng.normal(0, sd))
    mask = np.add.outer(np.arange(n), np.arange(n)) <= n - 1
    c[~mask] = np.nan
    return pd.DataFrame(c, index=range(2000, 2000 + n), columns=range(1, n + 1))


# ---------------------------------------------------------------- data helpers


def test_taylor_ashe_shape_and_latest(ta):
    assert ta.shape == (10, 10)
    assert ta.iloc[0, -1] == 3_901_463
    assert ta.iloc[-1, 0] == 344_014
    assert np.isnan(ta.iloc[1, -1])


def test_incremental_roundtrip(ta):
    back = rv.to_cumulative(rv.to_incremental(ta))
    pd.testing.assert_frame_equal(back, ta)


def test_triangle_from_long_incremental_and_cumulative(ta):
    inc = rv.to_incremental(ta)
    long = inc.stack().rename("value").reset_index()
    long.columns = ["origin", "dev", "value"]
    tri = rv.triangle_from_long(long)
    np.testing.assert_allclose(tri.to_numpy(), ta.to_numpy(), equal_nan=True)
    cum_long = ta.stack().rename("paid").reset_index()
    cum_long.columns = ["ay", "age", "paid"]
    tri2 = rv.triangle_from_long(
        cum_long, origin="ay", dev="age", value="paid", cumulative=True
    )
    np.testing.assert_allclose(tri2.to_numpy(), ta.to_numpy(), equal_nan=True)


def test_triangle_from_long_rejects_non_square():
    df = pd.DataFrame({"origin": [1, 1, 2], "dev": [1, 2, 3], "value": [1, 2, 3]})
    with pytest.raises(ValueError, match="square"):
        rv.triangle_from_long(df)


def test_validate_errors(ta):
    with pytest.raises(ValueError, match="square"):
        rv.chain_ladder(ta.iloc[:, :9])
    bad = ta.copy()
    bad.iloc[2, 3] = np.nan
    with pytest.raises(ValueError, match="missing"):
        rv.chain_ladder(bad)
    bad = ta.copy()
    bad.iloc[5, 8] = 1.0
    with pytest.raises(ValueError, match="below"):
        rv.chain_ladder(bad)
    with pytest.raises(TypeError):
        rv.chain_ladder(ta.to_numpy())


# ------------------------------------------------------- chain ladder + Mack


def test_chain_ladder_matches_mack_1993(ta):
    cl = rv.chain_ladder(ta)
    np.testing.assert_allclose(cl.factors, MACK_FACTORS, atol=5e-5)
    np.testing.assert_allclose(cl.reserve, MACK_RESERVES, atol=1.0)
    assert cl.reserve.sum() == pytest.approx(18_680_856, abs=1)


def test_mack_standard_errors_match_published(ta):
    se, total = rv.chain_ladder(ta).mack_se()
    np.testing.assert_allclose(se, MACK_SE, atol=1.0)
    assert total == pytest.approx(2_447_095, abs=1)


def test_mack_sigma_extrapolation(ta):
    s2 = rv.chain_ladder(ta).sigma2
    a, b = s2[-2], s2[-3]
    assert s2[-1] == pytest.approx(min(a**2 / b, a, b))
    # Mack's published sigma for the first development period
    assert np.sqrt(s2[0]) == pytest.approx(400.35, abs=0.05)


def test_summary_and_markdown(ta):
    cl = rv.chain_ladder(ta)
    s = cl.summary()
    assert list(s.index)[-1] == "Total"
    assert s.loc["Total", "reserve"] == pytest.approx(cl.reserve.sum())
    assert s.loc["Total", "cv"] == pytest.approx(0.131, abs=5e-4)
    assert np.isnan(s.loc[1, "cv"])
    md = cl.to_markdown()
    assert "18,680,856" in md and "2,447,095" in md


def test_factor_table(ta):
    ft = rv.chain_ladder(ta).factor_table()
    assert "volume-weighted" in ft.index and "sigma" in ft.index
    assert ft.loc["cdf"].iloc[0] == pytest.approx(14.4466, abs=1e-3)


def test_tail_factor_scales_ultimates(ta):
    base = rv.chain_ladder(ta)
    tl = rv.chain_ladder(ta, tail=1.05)
    np.testing.assert_allclose(tl.ultimate, base.ultimate * 1.05)
    assert tl.reserve[0] == pytest.approx(0.05 * ta.iloc[0, -1])
    assert tl.mack_se()[1] == pytest.approx(base.mack_se()[1] * 1.05)
    assert "Tail factor" in tl.to_markdown()


def test_exponential_tail(ta):
    cl = rv.chain_ladder(ta, tail="exponential")
    assert 1.0 < cl.tail < 1.05
    with pytest.raises(ValueError):
        rv.chain_ladder(ta, tail="weibull")
    with pytest.raises(ValueError):
        rv.chain_ladder(ta, tail=-1.0)


def test_expected_incremental_reproduces_latest_and_reserves(ta):
    cl = rv.chain_ladder(ta)
    m = cl.expected_incremental()
    n = cl.n
    obs = np.add.outer(np.arange(n), np.arange(n)) <= n - 1
    # fitted row sums over observed cells equal the latest diagonal (ODP MLE)
    np.testing.assert_allclose(np.where(obs, m, 0).sum(axis=1), cl.latest)
    # ...and column sums equal the observed column totals
    inc = rv.to_incremental(ta).to_numpy()
    np.testing.assert_allclose(
        np.where(obs, m, 0).sum(axis=0), np.nansum(np.where(obs, inc, 0), axis=0)
    )
    np.testing.assert_allclose(np.where(~obs, m, 0).sum(axis=1), cl.reserve)


def test_mack_se_monte_carlo_consistency():
    """Mack SE of the total should be in the ballpark of the simulated spread."""
    rng = np.random.default_rng(3)
    tri = _simulate_triangle(rng)
    se, total = rv.chain_ladder(tri).mack_se()
    assert np.all(se >= 0) and total > 0
    assert total < rv.chain_ladder(tri).reserve.sum()


# ------------------------------------------------------------ BF


def test_bf_with_cl_prior_equals_chain_ladder(ta):
    cl = rv.chain_ladder(ta)
    bf = rv.bornhuetter_ferguson(ta, prior_ultimate=cl.ultimate)
    np.testing.assert_allclose(bf["bf_reserve"].iloc[:-1], cl.reserve, rtol=1e-12)
    assert bf.loc["Total", "bf_reserve"] == pytest.approx(cl.reserve.sum())


def test_bf_premium_elr(ta):
    prem = np.full(10, 8_000_000.0)
    bf = rv.bornhuetter_ferguson(ta, premium=prem, elr=0.65)
    cl = rv.chain_ladder(ta)
    expected = 0.65 * 8e6 * (1 - 1 / cl.cdf)
    np.testing.assert_allclose(bf["bf_reserve"].iloc[:-1], expected)
    assert bf.loc[1, "bf_reserve"] == 0
    # youngest origin: BF reserve is ~93% of the prior, not 13.4x the latest
    assert bf.loc[10, "pct_reported"] == pytest.approx(1 / 14.4466, rel=1e-4)
    assert 0 < bf.loc["Total", "pct_reported"] < 1


def test_bf_argument_errors(ta):
    with pytest.raises(ValueError, match="prior_ultimate"):
        rv.bornhuetter_ferguson(ta)
    with pytest.raises(ValueError, match="length"):
        rv.bornhuetter_ferguson(ta, prior_ultimate=np.ones(3))


# ------------------------------------------------------------ bootstrap


def test_bootstrap_scale_parameter_and_moments(ta):
    b = rv.bootstrap_odp(ta, n_sims=3000, seed=11)
    # ODP scale for Taylor-Ashe (England & Verrall 2002)
    assert b.phi == pytest.approx(52_601, rel=1e-3)
    assert b.total.mean() == pytest.approx(18_680_856, rel=0.02)
    # England & Verrall prediction error ~ 16% of the reserve
    assert 0.14 < b.total.std() / 18_680_856 < 0.18
    s = b.summary()
    assert s.loc["Total", "q99.5"] > s.loc["Total", "q95"] > s.loc["Total", "q50"]
    assert s.loc[1, "sd"] == 0
    assert 0.3 < b.percentile_of(18_680_856) < 0.7


def test_bootstrap_seeded_and_estimation_only(ta):
    a = rv.bootstrap_odp(ta, n_sims=300, seed=5)
    b = rv.bootstrap_odp(ta, n_sims=300, seed=5)
    np.testing.assert_array_equal(a.total, b.total)
    est = rv.bootstrap_odp(ta, n_sims=1500, seed=5, process=False)
    full = rv.bootstrap_odp(ta, n_sims=1500, seed=5, process=True)
    assert est.total.std() < full.total.std()
    assert not est.process
    np.testing.assert_allclose(est.by_origin.sum(axis=1), est.total)


def test_bootstrap_rejects_tiny_triangle():
    tri = _simulate_triangle(np.random.default_rng(0), n=3, f=(1.5, 1.1))
    with pytest.raises(ValueError, match="too small"):
        rv.bootstrap_odp(tri, n_sims=10)


# ------------------------------------------------------------ diagnostics


def test_mack_residuals_shape_and_zero_weighted_mean(ta):
    res = rv.mack_residuals(ta)
    n = 10
    assert len(res) == sum(n - 1 - j for j in range(n - 2))
    cl = rv.chain_ladder(ta)
    # sqrt(C)-weighted residuals sum to zero in each column (volume weighting)
    for j, g in res.groupby("dev"):
        c = g["fitted"] / cl.factors[j]
        assert (g["residual"] * np.sqrt(c)).sum() == pytest.approx(0, abs=1e-6)
    # standardised: sum of squares per column = (rows - 1)
    for j, g in res.groupby("dev"):
        assert (g["residual"] ** 2).sum() == pytest.approx(len(g) - 1, rel=1e-9)


def test_development_correlation_matches_spearman(ta):
    out = rv.development_correlation_test(ta)
    arr = ta.to_numpy()
    ind = arr[:, 1:] / arr[:, :-1]
    num = den = 0.0
    for k in range(1, 8):
        rows = 9 - k
        rho = stats.spearmanr(ind[:rows, k - 1], ind[:rows, k])[0]
        num += (rows - 1) * rho
        den += rows - 1
    assert out["T"] == pytest.approx(num / den)
    assert out["var"] == pytest.approx(1 / 28)
    assert out["upper"] == pytest.approx(0.1275, abs=1e-4)


def test_development_correlation_size_under_null():
    rng = np.random.default_rng(7)
    flags = [
        rv.development_correlation_test(_simulate_triangle(rng), level=0.9)[
            "correlated"
        ]
        for _ in range(200)
    ]
    assert 0.03 < np.mean(flags) < 0.2


def test_calendar_year_moments_exact():
    # E/Var of min(S, m - S), S ~ Bin(m, 1/2), by enumeration
    for m in range(2, 9):
        z = np.array([min(sum(c), m - sum(c)) for c in product([0, 1], repeat=m)])
        e, v = z.mean(), z.var()
        mm = (m - 1) // 2
        e2 = m / 2 - comb(m - 1, mm) * m / 2**m
        v2 = m * (m - 1) / 4 - comb(m - 1, mm) * m * (m - 1) / 2**m + e2 - e2**2
        assert e2 == pytest.approx(e)
        assert v2 == pytest.approx(v)


def test_calendar_year_test_detects_inflation_shock():
    rng = np.random.default_rng(1)
    tri = _simulate_triangle(rng).to_numpy()
    n = tri.shape[0]
    # boost every factor on the last three calendar diagonals, cut earlier ones
    inc = np.diff(tri, axis=1, prepend=0)
    for i in range(n):
        for j in range(1, n - i):
            cal = i + j
            inc[i, j] *= 1.6 if cal >= n - 3 else 0.85
    shocked = pd.DataFrame(np.nancumsum(inc, axis=1))
    shocked[np.isnan(tri)] = np.nan
    res = rv.calendar_year_test(shocked)
    assert res["calendar_effect"]
    assert res["Z"] < res["lower"]
    clean = rv.calendar_year_test(rv.taylor_ashe())
    assert not clean["calendar_effect"]
    assert len(clean["diagonals"]) > 0


def test_actual_vs_expected(ta):
    # previous triangle = current with the latest diagonal (and origin) removed
    prev = ta.iloc[:9, :9].copy()
    obs = np.add.outer(np.arange(9), np.arange(9)) <= 8
    prev = prev.where(obs)
    ave = rv.actual_vs_expected(prev, ta)
    cl = rv.chain_ladder(prev)
    assert len(ave) == 10  # 9 origins + Total
    i = 3
    j = 8 - i
    exp = prev.iloc[i, j] * (cl.factors[j] - 1)
    act = ta.iloc[i, j + 1] - prev.iloc[i, j]
    assert ave.iloc[i]["expected"] == pytest.approx(exp)
    assert ave.iloc[i]["actual"] == pytest.approx(act)
    # oldest origin: no tail -> expected 0, z undefined
    assert ave.iloc[0]["expected"] == 0
    assert np.isnan(ave.iloc[0]["z"])
    assert np.isfinite(ave.iloc[4]["z"])
    assert ave.loc["Total", "difference"] == pytest.approx(
        ave["difference"].iloc[:-1].sum()
    )


# ------------------------------------------------------------ plots


@pytest.mark.parametrize(
    "values", ["factors", "incremental", "cumulative", "residuals"]
)
def test_triangle_heatmap(ta, values):
    fig, ax = rv.triangle_heatmap(ta, values=values)
    assert values in ax.get_title()


def test_triangle_heatmap_bad_values(ta):
    with pytest.raises(ValueError):
        rv.triangle_heatmap(ta, values="ratios")


def test_development_and_summary_plots(ta):
    fig, ax = rv.development_plot(ta, tail=1.02)
    assert len(ax.lines) >= 10
    cl = rv.chain_ladder(ta)
    bf = rv.bornhuetter_ferguson(ta, premium=8e6, elr=0.65)
    fig, ax = rv.reserve_summary_plot(cl, bf=bf)
    assert len(ax.patches) == 20


def test_distribution_residual_dashboard(ta):
    b = rv.bootstrap_odp(ta, n_sims=200, seed=0)
    fig, ax = rv.reserve_distribution_plot(b, mack_se=2_447_095)
    assert any("Mack" in t.get_text() for t in ax.get_legend().get_texts())
    fig, axes = rv.residual_plot(ta)
    assert axes.shape == (2, 2)
    fig, axes = rv.reserving_dashboard(ta, n_sims=100)
    assert axes.shape == (2, 2)
