"""Tests for riskplot.charts.merton (structural Merton / KMV credit risk)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

from riskplot.charts import merton as mt  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _simulated_firm(n=750, sigma=0.25, mu=0.06, V0=100.0, D=50.0, r=0.03, seed=3):
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    logv = np.log(V0) + np.cumsum(
        (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.standard_normal(n)
    )
    V = np.exp(logv)
    E = mt._call(V, sigma, D, r, 1.0)[0]
    idx = pd.bdate_range("2021-01-04", periods=n)
    return pd.Series(V, idx), pd.Series(E, idx)


# --- forward model ----------------------------------------------------------


def test_balance_sheet_identity_and_put_call_parity():
    res = mt.merton_equity(120, 0.3, 90, r=0.04, T=2)
    assert res.equity_value + res.debt_value == pytest.approx(120)
    # risky debt = riskless debt - put
    d1, d2 = mt._d1d2(120, 0.3, 90, 0.04, 2)
    put = 90 * np.exp(-0.08) * stats.norm.cdf(-d2) - 120 * stats.norm.cdf(-d1)
    assert res.debt_value == pytest.approx(90 * np.exp(-0.08) - put)
    assert res.debt_value < 90 * np.exp(-0.08)
    assert res.spread > 0
    assert 0 < res.recovery < 1


def test_physical_equals_risk_neutral_when_mu_is_r():
    res = mt.merton_equity(100, 0.2, 70, r=0.05)
    assert res.dd == pytest.approx(res.dd_rn)
    assert res.pd == pytest.approx(res.pd_rn)
    hi = mt.merton_equity(100, 0.2, 70, r=0.05, mu=0.12)
    assert hi.pd < res.pd


def test_spread_vanishes_at_low_leverage_and_rises_with_vol():
    assert mt.merton_equity(100, 0.2, 1, r=0.03).spread < 1e-10
    s = [mt.merton_equity(100, v, 70, r=0.03).spread for v in (0.1, 0.2, 0.4)]
    assert s[0] < s[1] < s[2]


def test_equity_vol_identity():
    res = mt.merton_equity(100, 0.25, 60, r=0.02)
    assert res.equity_vol == pytest.approx(res.delta * 100 * 0.25 / res.equity_value)
    assert res.equity_vol > res.asset_vol  # leverage amplifies volatility


def test_result_containers():
    res = mt.merton_equity(100, 0.25, 60)
    d = res.to_dict()
    assert d["asset_value"] == 100
    assert isinstance(res.to_series(), pd.Series)
    assert "DD=" in res.summary()


# --- inversion --------------------------------------------------------------


def test_solve_merton_reproduces_hull_example():
    # Hull, Options Futures & Other Derivatives: E=3, sigma_E=80%, D=10, r=5%, T=1
    res = mt.solve_merton(3, 0.80, 10, r=0.05, T=1)
    assert res.asset_value == pytest.approx(12.40, abs=0.005)
    assert res.asset_vol == pytest.approx(0.2123, abs=5e-5)
    assert res.pd_rn == pytest.approx(0.127, abs=5e-4)
    assert res.debt_value == pytest.approx(9.40, abs=0.005)
    # expected loss on the debt ~1.2% of its riskless value
    assert 1 - res.debt_value / (10 * np.exp(-0.05)) == pytest.approx(0.012, abs=5e-4)


@pytest.mark.parametrize(
    "V,s,D,r,T",
    [(100, 0.2, 60, 0.03, 1), (50, 0.5, 45, 0.0, 2), (300, 0.08, 100, 0.05, 0.5)],
)
def test_solve_round_trip(V, s, D, r, T):
    fwd = mt.merton_equity(V, s, D, r, T)
    inv = mt.solve_merton(fwd.equity_value, fwd.equity_vol, D, r, T)
    assert inv.asset_value == pytest.approx(V, rel=1e-7)
    assert inv.asset_vol == pytest.approx(s, rel=1e-6)


def test_invert_V_vectorised_and_monotone():
    V = np.array([60.0, 100, 200])
    E = mt._call(V, 0.3, 80, 0.02, 1)[0]
    assert np.allclose(mt._invert_V(E, 0.3, 80, 0.02, 1), V, rtol=1e-9)


def test_solve_merton_no_solution_raises():
    # equity vol below the zero-asset-vol floor (E/E... need sigma_E >= ~0)
    with pytest.raises(ValueError, match="no Merton solution"):
        mt.solve_merton(10, 1e-9, 100, r=0.0)


@pytest.mark.parametrize(
    "bad", [dict(E=-1), dict(sigma_E=0), dict(D=np.nan), dict(T=0)]
)
def test_solve_merton_validates(bad):
    kw = dict(E=10, sigma_E=0.4, D=20, T=1)
    kw.update(bad)
    with pytest.raises(ValueError):
        mt.solve_merton(**kw)


# --- iterative / rolling ---------------------------------------------------


def test_iterative_merton_recovers_assets_and_vol():
    V, E = _simulated_firm()
    res = mt.iterative_merton(E, 50.0, r=0.03)
    assert res.converged
    assert res.n_iter < 50
    # converges to the realised asset vol of the simulated path
    realised = np.std(np.diff(np.log(V.to_numpy())), ddof=1) * np.sqrt(252)
    assert res.asset_vol == pytest.approx(realised, rel=1e-3)
    assert np.allclose(res.history["asset_value"], V, rtol=5e-3)
    h = res.history
    assert list(h.index) == list(E.index)
    assert np.allclose(h["pd"], stats.norm.cdf(-h["dd"]))
    assert res.latest.name == E.index[-1]
    assert res.equity_vol > res.asset_vol


def test_iterative_merton_accepts_debt_and_rate_series():
    V, E = _simulated_firm(n=300)
    debt = pd.Series(np.linspace(45, 55, len(E)), E.index)
    rate = pd.Series(0.02, E.index)
    res = mt.iterative_merton(E, debt, r=rate)
    assert np.allclose(res.history["debt"], debt)
    with pytest.raises(ValueError, match="missing"):
        mt.iterative_merton(E, debt.iloc[:-5], r=0.02)
    with pytest.raises(ValueError, match="length"):
        mt.iterative_merton(E, np.ones(10), r=0.02)


def test_iterative_merton_more_leverage_lower_dd():
    _, E = _simulated_firm(n=300)
    lo = mt.iterative_merton(E, 30.0).latest
    hi = mt.iterative_merton(E, 60.0).latest
    # same equity with more debt behind it means a riskier firm
    assert hi["dd"] < lo["dd"]


def test_iterative_merton_validation():
    with pytest.raises(ValueError, match="at least 3"):
        mt.iterative_merton(pd.Series([1.0, 2.0]), 1.0)
    with pytest.raises(ValueError):
        mt.iterative_merton(pd.Series([1.0, -2.0, 3.0]), 1.0)
    with pytest.raises(ValueError, match="zero volatility"):
        mt.iterative_merton(pd.Series([5.0] * 10), 1.0)


def test_rolling_merton_is_point_in_time():
    _, E = _simulated_firm(n=600)
    roll = mt.rolling_merton(E, 50.0, r=0.03, window=252, step=50)
    assert roll.index[-1] == E.index[-1]
    assert roll.index[0] == E.index[251]
    assert (roll["window"] == 252).all()
    # changing data after an evaluation date must not change that row
    E2 = E.copy()
    E2.iloc[400:] *= 0.5
    roll2 = mt.rolling_merton(E2, 50.0, r=0.03, window=252, step=50)
    early = roll.index[roll.index < E.index[400]]
    pd.testing.assert_frame_equal(roll.loc[early], roll2.loc[early])
    late = roll.index[-1]
    assert roll2.loc[late, "dd"] < roll.loc[late, "dd"]


def test_rolling_merton_min_periods_and_validation():
    _, E = _simulated_firm(n=120)
    roll = mt.rolling_merton(E, 50.0, window=252, step=30, min_periods=60)
    assert roll["window"].iloc[0] == 60
    with pytest.raises(ValueError, match="min_periods"):
        mt.rolling_merton(E, 50.0, window=252)
    with pytest.raises(ValueError):
        mt.rolling_merton(E, 50.0, window=2)


# --- closed forms -----------------------------------------------------------


def test_naive_dd_formula_and_vectorised():
    out = mt.naive_dd(40, 60, 0.5, 0.1)
    sV = 0.4 * 0.5 + 0.6 * (0.05 + 0.125)
    assert out["asset_vol"] == pytest.approx(sV)
    assert out["dd"] == pytest.approx((np.log(100 / 60) + 0.1 - sV**2 / 2) / sV)
    vec = mt.naive_dd(
        np.array([40, 80]),
        np.array([60, 60]),
        np.array([0.5, 0.3]),
        np.array([0.1, 0.1]),
    )
    assert vec["dd"].shape == (2,)
    assert vec["dd"][1] > vec["dd"][0]


def test_kmv_default_point():
    assert mt.kmv_default_point(10, 40) == pytest.approx(30)
    s = mt.kmv_default_point(pd.Series([10.0, 20.0]), pd.Series([40.0, 40.0]))
    assert list(s) == [30.0, 40.0]
    with pytest.raises(ValueError):
        mt.kmv_default_point(1, 1, long_term_weight=2)


def test_first_passage_against_monte_carlo_and_terminal_pd():
    V, s, K, T, mu = 100, 0.3, 70, 1.0, 0.05
    p = mt.first_passage_pd(V, s, K, T, mu)
    terminal = mt.merton_equity(V, s, K, 0.0, T, mu=mu).pd
    assert p >= terminal
    rng = np.random.default_rng(0)
    steps, n = 2000, 20000
    dt = T / steps
    x = np.zeros(n)
    hit = np.zeros(n, bool)
    for _ in range(steps):
        x += (mu - 0.5 * s**2) * dt + s * np.sqrt(dt) * rng.standard_normal(n)
        hit |= x <= np.log(K / V)
    # discrete monitoring misses crossings; Broadie-Glasserman barrier shift
    shifted = mt.first_passage_pd(V, s, K * np.exp(-0.5826 * s * np.sqrt(dt)), T, mu)
    assert hit.mean() == pytest.approx(shifted, abs=0.008)  # ~2.7 MC SEs
    assert hit.mean() < p
    assert mt.first_passage_pd(60, 0.3, 70) == 1.0
    arr = mt.first_passage_pd(np.array([80.0, 100, 150]), 0.3, 70)
    assert np.all(np.diff(arr) < 0)


def test_credit_spread_curve_shapes():
    low = mt.credit_spread_curve(100, 0.2, 30, r=0.03, maturities=[0.5, 1, 3, 10])
    assert low["spread"].is_monotonic_increasing  # low leverage: upward
    high = mt.credit_spread_curve(
        100, 0.3, 80, r=0.03, maturities=np.linspace(0.1, 10, 30)
    )
    peak = high["spread"].idxmax()
    assert 0.1 < peak < 10  # humped
    under = mt.credit_spread_curve(
        100, 0.3, 140, r=0.0, maturities=np.linspace(0.1, 10, 30)
    )
    assert under["spread"].iloc[0] > under["spread"].iloc[-1]  # inverted


# --- plots ------------------------------------------------------------------


def test_asset_distribution_plot():
    res = mt.merton_equity(100, 0.25, 70, r=0.03, mu=0.06)
    fig, ax = mt.asset_distribution_plot(res, n_paths=5)
    assert "PD" in " ".join(t.get_text() for t in ax.get_legend().get_texts())
    assert any("DD" in t.get_text() for t in ax.texts)


def test_history_and_dashboard_plots():
    _, E = _simulated_firm(n=400)
    res = mt.iterative_merton(E, 50.0, r=0.03)
    fig, ax = mt.dd_history_plot(res.history)
    assert ax.twin_ax.get_yscale() == "log"
    roll = mt.rolling_merton(E, 50.0, r=0.03, window=200, step=40)
    fig, axes = mt.merton_dashboard(roll)
    assert axes.shape == (2, 2)
    fig, axes = mt.merton_dashboard(res.history)
    assert axes.shape == (2, 2)
    with pytest.raises(ValueError):
        mt.dd_history_plot(pd.DataFrame({"x": [1]}))


def test_row_result_recovers_rate():
    _, E = _simulated_firm(n=300)
    h = mt.iterative_merton(E, 50.0, r=0.037).history
    rebuilt = mt._row_result(h.iloc[-1])
    assert rebuilt.rate == pytest.approx(0.037)
    assert rebuilt.equity_value == pytest.approx(h["equity"].iloc[-1], rel=1e-6)


def test_spread_and_heatmap_plots():
    fig, ax = mt.spread_term_structure_plot(100, 0.25, [30, 60, 90], r=0.03)
    assert len(ax.lines) == 3
    fig, ax = mt.pd_sensitivity_heatmap(
        leverages=[0.3, 0.6, 0.9], asset_vols=[0.1, 0.3]
    )
    g = ax.pd_grid
    assert g.shape == (3, 2)
    assert (g.diff().dropna() > 0).all().all()  # more leverage, higher PD
    assert (g.T.diff().dropna() > 0).all().all()  # more vol, higher PD (D/V<1)
