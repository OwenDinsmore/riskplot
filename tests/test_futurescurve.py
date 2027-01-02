"""Tests for riskplot.charts.futurescurve (futures term-structure risk)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from riskplot.charts import futurescurve as FC  # noqa: E402

KAPPA, SIGMA = 1.5, 0.35


@pytest.fixture(scope="module")
def sim():
    return FC.simulate_schwartz(n_days=756, kappa=KAPPA, sigma=SIGMA, lam=0.05, seed=7)


def _linear_curve_panel(levels, slope=-0.1, n_contracts=6, start="2021-01-04"):
    """ln F_t(tau) = levels[t] + slope * tau, monthly expiries on the 15th."""
    dates = pd.bdate_range(start, periods=len(levels))
    exp = pd.date_range(
        "2021-01-15", periods=len(levels) // 15 + n_contracts + 2, freq="MS"
    )
    exp = exp + pd.Timedelta(days=14)
    rows = []
    for d, a in zip(dates, levels):
        for ex in exp[exp > d][:n_contracts]:
            tau = (ex - d).days / 365.25
            rows.append((d, ex, np.exp(a + slope * tau)))
    return pd.DataFrame(rows, columns=["date", "expiry", "price"])


# ---------------------------------------------------------------------------
# Panel handling and curves
# ---------------------------------------------------------------------------


def test_prepare_panel_cleans_and_validates():
    raw = pd.DataFrame(
        {
            "d": ["2024-01-02"] * 4,
            "x": ["2024-01-02", "2024-02-20", "2024-03-20", "2024-04-20"],
            "p": [50.0, 51.0, -1.0, 52.0],
        }
    )
    df = FC.prepare_panel(raw, date="d", expiry="x", price="p")
    # expired-today and non-positive rows dropped
    assert len(df) == 2
    assert np.allclose(df["logp"], np.log([51.0, 52.0]))
    assert np.allclose(df["tau"], df["days"] / 365.25)
    with pytest.raises(ValueError, match="missing"):
        FC.prepare_panel(raw)
    dup = pd.concat([raw, raw])
    with pytest.raises(ValueError, match="duplicate"):
        FC.prepare_panel(dup, date="d", expiry="x", price="p")


def test_prepare_panel_accepts_tz_aware_dates():
    raw = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-02"]).tz_localize("UTC"),
            "expiry": pd.to_datetime(["2024-02-20", "2024-03-20"]),
            "price": [1.0, 2.0],
        }
    )
    df = FC.prepare_panel(raw)
    assert df["date"].dt.tz is None
    assert (df["days"] == [49, 78]).all()


def test_constant_maturity_interpolates_in_log_price():
    raw = pd.DataFrame(
        {
            "date": ["2024-01-01"] * 2,
            "expiry": ["2025-01-01", "2026-01-01"],
            "price": [40.0, 90.0],
        }
    )
    df = FC.prepare_panel(raw)
    t1, t2 = df["tau"].to_numpy()
    mid = 0.5 * (t1 + t2)
    cm = FC.constant_maturity(df, taus=(t1, mid, t2, 5.0))
    row = cm.iloc[0].to_numpy()
    assert row[0] == pytest.approx(40.0)
    assert row[1] == pytest.approx(60.0)  # geometric mean
    assert row[2] == pytest.approx(90.0)
    assert np.isnan(row[3])
    cm2 = FC.constant_maturity(df, taus=(5.0,), extrapolate=True)
    assert cm2.iloc[0, 0] == pytest.approx(90.0)


def test_carry_sign_and_state():
    raw = pd.DataFrame(
        {
            "date": ["2024-01-02"] * 3 + ["2024-01-03"] * 3,
            "expiry": ["2024-01-05", "2024-02-20", "2024-03-20"] * 2,
            "price": [10.0, 100.0, 95.0, 10.0, 100.0, 105.0],
        }
    )
    df = FC.prepare_panel(raw)
    c = FC.carry(df, min_days=5)  # skips the contract 3 days from expiry
    assert list(c["state"]) == ["backwardation", "contango"]
    d0 = df[df["date"] == pd.Timestamp("2024-01-02")]
    dtau = d0["tau"].iloc[2] - d0["tau"].iloc[1]
    assert c["roll_yield"].iloc[0] == pytest.approx(np.log(100 / 95) / dtau)
    assert c["near_expiry"].iloc[0] == pd.Timestamp("2024-02-20")
    with pytest.raises(ValueError):
        FC.carry(df, legs=(2, 1))
    assert FC.carry(df, legs=(1, 4)).empty


def test_implied_convenience_yield_round_trip():
    S, r, y, tau = 80.0, 0.04, 0.07, np.array([0.25, 0.5, 1.0])
    F = S * np.exp((r - y) * tau)
    assert np.allclose(FC.implied_convenience_yield(F, S, tau, r), y)
    with pytest.raises(ValueError):
        FC.implied_convenience_yield(F, S, np.array([0.0, 1, 1]), r)


# ---------------------------------------------------------------------------
# Rolled returns
# ---------------------------------------------------------------------------


def test_decomposition_is_exact(sim):
    rr = FC.rolled_returns(sim, roll_days=5)
    assert len(rr) > 700
    assert np.allclose(rr["ret"], rr["curve_move"] + rr["roll_down"], atol=1e-14)
    # never holds a contract inside the roll window
    held_days = rr["tau"] * 365.25
    assert (held_days > 5).all()
    assert rr["rolled"].sum() >= 30
    assert not rr["extrapolated"].any()


def test_static_linear_curve_is_pure_roll_down():
    slope = (
        -0.2
    )  # contango in log price per year of maturity is +0.2; here backwardation
    panel = _linear_curve_panel(np.full(60, np.log(50.0)), slope=slope)
    rr = FC.rolled_returns(panel, roll_days=3)
    assert np.allclose(rr["curve_move"], 0.0, atol=1e-12)
    # held contract ages by dtau: return = -slope * dtau
    df = FC.prepare_panel(panel)
    dates = sorted(df["date"].unique())
    dtau = np.diff(np.asarray(dates, "datetime64[D]").astype(float)) / 365.25
    assert np.allclose(rr["roll_down"].to_numpy(), -slope * dtau[: len(rr)])


def test_parallel_shift_is_pure_curve_move():
    rng = np.random.default_rng(0)
    levels = np.log(50.0) + np.cumsum(rng.normal(0, 0.02, 80))
    panel = _linear_curve_panel(levels, slope=0.0)
    rr = FC.rolled_returns(panel, roll_days=3)
    assert np.allclose(rr["roll_down"], 0.0, atol=1e-12)
    assert np.allclose(rr["curve_move"], np.diff(levels)[: len(rr)])


def test_rank_selects_deferred_contract(sim):
    r1 = FC.rolled_returns(sim, rank=1)
    r2 = FC.rolled_returns(sim, rank=2)
    common = r1.index.intersection(r2.index)
    assert (r2.loc[common, "expiry"] > r1.loc[common, "expiry"]).all()
    # deferred contracts are less volatile (Samuelson)
    assert r2["ret"].std() < r1["ret"].std()
    with pytest.raises(ValueError):
        FC.rolled_returns(sim, rank=0)


def test_decomposition_summary_adds_up(sim):
    rr = FC.rolled_returns(sim)
    s = FC.decomposition_summary(rr)
    assert s.loc["ret", "ann_mean"] == pytest.approx(
        s.loc["curve_move", "ann_mean"] + s.loc["roll_down", "ann_mean"]
    )
    assert s["share"].iloc[1:].sum() == pytest.approx(1.0)
    assert s.loc["ret", "share"] == pytest.approx(1.0)
    # roll-down is smooth: much lower vol than the curve move
    assert s.loc["roll_down", "ann_vol"] < 0.2 * s.loc["curve_move", "ann_vol"]


def test_newey_west_matches_iid_se_without_lags():
    x = np.random.default_rng(3).normal(size=400)
    se = FC._newey_west_se(x, lags=0)
    assert se == pytest.approx(x.std(ddof=0) / np.sqrt(len(x)))


# ---------------------------------------------------------------------------
# Samuelson effect
# ---------------------------------------------------------------------------


def test_samuelson_recovers_schwartz_parameters(sim):
    res = FC.samuelson(sim, bins=8)
    fit = res["fit"]
    assert abs(fit["kappa"] - KAPPA) < 3 * fit["se"]["kappa"] + 0.05
    assert abs(fit["sigma_0"] - SIGMA) < 3 * fit["se"]["sigma_0"] + 0.01
    assert fit["sigma_inf"] < 0.03
    sl = res["slope"]
    assert sl["slope"] == pytest.approx(-KAPPA, abs=0.15)
    assert sl["p_decline"] < 1e-6
    assert sl["front_back_ratio"] > 2
    t = res["table"]
    assert (t["vol_lo"] < t["vol"]).all() and (t["vol"] < t["vol_hi"]).all()
    assert t["n"].min() >= 20


def test_samuelson_flat_without_mean_reversion():
    p = FC.simulate_schwartz(n_days=504, kappa=1e-6, sigma=0.3, seed=11)
    res = FC.samuelson(p, bins=5)
    assert abs(res["slope"]["z"]) < 3
    assert res["table"]["vol"].between(0.25, 0.35).all()


def test_samuelson_options():
    p = FC.simulate_schwartz(n_days=120, seed=2)
    res = FC.samuelson(p, bins=[0, 0.5, 1.1], time="calendar")
    assert len(res["table"]) == 2
    assert res["fit"] is None and res["slope"] is not None
    with pytest.raises(ValueError):
        FC.samuelson(p, time="business")


# ---------------------------------------------------------------------------
# Curve PCA and spreads
# ---------------------------------------------------------------------------


def test_pca_one_factor_and_sign_conventions(sim):
    cm = FC.constant_maturity(sim, (0.25, 0.5, 0.75)).dropna()
    res = FC.curve_pca(cm)
    assert res["explained"]["PC1"] > 0.999
    assert (res["loadings"]["PC1"] > 0).all()
    # one-factor Schwartz: PC1 loadings proportional to exp(-kappa tau)
    L = res["loadings"]["PC1"].to_numpy()
    ratio = L[1:] / L[:-1]
    assert np.allclose(ratio, np.exp(-KAPPA * 0.25), rtol=0.02)


def test_pca_level_and_slope_factors():
    rng = np.random.default_rng(5)
    taus = np.array([0.1, 0.5, 1.0, 2.0])
    n = 600
    level = rng.normal(0, 0.02, n)
    slope = rng.normal(0, 0.005, n)
    dlog = level[:, None] + slope[:, None] * (taus - taus.mean())[None, :]
    logp = np.log(50) + np.cumsum(dlog, axis=0)
    cm = pd.DataFrame(
        np.exp(logp), index=pd.bdate_range("2020-01-01", periods=n), columns=taus
    )
    res = FC.curve_pca(cm, n_components=2)
    L = res["loadings"]
    assert res["explained"].sum() == pytest.approx(1.0, abs=1e-8)
    assert np.allclose(L["PC1"], 0.5, atol=0.05)
    assert np.all(np.diff(L["PC2"]) > 0)
    assert res["scores"].shape == (n - 1, 2)
    with pytest.raises(ValueError):
        FC.curve_pca(cm.iloc[:2])


def test_spread_risk_hedge(sim):
    cm = FC.constant_maturity(sim, (1 / 12, 0.75)).dropna()
    res = FC.spread_risk(cm, 1 / 12, 0.75, alpha=0.05)
    t = res["table"]
    assert res["correlation"] > 0.999
    assert res["hedge_ratio"] == pytest.approx(
        np.exp(KAPPA * (0.75 - 1 / 12)), rel=0.05
    )
    assert res["variance_reduction"] > 0.99
    assert (t["ES"] >= t["VaR"]).all()
    assert t.loc["hedged_min_var", "ann_vol"] < t.loc["spread_1to1", "ann_vol"]
    assert t.loc["outright_far", "ann_vol"] < t.loc["outright_near", "ann_vol"]


def test_spread_risk_noisy_two_factor():
    rng = np.random.default_rng(9)
    n = 500
    a = rng.normal(0, 0.02, n)
    b = 0.6 * a + rng.normal(0, 0.01, n)
    cm = pd.DataFrame(
        np.exp(np.cumsum(np.column_stack([a, b]), axis=0)),
        columns=["near", "far"],
    )
    res = FC.spread_risk(cm, "near", "far")
    d = np.log(cm).diff().dropna()
    h = np.cov(d["near"], d["far"])[0, 1] / d["far"].var()
    assert res["hedge_ratio"] == pytest.approx(h)
    assert res["variance_reduction"] == pytest.approx(res["correlation"] ** 2)


# ---------------------------------------------------------------------------
# Schwartz model
# ---------------------------------------------------------------------------


def test_schwartz_futures_limits():
    x = np.log(70.0)
    assert FC.schwartz_log_futures(x, 0.0, 1.2, 4.0, 0.3) == pytest.approx(x)
    far = FC.schwartz_log_futures(x, 200.0, 1.2, 4.0, 0.3)
    assert far == pytest.approx(4.0 + 0.3**2 / (4 * 1.2))


def test_simulation_is_reproducible_and_near_spot(sim):
    again = FC.simulate_schwartz(n_days=756, kappa=KAPPA, sigma=SIGMA, lam=0.05, seed=7)
    pd.testing.assert_frame_equal(sim, again)
    spot = sim.attrs["spot"]
    df = FC.prepare_panel(sim)
    front = df[df["days"] <= 3]
    rel = front["price"].to_numpy() / spot.loc[front["date"]].to_numpy() - 1
    assert np.abs(rel).max() < 0.05
    assert df.groupby("date").size().eq(12).all()


def test_fixed_maturity_vol_matches_theory(sim):
    cm = FC.constant_maturity(sim, (0.5,)).dropna()
    vol = np.log(cm.iloc[:, 0]).diff().std() * np.sqrt(252)
    assert vol == pytest.approx(SIGMA * np.exp(-KAPPA * 0.5), rel=0.08)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def test_plots_render(sim):
    df = FC.prepare_panel(sim)
    ax = FC.term_structure_plot(df, n=3)
    assert len(ax.get_lines()) == 3
    ax = FC.carry_plot(FC.carry(df, min_days=5))
    assert "backwardated" in ax.get_title()
    ax = FC.decomposition_plot(FC.rolled_returns(df))
    assert len(ax.get_legend().get_texts()) == 3
    ax = FC.samuelson_plot(FC.samuelson(df))
    assert "half-life" in ax.get_legend().get_texts()[0].get_text()
    cm = FC.constant_maturity(df, (0.25, 0.5, 0.75)).dropna()
    ax = FC.pca_plot(FC.curve_pca(cm))
    assert len(ax.get_legend().get_texts()) == 3
    plt.close("all")


def test_dashboard(sim):
    fig = FC.futures_dashboard(sim.iloc[: 12 * 300])
    assert len(fig.axes) == 6
    plt.close(fig)
