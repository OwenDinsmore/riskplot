"""Tests for riskplot.charts.counterparty."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from riskplot.charts import counterparty as cp  # noqa: E402


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def brownian(n=20000, steps=250, sigma=1.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(steps + 1) / steps
    inc = sigma * np.sqrt(1 / steps) * rng.standard_normal((n, steps))
    v = np.concatenate([np.zeros((n, 1)), np.cumsum(inc, axis=1)], axis=1)
    return t, v


@pytest.fixture(scope="module")
def swap_case():
    hw = cp.HullWhite(kappa=0.05, sigma=0.01, f0=0.03)
    sch = cp.swap_schedule(10, 0.5)
    t = cp.simulation_grid(sch, 4)
    r = hw.simulate(t, 4000, seed=1)
    v = cp.swap_values(hw, r, t, sch)
    return hw, sch, t, r, v


# ---------------------------------------------------------------- models


def test_hull_white_reprices_initial_curve():
    hw = cp.HullWhite(kappa=0.1, sigma=0.012, f0=0.025)
    t = np.linspace(0, 5, 101)
    r = hw.simulate(t, 20000, seed=3)
    D = cp.discount_factors(r, t)
    assert np.allclose(D.mean(axis=0), hw.zcb0(t), atol=2e-3)
    # zero-coupon bonds are martingales after discounting: E[D(t) P(t, T)] = P(0, T)
    k = 60
    assert np.mean(D[:, k] * hw.zcb(t[k], 7.0, r[:, k])) == pytest.approx(
        hw.zcb0(7.0), abs=2e-3
    )
    assert hw.zcb(2.0, 2.0, 0.05) == pytest.approx(1.0)


def test_vasicek_moments_and_bonds():
    m = cp.Vasicek(kappa=0.3, theta=0.04, sigma=0.01, r0=0.02)
    t = np.linspace(0, 3, 31)
    r = m.simulate(t, 20000, seed=4)
    mean = 0.04 + (0.02 - 0.04) * np.exp(-0.3 * t)
    var = 0.01**2 * (1 - np.exp(-0.6 * t)) / 0.6
    assert np.allclose(r.mean(axis=0), mean, atol=3e-4)
    assert np.allclose(r.var(axis=0), var, rtol=0.05, atol=1e-8)
    D = cp.discount_factors(r, t)
    assert D[:, -1].mean() == pytest.approx(m.zcb0(3.0), abs=1e-3)


def test_model_validation():
    with pytest.raises(ValueError):
        cp.HullWhite(kappa=0)
    with pytest.raises(ValueError):
        cp.Vasicek(sigma=-1)
    with pytest.raises(ValueError):
        cp.HullWhite().simulate([0, 1, 1])


# ---------------------------------------------------------------- swaps


def test_schedule_and_grid():
    s = cp.swap_schedule(2.25, 0.5)
    assert np.allclose(s, [0, 0.5, 1.0, 1.5, 2.0, 2.25])
    g = cp.simulation_grid(s, 2)
    assert all(np.isclose(g, d).any() for d in s)
    assert len(g) == 2 * (len(s) - 1) + 1
    with pytest.raises(ValueError):
        cp.swap_schedule(1, 0)


def test_par_swap_values_zero_and_martingale(swap_case):
    hw, sch, t, r, v = swap_case
    assert np.allclose(v[:, 0], 0, atol=1e-12)
    assert np.allclose(v[:, -1], 0)
    D = cp.discount_factors(r, t)
    # discounted MtM is (up to MC/trapezoid error) a martingale
    assert np.abs((D * v).mean(axis=0)).max() < 1.5e-3
    # payer and receiver are mirror images
    rec = cp.swap_values(hw, r, t, sch, payer=False)
    assert np.allclose(rec, -v)


def test_swap_ee_hump_shape(swap_case):
    _, sch, t, _, v = swap_case
    p = cp.exposure_profile(v, t)
    i = int(np.argmax(p.ee))
    assert 0.15 * sch[-1] < t[i] < 0.6 * sch[-1]
    assert p.ee[0] == pytest.approx(0)
    assert p.ee[-1] == pytest.approx(0)
    assert p.peak["peak_ee"] > 3 * p.ee[len(t) - 3]


def test_off_par_swap_and_grid_check():
    hw = cp.HullWhite()
    sch = cp.swap_schedule(3, 0.5)
    t = cp.simulation_grid(sch, 2)
    r = hw.simulate(t, 200, seed=0)
    K = cp.par_swap_rate(hw, sch)
    v_hi = cp.swap_values(hw, r, t, sch, fixed_rate=K + 0.01, notional=100)
    annuity = np.sum(np.diff(sch) * hw.zcb0(sch[1:]))
    assert v_hi[0, 0] == pytest.approx(-100 * 0.01 * annuity)
    with pytest.raises(ValueError, match="grid"):
        cp.swap_values(hw, r[:, ::3], t[::3], sch)


def test_forward_start_swap():
    hw = cp.HullWhite()
    sch = cp.swap_schedule(4, 0.5, start=1.0)
    t = cp.simulation_grid(sch, 2)
    r = hw.simulate(t, 3000, seed=5)
    v = cp.swap_values(hw, r, t, sch)
    assert t[0] == 0 and np.allclose(v[:, 0], 0, atol=1e-12)
    assert v[:, 1].std() > 0


# ---------------------------------------------------------------- FX forward


def test_fx_forward_matches_closed_form():
    t = np.linspace(0, 1, 27)
    v, S = cp.simulate_fx_forward(1.1, 1.12, 1.0, t, sigma=0.12, n_paths=40000, seed=2)
    cf = cp.fx_forward_exposure(1.1, 1.12, 1.0, t, sigma=0.12, q=0.95)
    p = cp.exposure_profile(v, t, pfe_q=0.95)
    assert np.allclose(p.ee, cf["ee"], atol=1.5e-3)
    assert np.allclose(p.pfe["pfe_0.95"], cf["pfe_0.95"], atol=4e-3)
    # forward-price martingale under the domestic measure
    assert S[:, -1].mean() == pytest.approx(1.1 * np.exp(0.02), rel=3e-3)


def test_fx_short_and_after_maturity():
    t = np.linspace(0, 2, 21)
    v, _ = cp.simulate_fx_forward(1.0, 1.0, 1.0, t, n_paths=30000, long=False, seed=7)
    cf = cp.fx_forward_exposure(1.0, 1.0, 1.0, t, long=False, q=0.99)
    p = cp.exposure_profile(v, t, pfe_q=0.99)
    assert np.allclose(p.ee, cf["ee"], atol=1.5e-3)
    assert np.allclose(p.pfe["pfe_0.99"], cf["pfe_0.99"], atol=6e-3)
    assert np.all(v[:, t > 1.0] == 0) and np.all(cf["ee"][t > 1.0] == 0)


# ---------------------------------------------------------------- collateral


def test_collateral_mpor_sqrt_scaling():
    t, v = brownian()
    for mpor in (10 / 250, 20 / 250):
        p = cp.exposure_profile(v, t, cp.CSA(mpor=mpor))
        expected = np.sqrt(mpor) / np.sqrt(2 * np.pi)
        assert p.ee[150] == pytest.approx(expected, rel=0.05)
    E, NE, C = cp.exposure_paths(v, t, cp.CSA(mpor=0))
    assert np.allclose(E, 0) and np.allclose(NE, 0) and np.allclose(C, v)


def test_threshold_caps_exposure_and_one_way():
    t, v = brownian(n=2000)
    E, _, _ = cp.exposure_paths(v, t, cp.CSA(threshold=0.3, mpor=0))
    assert np.allclose(E, np.minimum(np.maximum(v, 0), 0.3))
    E1, NE1, C1 = cp.exposure_paths(v, t, cp.CSA(mpor=0, two_way=False))
    assert np.all(C1 >= 0)
    assert np.allclose(E1, 0) and np.allclose(NE1, np.maximum(-v, 0))
    _, NE2, _ = cp.exposure_paths(v, t, cp.CSA(mpor=0, own_threshold=0.2))
    assert np.allclose(NE2, np.minimum(np.maximum(-v, 0), 0.2))


def test_mta_and_independent_amount():
    t, v = brownian(n=2000)
    E, _, C = cp.exposure_paths(v, t, cp.CSA(mta=0.2, mpor=0))
    assert E.max() < 0.2 + 1e-12 and E.max() > 0.15
    # balance only moves in steps of at least the MTA
    bal = cp.collateral_balance(v, t, cp.CSA(mta=0.2))
    steps = np.abs(np.diff(bal, axis=1))
    assert np.all((steps == 0) | (steps >= 0.2 - 1e-12))
    E_ia, _, _ = cp.exposure_paths(v, t, cp.CSA(mpor=10 / 250, independent_amount=0.5))
    E_no, _, _ = cp.exposure_paths(v, t, cp.CSA(mpor=10 / 250))
    assert E_ia.mean() < 0.05 * E_no.mean()


def test_csa_validation():
    with pytest.raises(ValueError):
        cp.CSA(threshold=-1)
    with pytest.raises(ValueError):
        cp.CSA(own_threshold=-0.1)


# ---------------------------------------------------------------- profile


def test_profile_metrics_by_hand():
    t = np.array([0.0, 0.5, 1.0, 1.5])
    v = np.array([[0.0, 2.0, 1.0, 3.0], [0.0, -2.0, 1.0, -1.0]])
    p = cp.exposure_profile(v, t, pfe_q=0.5)
    assert np.allclose(p.ee, [0, 1, 1, 1.5])
    assert np.allclose(p.ene, [0, 1, 0, 0.5])
    assert np.allclose(p.effective_ee, [0, 1, 1, 1.5])
    assert p.epe == pytest.approx(1.0)  # first year only
    assert p.epe_full == pytest.approx((1 + 1 + 1.5) / 3)
    assert p.ead == pytest.approx(1.4 * p.eepe)
    tab = p.table
    assert list(tab.columns[:5]) == ["t", "ee", "ee_se", "ene", "effective_ee"]
    v2 = np.array([[0.0, 3.0, 1.0, 0.0]])
    p2 = cp.exposure_profile(v2, t)
    assert np.allclose(p2.effective_ee, [0, 3, 3, 3])
    assert p2.eepe == pytest.approx(3.0) and p2.epe == pytest.approx(2.0)


def test_profile_validation():
    t = np.linspace(0, 1, 5)
    with pytest.raises(ValueError):
        cp.exposure_profile(np.zeros((3, 4)), t)
    with pytest.raises(ValueError):
        cp.exposure_profile(np.zeros((3, 5)), t, pfe_q=1.2)
    bad = np.zeros((3, 5))
    bad[0, 1] = np.nan
    with pytest.raises(ValueError):
        cp.exposure_profile(bad, t)


# ---------------------------------------------------------------- CVA


def test_cva_constant_exposure_closed_form():
    t = np.linspace(0, 5, 501)
    E = np.ones((3, len(t)))
    lam = cp.hazard_from_spread(0.012, 0.4)
    assert lam == pytest.approx(0.02)
    res = cp.cva(E, t, 0.012, 0.4, rate=0.03)
    exact = 0.6 * lam / (lam + 0.03) * (1 - np.exp(-(lam + 0.03) * 5))
    assert res.value == pytest.approx(exact, rel=5e-4)  # right-point discounting
    assert res.buckets["contribution"].sum() == pytest.approx(res.value)
    assert res.buckets["survival"].iloc[-1] == pytest.approx(np.exp(-0.1))
    assert cp.cva(E, t, 0.0).value == 0.0


def test_cva_discount_inputs_agree():
    t = np.linspace(0, 2, 21)
    E = np.abs(np.random.default_rng(0).normal(size=(50, 21)))
    a = cp.cva(E, t, 0.01, rate=0.02).value
    b = cp.cva(E, t, 0.01, discount=np.exp(-0.02 * t)).value
    c = cp.cva(E, t, 0.01, discount=np.tile(np.exp(-0.02 * t), (50, 1))).value
    assert a == pytest.approx(b) == pytest.approx(c)
    with pytest.raises(ValueError):
        cp.cva(-E, t, 0.01)
    with pytest.raises(ValueError):
        cp.hazard_from_spread(0.01, 1.0)


def test_wrong_way_risk(swap_case):
    _, _, t, _, v = swap_case
    E = np.maximum(v, 0)
    base = cp.cva(E, t, 0.01, rate=0.03)
    q = np.exp(-cp.hazard_from_spread(0.01) * (t[1:] - t[0]))
    vals = {}
    for b in (-1.0, 0.0, 1.0):
        res = cp.cva(E, t, 0.01, rate=0.03, wwr=b, driver=v)
        assert np.allclose(res.buckets["survival"], q, rtol=1e-8)
        vals[b] = res.value
    assert vals[0.0] == pytest.approx(base.value)
    assert vals[-1.0] < vals[0.0] < vals[1.0]
    with pytest.raises(ValueError, match="driver"):
        cp.cva(E, t, 0.01, wwr=1.0)


def test_dva_and_first_to_default():
    t = np.linspace(0, 3, 31)
    NE = np.ones((4, 31))
    d = cp.dva(NE, t, 0.01)
    d2 = cp.dva(NE, t, 0.01, counterparty_spread=0.02)
    assert 0 < d2.value < d.value
    assert d.value == pytest.approx(cp.cva(NE, t, 0.01).value)


# ---------------------------------------------------------------- book


@pytest.fixture
def book():
    t, v = brownian(n=5000, steps=100, seed=11)
    b = cp.CounterpartyBook(t, rate=0.02)
    b.add_trade("a", v, "ns1").add_trade("b", -0.5 * v + 0.1, "ns1")
    b.add_trade("c", 0.3 * v)
    return b


def test_book_netting_and_allocation(book):
    assert book.netting_sets == {"ns1": ["a", "b"], "c": ["c"]}
    contrib = book.ee_contributions()
    assert np.allclose(contrib.sum(axis=1), book.profile().ee)
    for wwr in (0.0, 0.7):
        alloc = book.allocate(0.02, wwr=wwr)
        assert alloc["cva_allocated"].sum() == pytest.approx(
            book.cva(0.02, wwr=wwr).value
        )
    alloc = book.allocate(0.02)
    assert alloc["share_of_cva"].sum() == pytest.approx(1.0)
    # trade b hedges a inside the netting set: negative allocation
    assert alloc.loc["b", "cva_allocated"] < 0
    # a trade alone in its set: allocated = standalone = incremental
    c = alloc.loc["c"]
    assert c["cva_allocated"] == pytest.approx(c["cva_standalone"])
    assert c["cva_incremental"] == pytest.approx(c["cva_standalone"])
    nb = book.netting_benefit(0.02)
    assert nb["benefit"] > 0 and nb["cva_net"] < nb["cva_gross"]


def test_uncollateralised_allocation_is_euler(book):
    alloc = book.trade_exposures()
    V = book.trades["a"] + book.trades["b"]
    euler = (book.trades["a"] * (V > 0)).mean(axis=0)
    assert np.allclose(alloc["a"].mean(axis=0), euler)


def test_book_csa_reduces_cva(book):
    before = book.cva(0.02).value
    book.set_csa("ns1", cp.CSA(threshold=0.1, mpor=5 / 100))
    after = book.cva(0.02).value
    assert after < before
    alloc = book.allocate(0.02)
    assert alloc["cva_allocated"].sum() == pytest.approx(after)
    prof = book.profile(netting_set="ns1")
    assert prof.ee.max() < 0.1 + 0.6 * np.sqrt(0.05)
    book.set_csa("ns1", None)
    assert book.cva(0.02).value == pytest.approx(before)
    with pytest.raises(KeyError):
        book.set_csa("nope", cp.CSA())


def test_book_validation():
    t = np.linspace(0, 1, 5)
    b = cp.CounterpartyBook(t)
    with pytest.raises(ValueError):
        b.cva(0.01)
    b.add_trade("x", np.zeros((10, 5)))
    with pytest.raises(ValueError):
        b.add_trade("y", np.zeros((9, 5)))
    with pytest.raises(ValueError):
        b.add_trade("x", np.zeros((10, 5)))
    d = b.dva(0.01)
    assert d.value == 0.0


# ---------------------------------------------------------------- plots


def test_plots_and_dashboard(book, swap_case):
    _, _, t, _, v = swap_case
    prof = cp.exposure_profile(v, t)
    fig, ax = cp.exposure_profile_plot(prof)
    assert len(ax.lines) >= 4
    cp.exposure_paths_plot(v, t, n_show=10)
    cp.collateral_plot(book.trades["a"], book.times, cp.CSA(threshold=0.1))
    cp.cva_buckets_plot(book.cva(0.02, wwr=0.5))
    cp.contribution_plot(book)
    fig, axes = cp.counterparty_dashboard(book, 0.02)
    assert axes.shape == (2, 2)
    assert "CVA" in fig._suptitle.get_text()
    assert isinstance(book.allocate(0.02), pd.DataFrame)
