"""Tests for riskplot.charts.risk_contribution: Euler decompositions add up and
match finite-difference gradients, historical ES is exact, risk parity hits its
budget, and the chart draws what the table says."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from scipy import stats  # noqa: E402

import riskplot  # noqa: E402
from riskplot.charts.risk_contribution import (  # noqa: E402
    risk_contribution_chart,
    risk_contributions,
    risk_parity_weights,
)

NAMES = ["Equity", "Credit", "Rates", "Gold"]


def _cov():
    vol = np.array([0.18, 0.08, 0.05, 0.15])
    corr = np.array(
        [
            [1.0, 0.6, -0.3, 0.1],
            [0.6, 1.0, 0.1, 0.0],
            [-0.3, 0.1, 1.0, 0.2],
            [0.1, 0.0, 0.2, 1.0],
        ]
    )
    return pd.DataFrame(np.outer(vol, vol) * corr, index=NAMES, columns=NAMES)


def _weights():
    return pd.Series([0.4, 0.3, 0.2, 0.1], index=NAMES)


def _scenarios(n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    c = _cov().to_numpy() / 252
    return pd.DataFrame(rng.multivariate_normal(np.zeros(4), c, size=n), columns=NAMES)


def _risk(w, c, measure, alpha=0.99, mu=None):
    mu = np.zeros(len(w)) if mu is None else mu
    s = np.sqrt(w @ c @ w)
    if measure == "volatility":
        return s
    z = stats.norm.ppf(alpha)
    k = z if measure == "var" else stats.norm.pdf(z) / (1 - alpha)
    return -(w @ mu) + k * s


@pytest.mark.parametrize("measure", ["volatility", "var", "es"])
def test_parametric_contributions_sum_and_match_gradient(measure):
    c = _cov()
    w = _weights()
    mu = np.array([0.06, 0.04, 0.02, 0.03])
    t = risk_contributions(
        w, c, measure=measure, mean=mu if measure != "volatility" else None
    )
    total = _risk(
        w.to_numpy(), c.to_numpy(), measure, mu=mu if measure != "volatility" else None
    )
    assert t.attrs["total"] == pytest.approx(total, rel=1e-12)
    assert t["contribution"].sum() == pytest.approx(total, rel=1e-12)
    assert t["pct_contribution"].sum() == pytest.approx(1.0)
    # marginal = finite-difference gradient of the risk measure
    eps = 1e-7
    for i in range(4):
        up, dn = w.to_numpy().copy(), w.to_numpy().copy()
        up[i] += eps
        dn[i] -= eps
        mu_arg = mu if measure != "volatility" else None
        fd = (
            _risk(up, c.to_numpy(), measure, mu=mu_arg)
            - _risk(dn, c.to_numpy(), measure, mu=mu_arg)
        ) / (2 * eps)
        assert t["marginal"].iloc[i] == pytest.approx(fd, rel=1e-6)
    assert list(t.index) == NAMES
    assert t.attrs["method"] == "parametric"


def test_volatility_concentration_and_diversification_ratio():
    t = risk_contributions(_weights(), _cov())
    # equity is 40% of capital but carries most of the volatility
    assert t.loc["Equity", "pct_contribution"] > 0.6
    vols = np.sqrt(np.diag(_cov()))
    dr = float(_weights() @ vols) / t.attrs["total"]
    assert t.attrs["diversification_ratio"] == pytest.approx(dr)
    assert t.attrs["diversification_ratio"] > 1


def test_hedge_has_negative_contribution():
    w = pd.Series([0.6, 0.0, 0.4, 0.0], index=NAMES)
    t = risk_contributions(w, _cov())
    assert t.loc["Rates", "contribution"] < 0  # -0.3 correlated with equity
    assert t.loc["Credit", "contribution"] == 0.0


def test_dataframe_cov_reordered_to_weight_names():
    c = _cov()
    shuffled = c.loc[NAMES[::-1], NAMES[::-1]]
    a = risk_contributions(_weights(), c)
    b = risk_contributions(_weights(), shuffled)
    pd.testing.assert_frame_equal(a, b)


def test_mapping_and_array_inputs():
    w = dict(zip(NAMES, [0.4, 0.3, 0.2, 0.1]))
    t = risk_contributions(w, _cov().to_numpy())
    assert list(t.index) == NAMES
    t2 = risk_contributions([0.4, 0.3, 0.2, 0.1], _cov().to_numpy())
    assert list(t2.index) == [f"asset_{i}" for i in range(4)]
    np.testing.assert_allclose(
        t["contribution"].to_numpy(), t2["contribution"].to_numpy()
    )


def test_historical_es_is_exact_tail_mean():
    r = _scenarios(n=5_000)
    w = _weights()
    t = risk_contributions(w, returns=r, measure="es", alpha=0.975)
    loss = -(r.to_numpy() @ w.to_numpy())
    m = int(np.ceil(5_000 * 0.025))
    worst = np.sort(loss)[::-1][:m]
    assert t.attrs["total"] == pytest.approx(worst.mean(), rel=1e-12)
    assert t["contribution"].sum() == pytest.approx(worst.mean(), rel=1e-12)
    assert t.attrs["method"] == "historical"
    assert t.attrs["tail_scenarios"] == m


def test_historical_var_matches_empirical_quantile_and_parametric():
    r = _scenarios()
    w = _weights()
    t = risk_contributions(w, returns=r, measure="var", alpha=0.99)
    loss = -(r.to_numpy() @ w.to_numpy())
    m = int(np.ceil(20_000 * 0.01))
    assert t.attrs["total"] == pytest.approx(np.sort(loss)[::-1][m - 1])
    assert t["contribution"].sum() == pytest.approx(t.attrs["total"], rel=1e-10)
    # On Gaussian scenarios the historical shares approach the parametric ones.
    p = risk_contributions(w, _cov() / 252, measure="var", alpha=0.99)
    np.testing.assert_allclose(t["pct_contribution"], p["pct_contribution"], atol=0.08)


def test_returns_only_volatility_uses_sample_cov():
    r = _scenarios(n=500)
    t = risk_contributions(_weights(), returns=r)
    c = np.cov(r.to_numpy(), rowvar=False)
    assert t.attrs["total"] == pytest.approx(np.sqrt(_weights() @ c @ _weights()))


def test_parametric_from_returns_uses_sample_mean():
    r = _scenarios(n=500) + 0.001
    t = risk_contributions(_weights(), returns=r, measure="var", method="parametric")
    c = np.cov(r.to_numpy(), rowvar=False)
    mu = r.to_numpy().mean(axis=0)
    w = _weights().to_numpy()
    assert t.attrs["total"] == pytest.approx(_risk(w, c, "var", mu=mu))


def test_nan_scenarios_dropped_with_warning():
    r = _scenarios(n=1_000)
    r.iloc[[3, 9], 1] = np.nan
    with pytest.warns(UserWarning, match="dropped 2"):
        t = risk_contributions(_weights(), returns=r, measure="es")
    assert t.attrs["n_scenarios"] == 998


def test_zero_volatility_warns():
    with pytest.warns(UserWarning, match="zero"):
        t = risk_contributions([1.0, 0.0], np.zeros((2, 2)))
    assert t.attrs["total"] == 0.0
    assert t["pct_contribution"].isna().all()


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"measure": "cvar"}, "measure"),
        ({"method": "monte"}, "method"),
        ({"measure": "var", "alpha": 1.0}, "alpha"),
        ({"cov": np.eye(3)}, "3x3"),
        ({"cov": np.array([[1.0, 0.5], [0.0, 1.0]])}, "symmetric"),
        ({"cov": np.array([[1.0, 2.0], [2.0, 1.0]])}, "semi-definite"),
        ({"cov": None}, "provide cov"),
        ({"cov": None, "returns": np.zeros((5, 3)), "measure": "var"}, "one column"),
        ({"method": "historical", "measure": "var"}, "needs returns"),
        ({"mean": [0.1], "measure": "var"}, "mean has 1"),
    ],
)
def test_validation(kwargs, match):
    kwargs = dict(kwargs)
    cov = kwargs.pop("cov", np.eye(2))
    with pytest.raises(ValueError, match=match):
        risk_contributions([0.5, 0.5], cov, **kwargs)


def test_nan_weights_rejected():
    with pytest.raises(ValueError, match="NaN"):
        risk_contributions([np.nan, 1.0], np.eye(2))


def test_risk_parity_equal_contributions():
    w = risk_parity_weights(_cov())
    assert w.sum() == pytest.approx(1.0)
    assert (w > 0).all()
    t = risk_contributions(w, _cov())
    np.testing.assert_allclose(t["pct_contribution"], 0.25, atol=1e-8)
    assert list(w.index) == NAMES
    assert w.attrs["max_share_error"] <= 1e-10


def test_risk_parity_custom_budget_and_diagonal_closed_form():
    budget = {"Equity": 0.5, "Credit": 0.2, "Rates": 0.2, "Gold": 0.1}
    w = risk_parity_weights(_cov(), budget)
    t = risk_contributions(w, _cov())
    np.testing.assert_allclose(
        t["pct_contribution"], pd.Series(budget)[NAMES], atol=1e-8
    )
    # Uncorrelated assets: ERC weights are proportional to 1/vol.
    vol = np.array([0.1, 0.2, 0.4])
    w2 = risk_parity_weights(np.diag(vol**2))
    np.testing.assert_allclose(w2.to_numpy(), (1 / vol) / (1 / vol).sum(), rtol=1e-8)


@pytest.mark.parametrize(
    "budget, match",
    [([0.5, 0.5], "budget has 2"), ([1, 0, 1, 1], "strictly positive")],
)
def test_risk_parity_validation(budget, match):
    with pytest.raises(ValueError, match=match):
        risk_parity_weights(_cov(), budget)
    with pytest.raises(ValueError, match="positive variance"):
        risk_parity_weights(np.diag([0.0, 1.0]))


def test_chart_draws_shares_weights_and_budget():
    t = risk_contributions(_weights(), _cov())
    fig, ax = risk_contribution_chart(t, budget=[0.25] * 4)
    drawn = ax.risk_decomposition
    assert list(drawn.index)[-1] == "Equity"  # largest risk share on top
    np.testing.assert_allclose(drawn["risk_share"].sum(), 1.0)
    np.testing.assert_allclose(drawn["weight_share"].sum(), 1.0)
    assert np.allclose(drawn["budget"], 0.25)
    labels = [tl.get_text() for tl in ax.get_yticklabels()]
    assert labels == list(drawn.index)
    assert "Volatility contributions" in ax.get_title()
    assert "diversification ratio" in ax.get_title()
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert {"Share of capital", "Share of risk", "Risk budget"} <= set(legend)
    plt.close(fig)


def test_chart_hedge_coloured_and_labelled():
    w = pd.Series([0.6, 0.0, 0.4, 0.0], index=NAMES)
    t = risk_contributions(w, _cov(), measure="es", alpha=0.975)
    fig, ax = plt.subplots()
    out_fig, out_ax = risk_contribution_chart(t, ax=ax, show_weights=False)
    assert out_ax is ax and out_fig is fig
    assert "Hedge (reduces risk)" in [x.get_text() for x in ax.get_legend().get_texts()]
    texts = [x.get_text() for x in ax.texts]
    assert any(s.startswith("-") for s in texts)
    assert "97.5% Expected Shortfall" in ax.get_title()
    plt.close(fig)


def test_chart_budget_mapping_and_errors():
    t = risk_contributions(_weights(), _cov())
    fig, ax = risk_contribution_chart(t, budget=risk_parity_weights(_cov()))
    assert ax.risk_decomposition["budget"].sum() == pytest.approx(1.0)
    plt.close(fig)
    with pytest.raises(ValueError, match="missing"):
        risk_contribution_chart(t, budget={"Equity": 1.0})
    with pytest.raises(ValueError, match="contribution"):
        risk_contribution_chart(pd.DataFrame({"x": [1]}))


def test_chart_accepts_plain_contribution_frame_and_savefig(tmp_path):
    frame = pd.DataFrame({"contribution": [3.0, 1.0]}, index=["A", "B"])
    fig, ax = risk_contribution_chart(frame, title="custom")
    assert ax.get_title() == "custom"
    np.testing.assert_allclose(ax.risk_decomposition["risk_share"], [0.25, 0.75])
    fig.savefig(tmp_path / "rc.png")
    assert (tmp_path / "rc.png").stat().st_size > 0
    plt.close(fig)


def test_top_level_exports():
    assert riskplot.risk_contributions is risk_contributions
    assert riskplot.risk_parity_weights is risk_parity_weights
    assert riskplot.risk_contribution_chart is risk_contribution_chart


def test_chart_legend_colours_follow_meaning_not_draw_order():
    w = pd.Series([0.6, 0.0, 0.4, 0.0], index=NAMES)  # hedge bar is drawn first
    fig, ax = risk_contribution_chart(
        risk_contributions(w, _cov()), risk_color="#ff0000"
    )
    handles = dict(
        zip(
            [t.get_text() for t in ax.get_legend().get_texts()],
            ax.get_legend().legend_handles,
        )
    )
    assert (
        matplotlib.colors.to_hex(handles["Share of risk"].get_facecolor()) == "#ff0000"
    )
    plt.close(fig)
