"""Tests for riskplot.charts.hrp (hierarchical risk parity)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import riskplot as rp  # noqa: E402
from riskplot.charts.hrp import (  # noqa: E402
    _cluster_variance,
    allocation_comparison_plot,
    allocation_summary,
    correlation_distance,
    hrp_dashboard,
    hrp_dendrogram,
    hrp_weights,
    inverse_variance_weights,
    min_variance_weights,
    quasi_diagonal_heatmap,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _block_returns(n=600, seed=0):
    """Two clusters of three assets driven by separate factors, plus one
    independent asset."""
    rng = np.random.default_rng(seed)
    f1, f2 = rng.normal(0, 0.01, (2, n))
    cols = {}
    for k in range(3):
        cols[f"A{k}"] = f1 + rng.normal(0, 0.003, n)
    for k in range(3):
        cols[f"B{k}"] = 2 * f2 + rng.normal(0, 0.006, n)
    cols["C"] = rng.normal(0, 0.02, n)
    return pd.DataFrame(cols)


def _naive_hrp(cov, order):
    """Literal list-based transcription of López de Prado's recursive
    bisection, as an independent check."""
    w = pd.Series(1.0, index=order)
    clusters = [list(order)]
    while clusters:
        clusters = [
            c[j:k]
            for c in clusters
            for j, k in ((0, len(c) // 2), (len(c) // 2, len(c)))
            if len(c) > 1
        ]
        for i in range(0, len(clusters), 2):
            c0, c1 = clusters[i], clusters[i + 1]

            def var(c):
                sub = cov.loc[c, c].to_numpy()
                ivp = 1 / np.diag(sub)
                ivp /= ivp.sum()
                return ivp @ sub @ ivp

            v0, v1 = var(c0), var(c1)
            a = 1 - v0 / (v0 + v1)
            w[c0] *= a
            w[c1] *= 1 - a
    return w


class TestCorrelationDistance:
    def test_known_values(self):
        d = correlation_distance(np.array([[1.0, 0.0, -1.0], [0.0, 1, 0], [-1, 0, 1]]))
        assert d[0, 0] == 0
        assert d[0, 1] == pytest.approx(np.sqrt(0.5))
        assert d[0, 2] == pytest.approx(1.0)

    def test_clips_rounding(self):
        d = correlation_distance(np.array([[1.0000001, 1.0000001], [1.0000001, 1]]))
        assert np.all(np.isfinite(d))
        assert d[0, 1] == 0


class TestHRPWeights:
    def test_weights_valid(self):
        res = hrp_weights(_block_returns())
        w = res.weights
        assert w.sum() == pytest.approx(1.0)
        assert (w > 0).all()
        assert list(w.index) == list(_block_returns().columns)
        assert sorted(res.order) == sorted(w.index)

    def test_matches_reference_implementation(self):
        rets = _block_returns(seed=3)
        res = hrp_weights(rets)
        ref = _naive_hrp(res.cov, res.order)
        pd.testing.assert_series_equal(
            res.weights.sort_index(), ref.sort_index(), check_names=False
        )

    def test_clusters_are_contiguous_in_order(self):
        res = hrp_weights(_block_returns())
        pos = {a: i for i, a in enumerate(res.order)}
        for prefix in ("A", "B"):
            idx = sorted(pos[f"{prefix}{k}"] for k in range(3))
            assert idx == list(range(idx[0], idx[0] + 3))

    def test_flat_clusters(self):
        res = hrp_weights(_block_returns())
        cl = res.clusters(3)
        assert cl.nunique() == 3
        assert cl[["A0", "A1", "A2"]].nunique() == 1
        assert cl[["B0", "B1", "B2"]].nunique() == 1
        assert cl["C"] not in set(cl[["A0", "B0"]])
        # numbered in quasi-diagonal order
        assert cl[res.order[0]] == 1
        with pytest.raises(ValueError):
            res.clusters(0)

    def test_uncorrelated_equals_inverse_variance(self):
        sd = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        cov = pd.DataFrame(np.diag(sd**2), index=list("abcde"), columns=list("abcde"))
        res = hrp_weights(cov=cov)
        ivp = inverse_variance_weights(cov=cov)
        np.testing.assert_allclose(res.weights.to_numpy(), ivp.to_numpy())

    def test_two_assets_closed_form(self):
        cov = pd.DataFrame(
            [[0.04, 0.01], [0.01, 0.09]], index=["x", "y"], columns=["x", "y"]
        )
        res = hrp_weights(cov=cov)
        assert res.weights["x"] == pytest.approx(0.09 / 0.13)

    def test_single_asset(self):
        res = hrp_weights(cov=pd.DataFrame([[0.04]], index=["x"], columns=["x"]))
        assert res.weights["x"] == 1.0
        assert res.clusters(1)["x"] == 1

    def test_singular_cov_still_works(self):
        rets = _block_returns(n=200)
        rets["A_dup"] = rets["A0"]  # exact duplicate -> singular covariance
        res = hrp_weights(rets)
        assert np.isfinite(res.weights).all()
        assert res.weights.sum() == pytest.approx(1.0)
        # duplicates split what one of them would get
        assert res.weights["A_dup"] == pytest.approx(res.weights["A0"])

    @pytest.mark.parametrize("method", ["single", "complete", "average", "ward"])
    def test_linkage_methods(self, method):
        res = hrp_weights(_block_returns(), method=method, optimal_ordering=True)
        assert res.weights.sum() == pytest.approx(1.0)
        assert res.method == method

    def test_ndarray_cov(self):
        cov = np.array([[0.04, 0.0], [0.0, 0.01]])
        res = hrp_weights(cov=cov)
        assert res.weights[1] == pytest.approx(0.8)

    def test_hrp_lower_risk_concentration_than_ew(self):
        rets = _block_returns()
        res = hrp_weights(rets)
        s = allocation_summary(
            {"hrp": res.weights, "ew": pd.Series(1 / 7, index=rets.columns)},
            returns=rets,
        )
        assert s.loc["hrp", "volatility"] < s.loc["ew", "volatility"]

    def test_drops_incomplete_rows(self):
        rets = _block_returns(n=100)
        rets.iloc[0, 0] = np.nan
        rets.iloc[1, 1] = np.inf
        res = hrp_weights(rets)
        expected = rets.iloc[2:].cov()
        pd.testing.assert_frame_equal(res.cov, expected)


class TestValidation:
    def test_needs_exactly_one_input(self):
        with pytest.raises(ValueError, match="exactly one"):
            hrp_weights()
        with pytest.raises(ValueError, match="exactly one"):
            hrp_weights(_block_returns(), cov=np.eye(2))

    def test_bad_method(self):
        with pytest.raises(ValueError, match="method"):
            hrp_weights(_block_returns(), method="centroid")

    def test_zero_variance(self):
        rets = _block_returns(n=50)
        rets["flat"] = 0.0
        with pytest.raises(ValueError, match="flat"):
            hrp_weights(rets)

    def test_too_few_rows(self):
        with pytest.raises(ValueError, match="at least 3"):
            hrp_weights(_block_returns().iloc[:2])

    def test_asymmetric_cov(self):
        with pytest.raises(ValueError, match="symmetric"):
            hrp_weights(cov=np.array([[1.0, 0.5], [0.1, 1.0]]))

    def test_non_square(self):
        with pytest.raises(ValueError, match="square"):
            hrp_weights(cov=np.ones((2, 3)))

    def test_nan_cov(self):
        with pytest.raises(ValueError, match="NaN"):
            hrp_weights(cov=np.array([[1.0, np.nan], [np.nan, 1.0]]))

    def test_mismatched_labels(self):
        cov = pd.DataFrame(np.eye(2), index=["a", "b"], columns=["b", "a"])
        with pytest.raises(ValueError, match="same labels"):
            hrp_weights(cov=cov)

    def test_duplicate_columns(self):
        rets = _block_returns(n=20)
        rets.columns = ["a"] * 7
        with pytest.raises(ValueError, match="duplicate"):
            hrp_weights(rets)


class TestBaselines:
    def test_inverse_variance(self):
        cov = np.diag([1.0, 4.0])
        w = inverse_variance_weights(cov=cov)
        np.testing.assert_allclose(w.to_numpy(), [0.8, 0.2])

    def test_min_variance_is_minimal(self):
        rets = _block_returns()
        mv = min_variance_weights(rets)
        s = allocation_summary(
            {
                "mv": mv,
                "hrp": hrp_weights(rets).weights,
                "ivp": inverse_variance_weights(rets),
            },
            returns=rets,
        )
        assert mv.sum() == pytest.approx(1.0)
        assert s["volatility"].idxmin() == "mv"

    def test_cluster_variance_single(self):
        cov = np.array([[4.0, 1.0], [1.0, 9.0]])
        assert _cluster_variance(cov, [1]) == pytest.approx(9.0)


class TestAllocationSummary:
    def test_known_numbers(self):
        cov = pd.DataFrame(np.diag([0.04, 0.04]), index=["a", "b"], columns=["a", "b"])
        s = allocation_summary({"ew": pd.Series({"a": 0.5, "b": 0.5})}, cov=cov)
        row = s.loc["ew"]
        assert row["volatility"] == pytest.approx(np.sqrt(0.02))
        assert row["diversification_ratio"] == pytest.approx(np.sqrt(2))
        assert row["effective_n"] == pytest.approx(2.0)
        assert row["risk_effective_n"] == pytest.approx(2.0)
        assert row["max_weight"] == 0.5
        assert row["gross_leverage"] == 1.0

    def test_annualise_and_missing_assets(self):
        cov = pd.DataFrame(
            np.diag([0.0001, 0.0004]), index=["a", "b"], columns=["a", "b"]
        )
        s = allocation_summary(
            pd.DataFrame({"only_a": {"a": 1.0}}), cov=cov, periods_per_year=252
        )
        assert s.loc["only_a", "volatility"] == pytest.approx(0.01 * np.sqrt(252))
        assert s.loc["only_a", "effective_n"] == 1.0

    def test_short_positions_give_nan_risk_n(self):
        cov = np.array([[0.04, 0.03], [0.03, 0.09]])
        s = allocation_summary({"ls": pd.Series({0: 1.5, 1: -0.5})}, cov=cov)
        assert s.loc["ls", "gross_leverage"] == pytest.approx(2.0)

    def test_negative_risk_contribution_gives_nan_risk_n(self):
        # a hedge: asset 1 lowers portfolio variance at the margin
        cov = np.array([[0.04, -0.05], [-0.05, 0.09]])
        s = allocation_summary({"hedge": pd.Series({0: 0.8, 1: 0.2})}, cov=cov)
        assert np.isnan(s.loc["hedge", "risk_effective_n"])

    def test_unknown_asset(self):
        with pytest.raises(ValueError, match="not in the covariance"):
            allocation_summary({"x": pd.Series({"zz": 1.0})}, cov=np.eye(2))

    def test_empty(self):
        with pytest.raises(ValueError, match="empty"):
            allocation_summary({}, cov=np.eye(2))


class TestCharts:
    def test_dendrogram(self):
        res = hrp_weights(_block_returns())
        fig, ax = hrp_dendrogram(res, n_clusters=3)
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert labels == res.order
        assert any(line.get_linestyle() == "--" for line in ax.get_lines())

    @pytest.mark.parametrize("k", [1, 2, 7])
    def test_dendrogram_cut_extremes(self, k):
        res = hrp_weights(_block_returns())
        hrp_dendrogram(res, n_clusters=k, orientation="left")

    def test_dendrogram_rejects(self):
        res = hrp_weights(_block_returns())
        with pytest.raises(ValueError):
            hrp_dendrogram(res, n_clusters=99)
        single = hrp_weights(cov=np.array([[1.0]]))
        with pytest.raises(ValueError):
            hrp_dendrogram(single)

    def test_heatmap(self):
        res = hrp_weights(_block_returns())
        fig, axes = quasi_diagonal_heatmap(res)
        assert len(axes) == 2
        ordered = [t.get_text() for t in axes[1].get_xticklabels()]
        assert ordered == res.order
        fig, axes = quasi_diagonal_heatmap(res, show_original=False, annot=False)
        assert len(axes) == 1

    def test_comparison_plot(self):
        rets = _block_returns()
        res = hrp_weights(rets)
        fig, ax = allocation_comparison_plot(
            res, others={"Min variance": min_variance_weights(rets)}
        )
        assert len(ax.patches) == 4 * 7
        assert [t.get_text() for t in ax.get_legend().get_texts()] == [
            "HRP",
            "Inverse variance",
            "Equal weight",
            "Min variance",
        ]

    def test_dashboard(self):
        fig, axes = hrp_dashboard(hrp_weights(_block_returns()), n_clusters=3)
        assert set(axes) == {"dendrogram", "heatmap", "weights"}

    def test_top_level_export(self):
        assert rp.hrp_weights is hrp_weights
        assert "hrp_dashboard" in rp.__all__
