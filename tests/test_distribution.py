"""Tests for riskplot.charts.distribution (violin, box, density, Q-Q, summary)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PathCollection, PolyCollection
from scipy import stats

from riskplot.charts.distribution import (
    BoxPlot,
    DensityComparison,
    QQPlot,
    ViolinPlot,
    _safe_kde,
    _trapezoid,
    risk_distribution_summary,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "category": np.repeat(["A", "B", "C"], 60),
            "group": np.tile(["x", "y"], 90),
            "value": rng.normal(size=180),
        }
    )


@pytest.fixture
def degenerate():
    # A: constant, B: single observation, C: ordinary sample.
    return pd.DataFrame(
        {
            "category": ["A"] * 5 + ["B"] + ["C"] * 4,
            "value": [1.0] * 5 + [2.0] + [0.0, 1.0, 2.0, 3.0],
        }
    )


def _polys(ax):
    return [c for c in ax.collections if isinstance(c, PolyCollection)]


def _scatters(ax):
    return [c for c in ax.collections if isinstance(c, PathCollection)]


# --------------------------------------------------------------------- KDE


class TestSafeKde:
    def test_regular_sample(self):
        x, d = _safe_kde(np.array([0.0, 1.0, 2.0, 5.0]))
        assert len(x) == len(d) == 200
        assert x[0] == 0.0 and x[-1] == 5.0
        assert np.all(d > 0)

    @pytest.mark.parametrize(
        "data", [[], [3.0], [2.0, 2.0, 2.0], [np.nan, 1.0], [np.inf, 1.0, 1.0]]
    )
    def test_degenerate_returns_empty(self, data):
        x, d = _safe_kde(np.array(data, dtype=float))
        assert x.size == 0 and d.size == 0

    def test_bandwidth_is_used(self):
        data = np.array([0.0, 0.1, 0.2, 5.0, 5.1, 5.2])
        _, narrow = _safe_kde(data, 0.05)
        _, wide = _safe_kde(data, 2.0)
        # A wide kernel smooths the bimodal valley away.
        assert narrow[100] < wide[100]

    def test_trapezoid_integrates(self):
        x = np.linspace(0, 1, 101)
        assert _trapezoid(np.ones_like(x), x) == pytest.approx(1.0)


# ------------------------------------------------------------------ Violin


class TestViolinPlot:
    def test_basic(self, frame):
        fig, ax = ViolinPlot().plot(frame, "category", "value")
        assert isinstance(fig, plt.Figure)
        assert len(_polys(ax)) == 3
        assert [t.get_text() for t in ax.get_xticklabels()] == ["A", "B", "C"]

    def test_grouped_has_legend(self, frame):
        _, ax = ViolinPlot().plot(frame, "category", "value", group_col="group")
        assert len(_polys(ax)) == 6
        legend = ax.get_legend()
        assert legend is not None
        assert sorted(t.get_text() for t in legend.get_texts()) == ["x", "y"]

    def test_constant_and_single_value_categories(self, degenerate):
        # Previously raised numpy.linalg.LinAlgError from gaussian_kde.
        fig, ax = ViolinPlot().plot(degenerate, "category", "value")
        assert isinstance(fig, plt.Figure)
        # Only category C has a real density.
        assert len(_polys(ax)) == 1

    def test_all_optional_elements_off(self, frame):
        _, ax = ViolinPlot().plot(
            frame,
            "category",
            "value",
            show_box=False,
            show_median=False,
            show_mean=False,
            show_outliers=False,
        )
        assert len(ax.get_lines()) == 0
        assert len(_scatters(ax)) == 0
        assert len(_polys(ax)) == 3

    def test_flags_control_elements(self, frame):
        _, ax = ViolinPlot().plot(
            frame,
            "category",
            "value",
            show_box=True,
            show_median=False,
            show_mean=True,
            show_outliers=False,
        )
        # 3 box lines per violin, no median line; one mean marker per violin.
        assert len(ax.get_lines()) == 9
        assert len(_scatters(ax)) == 3

    def test_outliers_drawn_beyond_tukey_fences(self):
        values = np.concatenate([np.linspace(-1, 1, 50), [25.0, -30.0]])
        df = pd.DataFrame({"category": "A", "value": values})
        _, ax = ViolinPlot().plot(
            df, "category", "value", show_mean=False, show_outliers=True
        )
        (outliers,) = _scatters(ax)
        ys = sorted(outliers.get_offsets()[:, 1])
        assert ys == [-30.0, 25.0]

    def test_bandwidth_changes_shape(self, frame):
        _, ax1 = ViolinPlot().plot(frame, "category", "value", bandwidth=0.05)
        _, ax2 = ViolinPlot().plot(frame, "category", "value", bandwidth=1.0)
        v1 = _polys(ax1)[0].get_paths()[0].vertices
        v2 = _polys(ax2)[0].get_paths()[0].vertices
        assert not np.allclose(v1, v2)

    def test_missing_column(self, frame):
        with pytest.raises(ValueError, match="Missing required columns"):
            ViolinPlot().plot(frame, "category", "nope")


# --------------------------------------------------------------------- Box


class TestBoxPlot:
    def test_basic(self, frame):
        # Previously a TypeError on Matplotlib >= 3.11 (labels= kwarg removed).
        _, ax = BoxPlot().plot(frame, "category", "value")
        assert [t.get_text() for t in ax.get_xticklabels()] == ["A", "B", "C"]
        assert len(ax.patches) == 3

    def test_grouped(self, frame):
        _, ax = BoxPlot().plot(frame, "category", "value", group_col="group")
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert labels == ["A\nx", "A\ny", "B\nx", "B\ny", "C\nx", "C\ny"]
        assert len(ax.patches) == 6

    def test_non_string_categories(self):
        df = pd.DataFrame({"year": [2020] * 3 + [2021] * 3, "v": range(6)})
        _, ax = BoxPlot().plot(df, "year", "v", notch=False, show_fliers=False)
        assert [t.get_text() for t in ax.get_xticklabels()] == ["2020", "2021"]


# ----------------------------------------------------------------- Density


class TestDensityComparison:
    def test_basic_normalized(self, frame):
        # Previously AttributeError: numpy has no attribute 'trapz' (NumPy 2.x).
        _, ax = DensityComparison().plot(frame, "category", "value")
        lines = ax.get_lines()
        assert len(lines) == 3
        for line in lines:
            x, y = line.get_data()
            assert _trapezoid(y, x) == pytest.approx(1.0)
        assert ax.get_legend() is not None

    def test_skips_degenerate_categories(self, degenerate):
        _, ax = DensityComparison().plot(degenerate, "category", "value")
        assert [ln.get_label() for ln in ax.get_lines()] == ["C"]

    def test_all_degenerate_has_no_legend(self):
        df = pd.DataFrame({"category": ["A", "A", "B"], "value": [1.0, 1.0, 2.0]})
        _, ax = DensityComparison().plot(df, "category", "value")
        assert len(ax.get_lines()) == 0
        assert ax.get_legend() is None


# ---------------------------------------------------------------------- QQ


class TestQQPlot:
    def _fit_r(self, ax):
        pts, fit = ax.get_lines()[:2]
        x, y = pts.get_data()
        return np.corrcoef(x, y)[0, 1]

    def test_normal(self, frame):
        _, ax = QQPlot().plot(frame, "value")
        assert self._fit_r(ax) > 0.98

    def test_t_distribution(self):
        # Previously ValueError: t.fit returns (df, loc, scale), not 2 values.
        rng = np.random.default_rng(1)
        df = pd.DataFrame({"value": stats.t.rvs(3, size=400, random_state=rng)})
        _, ax = QQPlot().plot(df, "value", distribution="t")
        assert self._fit_r(ax) > 0.98

    def test_shape_distribution_lognorm(self):
        # Previously TypeError: lognorm needs its shape parameter 's'.
        rng = np.random.default_rng(2)
        df = pd.DataFrame({"value": rng.lognormal(sigma=0.8, size=400)})
        _, ax = QQPlot().plot(df, "value", distribution="lognorm")
        assert self._fit_r(ax) > 0.98

    def test_shapeless_distribution(self):
        rng = np.random.default_rng(3)
        df = pd.DataFrame({"value": rng.exponential(size=300)})
        _, ax = QQPlot().plot(df, "value", distribution="expon")
        assert self._fit_r(ax) > 0.97

    @pytest.mark.parametrize("name", ["not_a_dist", "poisson", "probplot"])
    def test_unknown_distribution(self, frame, name):
        with pytest.raises(ValueError, match="Unknown continuous distribution"):
            QQPlot().plot(frame, "value", distribution=name)


# ----------------------------------------------------------------- Summary


class TestRiskDistributionSummary:
    def test_basic(self, frame):
        fig, axes = risk_distribution_summary(frame, "value")
        assert axes.shape == (2, 2)
        assert len(axes[1, 1].get_lines()) == 1

    def test_constant_column(self):
        df = pd.DataFrame({"value": [0.5] * 10})
        fig, axes = risk_distribution_summary(df, "value")
        assert len(axes[1, 1].get_lines()) == 0
        assert "KDE undefined" in axes[1, 1].texts[0].get_text()

    def test_empty_column_raises(self):
        df = pd.DataFrame({"value": [np.nan, np.nan]})
        with pytest.raises(ValueError, match="no non-missing values"):
            risk_distribution_summary(df, "value")
