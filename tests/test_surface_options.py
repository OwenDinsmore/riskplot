"""Tests for surface plot options, input validation and the portfolio surface."""

import warnings
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.contour import ContourSet

from riskplot.charts.surface import (
    SurfaceRiskPlot,
    portfolio_optimization_surface,
)

try:
    import plotly.graph_objects  # noqa: F401

    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

needs_plotly = pytest.mark.skipif(not HAS_PLOTLY, reason="Plotly not available")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def triangle():
    """Three points whose convex hull covers only half of the bounding box."""
    return pd.DataFrame(
        {"x": [0.0, 1.0, 0.0], "y": [0.0, 0.0, 1.0], "z": [1.0, 2.0, 3.0]}
    )


@pytest.fixture
def scattered():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 5, 60)
    y = rng.uniform(0, 3, 60)
    return pd.DataFrame({"x": x, "y": y, "z": 0.5 * x + 0.3 * y})


def _contour_set(ax):
    return next(c for c in ax.collections if isinstance(c, ContourSet))


class TestInterpolationMethod:
    def test_nearest_is_honoured(self, triangle):
        plot = SurfaceRiskPlot()
        plot.plot(triangle, "x", "y", "z", interpolation_method="linear")
        linear = plot.surface_data["z_grid"]
        plot.plot(triangle, "x", "y", "z", interpolation_method="nearest")
        nearest = plot.surface_data["z_grid"]

        # Linear leaves cells outside the hull empty; nearest fills every cell
        # with one of the input values.
        assert np.isnan(linear).any()
        assert np.isfinite(nearest).all()
        assert set(np.unique(nearest)) <= {1.0, 2.0, 3.0}

    def test_cubic(self, scattered):
        plot = SurfaceRiskPlot()
        plot.plot(scattered, "x", "y", "z", interpolation_method="cubic")
        grid = plot.surface_data
        inside = np.isfinite(grid["z_grid"])
        expected = 0.5 * grid["x_grid"] + 0.3 * grid["y_grid"]
        np.testing.assert_allclose(grid["z_grid"][inside], expected[inside], atol=1e-6)

    def test_unknown_method_rejected(self, triangle):
        with pytest.raises(ValueError, match="interpolation_method"):
            SurfaceRiskPlot().plot(
                triangle, "x", "y", "z", interpolation_method="spline"
            )

    def test_extrapolate_fills_outside_hull(self, triangle):
        plot = SurfaceRiskPlot()
        plot.plot(triangle, "x", "y", "z", extrapolate=True)
        grid = plot.surface_data["z_grid"]
        assert np.isfinite(grid).all()
        # Corner (0, 0) is a data point, so linear interpolation keeps it exact.
        assert grid[0, 0] == pytest.approx(1.0)

    def test_degenerate_cubic_falls_back(self):
        collinear = pd.DataFrame(
            {"x": [0, 1, 2, 3], "y": [0, 0, 0, 0], "z": [1, 2, 3, 4]}
        )
        plot = SurfaceRiskPlot()
        plot.plot(collinear, "x", "y", "z", interpolation_method="cubic")
        assert np.isfinite(plot.surface_data["z_grid"]).all()


class TestValidation:
    def test_unknown_surface_type_rejected(self, triangle):
        # Used to silently draw a filled contour.
        with pytest.raises(ValueError, match="surface_type"):
            SurfaceRiskPlot().plot(triangle, "x", "y", "z", surface_type="heatmap")

    @pytest.mark.parametrize("res", [0, 1])
    def test_grid_resolution_too_small(self, triangle, res):
        with pytest.raises(ValueError, match="grid_resolution"):
            SurfaceRiskPlot().plot(triangle, "x", "y", "z", grid_resolution=res)

    @pytest.mark.parametrize("res", [2.5, "50", True])
    def test_grid_resolution_type(self, triangle, res):
        with pytest.raises(TypeError, match="grid_resolution"):
            SurfaceRiskPlot().plot(triangle, "x", "y", "z", grid_resolution=res)

    def test_grid_resolution_numpy_int(self, triangle):
        plot = SurfaceRiskPlot()
        plot.plot(triangle, "x", "y", "z", grid_resolution=np.int64(7))
        assert plot.surface_data["z_grid"].shape == (7, 7)

    def test_non_numeric_column(self):
        df = pd.DataFrame({"x": ["a", "b", "c"], "y": [0, 1, 0], "z": [1, 2, 3]})
        with pytest.raises(ValueError, match="'x' must be numeric"):
            SurfaceRiskPlot().plot(df, "x", "y", "z")

    def test_numeric_strings_coerced(self):
        df = pd.DataFrame({"x": ["0", "1", "0"], "y": [0, 0, 1], "z": [1, 2, 3]})
        fig, _ = SurfaceRiskPlot().plot(df, "x", "y", "z")
        assert isinstance(fig, plt.Figure)

    def test_dropped_rows_warn_with_count(self):
        df = pd.DataFrame(
            {"x": [0, 1, 0, np.nan, 1], "y": [0, 0, 1, 1, np.inf], "z": [1, 2, 3, 4, 5]}
        )
        with pytest.warns(UserWarning, match="Dropped 2 of 5 rows"):
            SurfaceRiskPlot().plot(df, "x", "y", "z")

    def test_clean_data_does_not_warn(self, triangle):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            SurfaceRiskPlot().plot(triangle, "x", "y", "z")

    def test_all_nan_raises(self):
        df = pd.DataFrame({"x": [np.nan], "y": [1.0], "z": [1.0]})
        with pytest.warns(UserWarning), pytest.raises(ValueError, match="No finite"):
            SurfaceRiskPlot().plot(df, "x", "y", "z")


class TestDegenerateAxes:
    def test_constant_x_gets_nonzero_width(self):
        df = pd.DataFrame({"x": [2.0, 2.0, 2.0], "y": [0.0, 1.0, 2.0], "z": [1, 2, 3]})
        plot = SurfaceRiskPlot()
        plot.plot(df, "x", "y", "z")
        xg = plot.surface_data["x_grid"]
        assert xg.min() < 2.0 < xg.max()
        assert np.isfinite(plot.surface_data["z_grid"]).all()

    def test_single_point_at_origin(self):
        df = pd.DataFrame({"x": [0.0], "y": [0.0], "z": [4.0]})
        plot = SurfaceRiskPlot()
        plot.plot(df, "x", "y", "z", surface_type="contourf")
        assert plot.surface_data["x_grid"].min() < 0 < plot.surface_data["x_grid"].max()
        assert np.all(plot.surface_data["z_grid"] == 4.0)


class TestRendering:
    def test_levels_honoured(self, scattered):
        _, ax = SurfaceRiskPlot().plot(
            scattered, "x", "y", "z", surface_type="contourf", levels=[0, 1, 2, 3]
        )
        np.testing.assert_array_equal(_contour_set(ax).levels, [0, 1, 2, 3])

    def test_integer_levels(self, scattered):
        _, ax = SurfaceRiskPlot().plot(scattered, "x", "y", "z", levels=4)
        assert len(_contour_set(ax).levels) <= 6

    def test_contourf_colorbar_label(self, scattered):
        fig, _ = SurfaceRiskPlot().plot(
            scattered, "x", "y", "z", surface_type="contourf", z_label="Loss"
        )
        cbar_ax = fig.axes[-1]
        assert cbar_ax.get_ylabel() == "Loss"

    @pytest.mark.parametrize("kind", ["surface", "wireframe"])
    def test_3d_sets_fig_so_save_works(self, scattered, kind, tmp_path):
        plot = SurfaceRiskPlot()
        fig, ax = plot.plot(scattered, "x", "y", "z", surface_type=kind)
        assert plot.fig is fig and plot.ax is ax
        out = tmp_path / "surface.png"
        plot.save(str(out))
        assert out.stat().st_size > 0

    def test_3d_figsize(self, scattered):
        fig, _ = SurfaceRiskPlot().plot(
            scattered, "x", "y", "z", surface_type="surface", figsize=(4, 3)
        )
        np.testing.assert_allclose(fig.get_size_inches(), (4, 3))


class TestMetrics:
    def test_metrics_ignore_nan_cells(self, triangle):
        plot = SurfaceRiskPlot()
        plot.plot(triangle, "x", "y", "z")
        metrics = plot.calculate_surface_metrics()
        assert 1.0 <= metrics["surface_min"] <= metrics["surface_max"] <= 3.0
        assert plot.get_metrics()["max"] == metrics["surface_max"]

    def test_all_nan_grid_raises_clear_error(self):
        plot = SurfaceRiskPlot()
        nan_grid = np.full((3, 3), np.nan)
        plot.surface_data = {"x_grid": nan_grid, "y_grid": nan_grid, "z_grid": nan_grid}
        with pytest.raises(ValueError, match="no finite values"):
            plot.get_metrics()
        with pytest.raises(ValueError, match="no finite values"):
            plot.calculate_surface_metrics()


@needs_plotly
class TestInteractive:
    def test_nan_rows_dropped(self):
        df = pd.DataFrame(
            {"x": [0, 1, 0, 1, np.nan], "y": [0, 0, 1, 1, 1], "z": [1, 2, 3, 9, 1]}
        )
        with pytest.warns(UserWarning, match="Dropped 1"):
            fig = SurfaceRiskPlot().plot_interactive(df, "x", "y", "z")
        z = np.asarray(fig.data[0].z, dtype=float)
        assert np.isfinite(z).all()

    def test_options_and_surface_data(self, scattered):
        plot = SurfaceRiskPlot()
        fig = plot.plot_interactive(
            scattered,
            "x",
            "y",
            "z",
            grid_resolution=12,
            interpolation_method="nearest",
            x_label="Horizon",
            title="T",
        )
        assert np.asarray(fig.data[0].z).shape == (12, 12)
        assert plot.surface_data["z_grid"].shape == (12, 12)
        assert fig.layout.scene.xaxis.title.text == "Horizon"
        assert fig.layout.scene.zaxis.title.text == "z"
        assert fig.layout.title.text == "T"
        assert np.isfinite(plot.get_metrics()["mean"])

    def test_degenerate_points(self):
        df = pd.DataFrame({"x": [0, 1, 2], "y": [0, 0, 0], "z": [1, 2, 3]})
        fig = SurfaceRiskPlot().plot_interactive(df, "x", "y", "z")
        assert np.isfinite(np.asarray(fig.data[0].z, dtype=float)).all()


@needs_plotly
class TestPortfolioSurface:
    @pytest.fixture
    def returns(self):
        rng = np.random.default_rng(1)
        n = 500
        return pd.DataFrame(
            {
                "Bonds": rng.normal(0.0002, 0.003, n),
                "Equity": rng.normal(0.0006, 0.012, n),
                "EM": rng.normal(0.0008, 0.018, n),
            }
        )

    def test_default_grid_unchanged_without_returns(self):
        fig = portfolio_optimization_surface(None)
        assert len(fig.data) == 1
        x = np.asarray(fig.data[0].x)
        y = np.asarray(fig.data[0].y)
        z = np.asarray(fig.data[0].z)
        assert x.min() == pytest.approx(0.05) and x.max() == pytest.approx(0.25)
        assert y.min() == pytest.approx(0.02) and y.max() == pytest.approx(0.15)
        np.testing.assert_allclose(z, (y - 0.02) / x)

    def test_returns_are_used(self, returns):
        # ``returns`` used to be accepted and ignored.
        fig = portfolio_optimization_surface(returns, periods_per_year=252)
        assets = fig.data[1]
        assert list(assets.text) == ["Bonds", "Equity", "EM"]
        mu = returns.mean() * 252
        sigma = returns.std(ddof=1) * np.sqrt(252)
        np.testing.assert_allclose(assets.x, sigma.to_numpy())
        np.testing.assert_allclose(assets.y, mu.to_numpy())
        np.testing.assert_allclose(assets.z, ((mu - 0.02) / sigma).to_numpy())

        # The grid covers every asset and keeps volatility strictly positive.
        x = np.asarray(fig.data[0].x)
        y = np.asarray(fig.data[0].y)
        assert 0 < x.min() <= sigma.min() and x.max() >= sigma.max()
        assert y.min() <= mu.min() and y.max() >= mu.max()

    def test_explicit_ranges_win(self, returns):
        fig = portfolio_optimization_surface(
            returns, risk_range=(0.1, 0.2), return_range=(0.0, 0.1)
        )
        x = np.asarray(fig.data[0].x)
        assert x.min() == pytest.approx(0.1) and x.max() == pytest.approx(0.2)

    def test_risk_free_rate_and_title(self):
        # ``title`` used to raise "got multiple values for keyword argument".
        fig = portfolio_optimization_surface(None, risk_free_rate=0.05, title="Custom")
        assert fig.layout.title.text == "Custom"
        x = np.asarray(fig.data[0].x)
        y = np.asarray(fig.data[0].y)
        np.testing.assert_allclose(np.asarray(fig.data[0].z), (y - 0.05) / x)

    def test_unusable_assets_warn(self, returns):
        returns = returns.assign(Cash=0.0, Empty=np.nan)
        with pytest.warns(UserWarning, match="Cash.*Empty"):
            fig = portfolio_optimization_surface(returns)
        assert list(fig.data[1].text) == ["Bonds", "Equity", "EM"]

    def test_series_input(self, returns):
        fig = portfolio_optimization_surface(returns["Equity"])
        assert list(fig.data[1].text) == ["Equity"]

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"risk_range": (0.0, 0.2)}, "strictly positive"),
            ({"risk_range": (0.2, 0.1)}, "low < high"),
            ({"return_range": (0.1,)}, "pair"),
            ({"grid_resolution": 1}, "grid_resolution"),
            ({"periods_per_year": 0, "returns": [[0.1], [0.2]]}, "periods_per_year"),
        ],
    )
    def test_validation(self, kwargs, match):
        kwargs.setdefault("returns", None)
        with pytest.raises(ValueError, match=match):
            portfolio_optimization_surface(**kwargs)

    def test_no_usable_assets(self):
        with pytest.warns(UserWarning), pytest.raises(ValueError, match="no asset"):
            portfolio_optimization_surface(pd.DataFrame({"A": [0.01, 0.01, 0.01]}))


def test_portfolio_surface_requires_plotly():
    with patch("riskplot.charts.surface.HAS_PLOTLY", False):
        with pytest.raises(ImportError, match="Plotly required"):
            portfolio_optimization_surface(None)


@needs_plotly
class TestCorrelationSurface:
    def test_fixed_symmetric_colour_scale(self):
        from riskplot.charts.surface import CorrelationSurface

        corr = pd.DataFrame(
            [[1.0, 0.3], [0.3, 1.0]], index=["A", "B"], columns=["A", "B"]
        )
        fig = CorrelationSurface().plot_correlation_surface(corr, title="C")
        surface = fig.data[0]
        assert (surface.cmin, surface.cmax) == (-1, 1)
        assert list(fig.layout.scene.xaxis.ticktext) == ["A", "B"]
        assert fig.layout.title.text == "C"

    def test_array_input_and_square_check(self):
        from riskplot.charts.surface import CorrelationSurface

        fig = CorrelationSurface().plot_correlation_surface(np.eye(3))
        assert np.asarray(fig.data[0].z).shape == (3, 3)
        with pytest.raises(ValueError, match="square"):
            CorrelationSurface().plot_correlation_surface(np.ones((2, 3)))


def test_correlation_surface_requires_plotly():
    from riskplot.charts.surface import CorrelationSurface

    with patch("riskplot.charts.surface.HAS_PLOTLY", False):
        with pytest.raises(ImportError, match="Plotly required"):
            CorrelationSurface().plot_correlation_surface(np.eye(2))
