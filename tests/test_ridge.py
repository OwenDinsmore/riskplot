"""
Tests for ridge plot functionality.
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from riskplot.ridge import _sort_rating_strings, ridge_plot


class TestRidgePlot:
    """Test cases for ridge_plot function."""

    def setup_method(self):
        """Set up test data."""
        self.simple_data = pd.DataFrame({
            'category': ['A', 'A', 'B', 'B', 'C', 'C'],
            'value': ['high', 'medium', 'low', 'medium', 'high', 'low']
        })

        self.numeric_data = pd.DataFrame({
            'category': ['A', 'A', 'B', 'B', 'C', 'C'],
            'value': [1, 2, 3, 4, 5, 6]
        })

        self.grouped_data = pd.DataFrame({
            'category': ['A', 'A', 'A', 'A', 'B', 'B'],
            'value': ['high', 'low', 'high', 'low', 'medium', 'high'],
            'group': ['G1', 'G1', 'G2', 'G2', 'G1', 'G2']
        })

    def test_basic_ridge_plot(self):
        """Test basic ridge plot creation."""
        fig, ax = ridge_plot(self.simple_data, 'category', 'value')
        assert isinstance(fig, plt.Figure)
        assert len(ax.get_lines()) > 0  # Should have some plotted lines
        plt.close(fig)

    def test_numeric_data(self):
        """Test ridge plot with numeric data."""
        fig, ax = ridge_plot(self.numeric_data, 'category', 'value')
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_grouped_ridge_plot(self):
        """Test ridge plot with groups."""
        fig, ax = ridge_plot(self.grouped_data, 'category', 'value', 'group')
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_custom_parameters(self):
        """Test ridge plot with custom parameters."""
        fig, ax = ridge_plot(
            self.simple_data,
            'category',
            'value',
            figsize=(8, 4),
            y_spacing=1.0,
            colormap1='Blues',
            show_mean=False,
            show_count=False
        )
        assert isinstance(fig, plt.Figure)
        assert fig.get_figwidth() == 8
        assert fig.get_figheight() == 4
        plt.close(fig)

    def test_invalid_columns(self):
        """Test error handling for invalid column names."""
        with pytest.raises(ValueError, match="Category column 'invalid' not found"):
            ridge_plot(self.simple_data, 'invalid', 'value')

        with pytest.raises(ValueError, match="Value column 'invalid' not found"):
            ridge_plot(self.simple_data, 'category', 'invalid')

    def test_custom_category_order(self):
        """Test custom category ordering."""
        custom_order = ['C', 'A', 'B']
        fig, ax = ridge_plot(
            self.simple_data,
            'category',
            'value',
            category_order=custom_order,
            sort_by_mean=False
        )
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_empty_data(self):
        """Test handling of empty data."""
        empty_df = pd.DataFrame(columns=['category', 'value'])
        fig, ax = ridge_plot(empty_df, 'category', 'value')
        assert isinstance(fig, plt.Figure)
        plt.close(fig)


class TestSortRatingStrings:
    """Test cases for _sort_rating_strings helper function."""

    def test_credit_ratings(self):
        """Test sorting of credit rating strings."""
        ratings = ['a', 'bbb', 'aa', 'b', 'aaa', 'bb', 'c']
        sorted_ratings = _sort_rating_strings(ratings)
        expected = ['c', 'b', 'bb', 'bbb', 'a', 'aa', 'aaa']
        assert sorted_ratings == expected

    def test_detailed_credit_ratings(self):
        """Test sorting of detailed credit ratings with +/-."""
        ratings = ['a+', 'bbb-', 'aa', 'b+', 'aaa-', 'bb+', 'c-']
        sorted_ratings = _sort_rating_strings(ratings)
        # Should handle the detailed ratings
        assert 'c-' in sorted_ratings
        assert 'aaa-' in sorted_ratings
        assert sorted_ratings.index('c-') < sorted_ratings.index('aaa-')

    def test_letter_grades(self):
        """Test sorting of letter grades."""
        grades = ['a', 'c+', 'b-', 'f', 'd']
        sorted_grades = _sort_rating_strings(grades)
        # Should recognize as grades pattern
        assert sorted_grades.index('f') < sorted_grades.index('a')

    def test_unknown_pattern(self):
        """Test fallback to alphabetical sorting."""
        random_strings = ['zebra', 'apple', 'banana']
        sorted_strings = _sort_rating_strings(random_strings)
        expected = ['apple', 'banana', 'zebra']
        assert sorted_strings == expected

    def test_risk_levels(self):
        """Test sorting of risk level strings."""
        risk_levels = ['high', 'low', 'medium']
        sorted_levels = _sort_rating_strings(risk_levels)
        assert sorted_levels.index('low') < sorted_levels.index('high')


def _xticklabels(ax):
    return [t.get_text() for t in ax.get_xticklabels()]


def _category_labels(ax):
    """Bold white category labels drawn on the ridges, bottom to top."""
    texts = [t for t in ax.texts if t.get_fontweight() == 'bold']
    texts.sort(key=lambda t: t.get_position()[1])
    return [t.get_text() for t in texts]


class TestOrdering:
    """category_order orders ridges; value_order orders string values."""

    def setup_method(self):
        self.df = pd.DataFrame({
            'category': ['A'] * 3 + ['B'] * 3 + ['C'] * 3,
            'value': ['low', 'medium', 'high'] * 3,
        })

    def teardown_method(self):
        plt.close('all')

    def test_category_order_orders_ridges_not_values(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            fig, ax = ridge_plot(self.df, 'category', 'value',
                                 category_order=['C', 'A', 'B'])
        # Previously the category names were used as the value mapping, so
        # every value became NaN, nothing was drawn and ticks read C/A/B.
        assert _xticklabels(ax) == ['LOW', 'MEDIUM', 'HIGH']
        assert len(ax.get_lines()) == 3
        assert _category_labels(ax) == ['C', 'A', 'B']

    def test_value_order(self):
        fig, ax = ridge_plot(self.df, 'category', 'value',
                             value_order=['high', 'medium', 'low'])
        assert _xticklabels(ax) == ['HIGH', 'MEDIUM', 'LOW']
        assert len(ax.get_lines()) == 3

    def test_value_order_and_category_order_together(self):
        fig, ax = ridge_plot(self.df, 'category', 'value',
                             category_order=['B', 'C', 'A'],
                             value_order=['low', 'medium', 'high'])
        assert _category_labels(ax) == ['B', 'C', 'A']
        assert _xticklabels(ax) == ['LOW', 'MEDIUM', 'HIGH']

    def test_legacy_category_order_as_value_order_warns(self):
        with pytest.warns(FutureWarning, match='value_order'):
            fig, ax = ridge_plot(self.df, 'category', 'value',
                                 category_order=['high', 'medium', 'low'])
        assert _xticklabels(ax) == ['HIGH', 'MEDIUM', 'LOW']
        assert len(ax.get_lines()) == 3

    def test_value_order_duplicates_rejected(self):
        with pytest.raises(ValueError, match='duplicate'):
            ridge_plot(self.df, 'category', 'value',
                       value_order=['low', 'low', 'high'])

    def test_values_outside_value_order_dropped(self):
        fig, ax = ridge_plot(self.df, 'category', 'value',
                             value_order=['low', 'high'])
        assert _xticklabels(ax) == ['LOW', 'HIGH']
        # each category keeps 2 distinct points -> a ridge each
        assert len(ax.get_lines()) == 3


class TestMissingAndMixedValues:

    def teardown_method(self):
        plt.close('all')

    def test_nan_in_string_values(self):
        df = pd.DataFrame({
            'category': ['A', 'A', 'A', 'B', 'B', 'B'],
            'value': ['bbb', None, 'aa', 'b', np.nan, 'a'],
        })
        # Used to raise TypeError (sorting str with float) / add a NAN tick.
        fig, ax = ridge_plot(df, 'category', 'value')
        assert _xticklabels(ax) == ['B', 'BBB', 'A', 'AA']
        assert len(ax.get_lines()) == 2

    def test_case_variants_both_kept(self):
        df = pd.DataFrame({
            'category': ['A', 'A', 'B', 'B'],
            'value': ['AA', 'aa', 'BBB', 'bbb'],
        })
        fig, ax = ridge_plot(df, 'category', 'value')
        # 'AA' and 'aa' used to collapse, turning one of them into NaN.
        assert len(ax.get_xticklabels()) == 4
        assert len(ax.get_lines()) == 2

    def test_category_with_only_unmapped_values_label_is_finite(self):
        df = pd.DataFrame({
            'category': ['A', 'A', 'B'],
            'value': ['low', 'high', 'unknown'],
        })
        fig, ax = ridge_plot(df, 'category', 'value',
                             value_order=['low', 'high'])
        for t in ax.texts:
            x, y = t.get_position()
            assert np.isfinite(x) and np.isfinite(y)


class TestRatingScales:

    def test_full_sp_scale_with_ccc_and_default(self):
        ratings = ['BBB', 'CCC+', 'D', 'AA-', 'CC', 'B-']
        assert _sort_rating_strings(ratings) == [
            'D', 'CC', 'CCC+', 'B-', 'BBB', 'AA-']

    def test_moodys_scale(self):
        ratings = ['Baa2', 'Aaa', 'Caa1', 'A3', 'Ba1', 'Aa2', 'B3', 'Ca']
        assert _sort_rating_strings(ratings) == [
            'Ca', 'Caa1', 'B3', 'Ba1', 'Baa2', 'A3', 'Aa2', 'Aaa']

    def test_whitespace_and_case_insensitive(self):
        assert _sort_rating_strings([' High', 'very  low', 'Medium']) == [
            'very  low', 'Medium', ' High']

    def test_existing_scales_unchanged(self):
        assert _sort_rating_strings(['a', 'bbb', 'aa', 'b', 'aaa', 'bb', 'c']) \
            == ['c', 'b', 'bb', 'bbb', 'a', 'aa', 'aaa']
        assert _sort_rating_strings(['a', 'c+', 'b-', 'f', 'd']) == [
            'f', 'd', 'c+', 'b-', 'a']


if __name__ == "__main__":
    pytest.main([__file__])