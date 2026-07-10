"""Styling presets and palettes shared across riskplot charts.

This module surfaces the reusable styling primitives -- :class:`PlotConfig`
and :class:`ColorScheme` -- from a single, discoverable location.  The classes
themselves live in :mod:`riskplot.base` for backward compatibility; they are
re-exported here so that ``riskplot.themes`` reads as the natural home for
styling concerns.
"""

from __future__ import annotations

from .base import ColorScheme, PlotConfig

__all__ = ["ColorScheme", "PlotConfig"]
