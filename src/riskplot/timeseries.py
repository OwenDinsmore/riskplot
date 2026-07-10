"""Deprecated compatibility shim.

``riskplot.timeseries`` moved to ``riskplot.charts.timeseries`` in v0.4. This module
re-exports the new location and emits a ``DeprecationWarning`` on import.
Scheduled for removal in v0.6.
"""

from __future__ import annotations

import importlib

from ._compat import reexport, warn_relocated

warn_relocated("riskplot.timeseries", "riskplot.charts.timeseries")

# Resolve the relocated module explicitly: some target names (e.g. the globe
# function) shadow their submodule in the parent package namespace.
_target = importlib.import_module("riskplot.charts.timeseries")

__all__ = reexport(_target, globals())
