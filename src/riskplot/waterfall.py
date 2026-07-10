"""Deprecated compatibility shim.

``riskplot.waterfall`` moved to ``riskplot.charts.waterfall`` in v0.4. This module
re-exports the new location and emits a ``DeprecationWarning`` on import.
Scheduled for removal in v0.6.
"""

from __future__ import annotations

import importlib

from ._compat import reexport, warn_relocated

warn_relocated("riskplot.waterfall", "riskplot.charts.waterfall")

# Resolve the relocated module explicitly: some target names (e.g. the globe
# function) shadow their submodule in the parent package namespace.
_target = importlib.import_module("riskplot.charts.waterfall")

__all__ = reexport(_target, globals())
