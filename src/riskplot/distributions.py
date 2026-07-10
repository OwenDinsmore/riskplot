"""Deprecated compatibility shim.

``riskplot.distributions`` moved to ``riskplot.charts.distribution`` in v0.4. This module
re-exports the new location and emits a ``DeprecationWarning`` on import.
Scheduled for removal in v0.6.
"""

from __future__ import annotations

import importlib

from ._compat import reexport, warn_relocated

warn_relocated("riskplot.distributions", "riskplot.charts.distribution")

# Resolve the relocated module explicitly: some target names (e.g. the globe
# function) shadow their submodule in the parent package namespace.
_target = importlib.import_module("riskplot.charts.distribution")

__all__ = reexport(_target, globals())
