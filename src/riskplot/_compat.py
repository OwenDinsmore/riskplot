"""Backward-compatibility helpers for relocated v0.3 modules.

In v0.4 the chart plotters moved from top-level modules (``riskplot.ridge``,
``riskplot.heatmap``, ...) into the :mod:`riskplot.charts` subpackage, and the
globe moved into :mod:`riskplot.geo`.  The thin shim modules that remain at the
old import paths call :func:`warn_relocated` and re-export the new location, so
existing code keeps working while surfacing a :class:`DeprecationWarning`.

These shims are scheduled for removal in v0.6.
"""

from __future__ import annotations

import warnings
from types import ModuleType


def warn_relocated(old: str, new: str) -> None:
    """Emit a ``DeprecationWarning`` for an import from a relocated module.

    Parameters
    ----------
    old : str
        The deprecated import path, e.g. ``"riskplot.ridge"``.
    new : str
        The current import path, e.g. ``"riskplot.charts.ridge"``.
    """
    warnings.warn(
        f"{old!r} has moved to {new!r} and the old path is deprecated; "
        f"import from {new!r} instead. The compatibility shim will be removed "
        "in riskplot 0.6.",
        DeprecationWarning,
        stacklevel=3,
    )


def reexport(target: ModuleType, namespace: dict) -> list[str]:
    """Copy every public and module-private name from ``target`` into a shim.

    Underscore-prefixed names (e.g. ``_sort_rating_strings``) are copied too so
    that code depending on them via the old path keeps working.  Dunder names
    are skipped.

    Parameters
    ----------
    target : module
        The module the shim now delegates to.
    namespace : dict
        The shim module's ``globals()``.

    Returns
    -------
    list of str
        The names copied, suitable for assigning to ``__all__``.
    """
    names = [name for name in vars(target) if not name.startswith("__")]
    for name in names:
        namespace[name] = getattr(target, name)
    return names
