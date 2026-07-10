"""Helpers for lazily importing optional dependencies.

Heavy or specialised dependencies (``geopandas``, ``shapely``, ``plotly``,
``scikit-learn``, ``libpysal``/``esda``) are declared as packaging *extras*
rather than hard requirements.  They are imported inside the functions that
need them via :func:`require`, which raises a friendly, actionable error when
the relevant extra has not been installed.
"""

from __future__ import annotations

import importlib
from types import ModuleType

# Maps a packaging extra name to the distributions it installs.  Used purely
# to build helpful error messages -- the authoritative list lives in
# ``pyproject.toml``.
EXTRA_PACKAGES: dict[str, tuple[str, ...]] = {
    "geo": ("geopandas", "shapely", "pyproj"),
    "spatial": ("libpysal", "esda"),
    "ml": ("scikit-learn",),
    "plotly": ("plotly",),
}

# Maps an importable module name back to the extra that provides it, so that a
# failed import can point the user at the correct ``pip install`` command.
_MODULE_TO_EXTRA: dict[str, str] = {
    "geopandas": "geo",
    "shapely": "geo",
    "pyproj": "geo",
    "libpysal": "spatial",
    "esda": "spatial",
    "sklearn": "ml",
    "plotly": "plotly",
}


def require_extra(extra: str) -> None:
    """Ensure every distribution behind a packaging extra is importable.

    Parameters
    ----------
    extra : str
        Name of the extra to check, e.g. ``"geo"`` or ``"spatial"``.

    Raises
    ------
    ImportError
        If any distribution associated with ``extra`` cannot be imported.  The
        message tells the user exactly which extra to install.
    """
    packages = EXTRA_PACKAGES.get(extra)
    if packages is None:
        raise KeyError(f"Unknown extra: {extra!r}")
    missing = []
    for pkg in packages:
        module = "sklearn" if pkg == "scikit-learn" else pkg
        if importlib.util.find_spec(module) is None:
            missing.append(pkg)
    if missing:
        raise ImportError(_message(extra, missing))


def require(module: str) -> ModuleType:
    """Import and return an optional module, or raise a friendly error.

    Parameters
    ----------
    module : str
        Importable module name, e.g. ``"geopandas"`` or ``"sklearn"``.

    Returns
    -------
    ModuleType
        The imported module.

    Raises
    ------
    ImportError
        If the module is not installed, with guidance on the extra to install.
    """
    try:
        return importlib.import_module(module)
    except ImportError as exc:  # pragma: no cover - exercised via require_extra
        extra = _MODULE_TO_EXTRA.get(module)
        if extra is None:
            raise
        raise ImportError(_message(extra, [module])) from exc


def has(module: str) -> bool:
    """Return ``True`` if ``module`` can be imported without importing it."""
    return importlib.util.find_spec(module) is not None


def _message(extra: str, missing: list[str]) -> str:
    joined = ", ".join(missing)
    return (
        f"This feature requires the optional '{extra}' dependencies "
        f"({joined}). Install them with: pip install 'riskplot[{extra}]'"
    )
