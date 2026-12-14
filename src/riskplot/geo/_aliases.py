"""Loading and normalization for the curated country alias table.

The alias data itself lives in ``riskplot/data/country_aliases.json`` (a data
asset, not code) and is loaded lazily and cached.  This module owns the
normalization routine used to build match keys so that resolution and the
alias table agree on exactly how raw strings are canonicalised.
"""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from importlib import resources
from typing import Any

# Punctuation that should be dropped entirely when forming a match key.  We
# keep this deliberately narrow so meaningful separators collapse to spaces
# rather than silently joining words.
_PUNCT_RE = re.compile(r"[.,'’‘`\"()\[\]{}]+")
_SEP_RE = re.compile(r"[-_/\\]+")
_WS_RE = re.compile(r"\s+")
# Abbreviated "Saint" ("St Lucia", "St. Kitts and Nevis") as a whole word
# followed by another word -- a bare "st" stays Sao Tome's alpha-2 code.
_SAINT_RE = re.compile(r"\bst\b(?= \S)")


def normalize_key(value: str) -> str:
    """Return the canonical match key for a raw country string.

    Normalization strips diacritics, casefolds, removes punctuation, collapses
    separators and whitespace, and expands the word ``"st"`` (when followed by
    another word) to ``"saint"`` so ``"St. Lucia"`` and ``"Saint Lucia"``
    share a key.  It is applied to both user input and the alias table so the
    two are compared on equal footing.  The original display
    string is never mutated -- only the *key* used for matching.

    Parameters
    ----------
    value : str
        Raw country text, e.g. ``" Côte d'Ivoire "``.

    Returns
    -------
    str
        Normalized key, e.g. ``"cote divoire"``.
    """
    if value is None:
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.casefold()
    text = _PUNCT_RE.sub("", text)
    text = _SEP_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    text = _SAINT_RE.sub("saint", text)
    return text


@lru_cache(maxsize=1)
def _load_raw() -> dict[str, Any]:
    """Load and cache the raw alias JSON from package data."""
    source = resources.files("riskplot.data").joinpath("country_aliases.json")
    with resources.as_file(source) as path:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)


@lru_cache(maxsize=1)
def alias_lookup() -> dict[str, str]:
    """Return ``{normalized_key: iso_a3}`` for the curated alias table."""
    raw = _load_raw()
    return {normalize_key(name): iso for name, iso in raw["aliases"].items()}


@lru_cache(maxsize=1)
def historical_lookup() -> dict[str, dict[str, Any]]:
    """Return ``{normalized_key: {iso_a3, renamed_year, current_name}}``."""
    raw = _load_raw()
    return {normalize_key(name): meta for name, meta in raw["historical"].items()}


@lru_cache(maxsize=1)
def groupings() -> dict[str, dict[str, Any]]:
    """Return the optional market/territory groupings, keyed by group name."""
    return dict(_load_raw()["groupings"])
