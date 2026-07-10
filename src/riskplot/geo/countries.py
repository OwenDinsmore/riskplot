"""Alias-aware country-code reconciliation.

Insurance and data teams routinely receive country fields as inconsistent free
text or mixed code systems: ``"Ivory Coast"`` vs ``"Côte d'Ivoire"``,
``"Burma"``/``"Myanmar"``, ``"UK"``/``"GB"``/``"United Kingdom"``.  Silent
mismatches break mapping and aggregation.  :class:`CountryResolver` reconciles
these to ISO 3166-1 codes with a full, auditable trail: every result carries a
confidence score and the method that produced it, so nothing resolves silently.

The resolver layers a curated alias / exonym / historical-name table on top of
the ISO 3166 reference data provided by :mod:`pycountry`.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Union

import pandas as pd
import pycountry

from ._aliases import alias_lookup, historical_lookup, normalize_key

# Terms that are genuinely ambiguous in real-world data and must never resolve
# silently to a single sovereign.  Mapped to their competing ISO alpha-3 codes.
_AMBIGUOUS_TERMS: dict[str, list[str]] = {
    "congo": ["COD", "COG"],
    "korea": ["KOR", "PRK"],
}


@dataclass(frozen=True)
class CountryMatch:
    """Result of resolving a single raw country string.

    Attributes
    ----------
    input : str
        The original, unmodified input string.
    iso_a3 : str or None
        ISO 3166-1 alpha-3 code, or ``None`` if unresolved or ambiguous.
    iso_a2 : str or None
        ISO 3166-1 alpha-2 code.
    iso_numeric : str or None
        ISO 3166-1 numeric code, zero-padded to three digits.
    name : str or None
        Canonical short country name.
    confidence : float
        Match confidence in ``[0, 1]``.  ``1.0`` for exact code/name/alias
        matches; reduced for fuzzy matches and flagged historical names.
    method : str
        One of ``"exact"``, ``"alias"``, ``"code"``, ``"fuzzy"`` or
        ``"unmatched"``.
    ambiguous : bool
        ``True`` when the input maps to more than one plausible country.
    candidates : list of str
        Alternative alpha-3 codes when ``ambiguous`` is ``True``.
    """

    input: str
    iso_a3: str | None
    iso_a2: str | None
    iso_numeric: str | None
    name: str | None
    confidence: float
    method: str
    ambiguous: bool = False
    candidates: list[str] = field(default_factory=list)


@lru_cache(maxsize=1)
def _iso_index() -> dict[str, dict]:
    """Build cached lookups from the ISO 3166 reference data in pycountry.

    Returns
    -------
    dict
        Mapping with keys ``"a2"``, ``"a3"``, ``"numeric"`` (code lookups) and
        ``"names"`` (normalized-name to alpha-3).
    """
    a2: dict[str, str] = {}
    a3: set[str] = set()
    numeric: dict[str, str] = {}
    names: dict[str, str] = {}
    for country in pycountry.countries:
        code = country.alpha_3
        a3.add(code)
        a2[country.alpha_2.upper()] = code
        num = getattr(country, "numeric", None)
        if num:
            numeric[str(num).zfill(3)] = code
        for attr in ("name", "official_name", "common_name"):
            value = getattr(country, attr, None)
            if value:
                names.setdefault(normalize_key(value), code)
    return {"a2": a2, "a3": a3, "numeric": numeric, "names": names}


@lru_cache(maxsize=1)
def _fuzzy_pool() -> tuple[tuple[str, str], ...]:
    """Return the ``(normalized_name, alpha_3)`` pool used for fuzzy matching."""
    index = _iso_index()
    pool = dict(index["names"])
    # Alias keys strengthen fuzzy recall for common exonyms/abbreviations.
    for key, code in alias_lookup().items():
        pool.setdefault(key, code)
    return tuple(pool.items())


def _record(iso_a3: str) -> tuple[str | None, str | None, str | None, str | None]:
    """Return ``(iso_a3, iso_a2, iso_numeric, name)`` for an alpha-3 code."""
    country = pycountry.countries.get(alpha_3=iso_a3)
    if country is None:
        return iso_a3, None, None, None
    numeric = getattr(country, "numeric", None)
    name = getattr(country, "common_name", None) or country.name
    return iso_a3, country.alpha_2, str(numeric).zfill(3) if numeric else None, name


def _as_year(as_at: _dt.date | int | None) -> int:
    """Coerce the ``as_at`` argument to a four-digit year."""
    if as_at is None:
        return _dt.date.today().year
    if isinstance(as_at, _dt.date):
        return as_at.year
    return int(as_at)


class CountryResolver:
    """Reconcile free-text or mixed-code country fields to ISO 3166 codes.

    Parameters
    ----------
    custom_aliases : dict of str to str, optional
        Additional ``{raw_text: iso_a3}`` overrides applied ahead of the
        bundled alias table.  Keys are normalized on insertion.
    as_at : datetime.date or int, optional
        Reference date or year used to decide whether historical names should
        resolve cleanly.  A historical name is honoured with full confidence
        only when ``as_at`` does not post-date the country's rename; otherwise
        it still resolves but is flagged with reduced confidence.  Defaults to
        the current year.
    fuzzy : bool, default True
        Whether to fall back to fuzzy string matching.
    fuzzy_threshold : float, default 0.87
        Minimum ``rapidfuzz`` ratio (``0..1``) for a fuzzy match to be
        accepted.

    Notes
    -----
    Resolution order per value: normalize, exact code, alias table, pycountry
    official/common name, fuzzy, otherwise unmatched.
    """

    def __init__(
        self,
        *,
        custom_aliases: dict[str, str] | None = None,
        as_at: _dt.date | int | None = None,
        fuzzy: bool = True,
        fuzzy_threshold: float = 0.87,
    ) -> None:
        self.as_at = as_at
        self._year = _as_year(as_at)
        self.fuzzy = fuzzy
        self.fuzzy_threshold = fuzzy_threshold
        self._custom: dict[str, str] = {}
        if custom_aliases:
            for raw, iso in custom_aliases.items():
                self._custom[normalize_key(raw)] = iso.upper()

    # -- public API ---------------------------------------------------------

    def add_alias(self, raw: str, iso_a3: str) -> None:
        """Register a custom alias mapping ``raw`` to an alpha-3 code."""
        self._custom[normalize_key(raw)] = iso_a3.upper()

    def resolve(self, value: str) -> CountryMatch:
        """Resolve a single raw country string to a :class:`CountryMatch`."""
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return CountryMatch(str(value), None, None, None, None, 0.0, "unmatched")
        raw = str(value)
        key = normalize_key(raw)
        if not key:
            return CountryMatch(raw, None, None, None, None, 0.0, "unmatched")

        # 1. Ambiguous terms are surfaced explicitly -- never auto-resolved.
        if key in _AMBIGUOUS_TERMS:
            candidates = list(_AMBIGUOUS_TERMS[key])
            return CountryMatch(
                raw,
                None,
                None,
                None,
                None,
                0.0,
                "alias",
                ambiguous=True,
                candidates=candidates,
            )

        # 2. Exact code match (alpha-2 / alpha-3 / numeric).
        match = self._match_code(raw, key)
        if match is not None:
            return match

        # 3. Custom + curated alias table (incl. historical names).
        match = self._match_alias(raw, key)
        if match is not None:
            return match

        # 4. pycountry official / common name.
        code = _iso_index()["names"].get(key)
        if code is not None:
            iso_a3, iso_a2, iso_numeric, name = _record(code)
            return CountryMatch(raw, iso_a3, iso_a2, iso_numeric, name, 1.0, "exact")

        # 5. Fuzzy fallback.
        if self.fuzzy:
            match = self._match_fuzzy(raw, key)
            if match is not None:
                return match

        # 6. Unmatched.
        return CountryMatch(raw, None, None, None, None, 0.0, "unmatched")

    def resolve_series(self, s: pd.Series) -> pd.DataFrame:
        """Resolve a Series of raw strings to a tidy audit DataFrame.

        Parameters
        ----------
        s : pandas.Series
            Raw country strings.

        Returns
        -------
        pandas.DataFrame
            One row per input with columns ``input``, ``iso_a3``, ``iso_a2``,
            ``iso_numeric``, ``name``, ``confidence`` and ``method``.  The
            index mirrors the input Series so results can be joined back.
        """
        rows = []
        for value in s:
            m = self.resolve(value)
            rows.append(
                {
                    "input": m.input,
                    "iso_a3": m.iso_a3,
                    "iso_a2": m.iso_a2,
                    "iso_numeric": m.iso_numeric,
                    "name": m.name,
                    "confidence": m.confidence,
                    "method": m.method,
                }
            )
        return pd.DataFrame(rows, index=s.index)

    def unmatched(self, s: pd.Series) -> pd.Series:
        """Return the subset of ``s`` whose values fail to resolve."""
        mask = [self.resolve(v).iso_a3 is None for v in s]
        return s[pd.Series(mask, index=s.index)]

    # -- internal resolution steps -----------------------------------------

    def _match_code(self, raw: str, key: str) -> CountryMatch | None:
        index = _iso_index()
        compact = key.replace(" ", "").upper()
        if len(compact) == 3 and compact in index["a3"]:
            iso_a3, iso_a2, iso_numeric, name = _record(compact)
            return CountryMatch(raw, iso_a3, iso_a2, iso_numeric, name, 1.0, "code")
        if len(compact) == 2 and compact in index["a2"]:
            iso_a3, iso_a2, iso_numeric, name = _record(index["a2"][compact])
            return CountryMatch(raw, iso_a3, iso_a2, iso_numeric, name, 1.0, "code")
        if compact.isdigit():
            code = index["numeric"].get(compact.zfill(3))
            if code is not None:
                iso_a3, iso_a2, iso_numeric, name = _record(code)
                return CountryMatch(raw, iso_a3, iso_a2, iso_numeric, name, 1.0, "code")
        return None

    def _match_alias(self, raw: str, key: str) -> CountryMatch | None:
        code = self._custom.get(key) or alias_lookup().get(key)
        if code is not None:
            iso_a3, iso_a2, iso_numeric, name = _record(code)
            return CountryMatch(raw, iso_a3, iso_a2, iso_numeric, name, 1.0, "alias")

        historical = historical_lookup().get(key)
        if historical is not None:
            code = historical["iso_a3"]
            renamed_year = historical["renamed_year"]
            iso_a3, iso_a2, iso_numeric, name = _record(code)
            # Honoured cleanly if the reference date predates the rename;
            # otherwise still resolved but flagged for review.
            if self._year <= renamed_year:
                confidence = 1.0
            else:
                confidence = 0.75
            return CountryMatch(
                raw, iso_a3, iso_a2, iso_numeric, name, confidence, "alias"
            )
        return None

    def _match_fuzzy(self, raw: str, key: str) -> CountryMatch | None:
        from rapidfuzz import fuzz, process

        pool = _fuzzy_pool()
        choices = [name for name, _ in pool]
        results = process.extract(key, choices, scorer=fuzz.WRatio, limit=5)
        if not results:
            return None
        best_name, best_score, best_idx = results[0]
        if best_score / 100.0 < self.fuzzy_threshold:
            return None
        best_code = pool[best_idx][1]

        # Detect ambiguity: a runner-up pointing at a different country with a
        # near-identical score.
        ambiguous = False
        candidates: list[str] = []
        for _, score, idx in results[1:]:
            code = pool[idx][1]
            if code != best_code and best_score - score <= 3:
                ambiguous = True
                candidates = [best_code, code]
                break

        iso_a3, iso_a2, iso_numeric, name = _record(best_code)
        confidence = round(best_score / 100.0, 3)
        if ambiguous:
            return CountryMatch(
                raw,
                None,
                None,
                None,
                None,
                confidence,
                "fuzzy",
                ambiguous=True,
                candidates=candidates,
            )
        return CountryMatch(raw, iso_a3, iso_a2, iso_numeric, name, confidence, "fuzzy")


# -- convenience functions --------------------------------------------------


def to_iso3(value: str | pd.Series, **kwargs) -> str | None | pd.Series:
    """Resolve a value or Series to ISO 3166-1 alpha-3 code(s).

    Parameters
    ----------
    value : str or pandas.Series
        A single raw country string or a Series of them.
    **kwargs
        Passed through to :class:`CountryResolver`.

    Returns
    -------
    str or None or pandas.Series
        The alpha-3 code for a scalar input (``None`` if unresolved), or a
        Series of codes aligned to the input index.
    """
    resolver = CountryResolver(**kwargs)
    if isinstance(value, pd.Series):
        return value.map(lambda v: resolver.resolve(v).iso_a3)
    return resolver.resolve(value).iso_a3


def normalize_countries(df: pd.DataFrame, column: str, **kwargs) -> pd.DataFrame:
    """Return a copy of ``df`` with resolved country columns appended.

    Parameters
    ----------
    df : pandas.DataFrame
        Input frame containing a raw country column.
    column : str
        Name of the column holding raw country strings.
    **kwargs
        Passed through to :class:`CountryResolver`.

    Returns
    -------
    pandas.DataFrame
        Copy of ``df`` with ``iso_a3``, ``iso_a2``, ``iso_numeric``,
        ``country_name``, ``resolve_confidence`` and ``resolve_method`` columns
        added.
    """
    if column not in df.columns:
        raise KeyError(f"Column {column!r} not found in DataFrame")
    resolver = CountryResolver(**kwargs)
    resolved = resolver.resolve_series(df[column])
    out = df.copy()
    out["iso_a3"] = resolved["iso_a3"].values
    out["iso_a2"] = resolved["iso_a2"].values
    out["iso_numeric"] = resolved["iso_numeric"].values
    out["country_name"] = resolved["name"].values
    out["resolve_confidence"] = resolved["confidence"].values
    out["resolve_method"] = resolved["method"].values
    return out
