"""Regression tests for CountryResolver edge cases seen in real exports."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riskplot.geo.countries import CountryResolver, normalize_countries, to_iso3


def _codes(values) -> list:
    """List values with any missing marker (None/NaN/pd.NA) as ``None``."""
    return [None if pd.isna(v) else v for v in values]


@pytest.fixture(scope="module")
def resolver() -> CountryResolver:
    return CountryResolver()


# -- missing values / placeholders -------------------------------------------


@pytest.mark.parametrize("value", [None, np.nan, pd.NA, pd.NaT, np.float32("nan")])
def test_scalar_missing_values_are_unmatched(resolver, value):
    match = resolver.resolve(value)
    assert match.iso_a3 is None
    assert match.method == "unmatched"
    assert match.confidence == 0.0


@pytest.mark.parametrize(
    "raw",
    ["N/A", "n/a", "#N/A", "n.a.", "N.A", " null ", "None", "NaT", "<NA>", "-", "?"],
)
def test_placeholder_strings_do_not_resolve(resolver, raw):
    # "N/A" used to normalise to "na" and resolve to Namibia with confidence 1.
    match = resolver.resolve(raw)
    assert match.iso_a3 is None
    assert match.method == "unmatched"


def test_bare_na_is_still_namibia(resolver):
    assert resolver.resolve("NA").iso_a3 == "NAM"
    assert resolver.resolve("Namibia").iso_a3 == "NAM"


# -- numeric codes that passed through a float column -----------------------


@pytest.mark.parametrize(
    "value, expected",
    [
        (840.0, "USA"),
        (np.float64(36.0), "AUS"),
        ("36.0", "AUS"),  # was Indonesia (360) after the dot was stripped
        ("036.0", "AUS"),
        ("840.00", "USA"),
        (np.int64(276), "DEU"),
        (4, "AFG"),
    ],
)
def test_numeric_codes_from_float_columns(resolver, value, expected):
    match = resolver.resolve(value)
    assert match.iso_a3 == expected
    assert match.method == "code"


@pytest.mark.parametrize("value", [36.5, float("inf"), 999.0, True])
def test_non_code_numbers_are_unmatched(resolver, value):
    assert resolver.resolve(value).iso_a3 is None


def test_float_series_with_missing_values():
    s = pd.Series([840, None, 36, 826])  # float64 dtype because of the NaN
    assert s.dtype == float
    assert _codes(to_iso3(s)) == ["USA", None, "AUS", "GBR"]


# -- fuzzy false positives ----------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    ["various", "EU", "USSR", "Netherlands Antilles", "Africa", "New Guinea", "Asia"],
)
def test_no_confident_match_from_partial_substrings(resolver, raw):
    # WRatio's partial matching gave e.g. various->USA, EU->Reunion at 0.9.
    match = resolver.resolve(raw)
    assert match.iso_a3 is None


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Germny", "DEU"),
        ("Austrailia", "AUS"),
        ("Swizerland", "CHE"),
        ("Phillipines", "PHL"),
        ("Untied States", "USA"),
        ("Kazakstan", "KAZ"),
        ("Columbia", "COL"),
        ("Congo DRC", "COD"),
    ],
)
def test_fuzzy_still_fixes_typos_and_word_order(resolver, raw, expected):
    match = resolver.resolve(raw)
    assert match.iso_a3 == expected
    assert match.method == "fuzzy"
    assert 0.87 <= match.confidence < 1.0


def test_virgin_islands_is_ambiguous(resolver):
    match = resolver.resolve("Virgin Islands")
    assert match.iso_a3 is None
    assert match.ambiguous
    assert set(match.candidates) == {"VIR", "VGB"}


# -- abbreviations and new aliases -------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("St Lucia", "LCA"),
        ("St. Lucia", "LCA"),
        ("St. Kitts and Nevis", "KNA"),
        ("St Vincent and the Grenadines", "VCT"),
        ("ST", "STP"),  # bare alpha-2 code is not expanded
        ("England", "GBR"),
        ("Scotland", "GBR"),
        ("Wales", "GBR"),
        ("Northern Ireland", "GBR"),
        ("Hong Kong SAR", "HKG"),
        ("Macao SAR", "MAC"),
        ("Bosnia", "BIH"),
        ("Trinidad", "TTO"),
    ],
)
def test_abbreviations_and_aliases(resolver, raw, expected):
    assert resolver.resolve(raw).iso_a3 == expected


# -- bulk resolution ----------------------------------------------------------


def test_resolve_series_resolves_each_distinct_value_once(monkeypatch):
    r = CountryResolver()
    calls = []
    original = r.resolve

    def counting(value):
        calls.append(value)
        return original(value)

    monkeypatch.setattr(r, "resolve", counting)
    s = pd.Series(["Germny", "UK", "Germny", "UK", "N/A"] * 200)
    out = r.resolve_series(s)
    assert sorted(set(calls)) == sorted({"Germny", "UK", "N/A"})
    assert len(calls) == 3
    assert _codes(out["iso_a3"])[:5] == ["DEU", "GBR", "DEU", "GBR", None]
    assert out.index.equals(s.index)


def test_bulk_cache_does_not_conflate_types():
    # Equal-hashing keys of different types (840 vs "840") stay separate.
    r = CountryResolver()
    s = pd.Series([840, "840", "US"], dtype=object)
    assert r.resolve_series(s)["iso_a3"].tolist() == ["USA", "USA", "USA"]


def test_unmatched_and_normalize_countries_with_placeholders():
    df = pd.DataFrame({"country": ["France", "N/A", "#N/A", None, "Narnia"]})
    r = CountryResolver()
    assert _codes(r.unmatched(df["country"])) == ["N/A", "#N/A", None, "Narnia"]
    out = normalize_countries(df, "country")
    assert _codes(out["iso_a3"]) == ["FRA", None, None, None, None]
