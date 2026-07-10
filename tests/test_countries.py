"""Tests for riskplot.geo.countries -- the country-code resolver (Phase 1)."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pycountry
import pytest

from riskplot.geo.countries import (
    CountryMatch,
    CountryResolver,
    normalize_countries,
    to_iso3,
)


@pytest.fixture(scope="module")
def resolver() -> CountryResolver:
    return CountryResolver()


# -- round trip -------------------------------------------------------------


def test_round_trip_all_iso_codes(resolver):
    """Every ISO alpha-2/alpha-3/numeric code resolves back to its country."""
    for country in pycountry.countries:
        a3 = country.alpha_3
        assert resolver.resolve(country.alpha_3).iso_a3 == a3, country.alpha_3
        assert resolver.resolve(country.alpha_2).iso_a3 == a3, country.alpha_2
        numeric = getattr(country, "numeric", None)
        if numeric:
            assert resolver.resolve(numeric).iso_a3 == a3, numeric


def test_code_matches_report_code_method(resolver):
    match = resolver.resolve("DEU")
    assert match.method == "code"
    assert match.confidence == 1.0
    assert match.iso_a2 == "DE"
    assert match.iso_numeric == "276"


# -- golden set of messy real-world strings ---------------------------------

GOLDEN = {
    # Ivory Coast variants
    "Ivory Coast": "CIV",
    "Cote d'Ivoire": "CIV",
    "Côte d'Ivoire": "CIV",
    "Cote dIvoire": "CIV",
    "Cote d Ivoire": "CIV",
    "Ivorycoast": "CIV",
    # Myanmar / Burma
    "Burma": "MMR",
    "Myanmar": "MMR",
    "  myanmar  ": "MMR",
    # Czechia
    "Czech Republic": "CZE",
    "Czechia": "CZE",
    # Turkey
    "Turkey": "TUR",
    "Türkiye": "TUR",
    "Turkiye": "TUR",
    # Eswatini
    "Eswatini": "SWZ",
    # Cabo Verde
    "Cabo Verde": "CPV",
    "Cape Verde": "CPV",
    # DRC vs Congo-Brazzaville
    "DRC": "COD",
    "DR Congo": "COD",
    "Congo, Dem. Rep.": "COD",
    "Congo (Kinshasa)": "COD",
    "Congo-Brazzaville": "COG",
    "Congo, Rep.": "COG",
    "Republic of the Congo": "COG",
    # Koreas
    "South Korea": "KOR",
    "Korea, Rep.": "KOR",
    "Republic of Korea": "KOR",
    "North Korea": "PRK",
    "Korea, Dem. People's Rep.": "PRK",
    "DPRK": "PRK",
    # UK / GB
    "UK": "GBR",
    "U.K.": "GBR",
    "United Kingdom": "GBR",
    "Great Britain": "GBR",
    "GB": "GBR",
    # USA
    "USA": "USA",
    "US": "USA",
    "U.S.": "USA",
    "United States": "USA",
    "United States of America": "USA",
    # UAE
    "UAE": "ARE",
    "Emirates": "ARE",
    "United Arab Emirates": "ARE",
    # Russia
    "Russia": "RUS",
    "Russian Federation": "RUS",
    # Laos
    "Laos": "LAO",
    "Lao PDR": "LAO",
    # Syria
    "Syria": "SYR",
    "Syrian Arab Republic": "SYR",
    # Iran / Persia
    "Iran": "IRN",
    "Persia": "IRN",
    # Vietnam
    "Vietnam": "VNM",
    "Viet Nam": "VNM",
    # North Macedonia
    "North Macedonia": "MKD",
    "Macedonia": "MKD",
    "FYROM": "MKD",
    # Other common quirks
    "Holland": "NLD",
    "The Netherlands": "NLD",
    "Taiwan": "TWN",
    "Vatican City": "VAT",
    "East Timor": "TLS",
    "Slovak Republic": "SVK",
    "The Bahamas": "BHS",
}


@pytest.mark.parametrize("raw,expected", list(GOLDEN.items()))
def test_golden_set(resolver, raw, expected):
    assert resolver.resolve(raw).iso_a3 == expected


def test_golden_set_has_at_least_sixty_entries():
    assert len(GOLDEN) >= 60


# -- ambiguity --------------------------------------------------------------


def test_congo_is_ambiguous(resolver):
    match = resolver.resolve("Congo")
    assert match.ambiguous is True
    assert match.iso_a3 is None
    assert set(match.candidates) == {"COD", "COG"}


def test_bare_korea_is_ambiguous(resolver):
    match = resolver.resolve("Korea")
    assert match.ambiguous is True
    assert set(match.candidates) == {"KOR", "PRK"}


# -- historical names -------------------------------------------------------


def test_historical_name_resolves_for_past_date():
    r = CountryResolver(as_at=2015)
    match = r.resolve("Swaziland")
    assert match.iso_a3 == "SWZ"
    assert match.confidence == 1.0


def test_historical_name_flagged_for_current_date():
    r = CountryResolver(as_at=2024)
    match = r.resolve("Swaziland")
    assert match.iso_a3 == "SWZ"  # still resolves so aggregation works
    assert match.confidence < 1.0  # but is flagged for review


def test_historical_accepts_date_object():
    r = CountryResolver(as_at=dt.date(2015, 6, 1))
    assert r.resolve("Swaziland").confidence == 1.0


def test_zaire_resolves_to_drc(resolver):
    assert resolver.resolve("Zaire").iso_a3 == "COD"


# -- fuzzy ------------------------------------------------------------------


@pytest.mark.parametrize("raw", ["Cote dIvoire", "Cote d Ivoire", "Ivorycoast"])
def test_fuzzy_ivory_coast_variants(resolver, raw):
    assert resolver.resolve(raw).iso_a3 == "CIV"


def test_fuzzy_typo_resolves():
    r = CountryResolver(fuzzy=True, fuzzy_threshold=0.8)
    match = r.resolve("Germny")
    assert match.iso_a3 == "DEU"
    assert match.method == "fuzzy"
    assert match.confidence < 1.0


def test_fuzzy_disabled_returns_unmatched():
    r = CountryResolver(fuzzy=False)
    match = r.resolve("Germny")
    assert match.iso_a3 is None
    assert match.method == "unmatched"


def test_unmatched_string(resolver):
    match = resolver.resolve("Narnia")
    assert match.iso_a3 is None
    assert match.method == "unmatched"
    assert match.confidence == 0.0


# -- custom aliases ---------------------------------------------------------


def test_custom_alias_via_constructor():
    r = CountryResolver(custom_aliases={"Home Office": "GBR"})
    assert r.resolve("Home Office").iso_a3 == "GBR"


def test_add_alias_method(resolver):
    r = CountryResolver()
    r.add_alias("Middle Kingdom", "CHN")
    assert r.resolve("Middle Kingdom").iso_a3 == "CHN"


# -- series / dataframe API -------------------------------------------------


def test_resolve_series_columns(resolver):
    s = pd.Series(["UK", "Narnia", "Burma"])
    df = resolver.resolve_series(s)
    assert list(df.columns) == [
        "input",
        "iso_a3",
        "iso_a2",
        "iso_numeric",
        "name",
        "confidence",
        "method",
    ]
    assert df.loc[0, "iso_a3"] == "GBR"
    assert pd.isna(df.loc[1, "iso_a3"])
    assert df.loc[2, "iso_a3"] == "MMR"


def test_resolve_series_preserves_index(resolver):
    s = pd.Series(["UK", "USA"], index=[10, 20])
    df = resolver.resolve_series(s)
    assert list(df.index) == [10, 20]


def test_unmatched_helper(resolver):
    s = pd.Series(["UK", "Narnia", "Atlantis", "USA"])
    unmatched = resolver.unmatched(s)
    assert set(unmatched) == {"Narnia", "Atlantis"}


def test_to_iso3_scalar_and_series():
    assert to_iso3("Ivory Coast") == "CIV"
    result = to_iso3(pd.Series(["UK", "USA"]))
    assert list(result) == ["GBR", "USA"]


def test_normalize_countries_appends_columns():
    df = pd.DataFrame({"ctry": ["UK", "Burma"], "exposure": [100, 200]})
    out = normalize_countries(df, "ctry")
    assert "iso_a3" in out.columns
    assert out["iso_a3"].tolist() == ["GBR", "MMR"]
    assert out["exposure"].tolist() == [100, 200]  # original columns preserved


def test_normalize_countries_missing_column_raises():
    df = pd.DataFrame({"ctry": ["UK"]})
    with pytest.raises(KeyError):
        normalize_countries(df, "does_not_exist")


# -- dataclass contract -----------------------------------------------------


def test_country_match_is_frozen():
    match = CountryMatch("UK", "GBR", "GB", "826", "United Kingdom", 1.0, "alias")
    with pytest.raises(Exception):
        match.iso_a3 = "USA"  # type: ignore[misc]


def test_nan_input_is_unmatched(resolver):
    match = resolver.resolve(float("nan"))
    assert match.iso_a3 is None
    assert match.method == "unmatched"
