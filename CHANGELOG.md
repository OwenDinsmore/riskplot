# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0] - 2026-07-10

Version 0.4 reorganises the package into subpackages and adds geospatial
mapping and machine-learning diagnostic plots. It is fully backward compatible:
every symbol importable from `riskplot` in v0.3 still imports in v0.4.

### Added

- **`riskplot.geo.countries` (Phase 1, complete):** alias-aware country-code
  reconciliation.
  - `CountryResolver` and the `CountryMatch` dataclass resolve free-text or
    mixed-code country fields to ISO 3166-1 alpha-3/alpha-2/numeric codes, with
    a confidence score and match method (`exact`, `alias`, `code`, `fuzzy`,
    `unmatched`) on every result.
  - Curated alias / exonym / historical-name table covering common insurance
    and reinsurance data quirks (Ivory Coast, Burma, Czechia, Türkiye,
    Eswatini, DRC vs Congo-Brazzaville, the Koreas, UK/GB, and more).
  - Historical names are honoured for an `as_at` date and flagged when
    outdated. Genuinely ambiguous terms (for example bare "Congo" or "Korea")
    are surfaced with candidate codes rather than silently resolved.
  - Fuzzy matching via `rapidfuzz`, a configurable threshold, custom aliases,
    and convenience helpers `to_iso3` and `normalize_countries`.
  - `resolve_series` returns a tidy audit DataFrame so every match is
    inspectable.
- **`riskplot.geo.choropleth` (Phase 1, complete):** country choropleth maps.
  Renders with matplotlib by default from bundled simplified geometry (no
  optional dependencies required), auto-resolves raw country names, supports
  quantile / equal-interval / Fisher-Jenks classification, and offers a
  `plotly` backend.
- **`riskplot.geo`:** `globe`, `bubble_map`, `hexbin_map`, `cartogram`, and
  `load_world` geometry loading (bundled or Natural Earth). Bundled simplified
  world admin-0 GeoJSON and the country alias table ship as package data.
- **`riskplot.ml`:** framework-agnostic ML plotting API (classification,
  regression, feature importance, learning/validation curves). Scaffolded with
  typed signatures and docstrings for Phase 2.
- **`riskplot.geo.ml`:** geospatial ML diagnostics (spatial CV splitters,
  fold/residual maps, Moran's I / Getis-Ord autocorrelation). Scaffolded with
  typed signatures and docstrings for Phase 3.
- Optional-dependency extras: `geo`, `spatial`, `ml`, `plotly`, `network`,
  `all`. Heavy dependencies are imported lazily with a friendly error pointing
  at the extra to install.

### Changed

- Adopted a `src/` layout.
- Chart plotters moved into the `riskplot.charts` subpackage. They remain
  importable from the top-level `riskplot` namespace.
- `pycountry` and `rapidfuzz` are now core dependencies (required by the
  country resolver).
- Tooling moved to `ruff` + `black`; CI now tests Python 3.10-3.13.
- Minimum supported Python is now 3.10.

### Deprecated

- The old top-level chart module paths (`riskplot.ridge`, `riskplot.heatmap`,
  `riskplot.waterfall`, `riskplot.distributions`, `riskplot.timeseries`,
  `riskplot.network`, `riskplot.surface`, `riskplot.globe`) now emit a
  `DeprecationWarning` and re-export from their new locations. These shims are
  scheduled for removal in v0.6. Import chart plotters from `riskplot` or
  `riskplot.charts` instead.

### Notes

- No network access is performed at import or render time; map geometry is
  bundled or explicitly loaded.
