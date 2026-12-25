# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **`riskplot.charts.factorrisk`:** factor risk models.
  - `fit_factor_model`: time-series regression on user factor returns (per-asset
    gaps allowed) or statistical PCA with the Bai-Ng (2002) `IC_p2` choice of
    the number of factors; optional exponential half-life; one
    reliability-weighted estimator throughout, so `diag(B F B' + D)` equals the
    sample variances on a complete panel. `FactorModel` exposes exposures,
    factor covariance, specific variances, residuals, R-squared, model
    covariance/correlation and a summary.
  - `decompose_risk`: total or active (tracking-error) risk split into factor
    and specific parts, per-factor exposure / Euler contribution / marginal
    risk / correlation, per-asset Euler and specific contributions (sum
    exactly to the total), benchmark risk and beta.
  - `return_attribution`: ex-post factor vs specific returns that sum exactly.
  - `risk_forecast_backtest`: rolling-window refits with no look-ahead, bias
    statistic with its `1 +/- 1.96/sqrt(2n)` band and verdict, QLIKE loss and a
    Diebold-Mariano (Newey-West) comparison against the sample covariance.
  - Plots: `risk_decomposition_plot`, `exposure_plot`,
    `asset_contribution_plot`, `scree_plot`, `r_squared_plot`,
    `return_attribution_plot`, `bias_plot`, `factor_risk_dashboard`.

## [0.5.0] - 2026-07-14

Implements the Phase 2 and Phase 3 roadmap: the general and geospatial ML
plotting tools that shipped as typed scaffolding in 0.4 are now functional.
Backward compatible with 0.4.

### Added

- **`riskplot.ml` (Phase 2):** framework-agnostic model-evaluation plots with
  metrics computed in numpy (no scikit-learn required).
  - classification: `roc_curve`, `pr_curve` (AUC / average precision),
    `confusion_matrix` (raw and normalized), `calibration_plot`,
    `threshold_analysis`
  - regression: `residual_plot`, `pred_vs_actual` (R-squared), `qq_residuals`
  - importance: `feature_importance`, `permutation_importance_plot` (accepts a
    scikit-learn permutation-importance result or a mapping)
  - learning: `learning_curve`, `validation_curve` with variability bands
- **`riskplot.geo` point maps (Phase 2):** `bubble_map` and `hexbin_map` drawn
  over the bundled world geometry, with size/colour encodings and
  count/sum/mean/median/max/min hex aggregation.
- **`riskplot.geo.ml` (Phase 3):** spatial ML diagnostics.
  - `SpatialBlockCV` and `LeaveRegionOut` scikit-learn-compatible spatial CV
    splitters, with an optional coordinate buffer
  - `plot_spatial_folds`, `residual_choropleth`, `pred_vs_actual_maps`
  - global and local Moran's I (permutation p-value), Getis-Ord Gi*, and a LISA
    cluster map, using a bundled country-adjacency table (no `libpysal`/`esda`
    required for the default path)
- Bundled `country_adjacency.json` derived from the world geometry and
  validated against known land borders.
- `choropleth` gained an optional `breaks` argument for rendering several maps
  on a shared colour scale.

### Fixed

- Modernized the v0.3 chart plotters for pandas 3, numpy 2 and matplotlib 3.11:
  robust string-column detection in `ridge_plot`, scalar coercion of KDE
  evaluations, guarding of degenerate KDE inputs, and nearest-neighbour
  interpolation fallback in the surface plot for degenerate point sets. The
  full test suite now passes on the current scientific stack.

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
