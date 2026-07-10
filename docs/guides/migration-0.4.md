# Migrating to riskplot 0.4

Version 0.4 reorganises the package and adds geospatial mapping and ML
diagnostic plots. **It is backward compatible** — existing code keeps working.
This guide covers what changed and how to adopt the new layout.

## Nothing breaks

Every symbol importable from `riskplot` in v0.3 still imports in v0.4:

```python
import riskplot as rp

rp.ridge_plot(df, "category", "value")
rp.correlation_heatmap(returns)
rp.risk_attribution_waterfall(data)
```

The base utilities remain in their original location:

```python
from riskplot.base import PlotConfig, ColorScheme, RiskVisualization
```

## What moved

The chart plotters now live in the `riskplot.charts` subpackage. They are
re-exported at the top level, so the preferred imports are unchanged:

```python
from riskplot import ridge_plot            # recommended
from riskplot.charts import ridge_plot     # equivalent, explicit
```

The old top-level module paths still work but now emit a `DeprecationWarning`:

| Deprecated (v0.3)          | New location (v0.4)              |
| -------------------------- | -------------------------------- |
| `riskplot.ridge`           | `riskplot.charts.ridge`          |
| `riskplot.heatmap`         | `riskplot.charts.heatmap`        |
| `riskplot.waterfall`       | `riskplot.charts.waterfall`      |
| `riskplot.distributions`   | `riskplot.charts.distribution`   |
| `riskplot.timeseries`      | `riskplot.charts.timeseries`     |
| `riskplot.network`         | `riskplot.charts.network`        |
| `riskplot.surface`         | `riskplot.charts.surface`        |
| `riskplot.globe`           | `riskplot.geo.globe`             |

These compatibility shims are scheduled for removal in **v0.6**. Update
`from riskplot.ridge import ...`-style imports to `from riskplot.charts.ridge
import ...` (or the top-level `from riskplot import ...`) when convenient.

## What's new

### Country-code reconciliation

```python
from riskplot.geo import CountryResolver, to_iso3, normalize_countries

to_iso3("Ivory Coast")          # "CIV"
to_iso3("Burma")                # "MMR"

resolver = CountryResolver()
audit = resolver.resolve_series(df["country"])   # tidy, inspectable DataFrame
df = normalize_countries(df, "country")          # adds iso_a3, confidence, ...
```

### Choropleth maps

```python
from riskplot.geo import choropleth

# Raw country names are auto-resolved to ISO codes.
ax = choropleth(df, location="country", value="risk", scheme="quantiles")
```

Basic choropleths work with no extra dependencies. Install `riskplot[geo]` for
custom geometries and CRS work, `riskplot[plotly]` for the interactive backend.

## Dependencies

`pycountry` and `rapidfuzz` are now core dependencies. Everything else stays
optional behind extras:

```bash
pip install riskplot                 # core: charts + country resolver + choropleth
pip install 'riskplot[geo]'          # geopandas / shapely / pyproj
pip install 'riskplot[spatial]'      # libpysal / esda (spatial autocorrelation)
pip install 'riskplot[ml]'           # scikit-learn metrics
pip install 'riskplot[plotly]'       # interactive backends
pip install 'riskplot[all]'          # everything
```

## Python support

The minimum supported Python is now 3.10; riskplot is tested on 3.10-3.13.
