# Getting started

riskplot renders risk charts and maps from pandas and numpy inputs. This guide
covers installation and the common tasks.

## Installation

```bash
pip install riskplot
```

The core install covers the charts, the country resolver, and basic
choropleths. Optional features live behind extras:

```bash
pip install 'riskplot[geo]'       # geopandas / shapely / pyproj
pip install 'riskplot[plotly]'    # interactive backends
pip install 'riskplot[spatial]'   # libpysal / esda (spatial autocorrelation)
pip install 'riskplot[ml]'        # scikit-learn metrics
pip install 'riskplot[network]'   # networkx-based network plots
pip install 'riskplot[all]'       # everything
```

Development install:

```bash
git clone https://github.com/OwenDinsmore/riskplot.git
cd riskplot
pip install -e '.[dev]'
```

Python 3.10 to 3.13 are supported.

## Reconciling country fields

`CountryResolver` maps messy, mixed-code country fields to ISO 3166 codes and
records a confidence and method for every match, so results stay auditable.

```python
from riskplot.geo import CountryResolver, to_iso3, normalize_countries

to_iso3("Ivory Coast")   # 'CIV'
to_iso3("Burma")         # 'MMR'
to_iso3("UK")            # 'GBR'

resolver = CountryResolver()
audit = resolver.resolve_series(df["country"])   # tidy DataFrame, one row per input
review = audit[audit["confidence"] < 1.0]         # rows worth checking

df = normalize_countries(df, "country")           # append iso_a3, confidence, ...
```

Historical names are honoured for a reference date and flagged when outdated;
genuinely ambiguous input (bare `Congo`, `Korea`) is surfaced with candidate
codes rather than guessed.

## Choropleth maps

`choropleth` resolves raw country names, bins the values, and draws from the
bundled world geometry — no geopandas required for country-level maps.

```python
import pandas as pd
from riskplot.geo import choropleth

data = pd.DataFrame({
    "country": ["United States", "Brazil", "Germany", "Ivory Coast", "UK"],
    "risk": [22, 55, 20, 70, 25],
})

ax = choropleth(data, location="country", value="risk", scheme="quantiles")
```

Use `backend="plotly"` for an interactive map (requires `riskplot[plotly]`), or
`globe(...)` for a 3D projection.

## Charts

The chart plotters are available at the top level and under `riskplot.charts`.

```python
import numpy as np
import pandas as pd
import riskplot as rp

data = pd.DataFrame({
    "category": ["Portfolio A", "Portfolio B", "Portfolio C"],
    "returns": [np.random.normal(0.05, 0.10, 100),
                np.random.normal(0.03, 0.08, 100),
                np.random.normal(0.07, 0.15, 100)],
})

fig, ax = rp.ridge_plot(data, "category", "returns")           # distributions
fig, ax = rp.correlation_heatmap(pd.DataFrame(np.random.rand(5, 5)))
fig, ax = rp.risk_matrix(risk_data, "probability", "impact", "risk_name")
fig, ax = rp.pnl_waterfall(pnl_data, "factor", "contribution")
```

## Configuration

Styling is controlled through `PlotConfig` and `ColorScheme`:

```python
from riskplot import PlotConfig, ColorScheme

config = PlotConfig(figsize=(12, 8), colormap="viridis", dpi=150)
palette = ColorScheme.get_risk_palette(4)
```

## Backward compatibility

Everything importable from `riskplot` in v0.3 still imports in v0.4. Chart
plotters moved into `riskplot.charts` but remain re-exported at the top level;
the old top-level module paths (`riskplot.ridge`, and so on) still work and emit
a `DeprecationWarning`. See the [migration guide](migration-0.4.md).

## Next steps

- [Migrating to 0.4](migration-0.4.md)
- [Advanced features](advanced-features.md)
- [Source on GitHub](https://github.com/OwenDinsmore/riskplot)
- [Issues](https://github.com/OwenDinsmore/riskplot/issues)
