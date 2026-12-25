# RiskPlot

[![PyPI version](https://badge.fury.io/py/riskplot.svg)](https://badge.fury.io/py/riskplot)
[![Tests](https://github.com/OwenDinsmore/riskplot/workflows/Tests/badge.svg)](https://github.com/OwenDinsmore/riskplot/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A visualization and mapping library for risk analysis. RiskPlot renders charts
and maps from framework-agnostic inputs (pandas DataFrames/Series and numpy
arrays), with matplotlib by default and optional plotly for interactive output.

RiskPlot is a plotting library: it renders, it does not own heavy analysis
workflows. Analysis engines can import RiskPlot for rendering; RiskPlot never
depends on them.

## Features

### Charts

- **Ridge plots** — distribution comparisons across categories
- **Heatmaps** — correlation matrices and risk matrices
- **Waterfall charts** — risk attribution and P&L decomposition
- **Time series** — VaR tracking and drawdown analysis
- **Distributions, network, and surface plots**
- **Counterparty credit exposure** (`riskplot.charts.counterparty`) — EE/PFE/EEPE profiles, CSA
  collateral with margin period of risk, netting sets, CVA/DVA with wrong-way risk, trade allocation

### Geospatial (`riskplot.geo`)

- **Country-code reconciliation** — alias-aware resolution of messy, mixed-code
  country fields to ISO 3166 codes, with a full audit trail
- **Choropleth maps** — country choropleths from bundled geometry, with
  automatic country-name resolution; matplotlib and plotly backends
- **Globe, bubble, hexbin, and cartogram maps**

### Machine-learning diagnostics

- **`riskplot.ml`** — classification, regression, feature-importance, and
  learning-curve plots (framework-agnostic; inputs are arrays, never models)
- **`riskplot.geo.ml`** — spatial cross-validation, residual maps, and spatial
  autocorrelation diagnostics

## Installation

```bash
pip install riskplot                 # core: charts, country resolver, choropleth
pip install 'riskplot[geo]'          # geopandas / shapely / pyproj
pip install 'riskplot[spatial]'      # libpysal / esda (spatial autocorrelation)
pip install 'riskplot[ml]'           # scikit-learn metrics
pip install 'riskplot[plotly]'       # interactive backends
pip install 'riskplot[network]'      # networkx-based network plots
pip install 'riskplot[all]'          # everything
```

Basic choropleths work with no optional dependencies: simplified world geometry
ships with the package. Heavy dependencies are imported lazily and raise a
friendly error naming the extra to install.

## Quick start

### Country-code reconciliation

```python
from riskplot.geo import CountryResolver, to_iso3, normalize_countries

to_iso3("Ivory Coast")     # "CIV"
to_iso3("Burma")           # "MMR"
to_iso3("UK")              # "GBR"

# Audit every match: confidence and method per row, nothing resolves silently.
resolver = CountryResolver()
audit = resolver.resolve_series(df["country"])
low_confidence = audit[audit["confidence"] < 1.0]

# Append resolved columns to a DataFrame.
df = normalize_countries(df, "country")
```

### Choropleth maps

```python
import pandas as pd
from riskplot.geo import choropleth

data = pd.DataFrame({
    "country": ["United States", "Brazil", "Germany", "Ivory Coast", "UK"],
    "risk": [10, 45, 22, 70, 18],
})

# Raw country names are auto-resolved to ISO alpha-3 codes.
ax = choropleth(data, location="country", value="risk", scheme="quantiles")
```

### Charts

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

fig, ax = rp.ridge_plot(data, "category", "returns")
fig, ax = rp.correlation_heatmap(pd.DataFrame(np.random.rand(5, 5)))
```

### Counterparty credit exposure

Turn simulated MtM paths into exposure profiles, apply netting and collateral,
and price and allocate CVA.

```python
from riskplot.charts import counterparty as cp

hw = cp.HullWhite(kappa=0.05, sigma=0.01, f0=0.03)  # fits a flat 3% curve
sched = cp.swap_schedule(10, 0.5)
t = cp.simulation_grid(sched, steps_per_period=6)   # keeps every reset date
r = hw.simulate(t, 4000, seed=0)
v = cp.swap_values(hw, r, t, sched, notional=100e6)  # par payer swap, (paths, times)

prof = cp.exposure_profile(v, t, csa=cp.CSA(threshold=1e6, mta=250e3, mpor=10 / 250))
prof.summary                                          # EPE, EEPE, EAD = 1.4 EEPE, peak EE/PFE

book = cp.CounterpartyBook(t, discount=cp.discount_factors(r, t))
book.add_trade("swap", v, netting_set="isda")
book.add_trade("fx", cp.simulate_fx_forward(1.1, 1.12, 1.0, t, n_paths=4000)[0])
book.set_csa("isda", cp.CSA(threshold=1e6, mpor=10 / 250))
book.cva(spread=0.015, recovery=0.4, wwr=0.5)          # Hull-White wrong-way risk
book.allocate(spread=0.015)                            # standalone / Euler / incremental CVA
fig, axes = cp.counterparty_dashboard(book, spread=0.015)
```

Values are from our side (positive = owed to us). Collateral available at `t`
is the CSA balance from `t - MPoR` (rounded down to the grid). Hazard rates
come from the credit triangle `s / (1 - R)`; with wrong-way risk the path-wise
hazard `exp(a(t) + b z)` is recalibrated so average survival still matches the
curve. `fx_forward_exposure` gives closed-form EE/PFE to check simulations.

## Package layout

```
riskplot/
├── charts/     ridge, heatmap, waterfall, timeseries, network, surface, distribution
├── geo/        countries, choropleth, globe, points, cartogram, geometry
│   └── ml/     splitters, cv_plot, residuals, autocorr
├── ml/         classification, regression, importance, learning
└── data/       bundled world geometry and country alias table
```

## Backward compatibility

Every symbol importable from `riskplot` in v0.3 still imports in v0.4. The chart
plotters moved into `riskplot.charts` but remain available at the top level. The
old top-level module paths (`riskplot.ridge`, etc.) still work and emit a
`DeprecationWarning`; see [docs/guides/migration-0.4.md](docs/guides/migration-0.4.md).

## Design principles

- **Backward compatible** — v0.3 imports keep working.
- **Framework-agnostic inputs** — DataFrames, Series, and arrays; never a
  specific model object.
- **Lazy heavy dependencies** — optional extras imported inside functions.
- **Deterministic output** — same inputs produce the same figure; no network
  calls at import or render time.

## Dependencies

**Core:** `matplotlib`, `pandas`, `numpy`, `scipy`, `pycountry`, `rapidfuzz`.

**Optional (extras):** `geopandas`/`shapely`/`pyproj` (`geo`), `libpysal`/`esda`
(`spatial`), `scikit-learn` (`ml`), `plotly` (`plotly`), `networkx` (`network`).

Python 3.10-3.13 are supported.

## License

MIT — see [LICENSE](LICENSE).

## Links

- [PyPI Package](https://pypi.org/project/riskplot/)
- [Documentation](https://owendinsmore.github.io/riskplot)
- [GitHub Repository](https://github.com/OwenDinsmore/riskplot)
- [Issue Tracker](https://github.com/OwenDinsmore/riskplot/issues)
