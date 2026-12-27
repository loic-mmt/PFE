# PFE · Price Feature Engineering

Python library for market-price features: standard OHLCV indicators and richer
candles built from finer data. The initial data source is **QQQ, 1-minute OHLCV**
from [London Strategic Edge](https://londonstrategicedge.com/), using its
[official SDK](https://github.com/londonstrategicedge/lse-data).

[Market-data inventory and DL roadmap (French)](docs/market-data-roadmap.md)
documents implemented coverage, free/licensed sources, point-in-time requirements
and remaining work. [Local LLM extraction prompts](docs/llm-extraction-prompts.md)
preserve the proposed extraction specification.

## Setup

The repository uses Python 3.14 by default. CI covers Python 3.12, 3.13 and 3.14.
The default [lockfile](uv.lock) uses pandas 2 and NumPy 2.3. CI also checks
[Trading System versions](.github/trading-system.txt) with pandas 3 and NumPy 2.5.
Install [uv](https://docs.astral.sh/uv/) and a C++17 compiler (Xcode command-line
tools on macOS, GCC/Clang on Linux, MSVC on Windows).

```bash
make setup                              # Library, LSE SDK, plotting, dev tools
uv run python examples/quickstart.py     # Synthetic example; no API key needed
```

C++ kernels compile automatically. `uv sync` installs the core library without
the optional LSE/plotting extras. On macOS, `.venv` points to `venv/` to preserve
editable imports.

## Data qualification before collection

Observation contracts, the security master and the source registry track versions and
availability. Raw collections use immutable files and atomic manifests. LSE metadata
audits read a saved snapshot or make capped requests; historical listings, point-in-time
coverage and account entitlements require separate verification.

```bash
uv run python examples/data_qualification.py  # Synthetic, offline
uv run python scripts/qualify_lse.py --snapshot discovery.json --symbol QQQ@etf
```

See [contracts, CLI, replay and qualification](docs/qualification.md).

## Exchange-session daily features

Daily downloads support multiple tickers, exchange calendars, RTH aggregation and
per-instrument indicators with quality masks and ages. Versioned splits/dividends
produce separate, availability-safe return bridges.

```bash
uv run --extra calendars python examples/daily_market.py  # Synthetic, offline
uv run --extra lse --extra calendars --env-file .env python scripts/download_data.py \
  --timeframe 1d --tickers SPY QQQ --dataset etf \
  --calendar XNYS --daily-label session_date --currency USD \
  --start 2026-03-01 --end 2026-04-01 --snapshot-id daily-20261012
```

Use an explicit calendar and provider label convention. Receipt is the default;
provider completeness and historical publication remain unqualified. See
[daily inputs, corporate actions, features and replay](docs/daily-market.md).

## Reference, macro and fundamental features

Reference features cover benchmarks, FX, commodities and matched-horizon
beta/correlation. Bounded collectors support FRED/ALFRED, EIA, Cboe, World Bank and SEC
submissions/XBRL for financial ratios. Each series retains units, economic periods,
availability and revisions. Receipt is the default; date-level reconstructions retain
explicit uncertainty. No provider key is needed for local calculations.

```bash
uv run python examples/context_features.py  # Synthetic, offline
uv sync --extra commodities                 # Optional Pink Sheet XLSX reader
```

Use `compute_reference_features`, `compute_fred_features` and
`compute_fundamental_features` at explicit decisions. See [reference, macro and
fundamental APIs](docs/context-features.md).

Document APIs archive TXT/HTML and optional PDF text, then extract facts from imported
JSON or a local Ollama model identified by digest. Evidence, rejected outputs and
semantic reviews are retained. Versioned graphs, events and actuals/guidance/estimates
produce features at explicit decisions, with coverage masks and optional
sentiment/embeddings. Install the model separately. See [document APIs, CLI and
budgets](docs/document-features.md) and `examples/document_features.py` for an offline
example.

International adapters cover TSMC/MOPS/TWSE, OpenDART, Eurostat, BoJ/e-Stat, NBS, USGS
and GDELT discovery/local event imports. Captures retain source clocks and revisions.
Factors join decisions through documented graph links, with missing/stale masks and
bounded collection budgets. See [international APIs, CLI and
budgets](docs/international-features.md).

CFTC COT captures, licensed consensus/detail imports and prospective option archives
feed bounded NumPy datasets for GRU/TCN, GNN and Event Encoder. Labels stay separate;
temporal splits purge overlapping label horizons; scalers fit unique training cells
only. Artifacts preserve masks and per-cell provenance without installing a DL
framework. See [COT, consensus and option archives](docs/p3-sources.md) and [model
datasets, API and CLI](docs/model-datasets.md).

## Reuse from another project

`TimeframeSpec`, `build_timeframe_observations` and `build_timeframe_dataset`
accept local OHLCV at explicit source frequencies and produce multiple completed
timeframes on any decision grid. Session bars use actual schedules. Source receipt
times gate inputs; labels count decision steps rather than days.

`run_pipeline` orders versioned operations by dependency, resumes immutable results and
enforces global download/archive budgets for the requested exports. Partitioned readers,
sequence writers and a global train-only scaler avoid materializing a whole panel. Macro
withdrawals/calendar revisions, dated security snapshots and sector ranks, and explicit
IFRS/custom/segment/debt mappings are also available as public APIs.

```bash
uv run python examples/reusable_pipeline.py  # Synthetic; no keys or downloads
```

See [reusable APIs, multi-timeframe examples and bounded CLIs](docs/reusable-pipelines.md)
and [small integration checks and their limits](docs/immediate-verification.md).

Graph APIs include supplier/customer/competitor channels, two-hop paths, shared
neighbors/exposures, directed centralities/PageRank and network changes. Explicit
structured relations can bypass LLM extraction; security bindings, context nodes,
separate edge attributes and partitioned GNN exports are supported. See [graph features
and data requirements](docs/graph-features.md). `examples/graph_features.py` runs
entirely offline.

Civil calendar features also cover daily sessions and explicit decision grids.
US electoral cycles, dated presidency/Congress states, bounded UCDP conflict
activity/annual war classifications and declared graph country exposures are available.
See [calendar, politics and conflict inputs](docs/calendar-politics-conflicts.md).
`examples/calendar_politics_conflicts.py` builds a small feature panel entirely offline.

## Download data

Copy `.env.example` to `.env` and set `LSE_API_KEY`, then run:

```bash
uv run --extra lse --env-file .env python scripts/download_data.py \
  --ticker QQQ --start 2026-01-05 --end 2026-01-10
```

Use **`YYYY-MM-DD`**: start inclusive, end exclusive, UTC. ISO timestamps such as
`2026-01-05T14:30:00Z` also work; the script filters the requested times locally.
Raw exports go to `data/raw/`, normalized Parquet to `data/processed/`.
Downloaded data and `.env` are ignored by Git.
Choose any ticker supported by your LSE account, e.g. `--ticker SPY` or
`--ticker AAPL`. Symbols are uppercased; QQQ remains the default. Paths include
the ticker, so identical date ranges for different symbols stay separate.

## Compute features

```python
from pfe import (
    load_bars,
    compute_feature,
    compute_selected_features,
    compute_features,
    enrich_bars,
    build_features,
)

bars = load_bars("data/processed/QQQ_1m_20260105T000000Z_20260110T000000Z.parquet")

# Individual features: compute only the requested dependencies.
rsi = compute_feature(bars, "technical.rsi", window=14)
selected = compute_selected_features(bars, ("returns.log", "technical.rsi_w14"))
rv = compute_feature(bars, "path.realized_variance", frequency="7min")

# Groups remain available.
source = compute_features(bars, windows=(5, 20), groups=("returns", "volatility"))
enriched = enrich_bars(bars, frequency="7min", segments=5, bins=12)
combined = build_features(bars, "45min", windows=(5, 20), groups=("trend",))
```

Choose any fixed integer multiple of the source duration: `3min`, `7min`, `45min`,
`2h`, etc. `source_frequency` defaults to `1min`; `origin` and `offset` control
alignment. Windows in `build_features` count **target candles**.
Indexes label opens; features become usable at close (`available_at` on enriched
frames). Warm-up values stay NaN, and rolling state resets across gaps by default.

## Linear-model features

OLS/Ridge forecasts trained on rolling windows, using only labels already known
at each bar close. Select individual outputs or groups:

```python
from pfe import compute_linear_feature, compute_linear_features

prediction = compute_linear_feature(bars, "linear.prediction_h5", train_window=250, refit_every=20)
models = compute_linear_features(
    bars, horizons=(5, 15), groups=("prediction", "coefficients"), model="ridge", alpha=1.0
)
```

### `linear.prediction`

| Features | Meaning |
|---|---|
| Prediction, scaled prediction | Future log-return forecast; optionally divided by training RMSE |

### `linear.fit`

| Features | Meaning |
|---|---|
| Training RMSE/R², sample count, model age | Diagnostics and refit history |

### `linear.coefficients`

| Features | Meaning |
|---|---|
| Intercept, per-predictor coefficients | Model parameters in original input units |

### `linear.errors`

| Features | Meaning |
|---|---|
| Realized error | Original forecast error, emitted only once its horizon has elapsed |

Horizons count input bars; predictors can be feature names or a precomputed
DataFrame. Normalization uses training data only. See [configuration, timing and
examples](docs/linear.md). Existing OHLCV/intrabar APIs remain available below.

## Macro features

Small LSE samples, no bulk exports (100 rows/query and 1 MiB output cap by default):

```bash
uv run --extra lse --env-file .env python scripts/download_macro.py \
  --series fdtr cpi_yoy --calendar --start 2025-01-01 --end 2025-01-08 --limit 20
```

```python
from pfe import load_macro, compute_macro_feature, compute_macro_features

data = load_macro("data/raw/lse/macro/sample.json")
inflation = compute_macro_feature(bars, "macro.cpi_yoy.level", observations=data.series)
macro = compute_macro_features(
    bars, observations=data.series, events=data.calendar, groups=("series", "calendar")
)
```

### `macro.series`

| Features | Meaning |
|---|---|
| Level, change, percentage change, revisions, ages | Latest known observation and provenance |
| Rolling mean/std/z-score/slope | Windows of distinct macro reference periods |

### `macro.calendar`

| Features | Meaning |
|---|---|
| Time to/from announcements, upcoming/recent counts, exact-time event count | Schedules known at the bar close |

### `macro.surprise`

| Features | Meaning |
|---|---|
| Actual/forecast/previous, surprise, relative surprise, actual change | Values emitted after their inputs become available |
| Surprise z-score, receipt age, provenance | Historical surprise scale and availability |

### `macro.spreads`

| Features | Meaning |
|---|---|
| Spread, ratio | Ordered pairs of independently aligned series in compatible units |

LSE latest snapshots lack historical publication/vintage timestamps. The loader
uses **receipt time**, so they cannot fill earlier historical bars. Verified
historical releases use explicit `available_at` inputs. See [schemas, exact names
and timing](docs/macro.md), or run `python examples/macro_features.py` offline.

## Options features

Bounded LSE samples: 20 rows per query, 1 MiB maximum output, no bulk exports.

```bash
uv run --extra lse --env-file .env python scripts/download_options.py --ticker QQQ --chain --flow
```

```python
from pfe import load_options, compute_option_feature

options = load_options("data/raw/lse/options/QQQ_sample.json")
iv = compute_option_feature(bars, "options.volatility.iv_mean", chain=options.chain)
```

Individual calculations and `compute_option_features(..., groups=...)` both work.
Chain snapshots become available at receipt; they do not provide historical chains.
Expired contracts are filtered by expiration date, independently of provider DTE.

| Group | Features |
|---|---|
| `options.activity` | Call/put volume and premium, ratios, imbalances |
| `options.volatility` | IV, ATM estimates, delta skew/butterfly, term structure, expected move |
| `options.greeks` | Mean and volume-weighted delta/gamma/theta/vega/rho |
| `options.positioning` | Optional OI totals, strike concentration/peaks, unsigned gamma/OI |
| `options.flow` | Windowed observed prints or contract candles, premium, IV, delta-weighted volume |
| `options.contract` | Per-contract returns, candle range, IV/greeks, volume and freshness |
| `options.quality` | Coverage, expired rows, age, provenance and query caps |

Missing OI/bid/ask stays NaN; incomplete samples describe only supplied contracts.
No dealer positioning or trade direction is inferred. See [schemas and exact
names](docs/options.md), or run `python examples/option_features.py` offline.

## OHLCV feature groups

Tables summarize families. Use `feature_catalog(result)` for exact output names
and [the feature reference](docs/features.md) for parameters and definitions.

### `price`

| Family | Features |
|---|---|
| Price transforms | Median, typical, OHLC mean, weighted close |
| Log transforms | Log prices, log1p volume |

### `returns`

| Family | Features |
|---|---|
| Moves | Simple/log returns, absolute changes, open-to-close returns, gaps (`open_gap` aliases `gap`) |
| Horizons | Multi-bar returns, acceleration, volatility-scaled returns |

### `candles`

| Family | Features |
|---|---|
| Geometry | Body, range, upper/lower wicks, ratios, direction |
| Relationships | Overlap, expansion, inside/outside bars |

### `statistics`

| Family | Features |
|---|---|
| Location and spread | Rolling mean, median, min/max, std, variance, quantiles, IQR, MAD |
| Distribution | Skewness, excess kurtosis, ranks, standard/robust z-scores |

### `volatility`

| Family | Features |
|---|---|
| Return and range measures | True range, ATR, close std, EWMA, realized variance/volatility, semivariances |
| OHLC estimators | Parkinson, Garman–Klass, Rogers–Satchell, Yang–Zhang |
| Volatility dynamics | Volatility of volatility, ranks, short/long ratios |

### `trend`

| Family | Features |
|---|---|
| Moving averages | SMA/EMA, distance, slope, curvature, crosses, age since cross |
| Fit and persistence | Regression slope/intercept/R²/residual, efficiency, VHF, choppiness |

### `volume`

| Family | Features |
|---|---|
| Activity | Changes, rolling sum/mean/EMA/std, relative volume, ranks, z-scores, zeros, concentration |
| Price relationships | Dollar volume, Amihud/signed-volume proxies, VWAP proxy, price–volume correlations |

### `levels`

| Family | Features |
|---|---|
| Extremes | Rolling highs/lows, position, distances, extreme ages, prior-window breakouts |
| Excursions | Drawdown/drawup, maximum drawdown, time below rolling high |

### `sequences`

| Family | Features |
|---|---|
| Direction | Positive-return fraction, direction changes, runs |
| Dependence | Return, absolute-return and squared-return autocorrelations |

### `technical`

| Family | Features |
|---|---|
| TA-Lib | All overlap, momentum, volume, volatility, price-transform, cycle and statistics functions |
| Adaptive averages | RMA, ALMA, HMA, ZLEMA, VIDYA, FRAMA |
| Oscillators and flow | TSI, Vortex, Fisher, SMI, KDJ, Schaff, Coppock, Connors RSI, KST, CMF, PVT, NVI/PVI and more |
| Channels and candles | Bollinger measures, Keltner, Donchian, envelopes, Supertrend, causal DPO, Heikin-Ashi, available Ichimoku spans |

### `patterns`

| Family | Features |
|---|---|
| Candlestick patterns | All 61 TA-Lib patterns, numeric scores/direction |
| History | Age since pattern, trailing pattern frequency |

### `complexity`

| Family | Features |
|---|---|
| Distribution and dependence | Tail statistics, historical expected shortfall, entropy, Hurst estimate, Petrosian dimension, AR(1), lag-2 PACF |
| Frequency and scale | FFT frequency/energy/entropy/coefficients, Haar wavelet detail energy/coefficients |

### `structure`

| Family | Features |
|---|---|
| Swings | Higher/lower highs/lows, confirmed pivots, levels, event ages/distances, threshold ZigZag |
| Shapes | Tolerance-based double tops/bottoms, slope convergence, consolidation width |

### `calendar` (includes `session.*`)

| Family | Features |
|---|---|
| Time | Local clock/cyclical encodings, session progress |
| Session context | Evolving levels/volume/VWAP, opening range, same-slot relative volume/movement, previous-session pivots |
| Opening gaps | `session.night_gap` (weekday closure), `session.weekend_gap` (closure crossing a weekend) |

Session defaults: New York weekdays, 09:30–16:00 by clock. No holiday or early-close
calendar is inferred; `1D` aggregation means 24 elapsed hours.
Session gaps equal regular-session open / previous observed regular-session close
− 1 and persist within that session. Missing exact endpoints yield NaN.
`returns.open_gap` compares adjacent bars and follows `gap_policy`.

## Intrabar feature groups

These retain information inside each target candle using finer source OHLCV.

### `path`

| Family | Features |
|---|---|
| Variability | Realized variance/volatility, absolute/quadratic variation, semivariances, fine ranges |
| Direction | Efficiency, up/down/flat fractions, imbalance, turns, run lengths |
| Timing and excursions | Extreme order/timing/retests, drawdown/drawup, recovery, underwater time, threshold episodes |
| Move concentration | Largest moves, top 1/3/5 energy shares, threshold counts, early/late variance shares |
| Shape | Regression, curvature, signed/absolute area, straight-path deviation, open crossings |
| Volume and coupling | Volume entropy/concentration/timing, price–volume correlations, weighted returns, delayed relationships |
| Segments and scales | Per-segment return/range/variance/volume/position, segment changes, coarser internal-scale comparisons |

### `profile`

| Family | Features |
|---|---|
| Close occupation | Price-zone shares, entropy, concentration, stays, transitions, crossings, revisits |
| TPO | Price–time presence matrix, point of control (POC), 70% value area, single-block rows |
| Evolution | Intersegment overlap, active zones, price-center migration |

### `quality`

| Family | Features |
|---|---|
| Coverage | Observed/expected/missing source bars, price-return coverage, largest gap, span |
| Status | Unchanged closes, local-date boundary, complete/closed flags |

`segments` divides elapsed time into equal blocks; `bins` sets price rows.
TPO letters record source-range presence. Profile width counts time blocks,
not traded volume or buy/sell imbalance. Missing observations remain visible
through quality flags; full realized variance is NaN when source coverage has gaps.

## Plots

All examples below use **synthetic data**, generated with `uv run --extra plots python examples/readme_plots.py`.

**Candles, volume and a moving average**

![Synthetic 7-minute candles with volume and SMA](docs/assets/candles.png)

**30-minute TPO candles, letters packed left by price level**

![Synthetic 30-minute TPO candles](docs/assets/profile_bars.png)

**Intrabar realized variance, directional efficiency and RSI**

![Feature time series on synthetic data](docs/assets/features.png)

```python
from pfe import plot_bars, plot_features, plot_profile_bars

fig = plot_bars(bars, frequency="7min")
fig.savefig("candles.png", dpi=150)
plot_features(enriched, ["path.realized_variance", "path.directional_efficiency"])
plot_profile_bars(bars.iloc[:120], frequency="30min", origin=bars.index[0], cell_alpha=0.14)
```

Also available: intrabar paths, single TPO profiles, distributions and correlation
matrices. Functions return Matplotlib figures; see [the plotting API](docs/plots.md).

## Large datasets and development

Individual calculations share dependencies; C++ accelerates TPO, intrabar paths
and rolling-window kernels. `iter_bars` + `iter_features` provide bounded batch
processing for supported features. Use `multi_timeframe_features` for causal
alignment across resolutions, and `transform_features` for lags and normalization.

```bash
make check   # Lint, format, tests
make build   # Wheel + source distribution
```

Code: `src/pfe/features/`, `src/pfe/data/`, `cpp/`, `tests/`.
More: [data contract](docs/data-contract.md), [development](docs/development.md),
[selective/streaming APIs](docs/performance.md), [C++ benchmarks](docs/cpp.md).
