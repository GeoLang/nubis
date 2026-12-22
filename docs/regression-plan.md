# Regression and spatial statistics in nubis

A checked box is built and tested, an unchecked one is not. The plan adds a
`nubis-statistics` crate with ordinary least squares (OLS), geographically
weighted regression (GWR), Moran's I, local Moran (LISA) and Getis-Ord Gi\*
over a table of features. A user reaches it from ViewTopia's Geoprocessing
panel through wasm, and from the chat through a geodukt route.

## What exists today

Read from the code at `origin/HEAD` of each repo on 2026-12-22. No repo has a
regression over vector features, a global or local Moran's I, or GWR.

Statistics a user can reach:

| Statistic | Code | Where a user reaches it |
|---|---|---|
| Ordinary kriging, IDW and variogram of point cloud heights | `nubis-core/src/geostatistics.rs`, `interpolation.rs` | `nubis interpolate-to-grid` and `nubis variogram`, on LAS files only |
| Ordinary, simple and universal kriging, and IDW, of up to 500 samples | `tiletopia-server/src/geostatistics.rs` | `POST /api/v1/geostatistics/interpolate`, `/tiles/v1/geostatistics/interpolate` through nginx. No ViewTopia panel and no agent tool calls it |
| DBSCAN clusters, distance outliers, count, area and length totals | `ptolemy-api/src/analytics.rs` | `GET /branches/{id}/analytics/clusters`, `/anomalies`, `/stats`. No panel or tool calls them. ViewTopia calls only `/analytics/coverage` |
| Similarity search, duplicates and groups by property embedding | `ptolemy-api/src/vector_search.rs` | `/branches/{id}/similarity/*`, only where pgvector is installed. No panel or tool calls them |
| Count, sum, min, max, avg, stddev and var per group | `ptolemy-api/src/arcgis/statistics.rs` | ArcGIS clients, through `outStatistics` |
| K-means and random forest classes of raster pixels | `geoplumb/src/kmeans.rs`, `classifier.rs` | A layer in the geoplumb server config, so an administrator sets it up |
| Zonal statistics and time series of raster pixels | `geoplumb-server/src/zonal.rs` | `POST /zonal/{layer}` and `/zonal/{layer}/series` |
| Zonal statistics in the browser | `terrano-core/src/zonal.rs` through `terrano-wasm` | ViewTopia's raster panel |
| DBSCAN and k-means of points | geolang `cluster_points` | The chat |
| Nearest neighbour index, mean centre, DBSCAN, k-means and kernel density | geolang `run_qgis_algorithm`, from the list in `qgis_session.py` | The chat |
| Count, sum and mean per grid cell | ViewTopia `spatialStats.ts` | The Statistics panel and the chat |
| K-means and ISODATA of raster bands | ViewTopia `raster-classification/classify.ts` | The raster classification plugin |
| Clusters of moving entities | ViewTopia `spacetime/analysis/clustering.ts` | The space-time panel |

Library code with no user path, each one a gap:

- `terrano_core::RasterStack`: the per-pixel linear trend, change detection,
  anomaly z-score and phenology. Neither `terrano-cli` nor `terrano-wasm`
  calls it.
- `jung_core::clustering`: grid, hierarchical and DBSCAN clusters. Only its
  own tests call it.

ViewTopia's Geoprocessing panel (`src/toolbox/catalog.ts`) has 18 geometry
tools and no statistics.

`morans_i` was removed from nubis on 2026-12-17, because its z-score was
close to 0 for any input. The copy in tiletopia was removed too. This plan
writes a new one.

The `similarity/cluster` route has its column named `kmeans_cluster` and
computes `ntile` over the distance to the mean embedding, which is not
k-means. That is a separate fix in ptolemy.

## Scope

In: OLS with diagnostics, GWR for a continuous dependent variable, Moran's I
on values and on residuals, LISA, and Gi\*.

LISA is in. It uses the same neighbour weights as Moran's I, and it is the
map that shows where the clustering is when the residual test reports some.

Multiscale GWR is out. It fits one bandwidth per variable by repeated
backfitting, and its standard errors need k matrices of n by n values
([Li and Fotheringham 2020](https://par.nsf.gov/servlets/purl/10141801)).
Esri's page gives "several hours" for more than about 10,000 points
([how MGWR works](https://doc.esri.com/en/arcgis-pro/latest/tool-reference/spatial-statistics/how-multiscale-geographically-weighted-regression-mgwr-works.html)).
It repeats this plan's GWR fit in a loop, so it can follow as its own plan.

Spatial lag and spatial error models are out. They keep one coefficient per
variable and add a term for neighbouring values, so they answer a different
question from GWR, and they share no solver with it. The Lagrange multiplier
tests that pick between them are left out with them.

Poisson and logistic GWR, queen contiguity weights, prediction at new
locations and coefficient rasters are out.

## Methods

n is the number of features in the fit and p the number of columns in the
design matrix, intercept included.

### OLS

- The fit is a QR factorization of the design matrix with each column scaled
  to unit length. The normal equations square the condition number, and the
  NIST Longley test below needs the digits.
- Per variable: coefficient, standard error, t, two-sided p on n - p degrees
  of freedom, the HC1 robust standard error with its t and p, and the
  variance inflation factor (VIF).
- Per model: R², adjusted R², F with p, residual sum of squares, AICc,
  Jarque-Bera, and the Koenker (studentized) Breusch-Pagan test.
- AICc is `-2 logL + 2n(p + 1) / (n - p - 2)`, which counts the error
  variance as a parameter. GWR uses the same formula with trace(S) for p, so
  the two values can be compared. statsmodels and spreg leave the variance
  out of AIC, so their values are lower.
- Moran's I on the residuals, with the mean and variance for OLS residuals
  from Cliff and Ord, as in `spreg`'s `moran_res`. The moments for raw values
  are wrong here, since residuals are correlated by the fit.

### GWR

The definitions follow
[mgwr](https://github.com/pysal/mgwr/blob/main/mgwr/gwr.py) and GWR4, so
every number has a published value to check.

- Kernels: bisquare, `(1 - (d/b)²)²` below b and 0 beyond, and Gaussian,
  `exp(-0.5 (d/b)²)`. The default is bisquare. Gaussian weights beyond 9b are
  below 1e-17 and are left out of the sums.
- Bandwidth: fixed, b is a distance, or adaptive, b is the distance from the
  feature to its N-th nearest feature, itself included, times 1.0000001. The
  default is adaptive.
- Each location is solved from `A = X'WX` and `B = X'W²X`, with columns
  scaled over the whole table. The coefficients are `A⁻¹X'Wy`, their
  covariance is `σ² A⁻¹BA⁻¹`, and the feature's share of trace(S'S) is
  `x' A⁻¹BA⁻¹ x`. No n by n matrix is stored, so memory is n times p.
- σ² is RSS / (n - 2 trace(S) + trace(S'S)), as in GWR4 and Fotheringham,
  Brunsdon and Charlton 2002. mgwr has that under `sigma2_v1=False`. Its
  default divides by n - trace(S).
- Local R² is `1 - Σ w e² / Σ w (y - ȳ_w)²`, where e are the residuals of the
  whole model and w the weights at the feature. It is a second pass over the
  weights, after every residual is known.
- The standardized residual is `e / (σ sqrt(1 - S_ii))`.

Bandwidth selection by AICc, the default, or by leave-one-out cross
validation, `Σ (e / (1 - S_ii))² / n`:

- Golden section search with mgwr's ratio 0.38197 and tolerance 1e-5, over
  whole numbers for an adaptive bandwidth. It also stops when the interval is
  narrower than 1e-4 of its upper end.
- The cross validation score is compared as `n ln(CV)`, which has the same
  minimum. On CV itself the tolerance depends on the unit of the dependent
  variable, and a search on a column of small values stops at its first step.
- Adaptive limits are 40 + 2p to n, as in mgwr. Fewer than 40 + 2p + 1
  features is an error for every GWR, with a fixed or entered bandwidth too.
- Fixed limits are the smallest distance at which every feature has 2p
  features in reach, itself included, up to twice the largest distance.
  mgwr's lower limit is half the smallest distance, where most fits are
  singular.
- A location is singular when the reciprocal condition number of its scaled A
  in the 1-norm is below 1e-12.
- A candidate is rejected when any location is singular, or when trace(S) is
  n - 2 or more, where the AICc formula changes sign. The report includes
  the number rejected.
- A result within 1% of the upper limit is reported as "The best bandwidth
  covers the whole area, so OLS describes this data as well as GWR."
- The user can enter a bandwidth, which skips the search.

Significance:

- The critical t is corrected for multiple tests by
  [da Silva and Fotheringham 2016](https://doi.org/10.1111/gean.12084), as
  in mgwr's `adj_alpha`: alpha is 0.05 p / (2 trace(S) - trace(S'S)),
  two-sided, on n - 1 degrees of freedom.
- A coefficient is significant when |t| is at or above the critical t.

Local collinearity:

- The local condition number and one local VIF per variable, as in mgwr's
  `local_collinearity`. Both come from A and B: the condition number from the
  eigenvalues of B with its columns scaled to unit length, the VIFs from the
  weighted correlations in A.
- The report gives the count of features with a condition number above 30,
  the limit Esri uses
  ([how GWR works](https://doc.esri.com/en/arcgis-pro/latest/tool-reference/spatial-statistics/how-geographicallyweightedregression-works.html)),
  and the count with a VIF above 7.5.

Residual Moran's I uses the raw-value moments under randomization. No
closed form exists for GWR residuals that is cheap to compute, so the report
labels the p value "approximate".

### Moran's I, LISA and Gi\*

- Weights: the k nearest features, default 8, row-standardized. A distance
  band is the other choice. A feature with no neighbour in the band is an
  error with the count of such features. Ties are ordered by row.
- Moran's I has its z and two-sided p under randomization.
- LISA's I is `z_i · lag_i / (Σz² / (n - 1))`, as in PySAL's `esda`, and the
  class is high-high, low-low, high-low or low-high. Its z uses the exact
  mean and variance of the lag when the other n - 1 values are shuffled.
  `esda` estimates the same two numbers from random permutations. The closed
  form gives the same result on every run. The p value takes the lag as
  normal, which is rough for skewed values with few neighbours.
- Gi\* uses binary weights with the feature itself included.
- LISA and Gi\* p values are corrected by Benjamini-Hochberg at 0.05. Both
  the corrected class and the uncorrected p are in the output.
- A feature that has every other feature as a neighbour is an error, since
  its neighbours are the same in any arrangement of the values. So is a table
  with over 20 million neighbour pairs, which needs 80 MB.

## Input

Coordinates:

- `great_circle`: longitude and latitude in degrees, with haversine distance
  on a sphere of radius 6,371,000 m, the radius in mgwr. Bandwidths are in
  meters. The toolbox and the agent tool always use it, since both have
  lon/lat. The toolbox's `frameFor` frame is over 1% off for a layer that
  spans many degrees of latitude, and great circle distance has no such
  limit.
- `planar`: x and y in one unit, for callers with projected data. Nothing is
  reprojected.
- Lines and polygons use their centroid: `topoiCentroid` in the toolbox,
  geopandas in the agent tool.

Categorical variables:

- A text or true/false column becomes one 0/1 column per value except the
  most frequent one, the reference. On a tie the first in alphabetical order
  is the reference, and the report includes its name.
- More than 10 values is an error, since an id or a name column is the usual
  cause.
- In GWR a value that is absent around a feature makes that fit singular. The
  tool shows "Categories that cluster in space often fail in GWR" when one is
  picked.
- A numeric code such as a zone number is read as a number. The panel has a
  "Treat as category" switch per numeric variable.
- A text column cannot be the dependent variable.

Missing values:

- A feature with a null, an absent or a non-finite value in any chosen column
  is left out of the fit. It stays in the output layer with null results, and
  the report has the count. Text that looks like a number is text.

Errors, each with the column or the feature in the message: a constant
column, columns that add up to another column, n not above p + 2 for OLS, two
result columns with the same name, a local fit that is singular at an entered
bandwidth, and a count over the limit.

## Cost and limits

One bandwidth candidate costs n² distances and, per pair with a weight,
p(p + 1)/2 + p multiplications. A search is 12 to 20 candidates. For n = 5,000
and p = 4 with a Gaussian kernel that is 25 million pairs, 350 million
multiplications per candidate and 7 billion for 20 candidates. For n = 20,000
it is 112 billion. These are counts, not measured times. A bisquare kernel at
a small bandwidth skips most of the multiplications.

| Where | GWR | OLS, Moran's I, LISA, Gi\* | Threads |
|---|---|---|---|
| Toolbox, wasm | 5,000 features | 20,000 features | 1, in the toolbox worker |
| geodukt route | 20,000 features | 50,000 features | 1, rayon with GWR, one run at a time |

At most 10 explanatory columns after categories are expanded, in both. The
limits are measured on the build machine:
20,000 features in wasm take 1.8 s for OLS with 10 columns, and 50,000 on the
route take 2.0 s for OLS with 10 columns, 1.9 s with 8 neighbours and 9.8 s with 380, the most the pair limit
allows. A GWR search over 5,000 features with 10 columns takes 16.3 s in chromium
on the build machine for an adaptive Gaussian kernel, and 27.0 s for a fixed
Gaussian kernel by cross validation, the slowest setting. On the route, with 4
CPUs, a Gaussian search over 20,000 features with 10 columns takes 63.5 s for
an adaptive bandwidth and 47.9 s for a fixed one, both by cross validation. One
CPU takes 4 times as long, so a server with fewer than 3 CPUs exceeds 120 s. The measurement in
Parts sets them so that the slowest allowed run stays under 30 s in the
toolbox and 120 s on the route. Over the limit is an error with the count and
the limit, never a sample of the rows. For comparison, Li and others gave about 15,000 features
as the most that open source GWR software could fit on a desktop in 2019
([FastGWR](https://par.nsf.gov/biblio/10089658-fast-geographically-weighted-regression-fastgwr-scalable-algorithm-investigate-spatial-process-heterogeneity-millions-observations)).

Threads in wasm need `SharedArrayBuffer`, which needs the
`Cross-Origin-Opener-Policy` and `Cross-Origin-Embedder-Policy` headers.
ViewTopia sends neither, and the second one blocks tiles from any server that
does not opt in. So wasm stays on one thread.

Each location is computed alone and the totals are added in row order after,
so the threaded and single-threaded results are equal bit for bit.

## Wasm for the toolbox, a route for the chat

The toolbox runs nubis compiled to wasm. The layer is already in the browser
as GeoJSON, every other toolbox tool runs in the same worker, and it works
with no server and no sign-in. The limit of 5,000 features covers counties,
tracts of one state and most survey data.

The chat cannot reach the browser's wasm, since its tools are Python in
geolang. It calls a route in geodukt, which has the auth, the `geodukt:run`
scope and nubis in its lock file through geoplumb. ptolemy is not used,
because the chat's layers are files in the user's outputs and not branches.

Both are thin wrappers over one function that takes and returns the same
JSON, so a result does not depend on where it ran.

## nubis

A new crate, `crates/nubis-statistics`. `nubis-core` is built around
`PointCloud`, and geoplumb and tiletopia build it for LAS files, so the new
dependencies stay out of it.

- Dependencies: `serde`, `thiserror`, `nalgebra` for QR, Cholesky and the
  symmetric eigenvalues, and `statrs` for the t, F, chi-squared and normal
  distributions with `default-features = false, features = ["std"]`. nalgebra
  0.35.0 is Apache-2.0 and statrs 0.19.1 is MIT, both allowed by `deny.toml`,
  and both need Rust 1.89. `rayon` 1.12 is behind the
  `parallel` feature, which the route turns on and wasm does not.
- Modules: `table.rs` (columns, categories, missing rows), `neighbours.rs`
  (distances and neighbours), `design.rs` (the design matrix and its QR),
  `ols.rs`, `autocorrelation.rs`, `error.rs`, and `gwr.rs` and `bandwidth.rs` with GWR.

The library has one entry point. The limit is an argument and not part of the
request, so a caller of the route cannot raise it.

```rust
pub enum StatisticsRequest { Ols(OlsRequest), Gwr(GwrRequest), MoransI(ValueRequest), LocalMoransI(ValueRequest), GetisOrdGiStar(ValueRequest) }
pub struct OlsRequest { pub locations: FeatureLocations, pub neighbours: NeighbourRule, pub dependent: Column, pub explanatory: Vec<Column> }
pub struct ValueRequest { pub locations: FeatureLocations, pub neighbours: NeighbourRule, pub value: Column }
pub struct FeatureLocations { pub coordinates: Vec<Option<[f64; 2]>>, pub distance: DistanceKind }
pub enum DistanceKind { GreatCircle, Planar }
pub enum NeighbourRule { Nearest(usize), Within(f64) }
pub struct Column { pub name: String, pub values: ColumnValues }
pub enum ColumnValues { Numbers(Vec<Option<f64>>), Categories(Vec<Option<String>>) }

pub fn run(request: &StatisticsRequest, feature_limit: usize) -> Result<StatisticsResponse, Error>;
```

The JSON is tagged by `method`: `ols`, `gwr`, `morans_i`, `local_morans_i` or
`getis_ord_gi_star`. `StatisticsResponse` has `columns`, each
a name and one value or null per input row, and `report`, the model numbers
and the counts. The README has an example.

`GwrRequest` has the fields of `OlsRequest` with `kernel`, `bandwidth_kind`
and `bandwidth`, of these types:

```rust
pub enum KernelShape { Bisquare, Gaussian }
pub enum BandwidthKind { Adaptive, Fixed }
pub enum BandwidthCriterion { Aicc, CrossValidation }
pub enum BandwidthChoice { Search(BandwidthCriterion), Given(f64) }
```

Result columns for LISA: `local_moran_i`, `local_moran_z`, `local_moran_p`
and `local_moran_class`. For Gi\*: `gi_star_z`, `gi_star_p` and
`gi_star_significant_z`. The class and the significant z are null where the
feature is not significant after correction.

Result columns for GWR: `gwr_coefficient_<name>`,
`gwr_standard_error_<name>`, `gwr_t_<name>`, `gwr_significant_<name>`,
`gwr_vif_<name>`, `gwr_predicted`, `gwr_residual`,
`gwr_standardized_residual`, `gwr_local_r2` and `gwr_condition_number`.
`gwr_significant_<name>` is the coefficient where it is significant and null
elsewhere. OLS gives `ols_predicted`, `ols_residual` and
`ols_standardized_residual`. Characters outside letters, digits and
underscore become an underscore, and a name is cut to 63 characters, the
limit of `SHADE_FIELD_PATTERN` in geolang's `a2ui.py`.

A second crate, `crates/nubis-statistics-wasm`, has one export:

```rust
#[wasm_bindgen(js_name = "runStatistics")]
pub fn wasm_run_statistics(request_json: &str) -> Result<String, JsError>;
```

## ViewTopia

- `src/toolbox/statistics-wasm/` has the built files and a `README.md` with
  the nubis commit and the build commands, like `src/toolbox/wasm/`.
- `src/toolbox/statistics.ts` builds the request from a collection, with
  `topoiCentroid` for lines and polygons, and merges the result columns into
  the features by row. `worker.ts` gets a `statistics` op, and that wasm
  module is initialized on the first statistics run.
- `catalog.ts`: a `Statistics` group with `ols`, `gwr`, `morans-i`,
  `local-morans-i` and `hot-spots`, and the parameter keys `dependent`,
  `explanatory`, `categories`, `neighbours`, `kernel`, `bandwidth` and
  `value`. The field pickers leave out the style keys that `applySymbology`
  adds.
- `engine.ts`: `ToolOutput` of kind `features` gets an optional `statistics`
  with the report and the result column names, so batch steps and "Last
  result" work with no change. Moran's I returns its input features with a report.
- `StatisticsReportView.tsx`: the report under the result with
  the coefficient table and the diagnostics. Each failed check is one
  sentence, for example "Residuals are clustered (Moran's I 0.075,
  p 0.013). A variable is missing, or the relationship changes across the
  area. Try GWR."

Drawing the result:

- "Add as layer" adds one layer, shaded by the column in a "Shade by" picker.
  For GWR the picker starts at the first `gwr_significant_<name>` of an
  explanatory variable with two or more values, else at `gwr_standardized_residual`. For OLS it starts at
  `ols_standardized_residual`.
- The layer colour is gray, `#9ca3af`. A feature with null in the shaded
  column keeps the layer colour, so places where the coefficient is not
  significant are gray with no new renderer code.
- `symbology.ts` gets a `zero-centred` break method: five equal classes from
  -M to M, where M is the largest absolute value, and a `burd` ramp, blue
  through near white to red, from ColorBrewer's RdBu. Zero is in the middle
  class, so negative is blue and positive is red.
- `columnSymbology` picks that method and ramp for any column with values on
  both sides of zero. A column with one sign keeps `equal` and `viridis`,
  which spreads all five colours over its values. On Georgia the significant
  `PctPov` coefficients run from -0.535 to -0.276, and zero-centred classes
  put them in two colours. The toolbox and the chat's `shade_by` both call
  this function, so their maps match. It also changes the default shading of
  other columns with both signs, such as elevation below sea level.
- `burd` is added to `ColorRamp`, `RAMPS` and `COLOR_RAMPS`. `zero-centred`
  is added to `BREAK_METHODS`. `CLASSIFICATION_IDS` in `qmlStyle.ts` has an
  entry per method. QGIS has no matching method, so QML export writes these
  breaks as `EqualInterval` with a note.
- LISA is shaded by class, categorized, with high-high red, low-low blue,
  high-low light red, low-high light blue and null gray. Gi\* is shaded by
  z, null where not significant. These colours are set by the tool, since
  `buildCategorized` takes them from `CATEGORY_PALETTE`.

## geodukt and geolang

- geodukt: `statistics.rs` with `POST /statistics` behind
  `auth::require_run_access`, a body limit of 16 MB on that route since
  axum's default is 2 MB and 50,000 features with 11 columns are 13.7 MB,
  `spawn_blocking`, and a semaphore with one permit. A request that
  waits over 60 s for it gets 503. Bad input is 400 with the nubis message. It
  is not a manifest operation, because a pipeline step returns features only and
  the report has no place in it.
- A user with an editor or admin token can call the route where geodukt is
  reachable. In the platform stack nginx proxies only `/api/pipeline/runs`,
  so there the route is internal.
- geolang: `regression.py`, with `input_path`, `dependent`, `explanatory`,
  `model` (`ols` or `gwr`), `categories`, `kernel`, `bandwidth_kind`,
  `bandwidth`, `criterion` and `output_filename`, and
  `spatial_autocorrelation.py`, with `input_path`, `value`, `method` and
  `neighbours`. Each reads the layer with `read_layer_file`, sends centroids
  and the chosen columns, joins the result by row, writes a GeoPackage, and
  returns the report as text with the column to pass as `shade_by` and
  `#9ca3af` as the colour.
- Both names go into `TOOL_SCOPES` with `GEODUKT_RUN_SCOPE`, so a viewer role
  cannot run them, into `tool_sweep/arguments.py`, and into the prompt in
  `agent_manager.py`.
  Hot spots of a value go to `spatial_autocorrelation`, and dense groups of
  points stay with `cluster_points`.

## Parts

Phase 1, OLS in the toolbox. A user picks a layer, a dependent variable and
explanatory variables, reads the diagnostics, and maps the residuals.

- [x] `nubis-statistics` with `table.rs`, `neighbours.rs` and
      the errors, and a check that nalgebra and statrs build for
      `wasm32-unknown-unknown`.
- [x] OLS with its diagnostics and residual Moran's I.
- [x] `run`, the JSON types and `nubis-statistics-wasm`.
- [x] The wasm in ViewTopia, `statistics.ts`, the worker op and the `ols`
      tool.
- [x] The report, "Shade by", `zero-centred` and `burd`.
- [x] README and CHANGELOG entries in nubis and ViewTopia.

Phase 2, GWR in the toolbox. A user maps where each coefficient is
significant, and its sign and size there.

- [x] The two kernels, fixed and adaptive, and the local fit with standard
      errors, trace(S) and trace(S'S).
- [x] Bandwidth search by AICc and by cross validation, with the limits and
      rejections above.
- [x] The corrected critical t, local R², local condition number and VIF, and
      residual Moran's I.
- [x] The `gwr` tool, its parameters and its report.
- [x] The toolbox limit set from the measurement in `statistics.spec.js`.

Phase 3, OLS and GWR from the chat, on up to 20,000 features.

- [x] The `parallel` feature.
- [x] `ols` and `gwr` on `POST /statistics`, with their limits set from a
      timing run at 20,000 features and 11 columns on the build machine.
- [x] geolang's `regression` tool, its scope, its sweep sample and the prompt.
- [ ] Two eval tasks, written in `test_nl_evals.py` and not yet run against a
      model.

Phase 4, Moran's I, LISA and hot spots of a value, in the toolbox and the
chat.

- [x] `morans_i`, `local_morans_i`, `getis_ord_gi_star` and
      Benjamini-Hochberg.
- [x] `getis_ord_gi_star` and its tests deleted from `nubis-core`.
- [x] The three toolbox tools and the LISA colours.
- [x] `POST /statistics` in geodukt for these three methods, with the limit
      set from a timing run on the build machine.
- [x] geolang's `spatial_autocorrelation` tool, its scope, its sweep sample
      and the prompt.
- [ ] One eval task, written in `test_nl_evals.py` and not yet run against a
      model.

## Test data

Georgia education data: 159 counties, 1990, percent with a bachelor's degree
(`PctBach`) on `PctRural`, `PctPov` and `PctBlack`. It is the example in
Fotheringham, Brunsdon and Charlton 2002.

- File: [GData_utm.csv](https://github.com/pysal/libpysal/blob/main/libpysal/examples/georgia/GData_utm.csv),
  sha256 `f3a54d25d3cb578e3284ba6701e3bc2ba38ce749997e006ed72d6789333fcebe`.
- Published results, from GWR4: the summary and per-county files next to it,
  such as [georgia_BS_NN_summary.txt](https://github.com/pysal/libpysal/blob/main/libpysal/examples/georgia/georgia_BS_NN_summary.txt)
  and `georgia_BS_NN_listwise.csv`. mgwr's
  [test_gwr.py](https://github.com/pysal/mgwr/blob/main/mgwr/tests/test_gwr.py)
  checks against the same files.
- Licence: libpysal and mgwr are BSD-3-Clause
  ([libpysal](https://github.com/pysal/libpysal/blob/main/LICENSE.txt),
  [mgwr](https://github.com/pysal/mgwr/blob/main/LICENSE)). The data folder
  has no licence statement for the table itself. The values are 1990
  county census figures, and works of the US government have no copyright in
  the US
  ([17 U.S.C. 105](https://www.law.cornell.edu/uscode/text/17/105)). The
  files are copied with `curl` into `crates/nubis-statistics/tests/data/`
  with libpysal's licence text.

Longley: 16 rows and 6 variables, with certified values from
[NIST](https://www.itl.nist.gov/div898/strd/lls/data/LINKS/DATA/Longley.dat).

Values marked "GWR4" are printed in the published files. The others were
computed for this plan from the same table with mgwr 2.2.1, spreg 1.9.2, esda
2.10.0 and statsmodels 0.15.0, or from the formula where the line has that.

## Tests

nubis-statistics, OLS:

- [x] x = 1 to 5 and y = 2, 4, 5, 4, 5: intercept 2.2, slope 0.6, R² 0.6,
      RSS 2.4, slope standard error sqrt(0.08) = 0.2828427, within 1e-12.
- [x] Longley: B0 -3482258.63459582 with standard error 890420.383607373, B1
      15.0618722713733 with 84.9149257747669, B6 1829.15146461355 with
      455.478499142212, residual standard deviation 304.854073561965, R²
      0.995479004577296 and F 330.285339234588, within 1e-7 relative.
- [x] Georgia, GWR4: coefficients 23.854615, -0.111395, -0.345778, 0.058331,
      standard errors 1.173043, 0.012878, 0.070863, 0.029187, RSS 2639.559476,
      R² 0.485273 and AICc 908.319245, within 1e-6.
- [x] Georgia: F 48.710160, VIF 1.130070, 2.451157, 2.388160, HC1 standard
      errors 1.686930, 0.021052, 0.110146, 0.036650, Jarque-Bera 558.749536,
      Koenker 11.112724 with p 0.011132, within 1e-5. Adjusted R² is
      0.475311. GWR4 prints 0.471903, since it subtracts one more degree of
      freedom.
- [x] Georgia residual Moran's I with 8 planar neighbours: 0.0747994, z
      2.475468, p 0.013306.
- [x] A category column b, b, b, a, a, a with y = 7, 6, 8, 1, 2, 3 gives
      intercept 2 and b 5, with reference a. Eleven values is an error
      with the column name.
- [x] One null in `PctPov` and one null location leave 157 rows in the fit, a
      null in those rows of each result column, and a left out count of 2.
- [x] A constant column and a column equal to the sum of two others are
      errors with the column name.

nubis-statistics, GWR on Georgia, planar unless noted:

- [x] Adaptive bisquare at 90, GWR4: RSS 2090.125305, trace(S) 14.925095,
      trace(S'S) 10.193958, σ 3.872954, AICc 896.462831, CV 19.186726, R²
      0.592415, within 1e-5 relative.
- [x] The same run, all 159 rows of `georgia_BS_NN_listwise.csv`:
      coefficients, standard errors, t, predicted, residual, standardized
      residual and local R² within 1e-4 relative, 1e-2 for `PctBlack`, the
      tolerances in mgwr's test. County 13001 has coefficients 18.375924,
      -0.087919, -0.218522, 0.069101, standard errors 2.414905, 0.021113,
      0.115485, 0.048422 and local R² 0.551117.
- [x] The same run: corrected alpha 0.01017489, critical t 2.6011011542649,
      both in mgwr's test, the second within 1e-7. Significant counties are 159
      for the intercept, 159 for `PctRural`, 56 for `PctPov` and 3 for `PctBlack`. With no
      correction `PctPov` has 87 and `PctBlack` 32.
- [x] The same run: condition number 14.917945 at county 13001 and 7.980102
      to 17.795481 over all, none above 30. VIFs at 13001 are 1.088715,
      1.433901, 1.387216.
- [x] The same run: residual Moran's I -0.0067671, z -0.011927, so the
      clustering in the OLS residuals is gone.
- [x] Fixed bisquare at 209267.689, fixed Gaussian at 87308.298 and adaptive
      Gaussian at 49 match their GWR4 files. AICc is 894.982602, 895.290158
      and 896.184042.
- [x] Adaptive bisquare search: 93 with AICc 896.349995, the lowest of every
      whole number from 48 to 159. By CV it is 147. Adaptive Gaussian gives
      50 and 68. GWR4's search stopped at 90.398, because it does not round
      its candidates.
- [x] Fixed search from the lower limit 79327.336: bisquare 211030 with AICc
      894.97306, Gaussian 88644 with 895.27873, within 50 m and 1e-3. By CV
      316508 and 129989.
- [x] Great circle on `Longitud` and `Latitud`, adaptive bisquare at 90:
      AICc 896.702096, RSS 2091.783288, county 13001 coefficients 18.312227,
      -0.088266, -0.212145, 0.067790. The search gives 92 with AICc
      896.361128.
- [x] A fixed Gaussian bandwidth of 1e12 gives the OLS coefficients and
      standard errors at every county, within 1e-6 relative.
- [x] An entered adaptive bandwidth of 4 is an error with a feature number.
      45 rows with 3 variables is an error with the count 49.
- [x] `parallel` on and off give equal bits.

nubis-statistics, autocorrelation:

- [x] Points at x = 0, 1, 10, 11 with values 1, 2, 3, 4 and one neighbour:
      Moran's I 0.6, expected -1/3.
- [x] Georgia `PctBach`, 8 planar neighbours: Moran's I 0.1799470, z
      5.092059, p 3.54e-7.
- [x] LISA on the same: I 0.187032, -0.083238, 0.024652 at counties 13001,
      13153 and 13321, and z 1.132019,
      -0.255971, 0.102607 from the closed form. `esda` with 9,999
      permutations and seed 1 has z 1.130, -0.244, 0.095. The highest I is
      5.782558 at 13089. 20 counties have p at or below 0.05. 10 remain after
      correction: 8 high-high and 2 low-high.
- [x] Gi\* on the same: z -1.230368, 0.046714, -0.362916 at the three
      counties, highest 5.468290 at 13089, 21 with p at or below 0.05, 9
      after correction, all hot.
- [x] A distance band of 1 m is an error with the count 159.

nubis-statistics-wasm:

- [x] A native test of `wasm_run_statistics` with the five-row OLS request
      returns slope 0.6 and five `ols_residual` values.

ViewTopia, vitest:

- [x] `tests/unit/toolbox-statistics.test.ts` runs the vendored wasm through
      `initSync` on Georgia as lon/lat points: OLS coefficients as above, the
      Moran's I, LISA and Gi\* values of `esda` for great circle neighbours, a
      feature with a null keeps its geometry and has null results, and
      polygons give the result of their centroids.
- [x] `tests/unit/symbology.test.ts`: `zero-centred` on -2 to 10 gives breaks
      -10, -6, -2, 2, 6. `columnSymbology` picks it with `burd` for that
      column, and `equal` with `viridis` for 1 to 10. A null keeps the layer
      colour. LISA classes and hot spots have fixed colours.
- [x] `tests/unit/toolbox-panel.test.tsx`: the report lists each variable and
      each failed check, "Shade by" starts at the standardized residual, and
      the added layer has its colours.
- [x] The same three files for GWR: AICc 896.702096 at 90, and "Shade by"
      starts at the first significant column with two values.

ViewTopia, Playwright under `playwright.panels.config.js`:

- [x] `tests/e2e/panels/statistics.spec.js` imports Georgia, runs OLS and the
      three autocorrelation tools from the panel, reads the numbers in the
      report, adds the layers, and reads the colours MapLibre draws: red for
      the largest residual, the LISA colours, and gray for county 13001.
- [x] The same spec runs GWR with an entered bandwidth of 90, reads "896.70"
      in the report, adds the layer, and reads gray for county 13001 and a
      `viridis` colour for a significant county, shaded by
      `gwr_significant_PctPov`.
- [x] The same spec times an adaptive Gaussian search over 5,000 generated
      points and 10 variables, attaches the time, and fails at 30 s.

geodukt and geolang:

- [x] `POST /statistics` with four points returns Moran's I 0.6. A viewer
      token gets 403, 50,001 features get 400 with the limit, a body of 15 MB
      is accepted, and a request behind a long run gets 503.
- [x] `spatial_autocorrelation` on a polygon GeoPackage against a stub geodukt
      sends centroids and only the chosen column, writes every row with the
      source columns kept, and returns the `shade_by` column. A column that is
      not in the file is an error with the column list.
- [x] `POST /statistics` with the Georgia request returns AICc 896.462831 for
      planar adaptive bisquare at 90. 20,001 features get 400 with the limit.
- [x] `regression` on a Georgia GeoPackage against a stub geodukt sends
      centroids and only the chosen columns, writes 159 rows with the source
      columns kept, and returns the critical t and the `shade_by` column.
- [ ] Two eval tasks: "does poverty explain education the same way across
      Georgia" calls `regression` with `gwr`, and "which variables predict
      education" calls it with `ols`.
- [ ] One eval task: "where are clusters of high education" calls
      `spatial_autocorrelation`, and not `cluster_points`.

## Open questions

1. Should nginx proxy `/statistics` to the public side? With it, the toolbox
   can send a layer of 5,000 to 20,000 features to the server, and outside
   scripts can call it. It also lets any editor start a run of up to two
   minutes. Recommendation: no for now. Add it when a user meets the toolbox
   limit.
2. Should every column with values on both sides of zero get the blue to red
   ramp centred on zero by default, or only statistics results? The first is
   one rule in `columnSymbology` for the toolbox and the chat, and it changes
   how some existing layers look when first shaded. Recommendation: every
   column.
