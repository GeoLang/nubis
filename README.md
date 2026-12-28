# Nubis

[![CI](https://github.com/GeoLang/nubis/actions/workflows/ci.yml/badge.svg)](https://github.com/GeoLang/nubis/actions)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)

Point cloud processing engine for the GeoLang GIS stack.

[Documentation](https://geolang.github.io/nubis/) · [GitHub](https://github.com/GeoLang/nubis)

## Features

- **LAS and LAZ I/O**: `read_las` reads point formats 0 to 10 from LAS and LAZ, keeping XYZ, intensity and classification. `read_las_with_records` also keeps the whole point records (GPS time, RGB, returns, flags, extra bytes), the point format, the scale and offset, and the CRS and extra bytes records. `write_las` and `write_laz` write all of it back. A cloud with no source file is written as LAS 1.2 format 0 at a 0.001 scale with no CRS
- **Point cloud types**: `Point3`, `PointCloud` with classification, intensity, and statistics
- **Classification**: ASPRS codes as `Classification`, 13 named (ground, vegetation, building, water and others) and the rest carried as `Other(code)`
- **Ground filtering**: `ground_filter_simple` takes a single-pass minimum-Z per grid cell plus a height threshold, with no opening, no window progression, no slope term and no iteration. `ground_filter_pmf` is the progressive morphological filter (Zhang et al. 2003), opening that surface with windows that grow until buildings and vegetation drop out
- **Thinning**: `thin_voxel` keeps the first point of each voxel. `thin_random` keeps a fraction of the points at evenly spaced indices. It draws no random numbers, so the same cloud always thins to the same points
- **IDW interpolation**: inverse distance weighting onto a grid. `idw_interpolation` grids the cloud bounds. `idw_window` grids a caller-supplied `GridWindow` for tiled output and bins points at the search radius, so each node only scans nearby points
- **Spline with tension**: `spline_with_tension` lays a regularized spline with tension through the points onto a `GridWindow`, the method of GRASS's `v.surf.rst`. `SplineSettings` has the `tension` and the `smoothing`. Every node gets a value, and at `smoothing` 0 the surface passes through the points. It is solved in segments, each from its nearest points and a thinned set of the points further away
- **Normal estimation**: `estimate_normals` fits a plane to each point's k nearest neighbours, found by brute-force search
- **Statistical outlier removal**: `statistical_outlier_removal` drops points whose mean distance to their k nearest neighbours is more than a multiple of the standard deviation above the average
- **Large scans**: `Scan` reads LAS and LAZ files in pieces, on all cores. `ScanRaster` makes a terrain model, a surface model or a statistic of the heights per cell, also above ground. `ScanCleaning` writes a new LAZ file without stray points, with the ground class, fewer classes, fewer points or new colors. Both give their memory before they run
- **Spatial indexing**: `Octree` with radius queries, a configurable leaf size and subdivision capped at depth 20
- **Geostatistics**: empirical variograms, spherical, exponential and gaussian models with a weighted least squares fit for each (`VariogramModel::fit_spherical`, `fit_exponential`, `fit_gaussian`), ordinary kriging onto a grid. See [Variogram models](#variogram-models)
- **Feature statistics**: `nubis-statistics` fits ordinary least squares and geographically weighted regression (GWR), and computes Moran's I, local Moran's I (LISA) and Getis-Ord Gi* over a table of features. See [Feature statistics](#feature-statistics)

## Usage

```rust
use nubis_core::{
    Octree, estimate_normals, ground_filter_simple, idw_interpolation, read_las_with_records,
    statistical_outlier_removal, write_laz,
};

// Read a LAS or LAZ file with everything needed to write it back
let file = std::io::BufReader::new(std::fs::File::open("scan.laz").unwrap());
let mut cloud = read_las_with_records(file).unwrap();

// Ground filtering: cell size, height threshold
ground_filter_simple(&mut cloud, 2.0, 0.5);

// IDW interpolation to grid: cell size, power, search radius, min points
let grid = idw_interpolation(&cloud, 1.0, 2.0, 10.0, 3).unwrap();

// Normals from the 10 nearest neighbours
let normals = estimate_normals(&cloud, 10);

// Outlier removal: 20 neighbours, 2 standard deviations
let cleaned = statistical_outlier_removal(&cloud, 20, 2.0);

// Octree with up to 64 points per leaf, indices within 5 units of the first point
let tree = Octree::build(cloud.points(), 64);
let nearby = tree.query_radius(cloud.points(), &cloud.points()[0], 5.0);

// Write LAZ with the point format, records, scale, offset and CRS of the input
let mut out = std::fs::File::create("clean.laz").unwrap();
write_laz(&cleaned, &mut out).unwrap();
```

## CLI

`cargo install --path crates/nubis-cli` builds the `nubis` binary. Tagged releases
attach it for Linux and macOS on x86_64 and aarch64.

`nubis` reads LAS and LAZ and writes LAZ when the output name ends in `.laz`, LAS otherwise.
The output has the point format, point records, scale, offset and CRS of the input. Its version
is that of the input, but at least 1.2, and 1.4 when the CRS is WKT or a point has a return
number above 5. Gridded output is an
Esri ASCII grid (`.asc`) with values on the grid nodes (`xllcenter`/`yllcenter`) and
`-9999` as nodata.

```sh
# summary: header, bounds, z statistics, classification counts
nubis info --input scan.las

# ground classification, single-pass minimum-Z per cell
nubis ground-classify --input scan.las --output ground.las --cell-size 2.0 --threshold 0.5

# ground classification, progressive morphological filter
nubis pmf --input scan.las --output ground.las --cell-size 1.0 --max-window-size 33.0 \
  --slope 0.15 --initial-distance 0.5 --max-distance 3.0

# decimation, voxel (default) or random
nubis thin --input scan.las --output thin.las --voxel-size 1.0
nubis thin --input scan.las --output thin.las --method random --fraction 0.25

# keep only chosen classes, repeat --keep for several
nubis filter-class --input scan.las --output ground.las --keep ground
nubis filter-class --input scan.las --output surfaces.las --keep ground --keep building

# statistical outlier removal
nubis outlier-removal --input scan.las --output clean.las --neighbours 20 --std-multiplier 2.0

# gridding, idw (default) or ordinary kriging with a fitted variogram, spherical by default
nubis interpolate-to-grid --input ground.las --output dem.asc --cell-size 1.0 --search-radius 10.0
nubis interpolate-to-grid --input ground.las --output dem.asc --method kriging --search-radius 10.0
nubis interpolate-to-grid --input ground.las --output dem.asc --method kriging --search-radius 10.0 \
  --variogram-model exponential

# empirical variogram and fitted model, --max-lag defaults to half the cloud diagonal
nubis variogram --input scan.laz --bins 10 --max-lag 25.0 --model gaussian

# synthetic terrain to try the commands on
nubis demo --output demo.las --count 1000
```

Kriging needs `--search-radius` above 0. It also sets the maximum lag used to fit the variogram.
Every command prints a short summary and exits non-zero with a message on stderr on failure.

A bare-earth DEM is four steps, clean then classify then select then grid:

```sh
nubis outlier-removal --input scan.las --output clean.las
nubis ground-classify --input clean.las --output classified.las --cell-size 3.0 --threshold 0.5
nubis filter-class --input classified.las --output bare.las --keep ground
nubis interpolate-to-grid --input bare.las --output dem.asc --cell-size 2.0 --search-radius 4.0
```

Limits worth knowing:

- `--keep` takes a name only for the 13 classes `Classification` has variants for. Any other
  code is selected by its bare number, 0 to 255, and round trips through read and write with
  its value intact. Point formats 0 to 5 store codes up to 31.
- A cloud with no source file, `nubis demo` for example, uses a 0.001 scale, so a cloud spanning
  more than about 4295 km on any axis is rejected rather than written with saturated coordinates.
- Point formats 4, 5, 9 and 10 can be read, for `info` or gridding, but a command that writes
  LAS or LAZ refuses them, since the waveform packets are not copied.
- Variable length records other than the CRS and the extra bytes descriptions are not copied.
- `write_las` and `write_laz` build the whole file in memory.

## Variogram models

With `h` the distance, `a` the range, `n` the nugget and `s` the sill, for `h` above 0:

- spherical: `n + s * (1.5 h/a - 0.5 (h/a)^3)`, and `n + s` from `a` on
- exponential: `n + s * (1 - exp(-3 h/a))`
- gaussian: `n + s * (1 - exp(-3 (h/a)^2))`

The range is the practical range, in the fits, in `VariogramModel` and in `ordinary_kriging`: the
distance where the exponential and gaussian models have risen 95% of the sill. gstat takes the
distance parameter instead, which is `a / 3` for exponential and `a / sqrt(3)` for gaussian. The
sill is the partial sill, without the nugget.

A fit minimizes the squared error weighted by pairs over squared lag, gstat's `fit.method = 7`,
with a nugget and sill of 0 or more. The range is searched from the shortest lag to 10 times the
longest. A range beyond the longest lag means the semivariance never levels off in the data.

## Feature statistics

`nubis_statistics::run` takes one request and a limit on the number of features. The types
read and write JSON, and `nubis-statistics-wasm` exports the same function to JavaScript as
`runStatistics(requestJson)`, with a limit of 5,000 features for `gwr` and 20,000 for the rest.

```json
{
  "method": "ols",
  "locations": { "coordinates": [[-82.28, 31.75], null], "distance": "great_circle" },
  "neighbours": { "nearest": 8 },
  "dependent": { "name": "PctBach", "numbers": [8.2, 6.4] },
  "explanatory": [
    { "name": "PctPov", "numbers": [19.9, null] },
    { "name": "zone", "categories": ["north", "south"] }
  ]
}
```

- `method` is `ols`, `gwr`, `morans_i`, `local_morans_i` or `getis_ord_gi_star`. The last three take
  one `value` column in place of `dependent` and `explanatory`.
- `distance` is `great_circle` for longitude and latitude, or `planar`. `neighbours` is
  `{"nearest": count}` or `{"within": distance}`, in meters for `great_circle`.
- `gwr` takes the fields of `ols` and three more: `kernel` is `bisquare` or `gaussian`,
  `bandwidth_kind` is `adaptive` (a count of features) or `fixed` (a distance), and `bandwidth`
  is `{"search": "aicc"}`, `{"search": "cross_validation"}` or `{"given": 90}`. It needs at
  least 43 features plus 2 per explanatory column.
- The cargo feature `parallel` runs `gwr` on every core with rayon, with the same results.
- The response has `columns`, each with one value or null per input feature, and `report`.
  A feature with a missing location or value is left out and has null in every column.
- `local_moran_class` and `gi_star_significant_z` have a value only where the feature is
  significant at 0.05 after the Benjamini-Hochberg correction.
- `gwr_significant_<name>` has the local coefficient only where its t is at or above
  `critical_t`, the 0.05 level corrected for multiple tests by da Silva and Fotheringham 2016.

## License

AGPL-3.0-or-later, see [LICENSE](LICENSE).

Copyright (C) 2026 Grok Image Compression Inc.
