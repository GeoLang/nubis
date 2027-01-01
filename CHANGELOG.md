# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added

- 2027-01-01: `Surface::compute_rows` of `nubis-surfaces` computes some of the rows and `Surface::checks` the leave-one-out
  errors and the variogram, so that several workers can share a surface. In `nubis-surfaces-wasm`, `planSurface` with
  `computeRows` and `checks` replaces `computeSurface`.
- 2026-12-31: `spline_with_tension` gives the same result on every platform with more than 600 points. Rounding
  decided which far points it used, so the values far from all points could differ.
- 2026-12-31: `nubis-surfaces` makes a grid from measured points by kriging, the variance of kriging, inverse distance or
  the spline, with leave-one-out errors and the variogram. The code was in tiletopia. `nubis-surfaces-wasm` is the same
  for the browser. `spline_with_tension` runs on rayon, so it works where there are no threads.
- 2026-12-30: `ScanCleaning::write` and `Scan::write_as_one_laz` take a CRS as WKT, which replaces the one of
  the source files.
- 2026-12-30: `Scan::write_as_one_laz` joins the files of a scan into one LAZ file, all points or those
  inside or outside an `Outline` of polygons with holes. Point formats, scales and extra attributes that
  differ are brought together, and overlap points of the old formats get the overlap flag.
- 2026-12-28: `Scan`, `ScanRaster` and `ScanCleaning` read LAS and LAZ scans in pieces: terrain and
  surface models, height statistics per cell, stray points, ground class, thinning and colors.
  `thin_voxel` keeps the order of the points. `statistical_outlier_removal` searches a tree.
- 2026-12-27: `spline_with_tension` lays a regularized spline with tension through scattered
  points onto a `GridWindow`, the method of GRASS's v.surf.rst. `SplineSettings::new` takes the
  tension and the smoothing.
- 2026-12-23: nubis reads LAZ and point formats 6 to 10, and writes LAZ when the output name
  ends in `.laz`. `write_laz` does the same from the library.
- 2026-12-23: `VariogramModel::fit_exponential` and `fit_gaussian`, `--model` on
  `nubis variogram` and `--variogram-model` on `nubis interpolate-to-grid`.
- 2026-12-22: `nubis-statistics` has a `parallel` feature that fits geographically weighted
  regression on every core with rayon. The results are the same bit for bit.
- 2026-12-22: `nubis-statistics` fits geographically weighted regression with the method
  `gwr`: bisquare and gaussian kernels, adaptive and fixed bandwidths, a bandwidth search by
  AICc or cross validation, and local coefficients, standard errors, R², condition numbers
  and variance inflation factors.
- 2026-12-22: `nubis-statistics` fits ordinary least squares with its diagnostics and
  computes Moran's I, local Moran's I (LISA) and Getis-Ord Gi* over a table of features,
  and `nubis-statistics-wasm` exports it to JavaScript. `getis_ord_gi_star` is removed from
  `nubis-core`, it used the height of a point cloud as the value and nothing called it.

### Fixed

- 2026-12-30: a LAS or LAZ file with an extended record that goes past the end of the file is refused.
  A small file could take all memory before.
- 2026-12-23: a CRS in an extended record of a LAS 1.4 file is kept.
- 2026-12-23: points with no source file are written as return 1 of 1. The byte said 1 of 2.
- 2026-12-23: a `nearest` count that gives over 20 million pairs is refused before the
  search, which could take minutes.
- 2026-12-17: every `nubis` command that writes a LAS file rounded longitude and latitude
  to 0.001 degrees, about 111 m, and dropped the CRS of any input. The output has the
  scale, offset and CRS records of the input. `LasEncoding` and `write_las_encoded` do the
  same from the library.
- 2026-12-17: `ground_filter_pmf` and `nubis pmf` leave cars, shrubs and other low
  objects out of the ground. A point was compared with the threshold of the largest
  window only, so with the default settings everything under 2.9 m tall came out as
  ground. A point is now ground only if it is within the threshold of every window.

### Removed

- 2026-12-30: `ground_filter_simple` and `nubis ground-classify`, `nubis pmf` classifies ground.
  `thin_random` and the options `--method` and `--fraction` of `nubis thin`, which thins by voxel.
  `estimate_normals` and `Octree`, which nothing called.
- 2026-12-23: `PointCloud::push`, which nothing called.
- 2026-12-17: `morans_i`. Its z-score was close to 0 for any input, so clustered data never
  came out as significant.

### Changed

- 2026-12-23: a rewritten LAS file keeps its point format and whole point records: GPS time,
  RGB, return numbers, flags and extra bytes. It was written as format 0 with none of them.
  `read_las_with_records` replaces `LasEncoding` and `write_las_encoded`.
- 2026-12-23: `fit_spherical` is a weighted least squares fit, so its parameters and kriged
  grids differ from before.
- 2026-12-23: `read_las` takes the reader by value, and `LasHeader` is the header type of the
  `las` crate.
- 2026-12-23: `nubis-core` and `nubis-cli` need Rust 1.88.
- 2026-11-04: CI and the release workflow call the reusable workflows in
  `GeoLang/.github`. The `nubis-<target>.tar.gz` archives are unchanged.
- 2026-09-16: docs match the code. `thin_random` is described as the even index
  stride it is, in both files: it draws no random numbers, and the docs page no
  longer calls it random sampling. The README's LAS feature line separates
  reading point record formats 0 to 3 from writing, which only ever produces
  LAS 1.2 format 0. The docs page carries the CI badge instead of a hardcoded
  green one.
- 2026-08-21: ground filtering is documented as a single-pass minimum-Z
  threshold, not a progressive morphological filter.

### Added

- 2026-08-21: `ground_filter_pmf` and `PmfParams` add the progressive morphological
  filter (Zhang et al. 2003), with a `pmf` CLI subcommand.

- `idw_window` interpolates onto a caller-specified grid window (`GridWindow`) instead of
  the cloud bounds, with points binned at the search radius so tiled gridding stays fast.

- CLI works on real LAS files: `info`, `ground-classify`, `thin`, `filter-class`,
  `outlier-removal`, `interpolate-to-grid` (idw and kriging), `variogram`, `demo`.
  Grid output is an Esri ASCII grid.
- `filter-class` keeps only chosen classifications, so a classified cloud can be reduced
  to bare earth before gridding.

### Changed

- `Classification` gained an `Other(u8)` variant, so ASPRS codes the enum does not name
  (8, 12, 13-31) keep their value instead of folding to `Unknown`. The enum no longer casts
  with `as u8`, use `Classification::to_u8`.
- `idw_interpolation` averages the returns sharing a grid node instead of taking whichever
  the cloud lists first.
- `thin_voxel` returns its points in a fixed order, so repeated runs write identical files.
- Removed the unused `Variogram` type.

### Fixed

- `write_las` left the header size field at 0, which made every other LAS reader reject
  the output.
- `read_las` treated the whole classification byte as the class, so any point carrying a
  synthetic, key-point, or withheld flag was read as the wrong class.
- `thin_random` used an integer stride, so any fraction above a half kept the whole cloud.
- `write_las` silently saturated coordinates on clouds too large for the LAS scale, and now
  reports the extent it cannot represent.

## [0.1.0] - 2026-05-30

### Added

- Initial release.
