use std::collections::HashSet;

use nalgebra::{Cholesky, DMatrix, DVector, SymmetricEigen};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use statrs::distribution::{ContinuousCDF, StudentsT};

use crate::autocorrelation::MoranTest;
use crate::bandwidth::{
    BandwidthCriterion, BandwidthKind, BandwidthLimits, BandwidthSearch, golden_section_search,
};
use crate::design::{CategoryReference, Design, ExplanatoryColumns};
use crate::error::Error;
use crate::neighbours::{DistanceKind, NeighbourRule, Neighbours, squared_distance};
use crate::table::{Column, CompleteRows, FeatureLocations};
use crate::{Report, ResultColumn, StatisticsResponse};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KernelShape {
    Bisquare,
    Gaussian,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BandwidthChoice {
    Search(BandwidthCriterion),
    Given(f64),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GwrRequest {
    pub locations: FeatureLocations,
    pub neighbours: NeighbourRule,
    pub dependent: Column,
    pub explanatory: Vec<Column>,
    pub kernel: KernelShape,
    pub bandwidth_kind: BandwidthKind,
    pub bandwidth: BandwidthChoice,
}

#[derive(Debug, Clone, Serialize)]
pub struct GwrVariable {
    pub name: String,
    pub minimum_coefficient: f64,
    pub median_coefficient: f64,
    pub maximum_coefficient: f64,
    pub significant_count: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct GwrReport {
    pub dependent: String,
    pub feature_count: usize,
    pub left_out_count: usize,
    pub kernel: KernelShape,
    pub bandwidth_kind: BandwidthKind,
    pub bandwidth: f64,
    pub bandwidth_search: Option<BandwidthSearch>,
    pub variables: Vec<GwrVariable>,
    pub category_references: Vec<CategoryReference>,
    pub r_squared: f64,
    pub residual_sum_of_squares: f64,
    pub residual_standard_deviation: f64,
    pub hat_matrix_trace: f64,
    pub hat_matrix_square_sum: f64,
    pub aicc: f64,
    pub cross_validation: Option<f64>,
    pub corrected_alpha: f64,
    pub critical_t: f64,
    pub high_condition_number_count: usize,
    pub high_vif_count: usize,
    pub residual_moran: MoranTest,
}

#[derive(Clone, Copy)]
struct WeightedRow {
    row: usize,
    weight: f64,
}

struct ProductTable {
    column_count: usize,
    width: usize,
    products: Vec<f64>,
}

struct WeightedSums {
    design: DMatrix<f64>,
    dependent: DVector<f64>,
}

impl ProductTable {
    fn new(design: &DMatrix<f64>, dependent: &DVector<f64>) -> Self {
        let column_count = design.ncols();
        let width = column_count * (column_count + 3) / 2;
        let mut products = Vec::with_capacity(design.nrows() * width);
        for (row, value) in design.row_iter().zip(dependent) {
            for one in 0..column_count {
                products.extend((one..column_count).map(|other| row[one] * row[other]));
            }
            products.extend(row.iter().map(|column| column * value));
        }
        Self {
            column_count,
            width,
            products,
        }
    }

    fn row(&self, row: usize) -> &[f64] {
        &self.products[row * self.width..(row + 1) * self.width]
    }

    fn weighted_sums(&self, weighted_rows: &[WeightedRow]) -> WeightedSums {
        let mut sums = vec![0.0; self.width];
        // four rows per pass take less time than one
        let (blocks, rest) = weighted_rows.as_chunks::<4>();
        for block in blocks {
            let [first, second, third, fourth] = block.map(|weighted| weighted.weight);
            let products = block.map(|weighted| self.row(weighted.row));
            for ((((sum, one), two), three), four) in sums
                .iter_mut()
                .zip(products[0])
                .zip(products[1])
                .zip(products[2])
                .zip(products[3])
            {
                *sum += first * one + second * two + third * three + fourth * four;
            }
        }
        for weighted in rest {
            for (sum, product) in sums.iter_mut().zip(self.row(weighted.row)) {
                *sum += weighted.weight * product;
            }
        }
        let dependent_start = self.width - self.column_count;
        let mut design = DMatrix::zeros(self.column_count, self.column_count);
        let mut next = 0;
        for one in 0..self.column_count {
            for other in one..self.column_count {
                design[(one, other)] = sums[next];
                design[(other, one)] = sums[next];
                next += 1;
            }
        }
        WeightedSums {
            design,
            dependent: DVector::from_column_slice(&sums[dependent_start..]),
        }
    }
}

struct FittedPoint {
    residual: f64,
    leverage: f64,
}

struct LocalFit {
    point: FittedPoint,
    coefficients: DVector<f64>,
    inverse: DMatrix<f64>,
    sums: WeightedSums,
}

struct LocalDiagnostics {
    fit: LocalFit,
    covariance: DMatrix<f64>,
    squared_leverage: f64,
    condition_number: f64,
    inflation_factors: Vec<f64>,
}

struct ModelTotals {
    residual_sum_of_squares: f64,
    hat_matrix_trace: f64,
    aicc: f64,
    cross_validation: Option<f64>,
}

impl ModelTotals {
    fn of<'a>(points: impl ExactSizeIterator<Item = &'a FittedPoint>) -> Result<Self, Error> {
        let n = points.len() as f64;
        let mut residual_sum_of_squares = 0.0;
        let mut hat_matrix_trace = 0.0;
        let mut left_out_square_sum = Some(0.0);
        for point in points {
            residual_sum_of_squares += point.residual.powi(2);
            hat_matrix_trace += point.leverage;
            let unexplained = 1.0 - point.leverage;
            // a feature with leverage 1 cannot be predicted from the others
            left_out_square_sum = left_out_square_sum
                .filter(|_| unexplained > 1e-10)
                .map(|sum| sum + (point.residual / unexplained).powi(2));
        }
        if hat_matrix_trace >= n - 2.0 {
            return Err(Error::TooFewDegreesOfFreedom);
        }
        Ok(Self {
            residual_sum_of_squares,
            hat_matrix_trace,
            aicc: n * ((std::f64::consts::TAU * residual_sum_of_squares / n).ln() + 1.0)
                + 2.0 * n * (hat_matrix_trace + 1.0) / (n - hat_matrix_trace - 2.0),
            cross_validation: left_out_square_sum.map(|sum| sum / n),
        })
    }
}

#[cfg(feature = "parallel")]
fn map_features<T: Send>(feature_count: usize, map: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    (0..feature_count).into_par_iter().map(map).collect()
}

#[cfg(not(feature = "parallel"))]
fn map_features<T>(feature_count: usize, map: impl Fn(usize) -> T) -> Vec<T> {
    (0..feature_count).map(map).collect()
}

#[cfg(feature = "parallel")]
fn try_map_features<T: Send>(
    feature_count: usize,
    map: impl Fn(usize) -> Result<T, Error> + Sync + Send,
) -> Result<Vec<T>, Error> {
    // rayon returns any one of several errors when it collects results itself
    map_features(feature_count, map).into_iter().collect()
}

#[cfg(not(feature = "parallel"))]
fn try_map_features<T>(
    feature_count: usize,
    map: impl Fn(usize) -> Result<T, Error>,
) -> Result<Vec<T>, Error> {
    (0..feature_count).map(map).collect()
}

fn nth_smallest(values: &[f64], count: usize) -> f64 {
    let mut values = values.to_vec();
    *values.select_nth_unstable_by(count - 1, f64::total_cmp).1
}

struct LocalModel<'a> {
    rows: &'a CompleteRows,
    positions: Vec<[f64; 3]>,
    distance: DistanceKind,
    kernel: KernelShape,
    bandwidth_kind: BandwidthKind,
    design: &'a DMatrix<f64>,
    dependent: &'a DVector<f64>,
    products: ProductTable,
}

impl LocalModel<'_> {
    fn squared_distances(&self, feature: usize) -> Vec<f64> {
        self.positions
            .iter()
            .map(|position| squared_distance(&self.positions[feature], position))
            .collect()
    }

    fn weighted_rows(&self, feature: usize, bandwidth: f64) -> Vec<WeightedRow> {
        let squared_distances = self.squared_distances(feature);
        let bandwidth = match self.bandwidth_kind {
            BandwidthKind::Fixed => bandwidth,
            BandwidthKind::Adaptive => {
                let farthest = nth_smallest(&squared_distances, bandwidth as usize).sqrt();
                // mgwr has this factor, which gives the farthest feature a weight above 0
                self.distance.from_straight_line(farthest) * 1.0000001
            }
        };
        if bandwidth == 0.0 {
            return Vec::new();
        }
        let bandwidths_in_reach = match self.kernel {
            KernelShape::Bisquare => 1.0,
            // gaussian weights past this distance are below 1e-17, too small to change a sum
            KernelShape::Gaussian => 9.0,
        };
        let squared_reach = self
            .distance
            .straight_line(bandwidths_in_reach * bandwidth)
            .powi(2);
        let squared_ratio =
            |squared: f64| (self.distance.from_straight_line(squared.sqrt()) / bandwidth).powi(2);
        squared_distances
            .into_iter()
            .enumerate()
            .filter(|(_, squared)| *squared <= squared_reach)
            .map(|(row, squared)| WeightedRow {
                row,
                weight: match self.kernel {
                    KernelShape::Bisquare => (1.0 - squared_ratio(squared)).powi(2),
                    KernelShape::Gaussian => (-0.5 * squared_ratio(squared)).exp(),
                },
            })
            .collect()
    }

    fn local_fit(&self, feature: usize, weighted_rows: &[WeightedRow]) -> Result<LocalFit, Error> {
        let sums = self.products.weighted_sums(weighted_rows);
        let inverse = Cholesky::new(sums.design.clone())
            .map(|factor| factor.inverse())
            .filter(|inverse| sums.design.one_norm() * inverse.one_norm() <= 1e12)
            .ok_or_else(|| Error::SingularLocalFit {
                feature: self.rows.feature_number(feature),
            })?;
        let row = self.design.row(feature);
        let coefficients = &inverse * &sums.dependent;
        Ok(LocalFit {
            point: FittedPoint {
                residual: self.dependent[feature] - (row * &coefficients)[0],
                // the weight of a feature in its own fit is 1
                leverage: (row * &inverse * row.transpose())[0],
            },
            coefficients,
            inverse,
            sums,
        })
    }

    fn local_diagnostics(&self, feature: usize, bandwidth: f64) -> Result<LocalDiagnostics, Error> {
        let weighted_rows = self.weighted_rows(feature, bandwidth);
        let fit = self.local_fit(feature, &weighted_rows)?;
        let squared_weights: Vec<WeightedRow> = weighted_rows
            .iter()
            .map(|weighted| WeightedRow {
                weight: weighted.weight.powi(2),
                ..*weighted
            })
            .collect();
        let squared_sums = self.products.weighted_sums(&squared_weights).design;
        let covariance = &fit.inverse * &squared_sums * &fit.inverse;
        let row = self.design.row(feature);

        let lengths = squared_sums.diagonal().map(f64::sqrt);
        let eigenvalues =
            SymmetricEigen::new(squared_sums.component_div(&(&lengths * lengths.transpose())))
                .eigenvalues;
        // rounding moves an eigenvalue of 0 by up to 1e-15 of the largest one
        let smallest = eigenvalues.min().max(1e-15 * eigenvalues.max());
        let sums = &fit.sums.design;
        let inflation_factors = (1..self.design.ncols())
            .map(|column| {
                let centred_square_sum =
                    sums[(column, column)] - sums[(0, column)].powi(2) / sums[(0, 0)];
                centred_square_sum * fit.inverse[(column, column)]
            })
            .collect();
        Ok(LocalDiagnostics {
            squared_leverage: (row * &covariance * row.transpose())[0],
            covariance,
            condition_number: (eigenvalues.max() / smallest).sqrt(),
            inflation_factors,
            fit,
        })
    }

    fn criterion_value(&self, bandwidth: f64, criterion: BandwidthCriterion) -> Result<f64, Error> {
        let points = try_map_features(self.positions.len(), |feature| {
            let weighted_rows = self.weighted_rows(feature, bandwidth);
            Ok(self.local_fit(feature, &weighted_rows)?.point)
        })?;
        let totals = ModelTotals::of(points.iter())?;
        match criterion {
            BandwidthCriterion::Aicc => Ok(totals.aicc),
            // the logarithm makes the search tolerance the same for any unit of the dependent column
            BandwidthCriterion::CrossValidation => totals
                .cross_validation
                .map(|value| points.len() as f64 * value.ln())
                .ok_or(Error::TooFewDegreesOfFreedom),
        }
    }

    fn bandwidth_limits(&self) -> BandwidthLimits {
        let feature_count = self.positions.len();
        let column_count = self.design.ncols();
        if self.bandwidth_kind == BandwidthKind::Adaptive {
            return BandwidthLimits {
                lower: smallest_adaptive_bandwidth(column_count) as f64,
                upper: feature_count as f64,
            };
        }
        let mut lower = 0.0_f64;
        let mut largest = 0.0_f64;
        for (reach, farthest) in map_features(feature_count, |feature| {
            let squared_distances = self.squared_distances(feature);
            let reach = nth_smallest(&squared_distances, 2 * column_count);
            (reach, squared_distances.into_iter().fold(0.0, f64::max))
        }) {
            lower = lower.max(reach);
            largest = largest.max(farthest);
        }
        BandwidthLimits {
            lower: self.distance.from_straight_line(lower.sqrt()),
            upper: 2.0 * self.distance.from_straight_line(largest.sqrt()),
        }
    }

    fn check_given_bandwidth(&self, bandwidth: f64) -> Result<(), Error> {
        let features = self.positions.len();
        match self.bandwidth_kind {
            BandwidthKind::Fixed if !(bandwidth.is_finite() && bandwidth > 0.0) => {
                Err(Error::NoBandwidthDistance)
            }
            BandwidthKind::Adaptive
                if bandwidth.fract() != 0.0 || !(1.0..=features as f64).contains(&bandwidth) =>
            {
                Err(Error::BandwidthNotACount { features })
            }
            _ => Ok(()),
        }
    }

    fn local_r_squared(&self, feature: usize, bandwidth: f64, residuals: &[f64]) -> Option<f64> {
        let weighted_rows = self.weighted_rows(feature, bandwidth);
        let dependent = self.dependent.as_slice();
        let weighted_sum = |value: &dyn Fn(usize) -> f64| -> f64 {
            weighted_rows
                .iter()
                .map(|weighted| weighted.weight * value(weighted.row))
                .sum()
        };
        let mean = weighted_sum(&|row| dependent[row]) / weighted_sum(&|_| 1.0);
        let total = weighted_sum(&|row| (dependent[row] - mean).powi(2));
        // where every feature in reach has one value, rounding leaves a small sum in place of 0
        let is_varied = total > 1e-24 * weighted_sum(&|row| dependent[row].powi(2));
        is_varied.then(|| 1.0 - weighted_sum(&|row| residuals[row].powi(2)) / total)
    }
}

fn smallest_adaptive_bandwidth(column_count: usize) -> usize {
    // mgwr has this lower limit
    40 + 2 * column_count
}

fn result_column_name(prefix: &str, variable: &str) -> String {
    const LONGEST_COLUMN_NAME: usize = 63;
    format!("gwr_{prefix}_{variable}")
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() {
                character
            } else {
                '_'
            }
        })
        .take(LONGEST_COLUMN_NAME)
        .collect()
}

fn median(values: &[f64]) -> f64 {
    let upper = nth_smallest(values, values.len() / 2 + 1);
    let lower = nth_smallest(values, values.len().div_ceil(2));
    (lower + upper) / 2.0
}

pub fn fit(request: &GwrRequest, feature_limit: usize) -> Result<StatisticsResponse, Error> {
    let columns: Vec<&Column> = std::iter::once(&request.dependent)
        .chain(&request.explanatory)
        .collect();
    let rows = CompleteRows::find(&request.locations, &columns, feature_limit)?;
    rows.require(1)?;
    let dependent = DVector::from_vec(rows.numbers(&request.dependent)?);
    let explanatory = ExplanatoryColumns::expand(&request.explanatory, &rows)?;
    let column_count = explanatory.named.len() + 1;
    rows.require(smallest_adaptive_bandwidth(column_count) + 1)?;
    let design = Design::factor(explanatory, rows.len())?;
    let mut result_names = HashSet::new();
    if let Some(column) = design
        .names
        .iter()
        // columns with the longest prefix are the first to be cut to one name
        .map(|name| result_column_name("standard_error", name))
        .find(|column| !result_names.insert(column.clone()))
    {
        return Err(Error::DuplicateResultColumn { column });
    }
    let neighbours = Neighbours::find(
        &rows.coordinates,
        request.locations.distance,
        request.neighbours,
    )?;

    let model = LocalModel {
        positions: rows
            .coordinates
            .iter()
            .map(|coordinate| request.locations.distance.position(*coordinate))
            .collect(),
        rows: &rows,
        distance: request.locations.distance,
        kernel: request.kernel,
        bandwidth_kind: request.bandwidth_kind,
        products: ProductTable::new(&design.scaled, &dependent),
        design: &design.scaled,
        dependent: &dependent,
    };
    let (bandwidth, bandwidth_search) = match request.bandwidth {
        BandwidthChoice::Given(bandwidth) => {
            model.check_given_bandwidth(bandwidth)?;
            (bandwidth, None)
        }
        BandwidthChoice::Search(criterion) => {
            let found = golden_section_search(
                &model.bandwidth_limits(),
                request.bandwidth_kind,
                criterion,
                |bandwidth| model.criterion_value(bandwidth, criterion).ok(),
            )?;
            (found.bandwidth, Some(found.search))
        }
    };

    let locals = try_map_features(rows.len(), |feature| {
        model.local_diagnostics(feature, bandwidth)
    })?;
    let totals = ModelTotals::of(locals.iter().map(|local| &local.fit.point))?;
    // rounding leaves a small sum in place of 0
    if totals.residual_sum_of_squares < 1e-24 * dependent.norm_squared() {
        return Err(Error::ExactFit {
            column: request.dependent.name.clone(),
        });
    }
    let n = rows.len() as f64;
    let hat_matrix_square_sum: f64 = locals.iter().map(|local| local.squared_leverage).sum();
    let residual_variance = totals.residual_sum_of_squares
        / (n - 2.0 * totals.hat_matrix_trace + hat_matrix_square_sum);
    // da Silva and Fotheringham 2016 divide the level by the number of independent tests
    let corrected_alpha =
        0.05 * column_count as f64 / (2.0 * totals.hat_matrix_trace - hat_matrix_square_sum);
    let critical_t = StudentsT::new(0.0, 1.0, n - 1.0)
        .unwrap()
        .inverse_cdf(1.0 - corrected_alpha / 2.0);

    let residuals: Vec<f64> = locals
        .iter()
        .map(|local| local.fit.point.residual)
        .collect();
    let mut result_columns = Vec::new();
    let mut add_column = |name: &str, values: Vec<Option<f64>>| {
        result_columns.push(ResultColumn::numbers(name, rows.to_all_rows(values)));
    };
    let mut variables = Vec::with_capacity(column_count);
    for (index, name) in design.names.iter().enumerate() {
        let coefficients: Vec<f64> = locals
            .iter()
            .map(|local| local.fit.coefficients[index] / design.lengths[index])
            .collect();
        let standard_errors: Vec<f64> = locals
            .iter()
            .map(|local| {
                (residual_variance * local.covariance[(index, index)]).sqrt()
                    / design.lengths[index]
            })
            .collect();
        let t_values: Vec<f64> = coefficients
            .iter()
            .zip(&standard_errors)
            .map(|(coefficient, standard_error)| coefficient / standard_error)
            .collect();
        let significant: Vec<Option<f64>> = coefficients
            .iter()
            .zip(&t_values)
            .map(|(coefficient, t)| (t.abs() >= critical_t).then_some(*coefficient))
            .collect();
        variables.push(GwrVariable {
            name: name.clone(),
            minimum_coefficient: coefficients.iter().copied().fold(f64::INFINITY, f64::min),
            median_coefficient: median(&coefficients),
            maximum_coefficient: coefficients
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max),
            significant_count: significant.iter().flatten().count(),
        });
        let all = |values: Vec<f64>| values.into_iter().map(Some).collect();
        add_column(&result_column_name("coefficient", name), all(coefficients));
        add_column(
            &result_column_name("standard_error", name),
            all(standard_errors),
        );
        add_column(&result_column_name("t", name), all(t_values));
        add_column(&result_column_name("significant", name), significant);
        if index > 0 {
            add_column(
                &result_column_name("vif", name),
                locals
                    .iter()
                    .map(|local| Some(local.inflation_factors[index - 1]))
                    .collect(),
            );
        }
    }
    add_column(
        "gwr_predicted",
        dependent
            .iter()
            .zip(&residuals)
            .map(|(value, residual)| Some(value - residual))
            .collect(),
    );
    add_column(
        "gwr_residual",
        residuals.iter().copied().map(Some).collect(),
    );
    add_column(
        "gwr_standardized_residual",
        locals
            .iter()
            .map(|local| {
                let unexplained = 1.0 - local.fit.point.leverage;
                // the only feature of a category has a residual of 0 and no spread to divide by
                (unexplained > 1e-10)
                    .then(|| local.fit.point.residual / (residual_variance * unexplained).sqrt())
            })
            .collect(),
    );
    add_column(
        "gwr_local_r2",
        map_features(rows.len(), |feature| {
            model.local_r_squared(feature, bandwidth, &residuals)
        }),
    );
    add_column(
        "gwr_condition_number",
        locals
            .iter()
            .map(|local| Some(local.condition_number))
            .collect(),
    );
    let residual_mean = residuals.iter().sum::<f64>() / n;
    let deviations: Vec<f64> = residuals
        .iter()
        .map(|residual| residual - residual_mean)
        .collect();
    let total_sum_of_squares = dependent.add_scalar(-dependent.mean()).norm_squared();
    Ok(StatisticsResponse {
        report: Report::Gwr(GwrReport {
            dependent: request.dependent.name.clone(),
            feature_count: rows.len(),
            left_out_count: rows.left_out_count(),
            kernel: request.kernel,
            bandwidth_kind: request.bandwidth_kind,
            bandwidth,
            bandwidth_search,
            variables,
            category_references: design.category_references,
            r_squared: 1.0 - totals.residual_sum_of_squares / total_sum_of_squares,
            residual_sum_of_squares: totals.residual_sum_of_squares,
            residual_standard_deviation: residual_variance.sqrt(),
            hat_matrix_trace: totals.hat_matrix_trace,
            hat_matrix_square_sum,
            aicc: totals.aicc,
            cross_validation: totals.cross_validation,
            corrected_alpha,
            critical_t,
            high_condition_number_count: locals
                .iter()
                .filter(|local| local.condition_number > 30.0)
                .count(),
            high_vif_count: locals
                .iter()
                .filter(|local| local.inflation_factors.iter().any(|factor| *factor > 7.5))
                .count(),
            residual_moran: MoranTest::under_randomization(
                &deviations,
                &neighbours,
                "the residuals",
            )?,
        }),
        columns: result_columns,
    })
}
