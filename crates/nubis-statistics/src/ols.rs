use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};
use statrs::distribution::{ChiSquared, ContinuousCDF, FisherSnedecor, StudentsT};

use crate::autocorrelation::MoranTest;
use crate::error::Error;
use crate::neighbours::{NeighbourRule, Neighbours};
use crate::table::{Column, ColumnValues, CompleteRows, FeatureLocations};
use crate::{Report, ResultColumn, ResultValues, StatisticsResponse};

const EXPLANATORY_LIMIT: usize = 10;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OlsRequest {
    pub locations: FeatureLocations,
    pub neighbours: NeighbourRule,
    pub dependent: Column,
    pub explanatory: Vec<Column>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OlsVariable {
    pub name: String,
    pub coefficient: f64,
    pub standard_error: f64,
    pub t: f64,
    pub p: f64,
    pub robust_standard_error: f64,
    pub robust_t: Option<f64>,
    pub robust_p: Option<f64>,
    pub vif: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CategoryReference {
    pub column: String,
    pub reference: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct OlsReport {
    pub dependent: String,
    pub feature_count: usize,
    pub left_out_count: usize,
    pub variables: Vec<OlsVariable>,
    pub category_references: Vec<CategoryReference>,
    pub r_squared: f64,
    pub adjusted_r_squared: f64,
    pub f: f64,
    pub f_p: f64,
    pub residual_sum_of_squares: f64,
    pub residual_standard_deviation: f64,
    pub aicc: f64,
    pub jarque_bera: f64,
    pub jarque_bera_p: f64,
    pub koenker: f64,
    pub koenker_p: f64,
    pub residual_moran: MoranTest,
}

struct ExplanatoryColumns {
    named: Vec<(String, Vec<f64>)>,
    references: Vec<CategoryReference>,
}

fn expand_explanatory(
    columns: &[Column],
    rows: &CompleteRows,
) -> Result<ExplanatoryColumns, Error> {
    let mut named = Vec::new();
    let mut references = Vec::new();
    for column in columns {
        match &column.values {
            ColumnValues::Numbers(_) => named.push((column.name.clone(), rows.numbers(column)?)),
            ColumnValues::Categories(values) => {
                let indicators = rows.indicators(&column.name, values)?;
                named.extend(indicators.columns);
                references.push(CategoryReference {
                    column: column.name.clone(),
                    reference: indicators.reference,
                });
            }
        }
    }
    match named.len() {
        0 => Err(Error::NoExplanatoryColumns),
        columns if columns > EXPLANATORY_LIMIT => Err(Error::TooManyColumns {
            columns,
            limit: EXPLANATORY_LIMIT,
        }),
        _ => Ok(ExplanatoryColumns { named, references }),
    }
}

fn centred_square_sum(values: &[f64]) -> f64 {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    values.iter().map(|value| (value - mean).powi(2)).sum()
}

struct KoenkerTest {
    statistic: f64,
    p: f64,
}

fn koenker_test(orthonormal: &DMatrix<f64>, squared_residuals: &DVector<f64>) -> KoenkerTest {
    let n = orthonormal.nrows() as f64;
    let total = centred_square_sum(squared_residuals.as_slice());
    if total <= 1e-24 * squared_residuals.norm_squared() {
        return KoenkerTest {
            statistic: 0.0,
            p: 1.0,
        };
    }
    let fitted = orthonormal * orthonormal.tr_mul(squared_residuals);
    let statistic = n * centred_square_sum(fitted.as_slice()) / total;
    let degrees = (orthonormal.ncols() - 1) as f64;
    KoenkerTest {
        statistic,
        p: ChiSquared::new(degrees).unwrap().sf(statistic),
    }
}

fn residual_moran(
    orthonormal: &DMatrix<f64>,
    residuals: &DVector<f64>,
    neighbours: &Neighbours,
) -> Result<MoranTest, Error> {
    let degrees = (orthonormal.nrows() - orthonormal.ncols()) as f64;
    let mut symmetric = orthonormal.clone();
    for (index, column) in orthonormal.column_iter().enumerate() {
        let means = DVector::from_vec(neighbours.neighbour_means(column.as_slice()));
        let received = DVector::from_vec(neighbours.received_sums(column.as_slice()));
        symmetric.set_column(index, &((means + received) / 2.0));
    }
    // Cliff and Ord 1981 have these moments for residuals, which the fit makes correlated
    let projected = orthonormal.tr_mul(&symmetric);
    let trace = projected.trace();
    let squared_trace = (&projected * &projected).trace();
    let expected = -trace / degrees;
    let variance = (neighbours.paired_weight_square_sum() + 2.0 * squared_trace
        - 4.0 * symmetric.norm_squared()
        - 2.0 * trace * trace / degrees)
        / (degrees * (degrees + 2.0));
    let neighbour_means = DVector::from_vec(neighbours.neighbour_means(residuals.as_slice()));
    let i = residuals.dot(&neighbour_means) / residuals.norm_squared();
    MoranTest::new(i, expected, variance, "the residuals")
}

pub fn fit(request: &OlsRequest, feature_limit: usize) -> Result<StatisticsResponse, Error> {
    let columns: Vec<&Column> = std::iter::once(&request.dependent)
        .chain(&request.explanatory)
        .collect();
    let rows = CompleteRows::find(&request.locations, &columns, feature_limit)?;
    rows.require(1)?;
    let dependent = DVector::from_vec(rows.numbers(&request.dependent)?);
    let explanatory = expand_explanatory(&request.explanatory, &rows)?;
    let row_count = rows.len();
    let column_count = explanatory.named.len() + 1;
    rows.require(column_count + 3)?;

    let mut names = vec!["intercept".to_string()];
    let mut design = DMatrix::from_element(row_count, column_count, 1.0);
    for (index, (name, values)) in explanatory.named.into_iter().enumerate() {
        names.push(name);
        design.set_column(index + 1, &DVector::from_vec(values));
    }
    let lengths: Vec<f64> = design.column_iter().map(|column| column.norm()).collect();
    let mut scaled = design.clone();
    for (mut column, length) in scaled.column_iter_mut().zip(&lengths) {
        column /= *length;
    }
    let factors = scaled.qr();
    let orthonormal = factors.q();
    let triangular = factors.r();
    // rounding leaves a small number here in place of 0
    if let Some(index) = (0..column_count).find(|index| triangular[(*index, *index)].abs() < 1e-10)
    {
        return Err(Error::DependentColumns {
            column: names[index].clone(),
        });
    }
    let mut inverse = triangular
        .solve_upper_triangular(&DMatrix::identity(column_count, column_count))
        .unwrap();
    for (mut row, length) in inverse.row_iter_mut().zip(&lengths) {
        row /= *length;
    }

    let coefficients = &inverse * orthonormal.tr_mul(&dependent);
    let predicted = &design * &coefficients;
    let residuals = &dependent - &predicted;
    let residual_sum_of_squares = residuals.norm_squared();
    // rounding leaves a small sum in place of 0
    if residual_sum_of_squares < 1e-24 * dependent.norm_squared() {
        return Err(Error::ExactFit {
            column: request.dependent.name.clone(),
        });
    }

    let n = row_count as f64;
    let p = column_count as f64;
    let degrees = n - p;
    let residual_variance = residual_sum_of_squares / degrees;
    let squared_residuals = residuals.map(|residual| residual * residual);
    let student = StudentsT::new(0.0, 1.0, degrees).unwrap();
    let two_sided = |t: f64| 2.0 * student.sf(t.abs());
    let coefficient_maps = &inverse * orthonormal.transpose();
    let variables = names
        .into_iter()
        .enumerate()
        .map(|(index, name)| {
            let coefficient = coefficients[index];
            let squared_map = coefficient_maps.row(index).map(|share| share * share);
            let inverse_diagonal = inverse.row(index).norm_squared();
            let standard_error = (residual_variance * inverse_diagonal).sqrt();
            let robust_standard_error =
                (n / degrees * squared_map.tr_dot(&squared_residuals)).sqrt();
            let t = coefficient / standard_error;
            // a group whose features all have one value has a robust error of 0
            let robust_t = (robust_standard_error > 1e-12 * standard_error)
                .then(|| coefficient / robust_standard_error);
            OlsVariable {
                name,
                coefficient,
                standard_error,
                t,
                p: two_sided(t),
                robust_standard_error,
                robust_t,
                robust_p: robust_t.map(two_sided),
                vif: (index > 0).then(|| {
                    inverse_diagonal * centred_square_sum(design.column(index).as_slice())
                }),
            }
        })
        .collect();

    let total_sum_of_squares = centred_square_sum(dependent.as_slice());
    let r_squared = 1.0 - residual_sum_of_squares / total_sum_of_squares;
    let f = (total_sum_of_squares - residual_sum_of_squares) / (p - 1.0) / residual_variance;
    let log_likelihood =
        -n / 2.0 * ((std::f64::consts::TAU * residual_sum_of_squares / n).ln() + 1.0);
    let mean_square = residual_sum_of_squares / n;
    let skewness =
        residuals.iter().map(|value| value.powi(3)).sum::<f64>() / n / mean_square.powf(1.5);
    let excess_kurtosis =
        residuals.iter().map(|value| value.powi(4)).sum::<f64>() / n / mean_square.powi(2) - 3.0;
    let jarque_bera = n / 6.0 * (skewness.powi(2) + excess_kurtosis.powi(2) / 4.0);
    let koenker = koenker_test(&orthonormal, &squared_residuals);
    let neighbours = Neighbours::find(
        &rows.coordinates,
        request.locations.distance,
        request.neighbours,
    )?;

    let standardized = residuals.iter().enumerate().map(|(row, residual)| {
        let unexplained = 1.0 - orthonormal.row(row).norm_squared();
        // the only feature of a category has a residual of 0 and no spread to divide by
        (unexplained > 1e-10).then(|| residual / (residual_variance * unexplained).sqrt())
    });
    Ok(StatisticsResponse {
        columns: vec![
            ResultColumn {
                name: "ols_predicted",
                values: ResultValues::Numbers(
                    rows.to_all_rows(predicted.iter().copied().map(Some)),
                ),
            },
            ResultColumn {
                name: "ols_residual",
                values: ResultValues::Numbers(
                    rows.to_all_rows(residuals.iter().copied().map(Some)),
                ),
            },
            ResultColumn {
                name: "ols_standardized_residual",
                values: ResultValues::Numbers(rows.to_all_rows(standardized)),
            },
        ],
        report: Report::Ols(OlsReport {
            dependent: request.dependent.name.clone(),
            feature_count: row_count,
            left_out_count: rows.left_out_count(),
            variables,
            category_references: explanatory.references,
            r_squared,
            adjusted_r_squared: 1.0 - (1.0 - r_squared) * (n - 1.0) / degrees,
            f,
            f_p: FisherSnedecor::new(p - 1.0, degrees).unwrap().sf(f),
            residual_sum_of_squares,
            residual_standard_deviation: residual_variance.sqrt(),
            aicc: -2.0 * log_likelihood + 2.0 * n * (p + 1.0) / (n - p - 2.0),
            jarque_bera,
            jarque_bera_p: ChiSquared::new(2.0).unwrap().sf(jarque_bera),
            koenker: koenker.statistic,
            koenker_p: koenker.p,
            residual_moran: residual_moran(&orthonormal, &residuals, &neighbours)?,
        }),
    })
}
