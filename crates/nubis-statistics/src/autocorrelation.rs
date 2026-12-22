use serde::{Deserialize, Serialize};
use statrs::distribution::{ContinuousCDF, Normal};

use crate::error::Error;
use crate::neighbours::{NeighbourRule, Neighbours};
use crate::table::{Column, CompleteRows, FeatureLocations};
use crate::{Report, ResultColumn, ResultValues, StatisticsResponse};

const SIGNIFICANCE_LEVEL: f64 = 0.05;
const MINIMUM_FEATURES: usize = 4;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ValueRequest {
    pub locations: FeatureLocations,
    pub neighbours: NeighbourRule,
    pub value: Column,
}

#[derive(Debug, Clone, Serialize)]
pub struct MoranTest {
    pub i: f64,
    pub expected: f64,
    pub z: f64,
    pub p: f64,
}

impl MoranTest {
    pub fn new(i: f64, expected: f64, variance: f64, column: &str) -> Result<Self, Error> {
        // rounding leaves a small variance in place of 0
        if variance < 1e-14 {
            return Err(Error::SameInEveryArrangement {
                column: column.to_string(),
            });
        }
        let z = (i - expected) / variance.sqrt();
        Ok(Self {
            i,
            expected,
            z,
            p: two_sided_p(z),
        })
    }

    pub fn under_randomization(
        deviations: &[f64],
        neighbours: &Neighbours,
        column: &str,
    ) -> Result<Self, Error> {
        let n = deviations.len() as f64;
        let square_sum: f64 = deviations.iter().map(|value| value.powi(2)).sum();
        let neighbour_means = neighbours.neighbour_means(deviations);
        let i = deviations
            .iter()
            .zip(&neighbour_means)
            .map(|(deviation, neighbour_mean)| deviation * neighbour_mean)
            .sum::<f64>()
            / square_sum;

        // the randomization moments of Cliff and Ord 1981, where rows of weights sum to 1 and S0 is n
        let expected = -1.0 / (n - 1.0);
        let s1 = neighbours.paired_weight_square_sum();
        let s2: f64 = neighbours
            .received_sums(&vec![1.0; deviations.len()])
            .iter()
            .map(|received| (1.0 + received).powi(2))
            .sum();
        let fourth_power_sum: f64 = deviations.iter().map(|value| value.powi(4)).sum();
        let kurtosis = n * fourth_power_sum / square_sum.powi(2);
        let second_moment = (n * ((n * n - 3.0 * n + 3.0) * s1 - n * s2 + 3.0 * n * n)
            - kurtosis * ((n * n - n) * s1 - 2.0 * n * s2 + 6.0 * n * n))
            / ((n - 1.0) * (n - 2.0) * (n - 3.0) * n * n);
        let variance = second_moment - expected * expected;
        Self::new(i, expected, variance, column)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct MoranReport {
    pub value: String,
    pub feature_count: usize,
    pub left_out_count: usize,
    pub moran: MoranTest,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum LocalMoranClass {
    HighHigh,
    LowLow,
    HighLow,
    LowHigh,
}

#[derive(Debug, Clone, Serialize)]
pub struct LocalMoranReport {
    pub value: String,
    pub feature_count: usize,
    pub left_out_count: usize,
    pub uncorrected_significant_count: usize,
    pub high_high_count: usize,
    pub low_low_count: usize,
    pub high_low_count: usize,
    pub low_high_count: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct HotSpotReport {
    pub value: String,
    pub feature_count: usize,
    pub left_out_count: usize,
    pub uncorrected_significant_count: usize,
    pub hot_spot_count: usize,
    pub cold_spot_count: usize,
}

fn two_sided_p(z: f64) -> f64 {
    2.0 * Normal::standard().sf(z.abs())
}

fn benjamini_hochberg(p_values: &[f64]) -> Vec<bool> {
    let mut sorted = p_values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let threshold = sorted
        .iter()
        .enumerate()
        .rev()
        .find(|(index, p)| **p <= SIGNIFICANCE_LEVEL * (index + 1) as f64 / p_values.len() as f64)
        .map(|(_, p)| *p);
    p_values
        .iter()
        .map(|p| threshold.is_some_and(|threshold| *p <= threshold))
        .collect()
}

fn count(flags: impl Iterator<Item = bool>) -> usize {
    flags.filter(|flag| *flag).count()
}

struct ValueTable {
    rows: CompleteRows,
    values: Vec<f64>,
    mean: f64,
    deviations: Vec<f64>,
    square_sum: f64,
    neighbours: Neighbours,
}

impl ValueTable {
    fn read(request: &ValueRequest, feature_limit: usize) -> Result<Self, Error> {
        let rows = CompleteRows::find(&request.locations, &[&request.value], feature_limit)?;
        rows.require(MINIMUM_FEATURES)?;
        let values = rows.numbers(&request.value)?;
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let deviations: Vec<f64> = values.iter().map(|value| value - mean).collect();
        let neighbours = Neighbours::find(
            &rows.coordinates,
            request.locations.distance,
            request.neighbours,
        )?;
        Ok(Self {
            square_sum: deviations.iter().map(|deviation| deviation.powi(2)).sum(),
            rows,
            values,
            mean,
            deviations,
            neighbours,
        })
    }

    fn number_column(&self, name: &'static str, values: &[f64]) -> ResultColumn {
        ResultColumn::numbers(
            name,
            self.rows.to_all_rows(values.iter().copied().map(Some)),
        )
    }
}

pub fn morans_i(request: &ValueRequest, feature_limit: usize) -> Result<StatisticsResponse, Error> {
    let table = ValueTable::read(request, feature_limit)?;
    Ok(StatisticsResponse {
        columns: Vec::new(),
        report: Report::MoransI(MoranReport {
            value: request.value.name.clone(),
            feature_count: table.rows.len(),
            left_out_count: table.rows.left_out_count(),
            moran: MoranTest::under_randomization(
                &table.deviations,
                &table.neighbours,
                &request.value.name,
            )?,
        }),
    })
}

pub fn local_morans_i(
    request: &ValueRequest,
    feature_limit: usize,
) -> Result<StatisticsResponse, Error> {
    let table = ValueTable::read(request, feature_limit)?;
    let variance = table.square_sum / (table.values.len() - 1) as f64;
    let neighbour_means = table.neighbours.neighbour_means(&table.deviations);
    let others = (table.values.len() - 1) as f64;

    let mut local_i = Vec::with_capacity(table.values.len());
    let mut z_scores = Vec::with_capacity(table.values.len());
    let mut classes = Vec::with_capacity(table.values.len());
    for (feature, (deviation, neighbour_mean)) in
        table.deviations.iter().zip(&neighbour_means).enumerate()
    {
        // the neighbours are a sample without replacement from the other features
        let sample_size = table.neighbours.of(feature).len() as f64;
        let mean_of_others = -deviation / others;
        let variance_of_others =
            (table.square_sum - deviation.powi(2)) / others - mean_of_others.powi(2);
        let sample_variance =
            variance_of_others / sample_size * (others - sample_size) / (others - 1.0);
        let is_fixed = *deviation == 0.0 || sample_variance < 1e-14 * variance;
        let z = if is_fixed {
            0.0
        } else {
            deviation.signum() * (neighbour_mean - mean_of_others) / sample_variance.sqrt()
        };
        local_i.push(deviation * neighbour_mean / variance);
        z_scores.push(z);
        classes.push(match (*deviation > 0.0, *neighbour_mean > 0.0) {
            (true, true) => LocalMoranClass::HighHigh,
            (false, false) => LocalMoranClass::LowLow,
            (true, false) => LocalMoranClass::HighLow,
            (false, true) => LocalMoranClass::LowHigh,
        });
    }
    let p_values: Vec<f64> = z_scores.iter().map(|z| two_sided_p(*z)).collect();
    let significant_classes: Vec<Option<LocalMoranClass>> = benjamini_hochberg(&p_values)
        .into_iter()
        .zip(classes)
        .map(|(is_significant, class)| is_significant.then_some(class))
        .collect();
    let class_count = |class: LocalMoranClass| {
        count(
            significant_classes
                .iter()
                .map(|found| *found == Some(class)),
        )
    };

    Ok(StatisticsResponse {
        report: Report::LocalMoransI(LocalMoranReport {
            value: request.value.name.clone(),
            feature_count: table.rows.len(),
            left_out_count: table.rows.left_out_count(),
            uncorrected_significant_count: count(p_values.iter().map(|p| *p <= SIGNIFICANCE_LEVEL)),
            high_high_count: class_count(LocalMoranClass::HighHigh),
            low_low_count: class_count(LocalMoranClass::LowLow),
            high_low_count: class_count(LocalMoranClass::HighLow),
            low_high_count: class_count(LocalMoranClass::LowHigh),
        }),
        columns: vec![
            table.number_column("local_moran_i", &local_i),
            table.number_column("local_moran_z", &z_scores),
            table.number_column("local_moran_p", &p_values),
            ResultColumn {
                name: "local_moran_class".to_string(),
                values: ResultValues::LocalMoranClasses(
                    table.rows.to_all_rows(significant_classes),
                ),
            },
        ],
    })
}

pub fn getis_ord_gi_star(
    request: &ValueRequest,
    feature_limit: usize,
) -> Result<StatisticsResponse, Error> {
    let table = ValueTable::read(request, feature_limit)?;
    let n = table.values.len() as f64;
    let standard_deviation = (table.square_sum / n).sqrt();
    let z_scores: Vec<f64> = (0..table.values.len())
        .map(|feature| {
            let size = (table.neighbours.of(feature).len() + 1) as f64;
            let sum = table.values[feature] + table.neighbours.sum(feature, &table.values);
            let spread = ((n * size - size * size) / (n - 1.0)).sqrt();
            (sum - table.mean * size) / (standard_deviation * spread)
        })
        .collect();
    let p_values: Vec<f64> = z_scores.iter().map(|z| two_sided_p(*z)).collect();
    let significant_z: Vec<Option<f64>> = benjamini_hochberg(&p_values)
        .into_iter()
        .zip(&z_scores)
        .map(|(is_significant, z)| is_significant.then_some(*z))
        .collect();

    Ok(StatisticsResponse {
        report: Report::GetisOrdGiStar(HotSpotReport {
            value: request.value.name.clone(),
            feature_count: table.rows.len(),
            left_out_count: table.rows.left_out_count(),
            uncorrected_significant_count: count(p_values.iter().map(|p| *p <= SIGNIFICANCE_LEVEL)),
            hot_spot_count: count(significant_z.iter().flatten().map(|z| *z > 0.0)),
            cold_spot_count: count(significant_z.iter().flatten().map(|z| *z < 0.0)),
        }),
        columns: vec![
            table.number_column("gi_star_z", &z_scores),
            table.number_column("gi_star_p", &p_values),
            ResultColumn::numbers(
                "gi_star_significant_z",
                table.rows.to_all_rows(significant_z),
            ),
        ],
    })
}
