use std::f64::consts::FRAC_PI_2;

use serde::Deserialize;

use crate::error::Error;

const EARTH_RADIUS_METERS: f64 = 6_371_000.0;
const PAIR_LIMIT: usize = 20_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DistanceKind {
    GreatCircle,
    Planar,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NeighbourRule {
    Nearest(usize),
    Within(f64),
}

impl DistanceKind {
    pub fn position(self, [x, y]: [f64; 2]) -> [f64; 3] {
        // straight lines through a sphere sort in the same order as great circles
        match self {
            DistanceKind::Planar => [x, y, 0.0],
            DistanceKind::GreatCircle => {
                let (longitude_sine, longitude_cosine) = x.to_radians().sin_cos();
                let (latitude_sine, latitude_cosine) = y.to_radians().sin_cos();
                [
                    latitude_cosine * longitude_cosine,
                    latitude_cosine * longitude_sine,
                    latitude_sine,
                ]
            }
        }
    }

    pub fn straight_line(self, distance: f64) -> f64 {
        match self {
            DistanceKind::Planar => distance,
            DistanceKind::GreatCircle => {
                let half_angle = distance / (2.0 * EARTH_RADIUS_METERS);
                2.0 * half_angle.min(FRAC_PI_2).sin()
            }
        }
    }

    pub fn from_straight_line(self, straight_line: f64) -> f64 {
        match self {
            DistanceKind::Planar => straight_line,
            // rounding gives opposite points a line slightly longer than 2
            DistanceKind::GreatCircle => {
                2.0 * EARTH_RADIUS_METERS * (straight_line / 2.0).min(1.0).asin()
            }
        }
    }
}

pub fn squared_distance(from: &[f64; 3], to: &[f64; 3]) -> f64 {
    (from[0] - to[0]).powi(2) + (from[1] - to[1]).powi(2) + (from[2] - to[2]).powi(2)
}

fn nearest(positions: &[[f64; 3]], feature: usize, count: usize) -> Vec<u32> {
    let mut found: Vec<(f64, u32)> = Vec::with_capacity(count + 1);
    for (other, position) in positions.iter().enumerate() {
        if other == feature {
            continue;
        }
        let distance = squared_distance(&positions[feature], position);
        if found.len() == count && distance >= found[count - 1].0 {
            continue;
        }
        let place = found.partition_point(|(closer, _)| *closer <= distance);
        found.insert(place, (distance, other as u32));
        found.truncate(count);
    }
    let mut rows: Vec<u32> = found.into_iter().map(|(_, row)| row).collect();
    rows.sort_unstable();
    rows
}

fn within(positions: &[[f64; 3]], feature: usize, squared_reach: f64) -> Vec<u32> {
    (0..positions.len())
        .filter(|other| {
            *other != feature
                && squared_distance(&positions[feature], &positions[*other]) <= squared_reach
        })
        .map(|other| other as u32)
        .collect()
}

pub struct Neighbours {
    ends: Vec<usize>,
    rows: Vec<u32>,
}

impl Neighbours {
    pub fn find(
        coordinates: &[[f64; 2]],
        distance: DistanceKind,
        rule: NeighbourRule,
    ) -> Result<Self, Error> {
        let feature_count = coordinates.len();
        match rule {
            NeighbourRule::Nearest(0) => return Err(Error::NoNeighbours),
            NeighbourRule::Nearest(count) if count >= feature_count.saturating_sub(1) => {
                return Err(Error::EveryFeatureIsNeighbour {
                    features: feature_count,
                });
            }
            NeighbourRule::Nearest(count) if feature_count.saturating_mul(count) > PAIR_LIMIT => {
                return Err(Error::TooManyPairs { limit: PAIR_LIMIT });
            }
            NeighbourRule::Within(reach) if reach.is_nan() || reach <= 0.0 => {
                return Err(Error::NoNeighbourDistance);
            }
            _ => {}
        }
        let positions: Vec<[f64; 3]> = coordinates
            .iter()
            .map(|coordinate| distance.position(*coordinate))
            .collect();

        let mut ends = Vec::with_capacity(feature_count);
        let mut rows = Vec::new();
        let mut isolated = 0;
        let mut surrounded = 0;
        for feature in 0..feature_count {
            let found = match rule {
                NeighbourRule::Nearest(count) => nearest(&positions, feature, count),
                NeighbourRule::Within(reach) => {
                    within(&positions, feature, distance.straight_line(reach).powi(2))
                }
            };
            isolated += usize::from(found.is_empty());
            surrounded += usize::from(found.len() + 1 == feature_count);
            rows.extend(found);
            ends.push(rows.len());
            if rows.len() > PAIR_LIMIT {
                return Err(Error::TooManyPairs { limit: PAIR_LIMIT });
            }
        }
        if isolated > 0 {
            return Err(Error::IsolatedFeatures { features: isolated });
        }
        if surrounded > 0 {
            return Err(Error::EveryFeatureIsNeighbour {
                features: surrounded,
            });
        }
        Ok(Self { ends, rows })
    }

    pub fn len(&self) -> usize {
        self.ends.len()
    }

    pub fn of(&self, feature: usize) -> &[u32] {
        let start = match feature {
            0 => 0,
            _ => self.ends[feature - 1],
        };
        &self.rows[start..self.ends[feature]]
    }

    fn weight(&self, feature: usize) -> f64 {
        1.0 / self.of(feature).len() as f64
    }

    pub fn sum(&self, feature: usize, values: &[f64]) -> f64 {
        self.of(feature)
            .iter()
            .map(|neighbour| values[*neighbour as usize])
            .sum()
    }

    pub fn neighbour_means(&self, values: &[f64]) -> Vec<f64> {
        (0..self.len())
            .map(|feature| self.sum(feature, values) * self.weight(feature))
            .collect()
    }

    pub fn received_sums(&self, values: &[f64]) -> Vec<f64> {
        let mut sums = vec![0.0; self.len()];
        for (feature, value) in values.iter().enumerate() {
            let share = value * self.weight(feature);
            for neighbour in self.of(feature) {
                sums[*neighbour as usize] += share;
            }
        }
        sums
    }

    pub fn paired_weight_square_sum(&self) -> f64 {
        // S1 of Cliff and Ord is half the sum of (w_ij + w_ji) squared
        let mut sum = 0.0;
        for feature in 0..self.len() {
            let weight = self.weight(feature);
            for neighbour in self.of(feature) {
                let neighbour = *neighbour as usize;
                let is_mutual = self.of(neighbour).binary_search(&(feature as u32)).is_ok();
                let returned = if is_mutual {
                    self.weight(neighbour)
                } else {
                    0.0
                };
                sum += weight * (weight + returned);
            }
        }
        sum
    }
}
