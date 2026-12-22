use std::collections::BTreeMap;

use serde::Deserialize;

use crate::error::Error;
use crate::neighbours::DistanceKind;

const CATEGORY_LIMIT: usize = 10;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeatureLocations {
    pub coordinates: Vec<Option<[f64; 2]>>,
    pub distance: DistanceKind,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Column {
    pub name: String,
    #[serde(flatten)]
    pub values: ColumnValues,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColumnValues {
    Numbers(Vec<Option<f64>>),
    Categories(Vec<Option<String>>),
}

impl Column {
    fn len(&self) -> usize {
        match &self.values {
            ColumnValues::Numbers(values) => values.len(),
            ColumnValues::Categories(values) => values.len(),
        }
    }

    fn has_value(&self, row: usize) -> bool {
        match &self.values {
            ColumnValues::Numbers(values) => values[row].is_some_and(f64::is_finite),
            ColumnValues::Categories(values) => values[row].is_some(),
        }
    }
}

pub struct CompleteRows {
    rows: Vec<usize>,
    total: usize,
    pub coordinates: Vec<[f64; 2]>,
}

impl CompleteRows {
    pub fn find(
        locations: &FeatureLocations,
        columns: &[&Column],
        feature_limit: usize,
    ) -> Result<Self, Error> {
        let total = locations.coordinates.len();
        for column in columns {
            if column.len() != total {
                return Err(Error::ColumnLength {
                    column: column.name.clone(),
                    values: column.len(),
                    locations: total,
                });
            }
        }
        let (rows, coordinates): (Vec<_>, Vec<_>) = locations
            .coordinates
            .iter()
            .enumerate()
            .filter_map(|(row, coordinate)| Some((row, (*coordinate)?)))
            .filter(|(row, coordinate)| {
                coordinate.iter().all(|value| value.is_finite())
                    && columns.iter().all(|column| column.has_value(*row))
            })
            .unzip();
        if rows.len() > feature_limit {
            return Err(Error::TooManyFeatures {
                features: rows.len(),
                limit: feature_limit,
            });
        }
        if locations.distance == DistanceKind::GreatCircle {
            for (row, [longitude, latitude]) in rows.iter().zip(&coordinates) {
                if longitude.abs() > 360.0 || latitude.abs() > 90.0 {
                    return Err(Error::NotGeographic {
                        feature: row + 1,
                        longitude: *longitude,
                        latitude: *latitude,
                    });
                }
            }
        }
        Ok(Self {
            rows,
            total,
            coordinates,
        })
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn feature_number(&self, row: usize) -> usize {
        self.rows[row] + 1
    }

    pub fn left_out_count(&self) -> usize {
        self.total - self.rows.len()
    }

    pub fn require(&self, minimum: usize) -> Result<(), Error> {
        if self.rows.len() < minimum {
            return Err(Error::TooFewFeatures {
                features: self.rows.len(),
                minimum,
            });
        }
        Ok(())
    }

    fn pick<T: Clone>(&self, values: &[Option<T>]) -> Vec<T> {
        self.rows
            .iter()
            .map(|row| values[*row].clone().unwrap())
            .collect()
    }

    pub fn numbers(&self, column: &Column) -> Result<Vec<f64>, Error> {
        let ColumnValues::Numbers(values) = &column.values else {
            return Err(Error::TextColumn {
                column: column.name.clone(),
            });
        };
        let numbers = self.pick(values);
        if numbers.iter().all(|value| *value == numbers[0]) {
            return Err(Error::ConstantColumn {
                column: column.name.clone(),
            });
        }
        Ok(numbers)
    }

    pub fn indicators(
        &self,
        column: &str,
        values: &[Option<String>],
    ) -> Result<CategoryIndicators, Error> {
        let categories = self.pick(values);
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for category in &categories {
            *counts.entry(category).or_default() += 1;
        }
        if counts.len() < 2 {
            return Err(Error::ConstantColumn {
                column: column.to_string(),
            });
        }
        if counts.len() > CATEGORY_LIMIT {
            return Err(Error::TooManyCategories {
                column: column.to_string(),
                values: counts.len(),
                limit: CATEGORY_LIMIT,
            });
        }
        let most = counts.values().max().unwrap();
        let reference = *counts
            .iter()
            .find(|(_, count)| *count == most)
            .map(|(category, _)| category)
            .unwrap();
        let columns = counts
            .keys()
            .filter(|category| **category != reference)
            .map(|category| {
                let indicator = categories
                    .iter()
                    .map(|value| f64::from(value == category))
                    .collect();
                (format!("{column}: {category}"), indicator)
            })
            .collect();
        Ok(CategoryIndicators {
            reference: reference.to_string(),
            columns,
        })
    }

    pub fn to_all_rows<T: Clone>(
        &self,
        values: impl IntoIterator<Item = Option<T>>,
    ) -> Vec<Option<T>> {
        let mut all = vec![None; self.total];
        for (row, value) in self.rows.iter().zip(values) {
            all[*row] = value;
        }
        all
    }
}

pub struct CategoryIndicators {
    pub reference: String,
    pub columns: Vec<(String, Vec<f64>)>,
}
