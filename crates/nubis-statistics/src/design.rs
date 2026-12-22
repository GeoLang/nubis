use nalgebra::{DMatrix, DVector};
use serde::Serialize;

use crate::error::Error;
use crate::table::{Column, ColumnValues, CompleteRows};

const EXPLANATORY_LIMIT: usize = 10;

#[derive(Debug, Clone, Serialize)]
pub struct CategoryReference {
    pub column: String,
    pub reference: String,
}

pub struct ExplanatoryColumns {
    pub named: Vec<(String, Vec<f64>)>,
    category_references: Vec<CategoryReference>,
}

impl ExplanatoryColumns {
    pub fn expand(columns: &[Column], rows: &CompleteRows) -> Result<Self, Error> {
        let mut named = Vec::new();
        let mut category_references = Vec::new();
        for column in columns {
            match &column.values {
                ColumnValues::Numbers(_) => {
                    named.push((column.name.clone(), rows.numbers(column)?))
                }
                ColumnValues::Categories(values) => {
                    let indicators = rows.indicators(&column.name, values)?;
                    named.extend(indicators.columns);
                    category_references.push(CategoryReference {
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
            _ => Ok(Self {
                named,
                category_references,
            }),
        }
    }
}

pub struct Design {
    pub names: Vec<String>,
    pub category_references: Vec<CategoryReference>,
    pub matrix: DMatrix<f64>,
    pub lengths: Vec<f64>,
    pub scaled: DMatrix<f64>,
    pub orthonormal: DMatrix<f64>,
    pub triangular: DMatrix<f64>,
}

impl Design {
    pub fn factor(explanatory: ExplanatoryColumns, row_count: usize) -> Result<Self, Error> {
        let column_count = explanatory.named.len() + 1;
        let mut names = vec!["intercept".to_string()];
        let mut matrix = DMatrix::from_element(row_count, column_count, 1.0);
        for (index, (name, values)) in explanatory.named.into_iter().enumerate() {
            names.push(name);
            matrix.set_column(index + 1, &DVector::from_vec(values));
        }
        let lengths: Vec<f64> = matrix.column_iter().map(|column| column.norm()).collect();
        let mut scaled = matrix.clone();
        for (mut column, length) in scaled.column_iter_mut().zip(&lengths) {
            column /= *length;
        }
        let factors = scaled.clone().qr();
        let triangular = factors.r();
        // rounding leaves a small number here in place of 0
        if let Some(index) =
            (0..column_count).find(|index| triangular[(*index, *index)].abs() < 1e-10)
        {
            return Err(Error::DependentColumns {
                column: names[index].clone(),
            });
        }
        Ok(Self {
            names,
            category_references: explanatory.category_references,
            matrix,
            lengths,
            scaled,
            orthonormal: factors.q(),
            triangular,
        })
    }
}
