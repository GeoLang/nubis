mod georgia;

use georgia::Georgia;
use nubis_statistics::{
    Column, ColumnValues, DistanceKind, Error, FeatureLocations, NeighbourRule, OlsReport,
    OlsRequest, Report, ResultValues, StatisticsRequest, StatisticsResponse, run,
};

const FEATURE_LIMIT: usize = 1000;

fn numbers(name: &str, values: &[f64]) -> Column {
    Column {
        name: name.to_string(),
        values: ColumnValues::Numbers(values.iter().copied().map(Some).collect()),
    }
}

fn on_a_line(dependent: Column, explanatory: Vec<Column>, feature_count: usize) -> OlsRequest {
    OlsRequest {
        locations: FeatureLocations {
            coordinates: (0..feature_count).map(|x| Some([x as f64, 0.0])).collect(),
            distance: DistanceKind::Planar,
        },
        neighbours: NeighbourRule::Nearest(1),
        dependent,
        explanatory,
    }
}

fn georgia_request(georgia: &Georgia) -> OlsRequest {
    OlsRequest {
        locations: georgia.planar(),
        neighbours: NeighbourRule::Nearest(8),
        dependent: georgia.column("PctBach"),
        explanatory: ["PctRural", "PctPov", "PctBlack"]
            .map(|name| georgia.column(name))
            .to_vec(),
    }
}

fn fit(request: OlsRequest) -> Result<StatisticsResponse, Error> {
    run(&StatisticsRequest::Ols(request), FEATURE_LIMIT)
}

fn fit_report(request: OlsRequest) -> OlsReport {
    let Report::Ols(report) = fit(request).unwrap().report else {
        panic!("not an ols report");
    };
    report
}

fn result_numbers(response: &StatisticsResponse, name: &str) -> Vec<Option<f64>> {
    let column = response
        .columns
        .iter()
        .find(|column| column.name == name)
        .unwrap();
    let ResultValues::Numbers(values) = &column.values else {
        panic!("{name} is not a number column");
    };
    values.clone()
}

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} is not {expected}"
    );
}

fn assert_relative(actual: f64, expected: f64, tolerance: f64) {
    assert_close(actual, expected, tolerance * expected.abs());
}

#[test]
fn five_rows_match_the_hand_computed_line() {
    let response = fit(on_a_line(
        numbers("y", &[2.0, 4.0, 5.0, 4.0, 5.0]),
        vec![numbers("x", &[1.0, 2.0, 3.0, 4.0, 5.0])],
        5,
    ))
    .unwrap();
    let residuals = result_numbers(&response, "ols_residual");
    for (residual, expected) in residuals.iter().zip([-0.8, 0.6, 1.0, -0.6, -0.2]) {
        assert_close(residual.unwrap(), expected, 1e-12);
    }
    let predicted = result_numbers(&response, "ols_predicted");
    assert_close(predicted[4].unwrap(), 5.2, 1e-12);
    // the first row has leverage 0.6 and the residual variance is 0.8
    let standardized = result_numbers(&response, "ols_standardized_residual");
    assert_close(
        standardized[0].unwrap(),
        -0.8 / (0.8_f64 * 0.4).sqrt(),
        1e-12,
    );

    let Report::Ols(report) = response.report else {
        panic!("not an ols report");
    };
    assert_close(report.variables[0].coefficient, 2.2, 1e-12);
    assert_close(report.variables[1].coefficient, 0.6, 1e-12);
    assert_close(report.variables[1].standard_error, 0.08_f64.sqrt(), 1e-12);
    assert_close(report.r_squared, 0.6, 1e-12);
    assert_close(report.residual_sum_of_squares, 2.4, 1e-12);
}

#[test]
fn longley_matches_the_nist_certified_values() {
    let rows: Vec<Vec<f64>> = include_str!("data/longley.dat")
        .lines()
        .skip_while(|line| !line.starts_with("Data:     y"))
        .skip(1)
        .map(|line| {
            line.split_whitespace()
                .map(|value| value.parse().unwrap())
                .collect()
        })
        .collect();
    let column = |index: usize| -> Vec<f64> { rows.iter().map(|row| row[index]).collect() };
    let explanatory = (1..=6)
        .map(|index| numbers(&format!("x{index}"), &column(index)))
        .collect();
    let report = fit_report(on_a_line(numbers("y", &column(0)), explanatory, rows.len()));

    for (index, coefficient, standard_error) in [
        (0, -3482258.63459582, 890420.383607373),
        (1, 15.0618722713733, 84.9149257747669),
        (6, 1829.15146461355, 455.478499142212),
    ] {
        assert_relative(report.variables[index].coefficient, coefficient, 1e-7);
        assert_relative(report.variables[index].standard_error, standard_error, 1e-7);
    }
    assert_relative(report.residual_standard_deviation, 304.854073561965, 1e-7);
    assert_relative(report.r_squared, 0.995479004577296, 1e-7);
    assert_relative(report.f, 330.285339234588, 1e-7);
}

#[test]
fn georgia_matches_gwr4_and_spreg() {
    let report = fit_report(georgia_request(&Georgia::read()));

    let coefficients = [23.854615, -0.111395, -0.345778, 0.058331];
    let standard_errors = [1.173043, 0.012878, 0.070863, 0.029187];
    let robust_standard_errors = [1.686930, 0.021052, 0.110146, 0.036650];
    for (index, variable) in report.variables.iter().enumerate() {
        assert_close(variable.coefficient, coefficients[index], 1e-6);
        assert_close(variable.standard_error, standard_errors[index], 1e-6);
        assert_close(
            variable.robust_standard_error,
            robust_standard_errors[index],
            1e-5,
        );
    }
    assert_close(report.residual_sum_of_squares, 2639.559476, 1e-6);
    assert_close(report.r_squared, 0.485273, 1e-6);
    assert_close(report.aicc, 908.319245, 1e-6);

    assert!(report.variables[0].vif.is_none());
    for (index, vif) in [(1, 1.130070), (2, 2.451157), (3, 2.388160)] {
        assert_close(report.variables[index].vif.unwrap(), vif, 1e-5);
    }
    assert_close(report.adjusted_r_squared, 0.475311, 1e-6);
    assert_close(report.f, 48.710160, 1e-5);
    assert_close(report.jarque_bera, 558.749536, 1e-5);
    assert_close(report.koenker, 11.112724, 1e-5);
    assert_close(report.koenker_p, 0.011132, 1e-6);

    assert_close(report.residual_moran.i, 0.0747994, 1e-7);
    assert_close(report.residual_moran.z, 2.475468, 1e-6);
    assert_close(report.residual_moran.p, 0.013306, 1e-6);
}

fn zone(values: &[&str]) -> Column {
    Column {
        name: "zone".to_string(),
        values: ColumnValues::Categories(
            values.iter().map(|value| Some(value.to_string())).collect(),
        ),
    }
}

#[test]
fn a_category_column_is_measured_from_its_reference() {
    let report = fit_report(on_a_line(
        numbers("y", &[7.0, 6.0, 8.0, 1.0, 2.0, 3.0]),
        vec![zone(&["b", "b", "b", "a", "a", "a"])],
        6,
    ));
    assert_eq!(report.category_references[0].reference, "a");
    assert_eq!(report.variables[1].name, "zone: b");
    assert_close(report.variables[0].coefficient, 2.0, 1e-12);
    assert_close(report.variables[1].coefficient, 5.0, 1e-12);

    let names: Vec<String> = (0..11).map(|index| index.to_string()).collect();
    let too_many: Vec<&str> = names.iter().map(String::as_str).collect();
    let values: Vec<f64> = (0..11).map(f64::from).collect();
    assert_eq!(
        fit(on_a_line(numbers("y", &values), vec![zone(&too_many)], 11)).unwrap_err(),
        Error::TooManyCategories {
            column: "zone".to_string(),
            values: 11,
            limit: 10
        }
    );
}

#[test]
fn the_only_feature_of_a_category_has_no_standardized_residual() {
    let response = fit(on_a_line(
        numbers("y", &[1.0, 2.0, 4.0, 6.0, 7.0, 9.0]),
        vec![zone(&["a", "a", "a", "a", "a", "b"])],
        6,
    ))
    .unwrap();
    let standardized = result_numbers(&response, "ols_standardized_residual");
    assert!(standardized[0].is_some());
    assert_eq!(standardized[5], None);
}

#[test]
fn a_feature_with_a_missing_value_is_left_out() {
    let georgia = Georgia::read();
    let mut request = georgia_request(&georgia);
    let ColumnValues::Numbers(poverty) = &mut request.explanatory[1].values else {
        panic!("PctPov is a number column");
    };
    poverty[3] = None;
    request.locations.coordinates[5] = None;

    let response = fit(request).unwrap();
    for column in ["ols_predicted", "ols_residual", "ols_standardized_residual"] {
        let values = result_numbers(&response, column);
        assert_eq!(values.len(), 159);
        let missing: Vec<usize> = (0..159).filter(|row| values[*row].is_none()).collect();
        assert_eq!(missing, [3, 5]);
    }
    // PctBach of the row after the first missing one, so results are not shifted
    let predicted = result_numbers(&response, "ols_predicted")[4].unwrap();
    let residual = result_numbers(&response, "ols_residual")[4].unwrap();
    assert_close(predicted + residual, georgia.values("PctBach")[4], 1e-9);
    let Report::Ols(report) = response.report else {
        panic!("not an ols report");
    };
    assert_eq!(report.feature_count, 157);
    assert_eq!(report.left_out_count, 2);
}

#[test]
fn columns_that_cannot_be_fitted_are_named() {
    let georgia = Georgia::read();
    let mut request = georgia_request(&georgia);
    request.explanatory.push(numbers("one", &[1.0; 159]));
    assert_eq!(
        fit(request).unwrap_err(),
        Error::ConstantColumn {
            column: "one".to_string()
        }
    );

    let mut request = georgia_request(&georgia);
    let sums: Vec<f64> = georgia
        .values("PctPov")
        .iter()
        .zip(georgia.values("PctBlack"))
        .map(|(poverty, black)| poverty + black)
        .collect();
    request.explanatory.push(numbers("sum", &sums));
    assert_eq!(
        fit(request).unwrap_err(),
        Error::DependentColumns {
            column: "sum".to_string()
        }
    );

    let mut request = georgia_request(&georgia);
    request.explanatory.push(georgia.column("PctBach"));
    assert_eq!(
        fit(request).unwrap_err(),
        Error::ExactFit {
            column: "PctBach".to_string()
        }
    );
}

#[test]
fn feature_counts_outside_the_limits_are_errors() {
    let request = StatisticsRequest::Ols(georgia_request(&Georgia::read()));
    assert_eq!(
        run(&request, 158).unwrap_err(),
        Error::TooManyFeatures {
            features: 159,
            limit: 158
        }
    );
    assert_eq!(
        fit(on_a_line(
            numbers("y", &[1.0, 3.0, 2.0, 5.0]),
            vec![numbers("x", &[1.0, 2.0, 3.0, 4.0])],
            4
        ))
        .unwrap_err(),
        Error::TooFewFeatures {
            features: 4,
            minimum: 5
        }
    );
}
