mod georgia;

use georgia::Georgia;
use nubis_statistics::{
    BandwidthChoice, BandwidthCriterion, BandwidthKind, Column, ColumnValues, DistanceKind, Error,
    FeatureLocations, GwrReport, GwrRequest, KernelShape, NeighbourRule, OlsRequest, Report,
    ResultValues, StatisticsRequest, StatisticsResponse, run,
};

const VARIABLES: [&str; 4] = ["intercept", "PctRural", "PctPov", "PctBlack"];

struct Setting {
    kernel: KernelShape,
    kind: BandwidthKind,
    bandwidth: BandwidthChoice,
}

const PUBLISHED: Setting = Setting {
    kernel: KernelShape::Bisquare,
    kind: BandwidthKind::Adaptive,
    bandwidth: BandwidthChoice::Given(90.0),
};

fn georgia_request(georgia: &Georgia, setting: Setting) -> GwrRequest {
    GwrRequest {
        locations: georgia.planar(),
        neighbours: NeighbourRule::Nearest(8),
        dependent: georgia.column("PctBach"),
        explanatory: ["PctRural", "PctPov", "PctBlack"]
            .map(|name| georgia.column(name))
            .to_vec(),
        kernel: setting.kernel,
        bandwidth_kind: setting.kind,
        bandwidth: setting.bandwidth,
    }
}

fn great_circle(georgia: &Georgia) -> FeatureLocations {
    FeatureLocations {
        coordinates: georgia
            .values("Longitud")
            .into_iter()
            .zip(georgia.values("Latitude"))
            .map(|(longitude, latitude)| Some([longitude, latitude]))
            .collect(),
        distance: DistanceKind::GreatCircle,
    }
}

fn fit(request: GwrRequest) -> Result<StatisticsResponse, Error> {
    run(&StatisticsRequest::Gwr(request), 1000)
}

fn report(response: &StatisticsResponse) -> &GwrReport {
    let Report::Gwr(report) = &response.report else {
        panic!("not a gwr report");
    };
    report
}

fn optional_numbers(response: &StatisticsResponse, name: &str) -> Vec<Option<f64>> {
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

fn numbers(response: &StatisticsResponse, name: &str) -> Vec<f64> {
    optional_numbers(response, name)
        .into_iter()
        .map(Option::unwrap)
        .collect()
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

fn assert_matches_gwr4(response: &StatisticsResponse, listwise: &str) {
    let mut lines = listwise.lines();
    let header: Vec<&str> = lines.next().unwrap().split(',').map(str::trim).collect();
    let rows: Vec<Vec<f64>> = lines
        .map(|line| {
            line.split(',')
                .map(|value| value.trim().parse().unwrap())
                .collect()
        })
        .collect();
    assert_eq!(rows.len(), 159);

    let mut names = vec![
        ("gwr_predicted".to_string(), "yhat".to_string()),
        ("gwr_residual".to_string(), "residual".to_string()),
        (
            "gwr_standardized_residual".to_string(),
            "std_residual".to_string(),
        ),
        ("gwr_local_r2".to_string(), "localR2".to_string()),
    ];
    for (variable, published) in
        VARIABLES
            .iter()
            .zip(["Intercept", "PctRural", "PctPov", "PctBlack"])
    {
        for (ours, theirs) in [("coefficient", "est"), ("standard_error", "se"), ("t", "t")] {
            names.push((
                format!("gwr_{ours}_{variable}"),
                format!("{theirs}_{published}"),
            ));
        }
    }
    for (ours, theirs) in names {
        let index = header.iter().position(|column| *column == theirs).unwrap();
        // mgwr has these tolerances against the same files
        let tolerance = if theirs.ends_with("PctBlack") {
            1e-2
        } else {
            1e-4
        };
        for (value, row) in numbers(response, &ours).iter().zip(&rows) {
            // the files have six decimals
            assert_close(*value, row[index], tolerance * row[index].abs() + 6e-7);
        }
    }
}

#[test]
fn georgia_adaptive_bisquare_matches_gwr4() {
    let response = fit(georgia_request(&Georgia::read(), PUBLISHED)).unwrap();
    assert_matches_gwr4(&response, include_str!("data/georgia_BS_NN_listwise.csv"));

    let report = report(&response);
    assert_relative(report.residual_sum_of_squares, 2090.125305, 1e-5);
    assert_relative(report.hat_matrix_trace, 14.925095, 1e-5);
    assert_relative(report.hat_matrix_square_sum, 10.193958, 1e-5);
    assert_relative(report.residual_standard_deviation, 3.872954, 1e-5);
    assert_relative(report.aicc, 896.462831, 1e-5);
    assert_relative(report.cross_validation.unwrap(), 19.186726, 1e-5);
    assert_relative(report.r_squared, 0.592415, 1e-5);
    assert!(report.bandwidth_search.is_none());

    assert_close(report.corrected_alpha, 0.01017489, 1e-8);
    assert_close(report.critical_t, 2.6011011542649, 1e-7);
    let significant_counts = [159, 159, 56, 3];
    let uncorrected_counts = [159, 159, 87, 32];
    for (index, variable) in report.variables.iter().enumerate() {
        assert_eq!(variable.name, VARIABLES[index]);
        assert_eq!(variable.significant_count, significant_counts[index]);
        let t = numbers(&response, &format!("gwr_t_{}", variable.name));
        // 1.975092 is the uncorrected critical t on 158 degrees of freedom
        assert_eq!(
            t.iter().filter(|t| t.abs() >= 1.975092).count(),
            uncorrected_counts[index]
        );
        let coefficients = numbers(&response, &format!("gwr_coefficient_{}", variable.name));
        let significant =
            optional_numbers(&response, &format!("gwr_significant_{}", variable.name));
        for ((t, coefficient), significant) in t.iter().zip(coefficients).zip(significant) {
            assert_eq!(
                significant,
                (t.abs() >= report.critical_t).then_some(coefficient)
            );
        }
    }
    // the summary file has the range and median of each coefficient
    assert_close(report.variables[2].minimum_coefficient, -0.534973, 1e-6);
    assert_close(report.variables[2].median_coefficient, -0.248679, 1e-6);
    assert_close(report.variables[2].maximum_coefficient, -0.064893, 1e-6);

    let condition_numbers = numbers(&response, "gwr_condition_number");
    assert_close(condition_numbers[0], 14.917945, 1e-6);
    let smallest = condition_numbers.iter().copied().fold(f64::MAX, f64::min);
    let largest = condition_numbers.iter().copied().fold(f64::MIN, f64::max);
    assert_close(smallest, 7.980102, 1e-6);
    assert_close(largest, 17.795481, 1e-6);
    assert_eq!(report.high_condition_number_count, 0);
    for (variable, inflation_factor) in VARIABLES[1..].iter().zip([1.088715, 1.433901, 1.387216]) {
        let inflation_factors = numbers(&response, &format!("gwr_vif_{variable}"));
        assert_close(inflation_factors[0], inflation_factor, 1e-6);
    }
    assert_eq!(report.high_vif_count, 0);

    assert_close(report.residual_moran.i, -0.0067671, 1e-7);
    assert_close(report.residual_moran.z, -0.011927, 1e-6);
}

#[test]
fn georgia_other_kernels_match_gwr4() {
    for (kernel, kind, bandwidth, listwise, aicc) in [
        (
            KernelShape::Bisquare,
            BandwidthKind::Fixed,
            209267.689,
            include_str!("data/georgia_BS_F_listwise.csv"),
            894.982602,
        ),
        (
            KernelShape::Gaussian,
            BandwidthKind::Fixed,
            87308.298,
            include_str!("data/georgia_GS_F_listwise.csv"),
            895.290158,
        ),
        (
            KernelShape::Gaussian,
            BandwidthKind::Adaptive,
            49.0,
            include_str!("data/georgia_GS_NN_listwise.csv"),
            896.184042,
        ),
    ] {
        let setting = Setting {
            kernel,
            kind,
            bandwidth: BandwidthChoice::Given(bandwidth),
        };
        let response = fit(georgia_request(&Georgia::read(), setting)).unwrap();
        assert_matches_gwr4(&response, listwise);
        assert_close(report(&response).aicc, aicc, 1e-5);
    }
}

#[test]
fn georgia_adaptive_searches_find_the_best_count() {
    let georgia = Georgia::read();
    for (kernel, criterion, bandwidth) in [
        (KernelShape::Bisquare, BandwidthCriterion::Aicc, 93.0),
        (
            KernelShape::Bisquare,
            BandwidthCriterion::CrossValidation,
            147.0,
        ),
        (KernelShape::Gaussian, BandwidthCriterion::Aicc, 50.0),
        (
            KernelShape::Gaussian,
            BandwidthCriterion::CrossValidation,
            68.0,
        ),
    ] {
        let setting = Setting {
            kernel,
            kind: BandwidthKind::Adaptive,
            bandwidth: BandwidthChoice::Search(criterion),
        };
        let response = fit(georgia_request(&georgia, setting)).unwrap();
        assert_eq!(report(&response).bandwidth, bandwidth);
    }

    let aicc = |bandwidth| {
        let response = fit(georgia_request(
            &georgia,
            Setting {
                bandwidth,
                ..PUBLISHED
            },
        ))
        .unwrap();
        report(&response).aicc
    };
    let found = aicc(BandwidthChoice::Search(BandwidthCriterion::Aicc));
    assert_close(found, 896.349995, 1e-6);
    for count in 48..=159 {
        assert!(found <= aicc(BandwidthChoice::Given(f64::from(count))));
    }
}

#[test]
fn georgia_fixed_searches_match_mgwr() {
    for (kernel, criterion, bandwidth, aicc) in [
        (
            KernelShape::Bisquare,
            BandwidthCriterion::Aicc,
            211030.0,
            Some(894.97306),
        ),
        (
            KernelShape::Gaussian,
            BandwidthCriterion::Aicc,
            88644.0,
            Some(895.27873),
        ),
        (
            KernelShape::Bisquare,
            BandwidthCriterion::CrossValidation,
            316508.0,
            None,
        ),
        (
            KernelShape::Gaussian,
            BandwidthCriterion::CrossValidation,
            129989.0,
            None,
        ),
    ] {
        let setting = Setting {
            kernel,
            kind: BandwidthKind::Fixed,
            bandwidth: BandwidthChoice::Search(criterion),
        };
        let response = fit(georgia_request(&Georgia::read(), setting)).unwrap();
        let report = report(&response);
        assert_close(report.bandwidth, bandwidth, 50.0);
        if let Some(aicc) = aicc {
            assert_close(report.aicc, aicc, 1e-3);
        }
        let search = report.bandwidth_search.as_ref().unwrap();
        assert!(!search.is_near_upper_limit);
    }
}

#[test]
fn georgia_on_the_sphere_matches_mgwr() {
    let georgia = Georgia::read();
    let mut request = georgia_request(&georgia, PUBLISHED);
    request.locations = great_circle(&georgia);
    let response = fit(request.clone()).unwrap();
    assert_close(report(&response).aicc, 896.702096, 1e-6);
    assert_close(report(&response).residual_sum_of_squares, 2091.783288, 1e-6);
    for (variable, coefficient) in VARIABLES
        .iter()
        .zip([18.312227, -0.088266, -0.212145, 0.067790])
    {
        let coefficients = numbers(&response, &format!("gwr_coefficient_{variable}"));
        assert_close(coefficients[0], coefficient, 1e-6);
    }

    request.bandwidth = BandwidthChoice::Search(BandwidthCriterion::Aicc);
    let response = fit(request.clone()).unwrap();
    assert_eq!(report(&response).bandwidth, 92.0);
    assert_close(report(&response).aicc, 896.361128, 1e-6);

    // mgwr 2.2.1 gives this at 209.267689 km
    request.bandwidth_kind = BandwidthKind::Fixed;
    request.bandwidth = BandwidthChoice::Given(209267.689);
    assert_close(report(&fit(request).unwrap()).aicc, 894.694665, 1e-6);
}

#[test]
fn a_bandwidth_wider_than_the_area_gives_the_ols_line_everywhere() {
    let setting = Setting {
        kernel: KernelShape::Gaussian,
        kind: BandwidthKind::Fixed,
        bandwidth: BandwidthChoice::Given(1e12),
    };
    let request = georgia_request(&Georgia::read(), setting);
    let ols = StatisticsRequest::Ols(OlsRequest {
        locations: request.locations.clone(),
        neighbours: request.neighbours,
        dependent: request.dependent.clone(),
        explanatory: request.explanatory.clone(),
    });
    let Report::Ols(ols) = run(&ols, 1000).unwrap().report else {
        panic!("not an ols report");
    };
    let response = fit(request).unwrap();
    for variable in ols.variables {
        for value in numbers(&response, &format!("gwr_coefficient_{}", variable.name)) {
            assert_relative(value, variable.coefficient, 1e-6);
        }
        for value in numbers(&response, &format!("gwr_standard_error_{}", variable.name)) {
            assert_relative(value, variable.standard_error, 1e-6);
        }
    }
    assert_close(report(&response).aicc, 908.319245, 1e-6);
    assert_close(report(&response).corrected_alpha, 0.05, 1e-9);
}

#[test]
fn a_cross_validation_search_is_the_same_in_any_unit() {
    let georgia = Georgia::read();
    let setting = Setting {
        kernel: KernelShape::Bisquare,
        kind: BandwidthKind::Adaptive,
        bandwidth: BandwidthChoice::Search(BandwidthCriterion::CrossValidation),
    };
    let mut request = georgia_request(&georgia, setting);
    let shares = georgia
        .values("PctBach")
        .iter()
        .map(|percent| percent * 1e-4)
        .collect();
    request.dependent = column("share", shares);
    assert_eq!(report(&fit(request).unwrap()).bandwidth, 147.0);
}

#[test]
fn a_feature_with_a_missing_value_is_left_out() {
    let georgia = Georgia::read();
    let mut request = georgia_request(&georgia, PUBLISHED);
    request.locations.coordinates[5] = None;
    let response = fit(request).unwrap();
    assert_eq!(report(&response).feature_count, 158);
    assert_eq!(report(&response).left_out_count, 1);
    for column in &response.columns {
        let values = optional_numbers(&response, &column.name);
        assert_eq!(values.len(), 159);
        assert_eq!(values[5], None);
    }
    let predicted = optional_numbers(&response, "gwr_predicted")[6].unwrap();
    let residual = optional_numbers(&response, "gwr_residual")[6].unwrap();
    assert_close(predicted + residual, georgia.values("PctBach")[6], 1e-9);
}

#[cfg(feature = "parallel")]
#[test]
fn the_number_of_threads_changes_no_bit() {
    let georgia = Georgia::read();
    let run_with = |threads, setting| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| fit(georgia_request(&georgia, setting)))
    };
    let search = || Setting {
        kernel: KernelShape::Gaussian,
        kind: BandwidthKind::Fixed,
        bandwidth: BandwidthChoice::Search(BandwidthCriterion::Aicc),
    };
    // serde_json prints a different text for every different f64
    let text = |threads| serde_json::to_string(&run_with(threads, search()).unwrap()).unwrap();
    assert_eq!(text(8), text(1));

    let singular = || Setting {
        bandwidth: BandwidthChoice::Given(4.0),
        ..PUBLISHED
    };
    assert_eq!(
        run_with(8, singular()).unwrap_err(),
        Error::SingularLocalFit { feature: 1 }
    );
}

#[test]
fn bandwidths_that_cannot_be_fitted_are_errors() {
    let georgia = Georgia::read();
    let error = |kind, bandwidth| {
        let setting = Setting {
            kernel: KernelShape::Bisquare,
            kind,
            bandwidth: BandwidthChoice::Given(bandwidth),
        };
        fit(georgia_request(&georgia, setting)).unwrap_err()
    };
    assert_eq!(
        error(BandwidthKind::Adaptive, 4.0),
        Error::SingularLocalFit { feature: 1 }
    );
    for bandwidth in [0.0, 60.5, 160.0, f64::NAN] {
        assert_eq!(
            error(BandwidthKind::Adaptive, bandwidth),
            Error::BandwidthNotACount { features: 159 }
        );
    }
    for bandwidth in [0.0, -1.0, f64::INFINITY] {
        assert_eq!(
            error(BandwidthKind::Fixed, bandwidth),
            Error::NoBandwidthDistance
        );
    }

    let mut request = on_a_grid(|index| scattered(index, 61), vec![scattered_column()]);
    request.kernel = KernelShape::Gaussian;
    request.bandwidth_kind = BandwidthKind::Fixed;
    request.bandwidth = BandwidthChoice::Given(0.2);
    assert_eq!(fit(request).unwrap_err(), Error::TooFewDegreesOfFreedom);
}

#[test]
fn tables_that_cannot_be_fitted_are_errors() {
    let georgia = Georgia::read();
    let mut request = georgia_request(&georgia, PUBLISHED);
    for coordinate in &mut request.locations.coordinates[45..] {
        *coordinate = None;
    }
    assert_eq!(
        fit(request).unwrap_err(),
        Error::TooFewFeatures {
            features: 45,
            minimum: 49
        }
    );

    let mut request = georgia_request(&georgia, PUBLISHED);
    request.explanatory[0].name = "Pct Pov".to_string();
    request.explanatory[1].name = "Pct_Pov".to_string();
    assert_eq!(
        fit(request).unwrap_err(),
        Error::DuplicateResultColumn {
            column: "gwr_standard_error_Pct_Pov".to_string()
        }
    );
}

fn column(name: &str, values: Vec<f64>) -> Column {
    Column {
        name: name.to_string(),
        values: ColumnValues::Numbers(values.into_iter().map(Some).collect()),
    }
}

fn scattered(index: u32, step: u32) -> f64 {
    f64::from(index * step % 101) / 101.0
}

fn on_a_grid(dependent: impl Fn(u32) -> f64, explanatory: Vec<Column>) -> GwrRequest {
    GwrRequest {
        locations: FeatureLocations {
            coordinates: (0..100)
                .map(|index| Some([f64::from(index % 10), f64::from(index / 10)]))
                .collect(),
            distance: DistanceKind::Planar,
        },
        neighbours: NeighbourRule::Nearest(8),
        dependent: column("y", (0..100).map(dependent).collect()),
        explanatory,
        kernel: KernelShape::Bisquare,
        bandwidth_kind: BandwidthKind::Adaptive,
        bandwidth: BandwidthChoice::Search(BandwidthCriterion::Aicc),
    }
}

fn scattered_column() -> Column {
    column("x", (0..100).map(|index| scattered(index, 37)).collect())
}

fn zone(is_inside: impl Fn(u32) -> bool) -> Column {
    Column {
        name: "zone".to_string(),
        values: ColumnValues::Categories(
            (0..100)
                .map(|index| Some(if is_inside(index) { "in" } else { "out" }.to_string()))
                .collect(),
        ),
    }
}

#[test]
fn one_relationship_everywhere_gives_the_widest_bandwidth() {
    let response = fit(on_a_grid(
        |index| 2.0 * scattered(index, 37) + scattered(index, 61),
        vec![scattered_column()],
    ))
    .unwrap();
    let search = report(&response).bandwidth_search.as_ref().unwrap();
    assert!(search.is_near_upper_limit);
    assert_eq!(search.rejected_count, 0);
}

#[test]
fn bandwidths_that_miss_a_category_are_rejected() {
    let y = |index| scattered(index, 37) + scattered(index, 61);
    // the category fills the two rows of features at y 8 and 9
    let response = fit(on_a_grid(
        y,
        vec![scattered_column(), zone(|index| index >= 80)],
    ))
    .unwrap();
    let report = report(&response);
    let search = report.bandwidth_search.as_ref().unwrap();
    assert!(search.rejected_count > 0);
    assert!(search.candidate_count > search.rejected_count);
    assert!(report.bandwidth > 80.0, "{}", report.bandwidth);
    assert_eq!(report.category_references[0].reference, "out");

    let one_corner = zone(|index| index == 99);
    assert_eq!(
        fit(on_a_grid(y, vec![scattered_column(), one_corner])).unwrap_err(),
        Error::NoUsableBandwidth
    );
}

#[test]
fn local_r2_is_null_where_the_dependent_value_is_the_same_all_around() {
    let mut request = on_a_grid(
        |index| {
            if index < 80 {
                0.1
            } else {
                scattered(index, 61)
            }
        },
        vec![scattered_column()],
    );
    request.bandwidth = BandwidthChoice::Given(20.0);
    let r_squared = optional_numbers(&fit(request).unwrap(), "gwr_local_r2");
    assert_eq!(r_squared[0], None);
    assert!(r_squared[99].is_some());
}
