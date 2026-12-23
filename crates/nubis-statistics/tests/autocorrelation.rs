mod georgia;

use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use georgia::Georgia;
use nubis_statistics::{
    Column, ColumnValues, DistanceKind, Error, FeatureLocations, LocalMoranClass, MoranTest,
    NeighbourRule, Report, ResultValues, StatisticsRequest, StatisticsResponse, ValueRequest, run,
};

const FEATURE_LIMIT: usize = 1000;

fn georgia_request(neighbours: NeighbourRule) -> ValueRequest {
    let georgia = Georgia::read();
    ValueRequest {
        locations: georgia.planar(),
        neighbours,
        value: georgia.column("PctBach"),
    }
}

fn moran(request: ValueRequest) -> Result<MoranTest, Error> {
    let Report::MoransI(report) = run(&StatisticsRequest::MoransI(request), FEATURE_LIMIT)?.report
    else {
        panic!("not a Moran's I report");
    };
    Ok(report.moran)
}

fn result_numbers(response: &StatisticsResponse, name: &str) -> Vec<f64> {
    let column = response
        .columns
        .iter()
        .find(|column| column.name == name)
        .unwrap();
    let ResultValues::Numbers(values) = &column.values else {
        panic!("{name} is not a number column");
    };
    values.iter().map(|value| value.unwrap()).collect()
}

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} is not {expected}"
    );
}

fn county(area_key: f64) -> usize {
    Georgia::read()
        .values("AreaKey")
        .iter()
        .position(|key| *key == area_key)
        .unwrap()
}

fn highest(values: &[f64]) -> usize {
    (0..values.len())
        .max_by(|left, right| values[*left].total_cmp(&values[*right]))
        .unwrap()
}

#[test]
fn two_pairs_have_a_hand_computed_moran() {
    let test = moran(ValueRequest {
        locations: FeatureLocations {
            coordinates: [0.0, 1.0, 10.0, 11.0].map(|x| Some([x, 0.0])).to_vec(),
            distance: DistanceKind::Planar,
        },
        neighbours: NeighbourRule::Nearest(1),
        value: Column {
            name: "value".to_string(),
            values: ColumnValues::Numbers([1.0, 2.0, 3.0, 4.0].map(Some).to_vec()),
        },
    })
    .unwrap();
    assert_close(test.i, 0.6, 1e-12);
    assert_close(test.expected, -1.0 / 3.0, 1e-12);
}

#[test]
fn georgia_moran_matches_esda() {
    let test = moran(georgia_request(NeighbourRule::Nearest(8))).unwrap();
    assert_close(test.i, 0.1799470, 1e-7);
    assert_close(test.z, 5.092059, 1e-6);
    assert_close(test.p, 3.54e-7, 1e-9);
}

#[test]
fn georgia_local_moran_matches_esda() {
    let request = StatisticsRequest::LocalMoransI(georgia_request(NeighbourRule::Nearest(8)));
    let response = run(&request, FEATURE_LIMIT).unwrap();
    let local_i = result_numbers(&response, "local_moran_i");
    let z_scores = result_numbers(&response, "local_moran_z");
    for (area_key, expected_i, expected_z) in [
        (13001.0, 0.187032, 1.132019),
        (13153.0, -0.083238, -0.255971),
        (13321.0, 0.024652, 0.102607),
    ] {
        assert_close(local_i[county(area_key)], expected_i, 1e-6);
        assert_close(z_scores[county(area_key)], expected_z, 1e-6);
    }
    assert_eq!(highest(&local_i), county(13089.0));
    assert_close(local_i[county(13089.0)], 5.782558, 1e-6);

    let ResultValues::LocalMoranClasses(classes) = &response.columns.last().unwrap().values else {
        panic!("the last column has the classes");
    };
    assert_eq!(classes[county(13089.0)], Some(LocalMoranClass::HighHigh));
    assert_eq!(classes[county(13001.0)], None);

    let Report::LocalMoransI(report) = response.report else {
        panic!("not a local Moran's I report");
    };
    assert_eq!(report.uncorrected_significant_count, 20);
    assert_eq!(report.high_high_count, 8);
    assert_eq!(report.low_high_count, 2);
    assert_eq!(report.high_low_count, 0);
    assert_eq!(report.low_low_count, 0);
    assert_eq!(classes.iter().flatten().count(), 10);
}

#[test]
fn georgia_hot_spots_match_esda() {
    let request = StatisticsRequest::GetisOrdGiStar(georgia_request(NeighbourRule::Nearest(8)));
    let response = run(&request, FEATURE_LIMIT).unwrap();
    let z_scores = result_numbers(&response, "gi_star_z");
    for (area_key, expected) in [
        (13001.0, -1.230368),
        (13153.0, 0.046714),
        (13321.0, -0.362916),
        (13089.0, 5.468290),
    ] {
        assert_close(z_scores[county(area_key)], expected, 1e-6);
    }
    assert_eq!(highest(&z_scores), county(13089.0));

    let Report::GetisOrdGiStar(report) = response.report else {
        panic!("not a hot spot report");
    };
    assert_eq!(report.uncorrected_significant_count, 21);
    assert_eq!(report.hot_spot_count, 9);
    assert_eq!(report.cold_spot_count, 0);
}

#[test]
fn a_single_different_value_has_no_local_test() {
    let mut values = [1.0; 6];
    values[2] = 4.0;
    let request = StatisticsRequest::LocalMoransI(ValueRequest {
        locations: FeatureLocations {
            coordinates: (0..6).map(|x| Some([f64::from(x), 0.0])).collect(),
            distance: DistanceKind::Planar,
        },
        neighbours: NeighbourRule::Nearest(2),
        value: Column {
            name: "value".to_string(),
            values: ColumnValues::Numbers(values.map(Some).to_vec()),
        },
    });
    let response = run(&request, FEATURE_LIMIT).unwrap();
    assert_eq!(result_numbers(&response, "local_moran_p")[2], 1.0);
}

#[test]
fn a_great_circle_band_is_in_meters() {
    // the neighbours are one degree of the equator apart, 111,195 m
    let request = |reach: f64| ValueRequest {
        locations: FeatureLocations {
            coordinates: (0..6).map(|x| Some([f64::from(x), 0.0])).collect(),
            distance: DistanceKind::GreatCircle,
        },
        neighbours: NeighbourRule::Within(reach),
        value: Column {
            name: "value".to_string(),
            values: ColumnValues::Numbers([1.0, 2.0, 3.0, 4.0, 5.0, 7.0].map(Some).to_vec()),
        },
    };
    assert!(moran(request(111_196.0)).unwrap().i > 0.0);
    assert_eq!(
        moran(request(111_194.0)).unwrap_err(),
        Error::IsolatedFeatures { features: 6 }
    );
}

#[test]
fn neighbour_rules_that_cannot_be_tested_are_errors() {
    assert_eq!(
        moran(georgia_request(NeighbourRule::Within(1.0))).unwrap_err(),
        Error::IsolatedFeatures { features: 159 }
    );
    assert_eq!(
        moran(georgia_request(NeighbourRule::Within(1e9))).unwrap_err(),
        Error::EveryFeatureIsNeighbour { features: 159 }
    );
    assert_eq!(
        moran(georgia_request(NeighbourRule::Nearest(158))).unwrap_err(),
        Error::EveryFeatureIsNeighbour { features: 159 }
    );
    assert_eq!(
        moran(georgia_request(NeighbourRule::Nearest(0))).unwrap_err(),
        Error::NoNeighbours
    );
}

#[test]
fn too_many_nearest_neighbours_are_refused_before_the_search() {
    const FEATURES: u32 = 50_000;
    const SCATTER: u32 = 7_919;
    // the search takes minutes for this many neighbours in scattered order
    const REFUSAL_DEADLINE: Duration = Duration::from_secs(20);
    let request = ValueRequest {
        locations: FeatureLocations {
            coordinates: (0..FEATURES)
                .map(|feature| Some([f64::from(feature * SCATTER % FEATURES), 0.0]))
                .collect(),
            distance: DistanceKind::Planar,
        },
        neighbours: NeighbourRule::Nearest(FEATURES as usize - 2),
        value: Column {
            name: "value".to_string(),
            values: ColumnValues::Numbers((0..FEATURES).map(|x| Some(f64::from(x))).collect()),
        },
    };
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        sender.send(run(&StatisticsRequest::MoransI(request), FEATURES as usize).map(|_| ()))
    });
    assert_eq!(
        receiver.recv_timeout(REFUSAL_DEADLINE),
        Ok(Err(Error::TooManyPairs { limit: 20_000_000 }))
    );
}

#[test]
fn a_value_that_scores_the_same_wherever_it_is_has_no_moran_test() {
    let pairs = [0.0, 1.0, 10.0, 11.0, 20.0, 21.0].map(|x| Some([x, 0.0]));
    let result = moran(ValueRequest {
        locations: FeatureLocations {
            coordinates: pairs.to_vec(),
            distance: DistanceKind::Planar,
        },
        neighbours: NeighbourRule::Nearest(1),
        value: Column {
            name: "value".to_string(),
            values: ColumnValues::Numbers([1.0, 0.0, 0.0, 0.0, 0.0, 0.0].map(Some).to_vec()),
        },
    });
    assert_eq!(
        result.unwrap_err(),
        Error::SameInEveryArrangement {
            column: "value".to_string()
        }
    );
}
