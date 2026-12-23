//! Variogram and ordinary kriging numerics, checked against values worked out by hand
//! and against the invariants kriging is supposed to hold.

use nubis_core::{
    Point3, PointCloud, VariogramBin, VariogramModel, empirical_variogram, ordinary_kriging,
};

fn cloud(points: Vec<Point3>) -> PointCloud {
    PointCloud::from_points(points)
}

/// Unit square with a point at each corner, so the grid origin sits on a data point.
fn unit_square(z: [f64; 4]) -> PointCloud {
    cloud(vec![
        Point3::new(0.0, 0.0, z[0]),
        Point3::new(1.0, 0.0, z[1]),
        Point3::new(0.0, 1.0, z[2]),
        Point3::new(1.0, 1.0, z[3]),
    ])
}

fn no_nugget() -> VariogramModel {
    VariogramModel::Spherical {
        nugget: 0.0,
        sill: 10.0,
        range: 5.0,
    }
}

// ── empirical variogram ───────────────────────────────────────────────────

#[test]
fn variogram_semivariance_matches_the_hand_computed_value() {
    // three points on a line, 1 unit apart, z = 0, 2, 4.
    // one bin wide enough for the 1-unit pairs only (the 2-unit pair is at the
    // max lag and is excluded by `dist >= max_lag`).
    let c = cloud(vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.0, 0.0, 2.0),
        Point3::new(2.0, 0.0, 4.0),
    ]);
    let bins = empirical_variogram(&c, 1, 2.0);

    assert_eq!(bins.len(), 1);
    // pairs at distance 1: (0,2) and (2,4), both dz = 2
    assert_eq!(bins[0].count, 2);
    // semivariance = Σdz² / 2n = (4 + 4) / 4 = 2
    assert!(
        (bins[0].semivariance - 2.0).abs() < 1e-12,
        "got {}",
        bins[0].semivariance
    );
    // lag is the bin centre: (0 + 0.5) * 2.0
    assert!((bins[0].lag - 1.0).abs() < 1e-12, "got {}", bins[0].lag);
}

#[test]
fn variogram_of_a_flat_surface_is_zero_everywhere() {
    let mut points = Vec::new();
    for y in 0..6 {
        for x in 0..6 {
            points.push(Point3::new(x as f64, y as f64, 17.5));
        }
    }
    let bins = empirical_variogram(&cloud(points), 5, 6.0);

    assert!(!bins.is_empty());
    for bin in &bins {
        assert!(
            bin.semivariance.abs() < 1e-12,
            "flat surface gave semivariance {} at lag {}",
            bin.semivariance,
            bin.lag
        );
    }
}

#[test]
fn variogram_bin_centres_are_evenly_spaced() {
    let mut points = Vec::new();
    for i in 0..40 {
        points.push(Point3::new(i as f64 * 0.5, 0.0, i as f64));
    }
    let bins = empirical_variogram(&cloud(points), 4, 8.0);

    assert_eq!(bins.len(), 4);
    for (i, bin) in bins.iter().enumerate() {
        let expected = (i as f64 + 0.5) * 2.0;
        assert!(
            (bin.lag - expected).abs() < 1e-12,
            "bin {i} lag {}",
            bin.lag
        );
        assert!(bin.count > 0);
        assert!(bin.semivariance >= 0.0);
    }
}

#[test]
fn variogram_excludes_pairs_beyond_the_max_lag() {
    let c = cloud(vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.0, 0.0, 1.0),
        Point3::new(100.0, 0.0, 500.0),
    ]);
    let bins = empirical_variogram(&c, 2, 2.0);
    let pairs: usize = bins.iter().map(|b| b.count).sum();
    assert_eq!(pairs, 1, "only the 1-unit pair is within the max lag");
}

#[test]
fn variogram_of_a_single_point_has_no_pairs() {
    let c = cloud(vec![Point3::new(0.0, 0.0, 1.0)]);
    assert!(empirical_variogram(&c, 5, 10.0).is_empty());
}

// log(zinc) of the meuse data set, from gstat 2.1.7 with cutoff 1500 and width 100
const MEUSE_BINS: [(usize, f64); 15] = [
    (52, 0.129965935023),
    (263, 0.209115447021),
    (381, 0.295162045664),
    (430, 0.383493805259),
    (475, 0.441166940884),
    (503, 0.521238560094),
    (525, 0.552022339277),
    (565, 0.615367912381),
    (535, 0.677004323813),
    (530, 0.643982387351),
    (487, 0.690509804258),
    (483, 0.671029966332),
    (431, 0.625636005336),
    (419, 0.634190587183),
    (427, 0.564530029464),
];

fn meuse_bins() -> Vec<VariogramBin> {
    MEUSE_BINS
        .iter()
        .enumerate()
        .map(|(index, &(count, semivariance))| VariogramBin {
            lag: (index as f64 + 0.5) * 100.0,
            semivariance,
            count,
        })
        .collect()
}

fn assert_close(name: &str, got: f64, expected: f64) {
    assert!(
        (got / expected - 1.0).abs() < 1e-4,
        "{name} is {got}, expected {expected}"
    );
}

// gstat fit.variogram with fit.method 7, its exponential range times 3

#[test]
fn the_spherical_fit_matches_gstat() {
    let VariogramModel::Spherical {
        nugget,
        sill,
        range,
    } = VariogramModel::fit_spherical(&meuse_bins())
    else {
        panic!("not a spherical model")
    };
    assert_close("nugget", nugget, 0.0845497229865);
    assert_close("sill", sill, 0.57110634258);
    assert_close("range", range, 986.822795559);
}

#[test]
fn the_exponential_fit_matches_gstat() {
    let VariogramModel::Exponential {
        nugget,
        sill,
        range,
    } = VariogramModel::fit_exponential(&meuse_bins())
    else {
        panic!("not an exponential model")
    };
    assert_close("nugget", nugget, 0.0663281467827);
    assert_close("sill", sill, 0.727211617525);
    assert_close("range", range, 1853.25201761);
}

// gstat stops at a range of 681.26, where its SSErr is 15% above that of this scipy minimum
#[test]
fn the_gaussian_fit_matches_scipy_least_squares() {
    let VariogramModel::Gaussian {
        nugget,
        sill,
        range,
    } = VariogramModel::fit_gaussian(&meuse_bins())
    else {
        panic!("not a gaussian model")
    };
    assert_close("nugget", nugget, 0.133190225);
    assert_close("sill", sill, 0.502178252);
    assert_close("range", range, 734.793717);
}

#[test]
fn a_fit_never_has_a_negative_nugget() {
    let mut bins = meuse_bins();
    for bin in &mut bins {
        bin.semivariance -= 0.1;
    }
    let VariogramModel::Exponential { nugget, sill, .. } = VariogramModel::fit_exponential(&bins)
    else {
        panic!("not an exponential model")
    };
    assert_eq!(nugget, 0.0);
    assert!(sill > 0.0);
}

#[test]
fn fit_spherical_falls_back_to_a_usable_model_without_data() {
    match VariogramModel::fit_spherical(&[]) {
        VariogramModel::Spherical { sill, range, .. } => {
            assert!(sill > 0.0);
            assert!(range > 0.0, "a zero range would divide by zero on evaluate");
        }
        other => panic!("expected spherical, got {other:?}"),
    }
}

#[test]
fn fitted_model_is_non_decreasing_in_distance() {
    let mut points = Vec::new();
    for i in 0..30 {
        let x = i as f64;
        points.push(Point3::new(x, 0.0, x * 0.3));
    }
    let bins = empirical_variogram(&cloud(points), 6, 12.0);
    let model = VariogramModel::fit_spherical(&bins);

    let mut previous = model.evaluate(0.0);
    for step in 1..60 {
        let value = model.evaluate(step as f64 * 0.5);
        assert!(
            value >= previous - 1e-12,
            "variogram dropped at h={}: {value} < {previous}",
            step as f64 * 0.5
        );
        previous = value;
    }
}

#[test]
fn model_evaluate_hits_the_documented_values() {
    let spherical = VariogramModel::Spherical {
        nugget: 1.0,
        sill: 9.0,
        range: 4.0,
    };
    assert!(spherical.evaluate(0.0).abs() < 1e-12, "gamma(0) must be 0");
    // at h = range the spherical model reaches nugget + sill
    assert!((spherical.evaluate(4.0) - 10.0).abs() < 1e-12);
    assert!(
        (spherical.evaluate(400.0) - 10.0).abs() < 1e-12,
        "flat past range"
    );
    // at h = range/2: 1 + 9 * (1.5*0.5 - 0.5*0.125) = 1 + 9*0.6875 = 7.1875
    assert!((spherical.evaluate(2.0) - 7.1875).abs() < 1e-12);

    let exponential = VariogramModel::Exponential {
        nugget: 0.0,
        sill: 8.0,
        range: 3.0,
    };
    assert!(exponential.evaluate(0.0).abs() < 1e-12);
    // at h = range: 8 * (1 - e^-3)
    let expected = 8.0 * (1.0 - (-3.0f64).exp());
    assert!((exponential.evaluate(3.0) - expected).abs() < 1e-12);

    let gaussian = VariogramModel::Gaussian {
        nugget: 0.0,
        sill: 8.0,
        range: 3.0,
    };
    assert!(gaussian.evaluate(0.0).abs() < 1e-12);
    assert!((gaussian.evaluate(3.0) - expected).abs() < 1e-12);
}

// ── ordinary kriging ──────────────────────────────────────────────────────

#[test]
fn kriging_of_a_constant_field_returns_that_constant() {
    // the kriging weights are constrained to sum to 1, so a field that is 42
    // everywhere must krige to 42 in every cell that gets a value
    let mut points = Vec::new();
    for y in 0..5 {
        for x in 0..5 {
            points.push(Point3::new(x as f64, y as f64, 42.0));
        }
    }
    let grid = ordinary_kriging(&cloud(points), &no_nugget(), 1.0, 3.0);

    let valued: Vec<f64> = grid.data.iter().copied().filter(|v| !v.is_nan()).collect();
    assert!(!valued.is_empty(), "no cell was estimated");
    for v in valued {
        assert!((v - 42.0).abs() < 1e-6, "constant field kriged to {v}");
    }
}

#[test]
fn kriging_reproduces_the_data_value_at_a_data_location() {
    // with a zero nugget, ordinary kriging is an exact interpolator: the grid
    // origin sits on the (0,0) point, so that cell must come back as its z
    let grid = ordinary_kriging(&unit_square([5.0, 9.0, 11.0, 20.0]), &no_nugget(), 1.0, 3.0);
    assert!(
        (grid.data[0] - 5.0).abs() < 1e-6,
        "corner cell was {} not 5.0",
        grid.data[0]
    );
}

#[test]
fn kriging_estimates_stay_within_the_range_of_the_inputs() {
    let z = [5.0, 9.0, 11.0, 20.0];
    let grid = ordinary_kriging(&unit_square(z), &no_nugget(), 0.25, 3.0);

    let lo = z.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut estimated = 0;
    for v in grid.data.iter().copied().filter(|v| !v.is_nan()) {
        // ordinary kriging can overshoot slightly, but not wildly
        assert!(
            v > lo - 5.0 && v < hi + 5.0,
            "estimate {v} is far outside the input range {lo}..{hi}"
        );
        estimated += 1;
    }
    assert!(estimated > 0);
}

#[test]
fn kriging_grid_geometry_follows_the_cloud_bounds() {
    let c = cloud(vec![
        Point3::new(10.0, 20.0, 1.0),
        Point3::new(13.0, 20.0, 2.0),
        Point3::new(10.0, 24.0, 3.0),
        Point3::new(13.0, 24.0, 4.0),
    ]);
    let grid = ordinary_kriging(&c, &no_nugget(), 1.0, 10.0);

    assert!((grid.origin_x - 10.0).abs() < 1e-12);
    assert!((grid.origin_y - 20.0).abs() < 1e-12);
    assert_eq!(grid.cell_size, 1.0);
    assert_eq!(grid.width, 4, "3 units across at 1.0 plus the closing node");
    assert_eq!(grid.height, 5, "4 units up at 1.0 plus the closing node");
    assert_eq!(grid.data.len(), grid.width * grid.height);
}

#[test]
fn kriging_leaves_cells_with_too_few_neighbours_unestimated() {
    // two far-apart pairs, and a search radius that never reaches three points
    let c = cloud(vec![
        Point3::new(0.0, 0.0, 1.0),
        Point3::new(0.5, 0.0, 2.0),
        Point3::new(50.0, 50.0, 3.0),
        Point3::new(50.5, 50.0, 4.0),
    ]);
    let grid = ordinary_kriging(&c, &no_nugget(), 5.0, 1.0);
    assert!(
        grid.data.iter().all(|v| v.is_nan()),
        "no cell has three neighbours within the radius"
    );
}

#[test]
fn kriging_survives_duplicate_points() {
    // identical points make two rows of the kriging matrix equal, so the solve
    // must fail cleanly and leave the cell empty rather than panic or return NaN maths
    let c = cloud(vec![
        Point3::new(0.0, 0.0, 5.0),
        Point3::new(0.0, 0.0, 5.0),
        Point3::new(0.0, 0.0, 5.0),
        Point3::new(1.0, 1.0, 7.0),
    ]);
    let grid = ordinary_kriging(&c, &no_nugget(), 0.5, 5.0);
    for v in &grid.data {
        assert!(v.is_nan() || v.is_finite(), "got a non-finite estimate {v}");
    }
}

#[test]
fn kriging_survives_collinear_points() {
    let points: Vec<Point3> = (0..8)
        .map(|i| Point3::new(i as f64, 0.0, 10.0 + i as f64))
        .collect();
    let grid = ordinary_kriging(&cloud(points), &no_nugget(), 1.0, 4.0);

    assert_eq!(grid.height, 1, "a line of points is one row tall");
    for v in &grid.data {
        assert!(v.is_nan() || v.is_finite());
    }
}

#[test]
fn kriging_of_an_empty_cloud_produces_an_empty_grid() {
    let grid = ordinary_kriging(&PointCloud::new(), &no_nugget(), 1.0, 5.0);
    assert!(
        grid.data.iter().all(|v| v.is_nan()),
        "nothing to interpolate from"
    );
}

#[test]
fn kriging_respects_the_search_radius() {
    // a distant high point must not influence the cells near the origin cluster
    let mut points = vec![Point3::new(100.0, 100.0, 9_999.0)];
    for y in 0..4 {
        for x in 0..4 {
            points.push(Point3::new(x as f64, y as f64, 20.0));
        }
    }
    let grid = ordinary_kriging(&cloud(points), &no_nugget(), 1.0, 2.0);

    // the cell at the cluster corner only sees the 20.0 points
    assert!(
        (grid.data[0] - 20.0).abs() < 1e-6,
        "corner cell was {}",
        grid.data[0]
    );
}
