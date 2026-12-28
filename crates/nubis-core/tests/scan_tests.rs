use std::path::{Path, PathBuf};

use nubis_core::{
    CellStatistic, Classification, MetresPerUnit, PmfParams, Point3, PointCloud, Scan, ScanRaster,
    ScanRasterContent, write_las, write_laz,
};

const METRES: MetresPerUnit = MetresPerUnit {
    horizontal: 1.0,
    vertical: 1.0,
};

fn stored(directory: &Path, name: &str, points: Vec<Point3>) -> PathBuf {
    let path = directory.join(name);
    let mut file = std::fs::File::create(&path).unwrap();
    let cloud = PointCloud::from_points(points);
    match name.ends_with("laz") {
        true => write_laz(&cloud, &mut file).unwrap(),
        false => write_las(&cloud, &mut file).unwrap(),
    }
    path
}

fn raster(content: ScanRasterContent, cell_size: f64) -> ScanRaster {
    ScanRaster {
        content,
        cell_size,
        ground_filter: PmfParams::default(),
        largest_gap: 20.0,
    }
}

fn heights(statistic: CellStatistic, above_ground: bool) -> ScanRasterContent {
    ScanRasterContent::Heights {
        statistic,
        above_ground,
    }
}

// flat ground at 100, a roof of 10 x 10 at 106, points every half metre
fn house() -> Vec<Point3> {
    (0..80 * 80)
        .map(|index| {
            let (x, y) = (
                f64::from(index % 80) * 0.5 + 0.25,
                f64::from(index / 80) * 0.5 + 0.25,
            );
            let is_roof = (15.0..25.0).contains(&x) && (15.0..25.0).contains(&y);
            Point3::new(x, y, if is_roof { 106.0 } else { 100.0 })
        })
        .collect()
}

#[test]
fn each_statistic_of_a_cell_can_be_worked_out_by_hand() {
    let directory = tempfile::tempdir().unwrap();
    let noise = Classification::HighNoise;
    let file = stored(
        directory.path(),
        "scan.las",
        vec![
            Point3::new(0.5, 1.5, 1.0),
            Point3::new(0.6, 1.4, 2.0),
            Point3::new(0.7, 1.6, 6.0),
            Point3::new(0.7, 1.6, 90.0).with_classification(noise),
            Point3::new(1.5, 0.5, 5.0),
        ],
    );
    let scan = Scan::open(&[file], METRES).unwrap();
    let cells = |statistic| {
        let computed = raster(heights(statistic, false), 1.0)
            .compute(&scan)
            .unwrap();
        assert_eq!((computed.grid.west, computed.grid.north), (0.0, 2.0));
        assert_eq!((computed.grid.columns, computed.grid.rows), (2, 2));
        assert!(computed.cells[2].is_nan() || computed.cells[2] == 0.0);
        [computed.cells[0], computed.cells[3]]
    };
    assert_eq!(cells(CellStatistic::Points), [3.0, 1.0]);
    assert_eq!(cells(CellStatistic::Lowest), [1.0, 5.0]);
    assert_eq!(cells(CellStatistic::Highest), [6.0, 5.0]);
    assert_eq!(cells(CellStatistic::Mean), [3.0, 5.0]);
    // 4, 1 and 9 over three points
    let [spread, of_one] = cells(CellStatistic::StandardDeviation);
    assert!((spread - (14f32 / 3.0).sqrt()).abs() < 1e-6);
    assert_eq!(of_one, 0.0);
    // rank 1.5 of 0 to 2 is halfway between 2 and 6
    assert_eq!(cells(CellStatistic::Percentile(75.0)), [4.0, 5.0]);
    assert_eq!(cells(CellStatistic::Percentile(100.0)), [6.0, 5.0]);
}

#[test]
fn the_terrain_model_has_no_house_and_the_surface_model_has_it() {
    let directory = tempfile::tempdir().unwrap();
    let file = stored(directory.path(), "scan.laz", house());
    let scan = Scan::open(&[file], METRES).unwrap();
    let middle = |content| {
        let computed = raster(content, 1.0).compute(&scan).unwrap();
        assert_eq!((computed.grid.columns, computed.grid.rows), (40, 40));
        (computed.cells[20 * 40 + 20], computed.ground_points)
    };
    let (terrain, ground) = middle(ScanRasterContent::TerrainModel);
    assert!((terrain - 100.0).abs() < 0.01, "{terrain}");
    let ground = ground.unwrap();
    assert!(ground.found_by_the_filter);
    assert_eq!(ground.count, 80 * 80 - 20 * 20);
    assert_eq!(middle(ScanRasterContent::SurfaceModel), (106.0, None));
    let (above_ground, _) = middle(heights(CellStatistic::Highest, true));
    assert!((above_ground - 6.0).abs() < 0.01, "{above_ground}");
}

#[test]
fn the_ground_class_of_a_scan_is_used_instead_of_the_filter() {
    let directory = tempfile::tempdir().unwrap();
    let points = house()
        .into_iter()
        .map(|point| match point.z > 105.0 {
            // a deck that its maker counts as ground
            true => point.with_classification(Classification::Ground),
            false => point,
        })
        .collect();
    let file = stored(directory.path(), "scan.las", points);
    let scan = Scan::open(&[file], METRES).unwrap();
    let computed = raster(ScanRasterContent::TerrainModel, 1.0)
        .compute(&scan)
        .unwrap();
    assert_eq!(computed.cells[20 * 40 + 20], 106.0);
    assert!(computed.cells[0].is_nan());
    assert!(!computed.ground_points.unwrap().found_by_the_filter);
}

#[test]
fn a_scan_in_feet_gives_metres() {
    let directory = tempfile::tempdir().unwrap();
    let file = stored(
        directory.path(),
        "scan.las",
        vec![Point3::new(0.0, 0.0, 10.0), Point3::new(100.0, 100.0, 20.0)],
    );
    let feet = MetresPerUnit {
        horizontal: 0.3048,
        vertical: 0.3048,
    };
    let scan = Scan::open(&[file], feet).unwrap();
    let computed = raster(heights(CellStatistic::Highest, false), 10.0)
        .compute(&scan)
        .unwrap();
    assert_eq!((computed.grid.columns, computed.grid.rows), (4, 4));
    assert!((computed.cells[3] - 6.096).abs() < 1e-4);
}

#[test]
fn a_scan_with_points_outside_its_header_is_refused() {
    let directory = tempfile::tempdir().unwrap();
    let file = stored(
        directory.path(),
        "scan.las",
        vec![Point3::new(0.0, 0.0, 0.0), Point3::new(10.0, 10.0, 0.0)],
    );
    let mut bytes = std::fs::read(&file).unwrap();
    // the highest x, at byte 179 of a LAS header
    bytes[179..187].copy_from_slice(&5f64.to_le_bytes());
    std::fs::write(&file, bytes).unwrap();
    let scan = Scan::open(&[file], METRES).unwrap();
    let error = raster(ScanRasterContent::SurfaceModel, 1.0)
        .compute(&scan)
        .unwrap_err();
    assert!(error.to_string().contains("outside the extent"), "{error}");
}
