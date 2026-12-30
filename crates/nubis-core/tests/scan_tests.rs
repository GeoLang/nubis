use std::path::{Path, PathBuf};

use nubis_core::{
    CellStatistic, Classification, MetresPerUnit, PmfParams, Point3, PointCloud, Scan,
    ScanCleaning, ScanRaster, ScanRasterContent, StrayPoints, read_las, write_las, write_laz,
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

fn points_in(path: &Path) -> Vec<Point3> {
    read_las(std::fs::File::open(path).unwrap())
        .unwrap()
        .points()
        .to_vec()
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
fn a_cleaned_scan_has_its_ground_class_and_no_stray_point() {
    let directory = tempfile::tempdir().unwrap();
    let mut points = house();
    points.push(Point3::new(5.0, 5.0, 180.0));
    points.push(Point3::new(30.0, 5.0, 100.0).with_classification(Classification::LowPoint));
    let count = points.len() as u64;
    let file = stored(directory.path(), "source.las", points);
    let scan = Scan::open(&[file], METRES).unwrap();
    let cleaning = ScanCleaning {
        stray_points: Some(StrayPoints {
            neighbours: 8,
            standard_deviations: 6.0,
        }),
        ground: Some(PmfParams::default()),
        ..ScanCleaning::default()
    };
    let cleaned = cleaning.write(&scan, directory.path(), None, None).unwrap();
    assert_eq!(cleaned.files, [directory.path().join("scan.laz")]);
    assert_eq!(cleaned.stray_points, Some(2));
    assert_eq!(cleaned.points_read, count);
    assert_eq!(cleaned.points_written, count - 2);
    assert_eq!(cleaned.ground_points, Some(80 * 80 - 20 * 20));
    let written = points_in(&cleaned.files[0]);
    assert_eq!(written.len() as u64, cleaned.points_written);
    for point in written {
        let is_ground = point.classification == Classification::Ground;
        assert_eq!(is_ground, point.z < 105.0, "{point:?}");
    }
}

#[test]
fn several_files_are_thinned_and_filtered_as_one_scan() {
    let directory = tempfile::tempdir().unwrap();
    let building = |x: f64| Point3::new(x, 0.0, 0.0).with_classification(Classification::Building);
    let files = [
        stored(
            directory.path(),
            "a.las",
            vec![building(0.1), building(0.4), Point3::new(5.5, 0.0, 0.0)],
        ),
        stored(
            directory.path(),
            "b.las",
            vec![building(0.6), building(9.5)],
        ),
        stored(directory.path(), "c.las", vec![Point3::new(7.5, 0.0, 0.0)]),
    ];
    let scan = Scan::open(&files, METRES).unwrap();
    let cleaning = ScanCleaning {
        kept_classes: vec![6],
        spacing: Some(1.0),
        ..ScanCleaning::default()
    };
    let cleaned = cleaning.write(&scan, directory.path(), None, None).unwrap();
    // the third file has nothing left
    assert_eq!(
        cleaned.files,
        ["scan-1.laz", "scan-2.laz"].map(|name| directory.path().join(name))
    );
    let kept: Vec<f64> = cleaned
        .files
        .iter()
        .flat_map(|file| points_in(file))
        .map(|point| point.x)
        .collect();
    assert_eq!(kept.len(), 2);
    assert!((kept[0] - 0.1).abs() < 1e-6 && (kept[1] - 9.5).abs() < 1e-6);

    let nothing = ScanCleaning {
        kept_classes: vec![9],
        ..ScanCleaning::default()
    };
    assert!(nothing.write(&scan, directory.path(), None, None).is_err());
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

#[test]
fn a_scan_without_colors_gets_them_where_the_photo_has_them() {
    let directory = tempfile::tempdir().unwrap();
    let file = stored(
        directory.path(),
        "scan.las",
        vec![Point3::new(1.0, 2.0, 3.0), Point3::new(50.0, 2.0, 4.0)],
    );
    let feet = MetresPerUnit {
        horizontal: 0.3048,
        vertical: 0.3048,
    };
    let scan = Scan::open(&[file], feet).unwrap();
    let mut asked = Vec::new();
    let mut colors = |places: &[[f64; 2]]| {
        asked.extend_from_slice(places);
        Ok(vec![Some([255, 0, 1]), None])
    };
    let cleaned = ScanCleaning::default()
        .write(&scan, directory.path(), Some(&mut colors), None)
        .unwrap();
    assert_eq!(cleaned.colored_points, Some(1));
    // in the feet of the file
    assert!((asked[1][0] - 50.0).abs() < 1e-9 && (asked[1][1] - 2.0).abs() < 1e-9);
    let mut reader = las::Reader::from_path(&cleaned.files[0]).unwrap();
    let points = reader.read_all().unwrap();
    let colors: Vec<_> = points.rgb().unwrap().collect();
    assert_eq!(colors, [(65535, 0, 257), (0, 0, 0)]);
    let heights: Vec<f64> = points.z().collect();
    assert!((heights[0] - 3.0).abs() < 1e-6 && (heights[1] - 4.0).abs() < 1e-6);
}
