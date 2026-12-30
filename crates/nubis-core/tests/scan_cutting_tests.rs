use std::path::{Path, PathBuf};

use las::point::{Classification, Format, ScanDirection};
use las::{Builder, Color, GpsTimeType, Point, Reader, Transform, Vector, Vlr, Writer};
use nubis_core::{Error, KeptSide, MetresPerUnit, Outline, Scan, ScanCleaning, ScanCut};

const METRES: MetresPerUnit = MetresPerUnit {
    horizontal: 1.0,
    vertical: 1.0,
};
const WKT: &str = r#"LOCAL_CS["site"]"#;

struct Source {
    format: u8,
    scale: f64,
    offset: f64,
    gps_time_type: GpsTimeType,
    // name, LAS type number and length
    extra: Vec<(&'static str, u8, u16)>,
}

impl Default for Source {
    fn default() -> Self {
        Self {
            format: 7,
            scale: 0.01,
            offset: 500.0,
            gps_time_type: GpsTimeType::Standard,
            extra: Vec::new(),
        }
    }
}

fn extra_bytes_record(attributes: &[(&str, u8, u16)]) -> Vlr {
    let mut data = Vec::new();
    for (name, number, _) in attributes {
        let mut description = [0u8; 192];
        description[2] = *number;
        description[4..4 + name.len()].copy_from_slice(name.as_bytes());
        data.extend(description);
    }
    Vlr {
        user_id: "LASF_Spec".to_string(),
        record_id: 4,
        description: String::new(),
        data,
    }
}

impl Source {
    fn write(&self, path: &Path, points: Vec<Point>) -> PathBuf {
        let mut builder = Builder::from((1, 4));
        builder.point_format = Format::new(self.format).unwrap();
        builder.point_format.extra_bytes = self.extra.iter().map(|(_, _, length)| length).sum();
        builder.gps_time_type = self.gps_time_type;
        let transform = Transform {
            scale: self.scale,
            offset: self.offset,
        };
        builder.transforms = Vector {
            x: transform,
            y: transform,
            z: Transform {
                offset: 0.0,
                ..transform
            },
        };
        if self.format >= 6 {
            builder.vlrs.push(Vlr {
                user_id: "LASF_Projection".to_string(),
                record_id: 2112,
                description: String::new(),
                data: WKT.as_bytes().to_vec(),
            });
        }
        if !self.extra.is_empty() {
            builder.vlrs.push(extra_bytes_record(&self.extra));
        }
        let mut writer = Writer::from_path(path, builder.into_header().unwrap()).unwrap();
        for point in points {
            writer.write_point(point).unwrap();
        }
        writer.close().unwrap();
        path.to_path_buf()
    }
}

fn at(x: f64, y: f64) -> Point {
    Point {
        x,
        y,
        z: 12.5,
        return_number: 2,
        number_of_returns: 3,
        gps_time: Some(1000.0 * x + y),
        color: Some(Color::new(x as u16, y as u16, 65535)),
        ..Point::default()
    }
}

fn square(west: f64, south: f64, side: f64) -> Vec<[f64; 2]> {
    let (east, north) = (west + side, south + side);
    vec![
        [west, south],
        [east, south],
        [east, north],
        [west, north],
        [west, south],
    ]
}

fn points_of(path: &Path) -> Vec<Point> {
    let mut reader = Reader::from_path(path).unwrap();
    let points = reader.read_all().unwrap();
    points.points().map(Result::unwrap).collect()
}

fn places(points: &[Point]) -> Vec<(i64, i64)> {
    points
        .iter()
        .map(|point| (point.x.round() as i64, point.y.round() as i64))
        .collect()
}

// a point on each whole metre from 0 to 20 in both directions
fn field() -> Vec<Point> {
    (0..21 * 21)
        .map(|index| at(f64::from(index % 21), f64::from(index / 21)))
        .collect()
}

#[test]
fn each_point_is_on_one_side_of_an_outline_with_a_hole_and_an_overlap() {
    let directory = tempfile::tempdir().unwrap();
    let source = Source::default().write(&directory.path().join("field.laz"), field());
    let scan = Scan::open(std::slice::from_ref(&source), METRES).unwrap();
    let polygons = vec![
        // 11 x 11 points, without the 3 x 3 inside the hole
        vec![square(0.0, 0.0, 10.0), square(3.0, 3.0, 4.0)],
        // two that overlap, 6 x 6 points each and 3 x 3 in both
        vec![square(12.0, 12.0, 5.0)],
        vec![square(14.0, 14.0, 5.0)],
    ];
    let in_the_outline = |&(x, y): &(i64, i64)| {
        let within = |low: i64, high: i64| (low..=high).contains(&x) && (low..=high).contains(&y);
        (within(0, 10) && !within(4, 6)) || within(12, 17) || within(14, 19)
    };
    let cut = |kept: KeptSide| {
        let file = directory.path().join(format!("{kept:?}.laz"));
        let outline = Outline::new(&polygons).unwrap();
        let count = scan
            .write_as_one_laz(
                &file,
                Some(&ScanCut {
                    outline_in_file_coordinates: outline,
                    kept,
                }),
                None,
            )
            .unwrap();
        let points = points_of(&file);
        assert_eq!(points.len() as u64, count);
        points
    };
    let (inside, outside) = (cut(KeptSide::Inside), cut(KeptSide::Outside));
    assert_eq!(inside.len(), 121 - 9 + 36 + 36 - 16);
    assert!(places(&inside).iter().all(in_the_outline));
    assert_eq!(inside.len() + outside.len(), 21 * 21);
    assert!(!places(&outside).iter().any(in_the_outline));
    let written: Vec<Point> = points_of(&source)
        .into_iter()
        .filter(|point| in_the_outline(&places(std::slice::from_ref(point))[0]))
        .collect();
    assert_eq!(inside, written);
}

#[test]
fn slanted_edges_and_open_rings_cut_where_the_line_runs() {
    let outline = Outline::new(&[vec![vec![[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]]]]).unwrap();
    assert_eq!(outline.west_south_east_north(), [0.0, 0.0, 10.0, 10.0]);
    for inside in [[4.9, 5.0], [5.0, 5.0], [0.0, 10.0], [3.0, 0.0], [0.0, 4.0]] {
        assert!(outline.contains_or_touches(inside), "{inside:?}");
    }
    for outside in [[5.1, 5.0], [-0.1, 5.0], [10.0, 10.0], [3.0, -0.1]] {
        assert!(!outline.contains_or_touches(outside), "{outside:?}");
    }
    assert!(Outline::new(&[]).is_err());
}

#[test]
fn a_cut_without_points_leaves_no_file() {
    let directory = tempfile::tempdir().unwrap();
    let source = Source::default().write(&directory.path().join("field.las"), field());
    let scan = Scan::open(&[source], METRES).unwrap();
    let file = directory.path().join("cut.laz");
    let cut = ScanCut {
        outline_in_file_coordinates: Outline::new(&[vec![square(2.2, 2.2, 0.5)]]).unwrap(),
        kept: KeptSide::Inside,
    };
    let refusal = scan.write_as_one_laz(&file, Some(&cut), None).unwrap_err();
    assert!(matches!(refusal, Error::EmptyCloud));
    assert!(!file.exists());
}

#[test]
fn a_scan_that_ends_too_early_leaves_no_file() {
    let directory = tempfile::tempdir().unwrap();
    let whole = Source::default().write(&directory.path().join("whole.las"), field());
    let cut_off = Source::default().write(&directory.path().join("cut_off.las"), field());
    let bytes = std::fs::metadata(&cut_off).unwrap().len();
    let to_shorten = std::fs::OpenOptions::new()
        .write(true)
        .open(&cut_off)
        .unwrap();
    to_shorten.set_len(bytes - 1000).unwrap();
    let file = directory.path().join("joined.laz");
    let scan = Scan::open(&[whole, cut_off], METRES).unwrap();
    assert!(scan.write_as_one_laz(&file, None, None).is_err());
    assert!(!file.exists());
}

#[test]
fn an_outline_tests_only_the_sides_at_the_height_of_a_point() {
    // a comb with teeth over its whole height, and a circle
    let teeth = (0..1000).map(|corner| [f64::from(corner), f64::from(corner % 2)]);
    let comb = Outline::new(&[vec![teeth.collect()]]).unwrap();
    assert!(comb.sides_tested_per_point() > 990.0);
    let circle = (0..1000).map(|corner| {
        let (sine, cosine) = (f64::from(corner) * std::f64::consts::TAU / 1000.0).sin_cos();
        [cosine, sine]
    });
    let circle = Outline::new(&[vec![circle.collect()]]).unwrap();
    assert!(circle.sides_tested_per_point() < 5.0);
}

#[test]
fn joined_scans_keep_every_attribute_of_every_point() {
    let directory = tempfile::tempdir().unwrap();
    let old = Source {
        format: 1,
        extra: vec![("height", 3, 2)],
        ..Source::default()
    };
    let new = Source {
        format: 8,
        scale: 0.00025,
        offset: 7.0,
        extra: vec![("quality", 1, 1), ("height", 3, 2)],
        ..Source::default()
    };
    let old_point = Point {
        color: None,
        intensity: 40_000,
        classification: Classification::Building,
        scan_direction: ScanDirection::LeftToRight,
        is_edge_of_flight_line: true,
        is_synthetic: true,
        is_withheld: true,
        scan_angle: -17.0,
        user_data: 9,
        point_source_id: 321,
        extra_bytes: vec![1, 2],
        ..at(700.12, 800.34)
    };
    let new_point = Point {
        nir: Some(77),
        return_number: 9,
        number_of_returns: 12,
        scan_angle: 1.5,
        is_key_point: true,
        is_overlap: true,
        scanner_channel: 2,
        classification: Classification::new(200).unwrap(),
        extra_bytes: vec![5, 6, 7],
        ..at(-650.00025, 12.0005)
    };
    let files = [
        old.write(&directory.path().join("old.las"), vec![old_point.clone()]),
        new.write(&directory.path().join("new.laz"), vec![new_point.clone()]),
    ];
    let scan = Scan::open(&files, METRES).unwrap();
    let file = directory.path().join("joined.laz");
    assert_eq!(scan.write_as_one_laz(&file, None, None).unwrap(), 2);

    let header = Reader::from_path(&file).unwrap().header().clone();
    assert_eq!(header.point_format().to_u8().unwrap() & 0b11_1111, 8);
    assert_eq!(header.get_wkt_crs_bytes(), Some(WKT.as_bytes()));
    let joined = points_of(&file);
    let same_place = |one: &Point, other: &Point| {
        [one.x - other.x, one.y - other.y, one.z - other.z]
            .iter()
            .all(|difference| difference.abs() < 1e-6)
    };
    assert!(same_place(&joined[0], &old_point) && same_place(&joined[1], &new_point));
    assert!((joined[0].scan_angle - old_point.scan_angle).abs() < 0.003);
    let moved = |point: &Point, joined: &Point| Point {
        x: joined.x,
        y: joined.y,
        z: joined.z,
        scan_angle: joined.scan_angle,
        ..point.clone()
    };
    // the attributes are height, then quality
    let expected_old = Point {
        color: Some(Color::new(0, 0, 0)),
        // las reads an infrared value of 0 as none
        nir: None,
        extra_bytes: vec![1, 2, 0],
        ..moved(&old_point, &joined[0])
    };
    let expected_new = Point {
        extra_bytes: vec![6, 7, 5],
        ..moved(&new_point, &joined[1])
    };
    assert_eq!(joined, [expected_old, expected_new]);
}

#[test]
fn scans_far_apart_get_a_coarser_scale() {
    let directory = tempfile::tempdir().unwrap();
    let fine = Source {
        scale: 0.0001,
        ..Source::default()
    };
    let far = Source {
        offset: 900_000.0,
        ..Source::default()
    };
    let (near_point, far_point) = (at(500.1234, 500.0), at(900_000.12, 900_000.0));
    let files = [
        fine.write(&directory.path().join("fine.las"), vec![near_point]),
        far.write(&directory.path().join("far.las"), vec![far_point]),
    ];
    let file = directory.path().join("joined.laz");
    let scan = Scan::open(&files, METRES).unwrap();
    scan.write_as_one_laz(&file, None, None).unwrap();
    let joined = points_of(&file);
    assert!((joined[0].x - 500.123).abs() < 1e-6);
    assert!((joined[1].x - 900_000.12).abs() < 1e-6);
}

#[test]
fn a_joined_scan_has_the_system_that_its_format_takes() {
    const GEO_KEY_DIRECTORY: u16 = 34735;
    let directory = tempfile::tempdir().unwrap();
    let old = directory.path().join("old.las");
    let mut builder = Builder::from((1, 2));
    builder.point_format = Format::new(3).unwrap();
    builder.gps_time_type = GpsTimeType::Standard;
    builder.vlrs.push(Vlr {
        user_id: "LASF_Projection".to_string(),
        record_id: GEO_KEY_DIRECTORY,
        description: String::new(),
        data: [1, 1, 0, 1, 3072, 0, 1, 25832u16]
            .iter()
            .flat_map(|number| number.to_le_bytes())
            .collect(),
    });
    let mut writer = Writer::from_path(&old, builder.into_header().unwrap()).unwrap();
    writer.write_point(at(1.0, 2.0)).unwrap();
    writer.close().unwrap();
    let new = Source::default().write(&directory.path().join("new.las"), vec![at(3.0, 4.0)]);
    let file = directory.path().join("joined.laz");
    let scan = Scan::open(&[old, new], METRES).unwrap();
    scan.write_as_one_laz(&file, None, None).unwrap();
    let header = Reader::from_path(&file).unwrap().header().clone();
    assert_eq!(header.get_wkt_crs_bytes(), Some(WKT.as_bytes()));
    assert!(header.has_wkt_crs());

    const GIVEN: &str = r#"LOCAL_CS["given"]"#;
    let cleaned = ScanCleaning::default()
        .write(&scan, directory.path(), None, Some(GIVEN))
        .unwrap();
    scan.write_as_one_laz(&file, None, Some(GIVEN)).unwrap();
    for file in cleaned.files.iter().chain([&file]) {
        let header = Reader::from_path(file).unwrap().header().clone();
        let ended_by_zero = format!("{GIVEN}\0");
        assert_eq!(header.get_wkt_crs_bytes(), Some(ended_by_zero.as_bytes()));
        assert!(header.has_wkt_crs());
        assert!(!header.all_vlrs().any(Vlr::is_geotiff_crs));
    }
}

#[test]
fn points_that_two_scans_share_stay_twice_and_unchanged() {
    let directory = tempfile::tempdir().unwrap();
    let files = ["a.laz", "b.laz"]
        .map(|name| Source::default().write(&directory.path().join(name), field()));
    let scan = Scan::open(&files, METRES).unwrap();
    let file = directory.path().join("joined.laz");
    assert_eq!(
        scan.write_as_one_laz(&file, None, None).unwrap(),
        2 * 21 * 21
    );
    let one = points_of(&files[0]);
    assert_eq!(points_of(&file), [one.clone(), one].concat());
}

#[test]
fn an_attribute_that_a_scan_does_not_have_is_zero_in_its_points() {
    let directory = tempfile::tempdir().unwrap();
    let with_height = Source {
        extra: vec![("height", 3, 2)],
        ..Source::default()
    };
    let high = Point {
        extra_bytes: vec![7, 7],
        ..at(1.0, 2.0)
    };
    let files = [
        with_height.write(&directory.path().join("high.las"), vec![high]),
        Source::default().write(&directory.path().join("plain.las"), vec![at(3.0, 4.0)]),
    ];
    let file = directory.path().join("joined.laz");
    let scan = Scan::open(&files, METRES).unwrap();
    scan.write_as_one_laz(&file, None, None).unwrap();
    let extra: Vec<Vec<u8>> = points_of(&file)
        .into_iter()
        .map(|point| point.extra_bytes)
        .collect();
    assert_eq!(extra, [vec![7, 7], vec![0, 0]]);
}

#[test]
fn scans_whose_values_cannot_be_in_one_file_are_refused() {
    let directory = tempfile::tempdir().unwrap();
    let reason = |other: Source, extra_bytes: Vec<u8>| {
        let first = Source {
            extra: vec![("height", 3, 2)],
            ..Source::default()
        };
        let with = |extra_bytes: Vec<u8>| Point {
            extra_bytes,
            ..at(1.0, 2.0)
        };
        let files = [
            first.write(&directory.path().join("first.las"), vec![with(vec![0, 0])]),
            other.write(&directory.path().join("other.las"), vec![with(extra_bytes)]),
        ];
        let file = directory.path().join("joined.laz");
        let refusal = Scan::open(&files, METRES)
            .unwrap()
            .write_as_one_laz(&file, None, None)
            .unwrap_err();
        assert!(!file.exists());
        refusal.to_string()
    };
    let other_type = Source {
        extra: vec![("height", 4, 2)],
        ..Source::default()
    };
    assert!(reason(other_type, vec![0, 0]).contains("attribute height"));
    // LAS has the length of the type 0 beside the type, and it is 0 here
    let undescribed = Source {
        extra: vec![("unknown", 0, 3)],
        ..Source::default()
    };
    assert!(reason(undescribed, vec![1, 2, 3]).contains("does not describe"));
    let other_clock = Source {
        gps_time_type: GpsTimeType::Week,
        ..Source::default()
    };
    assert!(reason(other_clock, Vec::new()).contains("GPS times"));
}

#[test]
fn an_outline_of_many_long_sides_takes_little_memory() {
    let teeth = (0..10_000).map(|corner| [f64::from(corner), f64::from(corner % 2)]);
    let comb = ScanCut {
        outline_in_file_coordinates: Outline::new(&[vec![teeth.collect()]]).unwrap(),
        kept: KeptSide::Inside,
    };
    let bytes = Scan::cutting_memory_bytes(Some(&comb)) - Scan::cutting_memory_bytes(None);
    assert!(bytes < 1 << 20, "{bytes}");
}

#[test]
fn overlap_points_of_an_old_format_have_the_overlap_flag_after_a_join() {
    const FLAGS_BYTE: usize = 15;
    const OVERLAP_FLAG: u8 = 0b1000;
    let directory = tempfile::tempdir().unwrap();
    let old = Source {
        format: 1,
        ..Source::default()
    };
    let shared = Point {
        is_overlap: true,
        color: None,
        ..at(1.0, 2.0)
    };
    let files = [
        old.write(&directory.path().join("old.las"), vec![shared]),
        Source::default().write(&directory.path().join("new.las"), vec![at(3.0, 4.0)]),
    ];
    let class_in_the_file = |file: &Path| {
        let points = Reader::from_path(file).unwrap().read_all().unwrap();
        let class = points.classification().next().unwrap();
        (class, points.raw_bytes()[FLAGS_BYTE] & OVERLAP_FLAG)
    };
    assert_eq!(class_in_the_file(&files[0]).0, 12);
    let file = directory.path().join("joined.laz");
    let scan = Scan::open(&files, METRES).unwrap();
    scan.write_as_one_laz(&file, None, None).unwrap();
    assert_eq!(class_in_the_file(&file), (1, OVERLAP_FLAG));
}

#[test]
fn scans_in_feet_far_from_the_origin_keep_the_finest_scale() {
    const FEET: MetresPerUnit = MetresPerUnit {
        horizontal: 0.3048,
        vertical: 0.3048,
    };
    let directory = tempfile::tempdir().unwrap();
    let with_scale = |scale: f64| Source {
        scale,
        offset: 17_000_000.0,
        ..Source::default()
    };
    let points = [
        at(17_000_100.001, 17_000_200.002),
        at(17_000_300.000_25, 17_000_400.000_5),
    ];
    let files = [
        with_scale(0.001).write(
            &directory.path().join("coarse.las"),
            vec![points[0].clone()],
        ),
        with_scale(0.00025).write(&directory.path().join("fine.las"), vec![points[1].clone()]),
    ];
    let file = directory.path().join("joined.laz");
    let scan = Scan::open(&files, FEET).unwrap();
    scan.write_as_one_laz(&file, None, None).unwrap();
    let header = Reader::from_path(&file).unwrap().header().clone();
    assert_eq!(header.transforms().x.scale, 0.00025);
    for (joined, source) in points_of(&file).iter().zip(&points) {
        let [x, y] = [joined.x - source.x, joined.y - source.y];
        assert!(x.abs().max(y.abs()) < 1e-6, "{x} {y}");
    }
}
