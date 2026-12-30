//! LAS reading and writing against hand-built files.
//!
//! The fixtures are assembled byte by byte, so the reader and the writer are not only
//! tested against each other.

use nubis_core::{
    Classification, LasHeader, Point3, PointCloud, read_las, read_las_with_records, write_las,
    write_laz,
};
use std::io::Cursor;

const HEADER_LEN: usize = 227;

fn record_len(point_format: u8) -> usize {
    match point_format {
        0 => 20,
        1 => 28,
        2 => 26,
        3 => 34,
        other => panic!("no record length for format {other}"),
    }
}

/// A point as it is stored on disk: raw coordinates, intensity, and the packed
/// classification byte (class in bits 0-4, flags in bits 5-7).
struct RawPoint {
    x: i32,
    y: i32,
    z: i32,
    intensity: u16,
    class_byte: u8,
}

/// Assemble a LAS 1.2 file with the given point format.
fn las_bytes(point_format: u8, scale: f64, offset: f64, points: &[RawPoint]) -> Vec<u8> {
    let len = record_len(point_format);
    let mut buf = vec![0u8; HEADER_LEN];

    buf[0..4].copy_from_slice(b"LASF");
    buf[24] = 1;
    buf[25] = 2;
    buf[94..96].copy_from_slice(&(HEADER_LEN as u16).to_le_bytes());
    buf[96..100].copy_from_slice(&(HEADER_LEN as u32).to_le_bytes());
    buf[104] = point_format;
    buf[105..107].copy_from_slice(&(len as u16).to_le_bytes());
    buf[107..111].copy_from_slice(&(points.len() as u32).to_le_bytes());
    for i in 0..3 {
        let at = 131 + i * 8;
        buf[at..at + 8].copy_from_slice(&scale.to_le_bytes());
    }
    for i in 0..3 {
        let at = 155 + i * 8;
        buf[at..at + 8].copy_from_slice(&offset.to_le_bytes());
    }

    for p in points {
        let mut rec = vec![0u8; len];
        rec[0..4].copy_from_slice(&p.x.to_le_bytes());
        rec[4..8].copy_from_slice(&p.y.to_le_bytes());
        rec[8..12].copy_from_slice(&p.z.to_le_bytes());
        rec[12..14].copy_from_slice(&p.intensity.to_le_bytes());
        rec[14] = 0x11;
        rec[15] = p.class_byte;
        buf.extend_from_slice(&rec);
    }

    buf
}

fn raw(x: i32, y: i32, z: i32, class_byte: u8) -> RawPoint {
    RawPoint {
        x,
        y,
        z,
        intensity: 0,
        class_byte,
    }
}

fn roundtrip(cloud: &PointCloud) -> PointCloud {
    let mut buf = Vec::new();
    write_las(cloud, &mut buf).expect("write");
    read_las(Cursor::new(buf)).expect("read")
}

// ── the reader on files nubis does not write ──────────────────────────────

#[test]
fn reads_every_supported_point_format() {
    // same three points in each format, only the record length differs
    let points = [
        raw(100, 200, 300, 2),
        raw(-500, 1500, 42, 6),
        raw(0, 0, -750, 5),
    ];

    for format in [0u8, 1, 2, 3] {
        let bytes = las_bytes(format, 0.01, 0.0, &points);
        let cloud = read_las(Cursor::new(bytes)).unwrap_or_else(|e| {
            panic!("format {format} failed to read: {e}");
        });

        assert_eq!(cloud.len(), 3, "format {format} point count");
        let p = cloud.points();
        assert!((p[0].x - 1.0).abs() < 1e-9, "format {format} x");
        assert!((p[0].y - 2.0).abs() < 1e-9, "format {format} y");
        assert!((p[0].z - 3.0).abs() < 1e-9, "format {format} z");
        assert!((p[1].x - -5.0).abs() < 1e-9, "format {format} negative x");
        assert!((p[2].z - -7.5).abs() < 1e-9, "format {format} negative z");
        assert_eq!(p[1].classification, Classification::Building);
        assert_eq!(p[2].classification, Classification::HighVegetation);
    }
}

#[test]
fn applies_scale_and_offset_from_the_header() {
    // raw 12345 at scale 0.001 with offset 500000 is 500012.345
    let bytes = las_bytes(0, 0.001, 500_000.0, &[raw(12_345, 12_345, 12_345, 2)]);
    let cloud = read_las(Cursor::new(bytes)).unwrap();
    let p = cloud.points()[0];
    assert!((p.x - 500_012.345).abs() < 1e-6, "got {}", p.x);
    assert!((p.z - 500_012.345).abs() < 1e-6);
}

#[test]
fn classification_flag_bits_do_not_corrupt_the_class() {
    // bits 5-7 are the synthetic / key-point / withheld flags, not part of the class
    for flags in [0x00u8, 0x20, 0x40, 0x80, 0xe0] {
        let bytes = las_bytes(
            0,
            0.01,
            0.0,
            &[raw(0, 0, 0, 2 | flags), raw(1, 1, 1, 6 | flags)],
        );
        let cloud = read_las(Cursor::new(bytes)).unwrap();
        assert_eq!(
            cloud.points()[0].classification,
            Classification::Ground,
            "ground point misread with flags {flags:#04x}"
        );
        assert_eq!(
            cloud.points()[1].classification,
            Classification::Building,
            "building point misread with flags {flags:#04x}"
        );
    }
}

#[test]
fn class_codes_without_a_name_keep_their_value() {
    for code in [8u8, 12, 13, 20, 31] {
        let bytes = las_bytes(0, 0.01, 0.0, &[raw(0, 0, 0, code)]);
        let cloud = read_las(Cursor::new(bytes)).unwrap();
        assert_eq!(
            cloud.points()[0].classification,
            Classification::Other(code),
            "code {code} was not carried through"
        );
    }
}

#[test]
fn roundtrip_preserves_every_class_code_the_field_can_hold() {
    // the class is 5 bits, so 0-31 must all survive read, write, and read again
    let points: Vec<RawPoint> = (0..=31u8)
        .map(|code| raw(code as i32, 0, 0, code))
        .collect();
    let cloud = read_las(Cursor::new(las_bytes(0, 0.01, 0.0, &points))).unwrap();
    assert_eq!(cloud.len(), 32);

    let back = roundtrip(&cloud);
    assert_eq!(back.len(), 32);
    for (i, point) in back.points().iter().enumerate() {
        let code = i as u8;
        assert_eq!(
            point.classification,
            Classification::from_u8(code),
            "code {code} did not survive the round trip"
        );
        assert_eq!(
            point.classification.to_u8(),
            code,
            "code {code} changed value"
        );
    }
}

#[test]
fn named_codes_still_map_to_their_own_variants() {
    // Other is only for codes with no name, it must not swallow the named ones
    for (code, expected) in [
        (0u8, Classification::Unclassified),
        (1, Classification::Unknown),
        (2, Classification::Ground),
        (7, Classification::LowPoint),
        (9, Classification::Water),
        (17, Classification::BridgeDeck),
        (18, Classification::HighNoise),
    ] {
        assert_eq!(Classification::from_u8(code), expected);
        assert_eq!(expected.to_u8(), code);
    }
}

#[test]
fn an_out_of_range_class_cannot_reach_the_flag_bits() {
    // the field is 5 bits wide, so a hand-built code above 31 must not corrupt
    // the synthetic / key-point / withheld flags packed into the same byte
    let cloud = PointCloud::from_points(vec![
        Point3::new(0.0, 0.0, 0.0).with_classification(Classification::Other(200)),
    ]);
    let mut buf = Vec::new();
    write_las(&cloud, &mut buf).unwrap();
    assert_eq!(buf[HEADER_LEN + 15] & 0xe0, 0, "flag bits were written");
}

#[test]
fn rejects_a_file_without_the_lasf_signature() {
    let mut bytes = las_bytes(0, 0.01, 0.0, &[raw(0, 0, 0, 2)]);
    bytes[0..4].copy_from_slice(b"XXXX");
    assert!(read_las(Cursor::new(bytes)).is_err());
}

#[test]
fn rejects_a_point_format_the_spec_does_not_have() {
    let mut bytes = las_bytes(0, 0.01, 0.0, &[raw(0, 0, 0, 2)]);
    bytes[104] = 11;
    let err = read_las(Cursor::new(bytes)).unwrap_err().to_string();
    assert!(err.contains("invalid format number: 11"), "got: {err}");
}

#[test]
fn rejects_a_file_truncated_mid_point_record() {
    let mut bytes = las_bytes(0, 0.01, 0.0, &[raw(0, 0, 0, 2), raw(1, 1, 1, 2)]);
    bytes.truncate(bytes.len() - 8); // second record is now short
    assert!(read_las(Cursor::new(bytes)).is_err());
}

#[test]
fn rejects_a_header_shorter_than_the_public_block() {
    let bytes = vec![0u8; 100];
    assert!(LasHeader::new(Cursor::new(bytes)).is_err());
}

#[test]
fn header_reports_the_declared_point_count_and_format() {
    let bytes = las_bytes(1, 0.01, 0.0, &[raw(0, 0, 0, 2), raw(1, 1, 1, 2)]);
    let header = LasHeader::new(Cursor::new(bytes)).unwrap();
    assert_eq!(header.version().to_string(), "1.2");
    assert_eq!(header.point_format().to_u8().unwrap(), 1);
    assert_eq!(header.point_format().len(), 28);
    assert_eq!(header.number_of_points(), 2);
}

// ── the writer ────────────────────────────────────────────────────────────

#[test]
fn writes_the_header_size_field() {
    // regression: leaving this at 0 makes every other LAS reader reject the file
    let cloud = PointCloud::from_points(vec![Point3::new(1.0, 2.0, 3.0)]);
    let mut buf = Vec::new();
    write_las(&cloud, &mut buf).unwrap();

    let header_size = u16::from_le_bytes([buf[94], buf[95]]);
    assert_eq!(header_size, HEADER_LEN as u16);
    let offset_to_points = u32::from_le_bytes([buf[96], buf[97], buf[98], buf[99]]);
    assert_eq!(offset_to_points, HEADER_LEN as u32);
}

#[test]
fn writes_one_fixed_size_record_per_point() {
    let cloud = PointCloud::from_points(vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(1.0, 1.0, 1.0),
        Point3::new(2.0, 2.0, 2.0),
    ]);
    let mut buf = Vec::new();
    write_las(&cloud, &mut buf).unwrap();
    assert_eq!(buf.len(), HEADER_LEN + 3 * 20);
    assert_eq!(buf[104], 0, "point format");
    assert_eq!(u16::from_le_bytes([buf[105], buf[106]]), 20);
}

#[test]
fn writes_the_cloud_bounds_into_the_header() {
    let cloud = PointCloud::from_points(vec![
        Point3::new(-10.0, 5.0, 100.0),
        Point3::new(30.0, 45.0, 250.0),
    ]);
    let mut buf = Vec::new();
    write_las(&cloud, &mut buf).unwrap();

    let f = |at: usize| f64::from_le_bytes(buf[at..at + 8].try_into().unwrap());
    assert!((f(179) - 30.0).abs() < 1e-9, "max x");
    assert!((f(187) - -10.0).abs() < 1e-9, "min x");
    assert!((f(195) - 45.0).abs() < 1e-9, "max y");
    assert!((f(203) - 5.0).abs() < 1e-9, "min y");
    assert!((f(211) - 250.0).abs() < 1e-9, "max z");
    assert!((f(219) - 100.0).abs() < 1e-9, "min z");
}

#[test]
fn refuses_to_write_an_extent_the_coordinate_field_cannot_hold() {
    // coordinates are i32 counts of a 1 mm scale measured from the midpoint, so
    // anything past about 4295 km across cannot be represented and used to saturate
    let too_wide = PointCloud::from_points(vec![
        Point3::new(-3_000_000.0, 0.0, 0.0),
        Point3::new(3_000_000.0, 0.0, 0.0),
    ]);
    let mut buf = Vec::new();
    let err = write_las(&too_wide, &mut buf).unwrap_err().to_string();
    assert!(err.contains("extent"), "unhelpful error: {err}");
    assert!(err.starts_with("invalid parameter"), "got: {err}");

    // just inside the limit still writes, and the extreme points survive
    let widest = i32::MAX as f64 * 0.001 * 2.0;
    let half = widest / 2.0 - 1.0;
    let ok = PointCloud::from_points(vec![
        Point3::new(-half, 0.0, 0.0),
        Point3::new(half, 0.0, 0.0),
    ]);
    let back = roundtrip(&ok);
    assert_eq!(back.len(), 2);
    assert!((back.points()[0].x - -half).abs() < 1.0);
    assert!((back.points()[1].x - half).abs() < 1.0);
}

#[test]
fn refuses_to_write_a_non_finite_extent() {
    let cloud = PointCloud::from_points(vec![
        Point3::new(0.0, 0.0, 0.0),
        Point3::new(f64::INFINITY, 0.0, 0.0),
    ]);
    let mut buf = Vec::new();
    assert!(write_las(&cloud, &mut buf).is_err());
}

#[test]
fn refuses_to_write_an_empty_cloud() {
    let mut buf = Vec::new();
    assert!(write_las(&PointCloud::new(), &mut buf).is_err());
    assert!(buf.is_empty(), "nothing should reach the writer");
}

fn with_record(mut las: Vec<u8>, user_id: &[u8], record_id: u16, data: &[u8]) -> Vec<u8> {
    let mut record = vec![0u8; 54];
    record[2..2 + user_id.len()].copy_from_slice(user_id);
    record[18..20].copy_from_slice(&record_id.to_le_bytes());
    record[20..22].copy_from_slice(&(data.len() as u16).to_le_bytes());
    record.extend_from_slice(data);

    let points_at = u32::from_le_bytes(las[96..100].try_into().unwrap());
    let count = u32::from_le_bytes(las[100..104].try_into().unwrap());
    las[96..100].copy_from_slice(&(points_at + record.len() as u32).to_le_bytes());
    las[100..104].copy_from_slice(&(count + 1).to_le_bytes());
    let points = las.split_off(points_at as usize);
    las.extend(record);
    las.extend(points);
    las
}

fn rewrite(source: &[u8]) -> Vec<u8> {
    let cloud = read_las_with_records(Cursor::new(source.to_vec())).unwrap();
    let mut written = Vec::new();
    write_las(&cloud, &mut written).unwrap();
    written
}

fn points_start(las: &[u8]) -> usize {
    u32::from_le_bytes(las[96..100].try_into().unwrap()) as usize
}

fn raw_coordinates(las: &[u8]) -> Vec<[i32; 3]> {
    let field =
        |record: &[u8], at: usize| i32::from_le_bytes(record[at..at + 4].try_into().unwrap());
    las[points_start(las)..]
        .chunks(20)
        .map(|record| [field(record, 0), field(record, 4), field(record, 8)])
        .collect()
}

#[test]
fn a_lon_lat_file_keeps_its_coordinates_and_crs_when_rewritten() {
    // ten metres apart at 8.5 E 47.3 N, in the 1e-7 degree scale lidar tools write
    let points = [
        raw(85_000_000, 473_000_000, 4_000_000, 2),
        raw(85_001_325, 473_000_899, 4_000_100, 2),
    ];
    let geo_keys = [1u16, 1, 0, 1, 2048, 0, 1, 4326]
        .map(u16::to_le_bytes)
        .concat();
    let source = with_record(
        with_record(
            las_bytes(0, 1e-7, 0.0, &points),
            b"OtherVendor",
            34735,
            &[9; 4],
        ),
        b"LASF_Projection",
        34735,
        &geo_keys,
    );

    let written = rewrite(&source);

    assert_eq!(
        raw_coordinates(&written),
        vec![
            [85_000_000, 473_000_000, 4_000_000],
            [85_001_325, 473_000_899, 4_000_100]
        ]
    );
    let header = LasHeader::new(Cursor::new(&written)).unwrap();
    let x = header.transforms().x;
    assert_eq!((x.scale, x.offset), (1e-7, 0.0));
    assert_eq!(header.version().to_string(), "1.2");
    assert_eq!(header.vlrs().len(), 1);
    let record = &written[HEADER_LEN..points_start(&written)];
    assert!(record[2..].starts_with(b"LASF_Projection"));
    assert_eq!(record[54..], geo_keys);
}

#[test]
fn a_wkt_crs_is_rewritten_as_las_1_4() {
    let wkt = b"GEOGCRS[\"WGS 84\"]\0";
    let source = with_record(
        las_bytes(0, 1e-7, 0.0, &[raw(85_000_000, 473_000_000, 0, 2)]),
        b"LASF_Projection",
        2112,
        wkt,
    );

    let written = rewrite(&source);

    let header = LasHeader::new(Cursor::new(&written)).unwrap();
    assert_eq!(header.version().to_string(), "1.4");
    assert_eq!(u16::from_le_bytes([written[94], written[95]]), 375);
    assert_eq!(
        written[6] & 0x10,
        0x10,
        "the global encoding names a wkt crs"
    );
    assert_eq!(u64::from_le_bytes(written[247..255].try_into().unwrap()), 1);
    assert_eq!(written[375 + 54..points_start(&written)], wkt[..]);
    assert_eq!(
        raw_coordinates(&written),
        vec![[85_000_000, 473_000_000, 0]]
    );
}

#[test]
fn a_point_outside_the_source_encoding_is_refused() {
    let source = las_bytes(0, 1e-7, 0.0, &[raw(0, 0, 0, 2)]);
    let mut cloud = read_las_with_records(Cursor::new(source)).unwrap();
    cloud.points_mut()[0].x = 500_000.0;
    let error = write_las(&cloud, &mut Vec::new()).unwrap_err();
    assert!(error.to_string().contains("x extent"), "{error}");
}

// ── whole point records ───────────────────────────────────────────────────

const RECORD_LENGTHS: [(u8, usize); 7] = [
    (0, 20),
    (1, 28),
    (2, 26),
    (3, 34),
    (6, 30),
    (7, 36),
    (8, 38),
];
const EXTRA_BYTES: usize = 3;

fn class_byte(point_format: u8) -> usize {
    if point_format < 6 { 15 } else { 16 }
}

// every byte after the coordinates differs, with return 1 of 2 and a class of 6
fn las_with_full_records(point_format: u8, record_length: usize, count: usize) -> Vec<u8> {
    let (version_minor, header_length) = if point_format < 6 { (2, 227) } else { (4, 375) };
    let mut las = vec![0u8; header_length];
    las[0..4].copy_from_slice(b"LASF");
    // global encoding: standard gps time, and a wkt crs for the extended formats
    las[6] = if point_format < 6 { 1 } else { 0x11 };
    las[24..26].copy_from_slice(&[1, version_minor]);
    las[94..96].copy_from_slice(&(header_length as u16).to_le_bytes());
    las[96..100].copy_from_slice(&(header_length as u32).to_le_bytes());
    las[104] = point_format;
    las[105..107].copy_from_slice(&((record_length + EXTRA_BYTES) as u16).to_le_bytes());
    las[107..111].copy_from_slice(&(count as u32).to_le_bytes());
    for (at, value) in [
        (131, 0.01),
        (139, 0.01),
        (147, 0.001),
        (155, 5e5),
        (163, 4e6),
    ] {
        las[at..at + 8].copy_from_slice(&f64::to_le_bytes(value));
    }
    if version_minor == 4 {
        las[247..255].copy_from_slice(&(count as u64).to_le_bytes());
    }
    for index in 0..count {
        let mut record: Vec<u8> = (0..record_length + EXTRA_BYTES)
            .map(|at| (index * 7 + at * 13) as u8)
            .collect();
        for (axis, step) in [101i32, -57, 13].into_iter().enumerate() {
            let coordinate = step * index as i32;
            record[axis * 4..axis * 4 + 4].copy_from_slice(&coordinate.to_le_bytes());
        }
        record[14] = if point_format < 6 { 0b1101_0001 } else { 0x21 };
        record[class_byte(point_format)] = if point_format < 6 { 0b1010_0110 } else { 6 };
        las.extend(record);
    }
    with_record(las, b"LASF_Spec", 4, &[7; 192])
}

fn uncompressed_records(las: Vec<u8>) -> Vec<Vec<u8>> {
    let mut reader = las::Reader::new(Cursor::new(las)).unwrap();
    let points = reader.read_all().unwrap();
    points
        .raw_bytes()
        .chunks(points.record_len())
        .map(<[u8]>::to_vec)
        .collect()
}

#[test]
fn a_rewritten_file_keeps_its_whole_point_records() {
    for (point_format, record_length) in RECORD_LENGTHS {
        let source = las_with_full_records(point_format, record_length, 500);
        let expected: Vec<Vec<u8>> = source[points_start(&source)..]
            .chunks(record_length + EXTRA_BYTES)
            .map(<[u8]>::to_vec)
            .collect();
        let cloud = read_las_with_records(Cursor::new(source.clone())).unwrap();

        let mut las = Vec::new();
        write_las(&cloud, &mut las).unwrap();
        let mut laz = Vec::new();
        write_laz(&cloud, &mut laz).unwrap();

        assert_eq!(las[104], point_format);
        assert_eq!(laz[104], point_format | 0x80, "the laz bit is set");
        assert_eq!(las[131..179], source[131..179], "scale and offset");
        assert_eq!(laz[131..179], source[131..179], "scale and offset");
        assert_eq!(las[6], source[6], "gps time type");
        for written in [las, laz] {
            let header = LasHeader::new(Cursor::new(&written)).unwrap();
            assert_eq!(header.vlrs()[0].user_id, "LASF_Spec");
            assert_eq!(header.vlrs()[0].data, [7; 192]);
            assert_eq!(
                uncompressed_records(written),
                expected,
                "format {point_format}"
            );
        }
    }
}

#[test]
fn an_edited_and_thinned_cloud_keeps_the_rest_of_each_record() {
    for (point_format, record_length) in [(3, 34), (7, 36)] {
        let source = las_with_full_records(point_format, record_length, 10);
        let mut expected = uncompressed_records(source.clone());
        let mut cloud = read_las_with_records(Cursor::new(source)).unwrap();
        cloud.points_mut()[4].classification = Classification::Ground;
        expected[4][class_byte(point_format)] = if point_format < 6 { 0b1010_0010 } else { 2 };

        let mut laz = Vec::new();
        write_laz(&cloud.select(&[0, 2, 4, 6, 8]), &mut laz).unwrap();

        let kept: Vec<Vec<u8>> = expected.into_iter().step_by(2).collect();
        assert_eq!(uncompressed_records(laz), kept, "format {point_format}");
    }
}

#[test]
fn a_class_above_31_survives_in_an_extended_format() {
    let source = las_with_full_records(6, 30, 1);
    let mut cloud = read_las_with_records(Cursor::new(source)).unwrap();
    cloud.points_mut()[0].classification = Classification::Other(200);
    let mut laz = Vec::new();
    write_laz(&cloud, &mut laz).unwrap();
    let back = read_las(Cursor::new(laz)).unwrap();
    assert_eq!(back.points()[0].classification, Classification::Other(200));
}

#[test]
fn a_sixth_return_is_written_as_las_1_4() {
    let mut source = las_bytes(1, 0.01, 0.0, &[raw(0, 0, 0, 2)]);
    source[HEADER_LEN + 14] = 0b0011_0110;
    let written = rewrite(&source);
    let header = LasHeader::new(Cursor::new(&written)).unwrap();
    assert_eq!(header.version().to_string(), "1.4");
    assert_eq!(header.number_of_points_by_return(6), Some(1));
}

#[test]
fn a_crs_in_the_second_extended_record_is_kept() {
    let wkt = b"PROJCRS[\"any\"]\0";
    let mut source = las_with_full_records(6, 30, 2);
    let start = source.len() as u64;
    source[235..243].copy_from_slice(&start.to_le_bytes());
    source[243..247].copy_from_slice(&2u32.to_le_bytes());
    for (user_id, record_id, data) in [
        (&b"copc"[..], 1000u16, &[1u8; 32][..]),
        (&b"LASF_Projection"[..], 2112, &wkt[..]),
    ] {
        let mut record = vec![0u8; 60];
        record[2..2 + user_id.len()].copy_from_slice(user_id);
        record[18..20].copy_from_slice(&record_id.to_le_bytes());
        record[20..28].copy_from_slice(&(data.len() as u64).to_le_bytes());
        source.extend(record);
        source.extend(data);
    }

    let header = LasHeader::new(Cursor::new(rewrite(&source))).unwrap();
    let kept: Vec<(&str, u16)> = header
        .all_vlrs()
        .map(|record| (record.user_id.as_str(), record.record_id))
        .collect();
    assert_eq!(kept, [("LASF_Spec", 4), ("LASF_Projection", 2112)]);
    assert_eq!(header.vlrs()[1].data, wkt);
}

#[test]
fn an_extended_record_that_ends_after_the_file_is_refused() {
    let mut source = las_with_full_records(6, 30, 2);
    let start = source.len() as u64;
    source[235..243].copy_from_slice(&start.to_le_bytes());
    source[243..247].copy_from_slice(&2u32.to_le_bytes());
    let mut records = [0u8; 120];
    let mut reason = |claimed_bytes: u64| {
        records[80..88].copy_from_slice(&claimed_bytes.to_le_bytes());
        let file = [source.as_slice(), &records].concat();
        read_las(Cursor::new(file))
            .err()
            .map(|error| error.to_string())
    };
    assert_eq!(reason(0), None);
    for claimed_bytes in [1, 70 << 40, u64::MAX] {
        let reason = reason(claimed_bytes).unwrap();
        assert!(
            reason.contains("extended record 2 goes past the end"),
            "{reason}"
        );
    }
}

#[test]
fn a_file_with_waveform_packets_is_refused_for_editing() {
    let mut source = las_with_full_records(1, 57 - EXTRA_BYTES, 1);
    source[25] = 3;
    source[104] = 4;
    source.splice(227..227, [0; 8]);
    source[94..96].copy_from_slice(&235u16.to_le_bytes());
    let points_at = points_start(&source) as u32 + 8;
    source[96..100].copy_from_slice(&points_at.to_le_bytes());

    assert_eq!(read_las(Cursor::new(source.clone())).unwrap().len(), 1);
    let error = read_las_with_records(Cursor::new(source)).unwrap_err();
    assert!(error.to_string().contains("waveform"), "{error}");
}

// ── round trips ───────────────────────────────────────────────────────────

#[test]
fn roundtrip_preserves_every_named_classification() {
    let classes = [
        Classification::Unclassified,
        Classification::Unknown,
        Classification::Ground,
        Classification::LowVegetation,
        Classification::MediumVegetation,
        Classification::HighVegetation,
        Classification::Building,
        Classification::LowPoint,
        Classification::Water,
        Classification::Rail,
        Classification::Road,
        Classification::BridgeDeck,
        Classification::HighNoise,
    ];
    let points: Vec<Point3> = classes
        .iter()
        .enumerate()
        .map(|(i, c)| Point3::new(i as f64, 0.0, 0.0).with_classification(*c))
        .collect();

    let back = roundtrip(&PointCloud::from_points(points));
    assert_eq!(back.len(), classes.len());
    for (point, expected) in back.points().iter().zip(classes.iter()) {
        assert_eq!(point.classification, *expected);
    }
}

#[test]
fn roundtrip_preserves_intensity() {
    let points = vec![
        Point3::new(0.0, 0.0, 0.0).with_intensity(0),
        Point3::new(1.0, 0.0, 0.0).with_intensity(1),
        Point3::new(2.0, 0.0, 0.0).with_intensity(30_000),
        Point3::new(3.0, 0.0, 0.0).with_intensity(u16::MAX),
    ];
    let back = roundtrip(&PointCloud::from_points(points));
    let got: Vec<u16> = back.points().iter().map(|p| p.intensity).collect();
    assert_eq!(got, vec![0, 1, 30_000, u16::MAX]);
}

#[test]
fn roundtrip_of_a_single_point_keeps_its_position() {
    // degenerate bounds: min == max, so the header offset lands on the point itself
    let cloud = PointCloud::from_points(vec![
        Point3::new(123.456, -78.9, 1000.5).with_classification(Classification::Water),
    ]);
    let back = roundtrip(&cloud);
    assert_eq!(back.len(), 1);
    let p = back.points()[0];
    assert!((p.x - 123.456).abs() < 1e-3, "x was {}", p.x);
    assert!((p.y - -78.9).abs() < 1e-3, "y was {}", p.y);
    assert!((p.z - 1000.5).abs() < 1e-3, "z was {}", p.z);
    assert_eq!(p.classification, Classification::Water);
}

#[test]
fn roundtrip_keeps_utm_scale_coordinates_to_the_millimetre() {
    // a realistic projected tile: 6-figure eastings, 7-figure northings, negative z
    let points = vec![
        Point3::new(499_123.456, 6_100_987.654, -412.345),
        Point3::new(499_623.999, 6_101_487.001, 87.001),
        Point3::new(500_123.001, 6_101_986.500, 1_234.567),
    ];
    let back = roundtrip(&PointCloud::from_points(points.clone()));

    for (got, want) in back.points().iter().zip(points.iter()) {
        assert!((got.x - want.x).abs() < 1e-3, "x {} vs {}", got.x, want.x);
        assert!((got.y - want.y).abs() < 1e-3, "y {} vs {}", got.y, want.y);
        assert!((got.z - want.z).abs() < 1e-3, "z {} vs {}", got.z, want.z);
    }
}

#[test]
fn roundtrip_keeps_bounds_and_count_of_a_larger_cloud() {
    let mut points = Vec::new();
    for i in 0..2_000 {
        let x = (i % 50) as f64 * 0.37;
        let y = (i / 50) as f64 * 0.41;
        points.push(Point3::new(x, y, 10.0 + (x * 0.1).sin()));
    }
    let cloud = PointCloud::from_points(points);
    let (min, max) = cloud.bounds().unwrap();

    let back = roundtrip(&cloud);
    assert_eq!(back.len(), cloud.len());
    let (bmin, bmax) = back.bounds().unwrap();
    assert!((bmin.x - min.x).abs() < 1e-3);
    assert!((bmax.x - max.x).abs() < 1e-3);
    assert!((bmin.z - min.z).abs() < 1e-3);
    assert!((bmax.z - max.z).abs() < 1e-3);
}
