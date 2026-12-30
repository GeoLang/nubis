use crate::{Classification, Error, Point3, PointCloud};
use las::raw;
use las::{
    Builder, Header, PointData, PointDataBuilder, Reader, Transform, Vector, Version, Vlr, Writer,
};
use std::io::{Cursor, Read, Seek, SeekFrom, Write};

const LAS_1_2: Version = Version { major: 1, minor: 2 };
pub(crate) const LAS_1_4: Version = Version { major: 1, minor: 4 };

pub(crate) fn with_checked_records<R: Read + Seek>(mut file: R) -> Result<R, Error> {
    const RECORD_HEADER_BYTES: u64 = 60;
    const LENGTH_START: u64 = 20;
    let file_bytes = file.seek(SeekFrom::End(0))?;
    file.rewind()?;
    if let Some(extended) = raw::Header::read_from(&mut file)?.evlr {
        let mut start = extended.start_of_first_evlr;
        for number in 1..=extended.number_of_evlrs {
            let mut length = [0; 8];
            if start.saturating_add(RECORD_HEADER_BYTES) <= file_bytes {
                file.seek(SeekFrom::Start(start + LENGTH_START))?;
                file.read_exact(&mut length)?;
            }
            start = start
                .saturating_add(RECORD_HEADER_BYTES)
                .saturating_add(u64::from_le_bytes(length));
            // las::raw::Vlr::read_from takes memory for the claimed length before it reads the record
            if start > file_bytes {
                return Err(Error::InvalidParameter(format!(
                    "extended record {number} goes past the end of the file, so the file is cut off or damaged"
                )));
            }
        }
    }
    file.rewind()?;
    Ok(file)
}

#[derive(Debug, Clone)]
pub(crate) struct LasRecords {
    header: Header,
    points: PointData,
}

impl LasRecords {
    fn new(header: Header, bytes: Vec<u8>) -> Result<Self, Error> {
        let points = PointDataBuilder::new()
            .for_header(&header)
            .build_from_bytes(bytes)?;
        Ok(Self { header, points })
    }

    pub(crate) fn select(&self, indices: &[usize]) -> Self {
        let record_length = self.points.record_len();
        let mut points = PointDataBuilder::new().for_header(&self.header).build();
        let selected = points.resize_for(indices.len());
        for (record, index) in selected.chunks_exact_mut(record_length).zip(indices) {
            let start = index * record_length;
            record.copy_from_slice(&self.points.raw_bytes()[start..start + record_length]);
        }
        Self {
            header: self.header.clone(),
            points,
        }
    }
}

const POINTS_PER_BATCH: u64 = 65_536;

pub(crate) fn most_points_at_once(header: &Header) -> u64 {
    // LAS points have up to 65 535 bytes, and LAZ stores a million equal ones in a small file
    const MOST_BYTES: u64 = 80 << 20;
    MOST_BYTES / u64::from(header.point_format().len())
}

pub(crate) fn for_each_batch(
    reader: &mut Reader,
    points_per_batch: u64,
    mut visit: impl FnMut(&PointData) -> Result<(), Error>,
) -> Result<(), Error> {
    let points_per_batch = points_per_batch.min(most_points_at_once(reader.header()));
    let mut batch = reader.read_points(points_per_batch)?;
    while !batch.is_empty() {
        visit(&batch)?;
        reader.fill_points(points_per_batch, &mut batch)?;
    }
    Ok(())
}

fn append_points(points: &mut Vec<Point3>, batch: &PointData) {
    let positions = batch.x().zip(batch.y()).zip(batch.z());
    let attributes = batch.intensity().zip(batch.classification());
    points.extend(
        positions
            .zip(attributes)
            .map(|(((x, y), z), (intensity, class))| Point3 {
                x,
                y,
                z,
                intensity,
                classification: Classification::from_u8(class),
            }),
    );
}

pub fn read_las<R: Read + Seek + Send + Sync + 'static>(reader: R) -> Result<PointCloud, Error> {
    let mut points = Vec::new();
    let mut reader = Reader::new(with_checked_records(reader)?)?;
    for_each_batch(&mut reader, POINTS_PER_BATCH, |batch| {
        append_points(&mut points, batch);
        Ok(())
    })?;
    Ok(PointCloud::from_points(points))
}

pub fn read_las_with_records<R: Read + Seek + Send + Sync + 'static>(
    reader: R,
) -> Result<PointCloud, Error> {
    let mut reader = with_checked_records(reader)?;
    let kept_records = read_kept_records(&mut reader)?;
    reader.rewind()?;
    let mut reader = Reader::new(reader)?;

    let header = kept_header(reader.header(), kept_records)?;

    let mut points = Vec::new();
    let mut bytes = Vec::new();
    for_each_batch(&mut reader, POINTS_PER_BATCH, |batch| {
        append_points(&mut points, batch);
        bytes.extend_from_slice(batch.raw_bytes());
        Ok(())
    })?;
    Ok(PointCloud::from_las(
        points,
        LasRecords::new(header, bytes)?,
    ))
}

pub(crate) fn kept_header(source: &Header, kept_records: Vec<Vlr>) -> Result<Header, Error> {
    if source.point_format().has_waveform {
        return Err(Error::InvalidParameter(format!(
            "{} has waveform packets, which nubis does not write",
            source.point_format()
        )));
    }
    let has_wkt_crs = kept_records.iter().any(Vlr::is_wkt_crs);
    let mut builder = nubis_builder();
    builder.version = source
        .version()
        .max(if has_wkt_crs { LAS_1_4 } else { LAS_1_2 });
    builder.has_wkt_crs = has_wkt_crs;
    builder.point_format = *source.point_format();
    builder.transforms = *source.transforms();
    builder.gps_time_type = source.gps_time_type();
    builder.file_source_id = source.file_source_id();
    builder.has_synthetic_return_numbers = source.has_synthetic_return_numbers();
    builder.vlrs = kept_records;
    Ok(builder.into_header()?)
}

pub(crate) const EXTRA_BYTES_RECORD_ID: u16 = 4;

pub(crate) fn is_extra_bytes_record(record: &Vlr) -> bool {
    record.user_id == "LASF_Spec" && record.record_id == EXTRA_BYTES_RECORD_ID
}

pub(crate) fn read_kept_records<R: Read + Seek>(reader: &mut R) -> Result<Vec<Vlr>, Error> {
    let header = Header::new(&mut *reader)?;
    let mut records = header.vlrs().clone();

    // las::Header has only the first extended record of the file
    reader.rewind()?;
    if let Some(extended) = raw::Header::read_from(&mut *reader)?.evlr {
        reader.seek(SeekFrom::Start(extended.start_of_first_evlr))?;
        for _ in 0..extended.number_of_evlrs {
            records.push(Vlr::new(raw::Vlr::read_from(&mut *reader, true)?));
        }
    }

    records.retain(|record| record.user_id == "LASF_Projection" || is_extra_bytes_record(record));
    Ok(records)
}

fn nubis_builder() -> Builder {
    let mut builder = Builder::default();
    builder.system_identifier = "Nubis".to_string();
    builder.generating_software = "Nubis".to_string();
    builder
}

pub fn write_las<W: Write>(cloud: &PointCloud, writer: &mut W) -> Result<(), Error> {
    writer.write_all(&encode(cloud, false)?)?;
    Ok(())
}

pub fn write_laz<W: Write>(cloud: &PointCloud, writer: &mut W) -> Result<(), Error> {
    writer.write_all(&encode(cloud, true)?)?;
    Ok(())
}

fn encode(cloud: &PointCloud, is_compressed: bool) -> Result<Vec<u8>, Error> {
    let (min, max) = cloud.bounds().ok_or(Error::EmptyCloud)?;
    let created;
    let records = match cloud.las_records() {
        Some(records) => records,
        None => {
            created = single_return_records(cloud.len(), &min, &max)?;
            &created
        }
    };
    refuse_extent_outside_scale(&min, &max, records.header.transforms())?;

    let mut builder = Builder::from(records.header.clone());
    builder.point_format.is_compressed = is_compressed;
    // LAS 1.2 and 1.3 headers count points in 32 bits, and by return for returns 1 to 5 only
    if u32::try_from(cloud.len()).is_err() || records.points.return_number().any(|n| n > 5) {
        builder.version = LAS_1_4;
    }

    // las::Writer panics when it is dropped after a failed write, a Vec takes every write
    let mut writer = Writer::new(Cursor::new(Vec::new()), builder.into_header()?)?;
    let record_length = records.points.record_len();
    let mut batch = PointDataBuilder::new().for_header(&records.header).build();
    let batches = cloud.points().chunks(POINTS_PER_BATCH as usize).zip(
        records
            .points
            .raw_bytes()
            .chunks(POINTS_PER_BATCH as usize * record_length),
    );
    for (points, source) in batches {
        let bytes = batch.resize_for(points.len());
        bytes.copy_from_slice(source);
        for (point, record) in points.iter().zip(bytes.chunks_exact_mut(record_length)) {
            update_record(record, point, &records.header)?;
        }
        writer.write_points(&batch)?;
    }
    Ok(writer.into_inner()?.into_inner())
}

fn single_return_records(count: usize, min: &Point3, max: &Point3) -> Result<LasRecords, Error> {
    let centred = |low: f64, high: f64| Transform {
        scale: 0.001,
        offset: (low + high) / 2.0,
    };
    let mut builder = nubis_builder();
    builder.transforms = Vector {
        x: centred(min.x, max.x),
        y: centred(min.y, max.y),
        z: centred(min.z, max.z),
    };
    let header = builder.into_header()?;

    let mut record = vec![0u8; usize::from(header.point_format().len())];
    record[RETURN_BYTE] = FIRST_OF_ONE_RETURN;
    LasRecords::new(header, record.repeat(count))
}

const INTENSITY_BYTE: usize = 12;
const RETURN_BYTE: usize = 14;
const LEGACY_CLASS_BYTE: usize = 15;
const LEGACY_CLASS_MASK: u8 = 0x1f;
const EXTENDED_CLASS_BYTE: usize = 16;
const FIRST_OF_ONE_RETURN: u8 = 0b0000_1001;

fn update_record(record: &mut [u8], point: &Point3, header: &Header) -> Result<(), Error> {
    let Vector { x, y, z } = header.transforms();
    for (axis, count) in [
        x.inverse(point.x)?,
        y.inverse(point.y)?,
        z.inverse(point.z)?,
    ]
    .into_iter()
    .enumerate()
    {
        record[axis * 4..axis * 4 + 4].copy_from_slice(&count.to_le_bytes());
    }
    record[INTENSITY_BYTE..INTENSITY_BYTE + 2].copy_from_slice(&point.intensity.to_le_bytes());

    write_class(
        record,
        point.classification.to_u8(),
        header.point_format().is_extended,
    );
    Ok(())
}

pub(crate) fn write_class(record: &mut [u8], class: u8, is_extended: bool) {
    if is_extended {
        record[EXTENDED_CLASS_BYTE] = class;
    } else {
        let flags = record[LEGACY_CLASS_BYTE] & !LEGACY_CLASS_MASK;
        record[LEGACY_CLASS_BYTE] = flags | (class & LEGACY_CLASS_MASK);
    }
}

fn refuse_extent_outside_scale(
    min: &Point3,
    max: &Point3,
    transforms: &Vector<Transform>,
) -> Result<(), Error> {
    for (axis, low, high, transform) in [
        ("x", min.x, max.x, transforms.x),
        ("y", min.y, max.y, transforms.y),
        ("z", min.z, max.z, transforms.z),
    ] {
        let Transform { scale, offset } = transform;
        // las rounds the header bounds outward, which takes the last i32 count out of range
        let fits = |value: f64| {
            let count = ((value - offset) / scale).round();
            count > f64::from(i32::MIN) && count < f64::from(i32::MAX)
        };
        if !fits(low) || !fits(high) {
            return Err(Error::InvalidParameter(format!(
                "{axis} extent {low} to {high} does not fit the LAS scale {scale} and offset {offset}"
            )));
        }
    }
    Ok(())
}

/// Statistics about a point cloud.
#[derive(Debug, Clone)]
pub struct CloudStats {
    pub count: usize,
    pub min_x: f64,
    pub min_y: f64,
    pub min_z: f64,
    pub max_x: f64,
    pub max_y: f64,
    pub max_z: f64,
    pub mean_z: f64,
    pub std_z: f64,
}

impl CloudStats {
    pub fn from_cloud(cloud: &PointCloud) -> Option<Self> {
        if cloud.is_empty() {
            return None;
        }
        let (min, max) = cloud.bounds()?;
        let n = cloud.len() as f64;
        let mean_z: f64 = cloud.points().iter().map(|p| p.z).sum::<f64>() / n;
        let var_z: f64 = cloud
            .points()
            .iter()
            .map(|p| (p.z - mean_z).powi(2))
            .sum::<f64>()
            / n;

        Some(Self {
            count: cloud.len(),
            min_x: min.x,
            min_y: min.y,
            min_z: min.z,
            max_x: max.x,
            max_y: max.y,
            max_z: max.z,
            mean_z,
            std_z: var_z.sqrt(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cloud_stats() {
        use crate::{Point3, PointCloud};
        let cloud = PointCloud::from_points(vec![
            Point3::new(0.0, 0.0, 10.0),
            Point3::new(1.0, 1.0, 20.0),
            Point3::new(2.0, 2.0, 30.0),
        ]);
        let stats = CloudStats::from_cloud(&cloud).unwrap();
        assert_eq!(stats.count, 3);
        assert!((stats.mean_z - 20.0).abs() < 1e-10);
        assert!((stats.min_z - 10.0).abs() < 1e-10);
        assert!((stats.max_z - 30.0).abs() < 1e-10);
    }

    #[test]
    fn test_las_roundtrip() {
        use crate::{Point3, PointCloud};

        let points = vec![
            Point3::new(100.0, 200.0, 50.0)
                .with_intensity(1000)
                .with_classification(crate::Classification::Ground),
            Point3::new(100.5, 200.5, 51.0)
                .with_intensity(2000)
                .with_classification(crate::Classification::Building),
            Point3::new(101.0, 201.0, 52.0)
                .with_intensity(500)
                .with_classification(crate::Classification::HighVegetation),
        ];
        let cloud = PointCloud::from_points(points);

        // Write
        let mut buf = Vec::new();
        write_las(&cloud, &mut buf).unwrap();

        // Read back
        let read_cloud = read_las(Cursor::new(buf)).unwrap();

        assert_eq!(read_cloud.len(), 3);

        // Check coordinates (should match to ~millimeter due to 0.001 scale)
        let pts = read_cloud.points();
        assert!((pts[0].x - 100.0).abs() < 0.002);
        assert!((pts[0].y - 200.0).abs() < 0.002);
        assert!((pts[0].z - 50.0).abs() < 0.002);
        assert_eq!(pts[0].intensity, 1000);

        assert!((pts[1].x - 100.5).abs() < 0.002);
        assert!((pts[2].z - 52.0).abs() < 0.002);
    }

    #[test]
    fn test_las_write_empty_cloud() {
        use PointCloud;
        let cloud = PointCloud::from_points(vec![]);
        let mut buf = Vec::new();
        let result = write_las(&cloud, &mut buf);
        assert!(result.is_err());
    }
}
