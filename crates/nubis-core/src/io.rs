use crate::{Classification, Error};
use std::io::{Read, Seek, SeekFrom};

/// Size of the LAS 1.2 public header block.
const HEADER_LEN: usize = 227;

/// Size of the LAS 1.4 public header block.
const HEADER_LEN_1_4: usize = 375;

const VARIABLE_LENGTH_RECORD_HEADER_LEN: usize = 54;
const PROJECTION_USER_ID: &[u8] = b"LASF_Projection";
const WKT_CRS_RECORD_ID: u16 = 2112;
const WKT_CRS_ENCODING_BIT: u16 = 1 << 4;

/// LAS file header (version 1.2+).
#[derive(Debug, Clone)]
pub struct LasHeader {
    pub version_major: u8,
    pub version_minor: u8,
    pub point_format: u8,
    pub point_record_length: u16,
    pub number_of_points: u32,
    pub scale_x: f64,
    pub scale_y: f64,
    pub scale_z: f64,
    pub offset_x: f64,
    pub offset_y: f64,
    pub offset_z: f64,
    pub min_x: f64,
    pub min_y: f64,
    pub min_z: f64,
    pub max_x: f64,
    pub max_y: f64,
    pub max_z: f64,
    pub offset_to_points: u32,
    pub header_size: u16,
    pub number_of_variable_length_records: u32,
}

impl LasHeader {
    /// Read a LAS header from a byte stream.
    pub fn read<R: Read>(reader: &mut R) -> Result<Self, Error> {
        let mut buf = [0u8; HEADER_LEN];
        reader.read_exact(&mut buf).map_err(Error::Io)?;

        // Validate file signature "LASF"
        if &buf[0..4] != b"LASF" {
            return Err(Error::InvalidParameter(
                "not a valid LAS file (missing LASF signature)".to_string(),
            ));
        }

        let version_major = buf[24];
        let version_minor = buf[25];
        let header_size = u16::from_le_bytes([buf[94], buf[95]]);
        let offset_to_points = u32::from_le_bytes([buf[96], buf[97], buf[98], buf[99]]);
        let number_of_variable_length_records =
            u32::from_le_bytes([buf[100], buf[101], buf[102], buf[103]]);
        let point_format = buf[104];
        let point_record_length = u16::from_le_bytes([buf[105], buf[106]]);
        let number_of_points = u32::from_le_bytes([buf[107], buf[108], buf[109], buf[110]]);

        let scale_x = f64::from_le_bytes(buf[131..139].try_into().unwrap());
        let scale_y = f64::from_le_bytes(buf[139..147].try_into().unwrap());
        let scale_z = f64::from_le_bytes(buf[147..155].try_into().unwrap());
        let offset_x = f64::from_le_bytes(buf[155..163].try_into().unwrap());
        let offset_y = f64::from_le_bytes(buf[163..171].try_into().unwrap());
        let offset_z = f64::from_le_bytes(buf[171..179].try_into().unwrap());
        let max_x = f64::from_le_bytes(buf[179..187].try_into().unwrap());
        let min_x = f64::from_le_bytes(buf[187..195].try_into().unwrap());
        let max_y = f64::from_le_bytes(buf[195..203].try_into().unwrap());
        let min_y = f64::from_le_bytes(buf[203..211].try_into().unwrap());
        let max_z = f64::from_le_bytes(buf[211..219].try_into().unwrap());
        let min_z = f64::from_le_bytes(buf[219..227].try_into().unwrap());

        Ok(Self {
            version_major,
            version_minor,
            point_format,
            point_record_length,
            number_of_points,
            scale_x,
            scale_y,
            scale_z,
            offset_x,
            offset_y,
            offset_z,
            min_x,
            min_y,
            min_z,
            max_x,
            max_y,
            max_z,
            offset_to_points,
            header_size,
            number_of_variable_length_records,
        })
    }
}

/// Read a LAS file (header + point records) from a seekable stream.
///
/// Supports point record formats 0-3:
/// - Format 0: XYZ + intensity + classification (20 bytes)
/// - Format 1: Format 0 + GPS time (28 bytes)
/// - Format 2: Format 0 + RGB (26 bytes)
/// - Format 3: Format 0 + GPS time + RGB (34 bytes)
///
/// Returns a PointCloud with XYZ coordinates (scaled and offset-applied),
/// intensity, and classification.
pub fn read_las<R: Read + Seek>(reader: &mut R) -> Result<crate::PointCloud, Error> {
    let header = LasHeader::read(reader)?;

    if header.point_format > 3 {
        return Err(Error::InvalidParameter(format!(
            "unsupported point format: {} (only 0-3 supported)",
            header.point_format
        )));
    }

    // Seek to start of point data
    reader
        .seek(SeekFrom::Start(header.offset_to_points as u64))
        .map_err(Error::Io)?;

    let mut points = Vec::with_capacity(header.number_of_points as usize);
    let record_len = header.point_record_length as usize;
    let mut record_buf = vec![0u8; record_len];

    for _ in 0..header.number_of_points {
        reader.read_exact(&mut record_buf).map_err(Error::Io)?;

        // All formats start with: X(i32), Y(i32), Z(i32), intensity(u16)
        let raw_x = i32::from_le_bytes(record_buf[0..4].try_into().unwrap());
        let raw_y = i32::from_le_bytes(record_buf[4..8].try_into().unwrap());
        let raw_z = i32::from_le_bytes(record_buf[8..12].try_into().unwrap());
        let intensity = u16::from_le_bytes(record_buf[12..14].try_into().unwrap());

        // Byte 15 packs the class in bits 0-4 and the synthetic/key-point/withheld
        // flags in bits 5-7, so mask before decoding or a flagged point reads as garbage.
        let classification = Classification::from_u8(record_buf[15] & 0x1f);

        let x = raw_x as f64 * header.scale_x + header.offset_x;
        let y = raw_y as f64 * header.scale_y + header.offset_y;
        let z = raw_z as f64 * header.scale_z + header.offset_z;

        let mut pt = crate::Point3::new(x, y, z);
        pt.intensity = intensity;
        pt.classification = classification;

        points.push(pt);
    }

    Ok(crate::PointCloud::from_points(points))
}

/// How a LAS file stores coordinates: the scale and offset of its integers, and the
/// records that name its CRS.
#[derive(Debug, Clone)]
pub struct LasEncoding {
    scale: [f64; 3],
    offset: [f64; 3],
    crs_records: Vec<Vec<u8>>,
}

impl LasEncoding {
    /// Read the encoding of a LAS file. A CRS in an extended record of a LAS 1.4 file is
    /// not read.
    pub fn read<R: Read + Seek>(reader: &mut R) -> Result<Self, Error> {
        let header = LasHeader::read(reader)?;
        reader.seek(SeekFrom::Start(header.header_size as u64))?;

        let mut crs_records = Vec::new();
        for _ in 0..header.number_of_variable_length_records {
            let mut record = vec![0u8; VARIABLE_LENGTH_RECORD_HEADER_LEN];
            reader.read_exact(&mut record)?;
            let data_len = u16::from_le_bytes([record[20], record[21]]) as usize;
            record.resize(VARIABLE_LENGTH_RECORD_HEADER_LEN + data_len, 0);
            reader.read_exact(&mut record[VARIABLE_LENGTH_RECORD_HEADER_LEN..])?;
            if record[2..].starts_with(PROJECTION_USER_ID) {
                crs_records.push(record);
            }
        }

        Ok(Self {
            scale: [header.scale_x, header.scale_y, header.scale_z],
            offset: [header.offset_x, header.offset_y, header.offset_z],
            crs_records,
        })
    }

    /// A 0.001 scale centred on the cloud, with no CRS.
    pub fn with_millimetre_scale(cloud: &crate::PointCloud) -> Result<Self, Error> {
        let (min, max) = cloud.bounds().ok_or(Error::EmptyCloud)?;
        Ok(Self {
            scale: [0.001; 3],
            offset: [
                (min.x + max.x) / 2.0,
                (min.y + max.y) / 2.0,
                (min.z + max.z) / 2.0,
            ],
            crs_records: Vec::new(),
        })
    }

    fn has_wkt_crs(&self) -> bool {
        self.crs_records
            .iter()
            .any(|record| u16::from_le_bytes([record[18], record[19]]) == WKT_CRS_RECORD_ID)
    }
}

/// Write a point cloud as a minimal LAS 1.2 file (format 0) in metres or feet. The scale
/// is 0.001 units, so write longitude and latitude with `write_las_encoded`.
pub fn write_las<W: std::io::Write>(
    cloud: &crate::PointCloud,
    writer: &mut W,
) -> Result<(), Error> {
    write_las_encoded(cloud, &LasEncoding::with_millimetre_scale(cloud)?, writer)
}

/// Write a point cloud as a LAS format 0 file with the scale, offset and CRS of
/// `encoding`. The version is 1.2, or 1.4 when the CRS is WKT.
pub fn write_las_encoded<W: std::io::Write>(
    cloud: &crate::PointCloud,
    encoding: &LasEncoding,
    writer: &mut W,
) -> Result<(), Error> {
    let (min, max) = cloud.bounds().ok_or(Error::EmptyCloud)?;
    let [scale_x, scale_y, scale_z] = encoding.scale;
    let [offset_x, offset_y, offset_z] = encoding.offset;

    // Coordinates are stored as i32 counts of the scale, measured from the offset
    for (axis, low, high, scale, offset) in [
        ("x", min.x, max.x, scale_x, offset_x),
        ("y", min.y, max.y, scale_y, offset_y),
        ("z", min.z, max.z, scale_z, offset_z),
    ] {
        let fits = |value: f64| {
            let count = ((value - offset) / scale).round();
            (i32::MIN as f64..=i32::MAX as f64).contains(&count)
        };
        if !fits(low) || !fits(high) {
            return Err(Error::InvalidParameter(format!(
                "{axis} extent {low} to {high} does not fit the LAS scale {scale} and offset {offset}"
            )));
        }
    }

    let has_wkt_crs = encoding.has_wkt_crs();
    let (version_minor, header_len) = if has_wkt_crs {
        (4, HEADER_LEN_1_4)
    } else {
        (2, HEADER_LEN)
    };
    let point_format: u8 = 0;
    let point_record_length: u16 = 20;
    let crs_records_len: usize = encoding.crs_records.iter().map(Vec::len).sum();
    let offset_to_points = (header_len + crs_records_len) as u32;
    let num_points = cloud.len() as u32;

    // Write header
    let mut header = vec![0u8; header_len];

    // Signature
    header[0..4].copy_from_slice(b"LASF");
    if has_wkt_crs {
        header[6..8].copy_from_slice(&WKT_CRS_ENCODING_BIT.to_le_bytes());
        // LAS 1.4 repeats the point count as 64 bits
        header[247..255].copy_from_slice(&(cloud.len() as u64).to_le_bytes());
    }
    // Version
    header[24] = 1;
    header[25] = version_minor;
    // System identifier (32 bytes at offset 26)
    header[26..32].copy_from_slice(b"Nubis\0");
    // Generating software (32 bytes at offset 58)
    header[58..64].copy_from_slice(b"Nubis\0");
    // Header size, other readers reject the file when this is left at 0
    header[94..96].copy_from_slice(&(header_len as u16).to_le_bytes());
    // Offset to point data
    header[96..100].copy_from_slice(&offset_to_points.to_le_bytes());
    // Number of variable length records
    header[100..104].copy_from_slice(&(encoding.crs_records.len() as u32).to_le_bytes());
    // Point data format
    header[104] = point_format;
    // Point record length
    header[105..107].copy_from_slice(&point_record_length.to_le_bytes());
    // Number of point records
    header[107..111].copy_from_slice(&num_points.to_le_bytes());

    // Scale factors
    header[131..139].copy_from_slice(&scale_x.to_le_bytes());
    header[139..147].copy_from_slice(&scale_y.to_le_bytes());
    header[147..155].copy_from_slice(&scale_z.to_le_bytes());
    // Offsets
    header[155..163].copy_from_slice(&offset_x.to_le_bytes());
    header[163..171].copy_from_slice(&offset_y.to_le_bytes());
    header[171..179].copy_from_slice(&offset_z.to_le_bytes());
    // Bounds
    header[179..187].copy_from_slice(&max.x.to_le_bytes());
    header[187..195].copy_from_slice(&min.x.to_le_bytes());
    header[195..203].copy_from_slice(&max.y.to_le_bytes());
    header[203..211].copy_from_slice(&min.y.to_le_bytes());
    header[211..219].copy_from_slice(&max.z.to_le_bytes());
    header[219..227].copy_from_slice(&min.z.to_le_bytes());

    writer.write_all(&header)?;
    for record in &encoding.crs_records {
        writer.write_all(record)?;
    }

    // Write point records (format 0: 20 bytes each)
    for pt in cloud.points() {
        let raw_x = ((pt.x - offset_x) / scale_x).round() as i32;
        let raw_y = ((pt.y - offset_y) / scale_y).round() as i32;
        let raw_z = ((pt.z - offset_z) / scale_z).round() as i32;

        writer.write_all(&raw_x.to_le_bytes())?;
        writer.write_all(&raw_y.to_le_bytes())?;
        writer.write_all(&raw_z.to_le_bytes())?;
        writer.write_all(&pt.intensity.to_le_bytes())?;
        // Return number + number of returns (byte 14)
        writer.write_all(&[0x11])?; // 1 return, return #1
        // Classification (byte 15), masked to the 5 bits the field allows so a
        // hand-built out-of-range code cannot spill into the flag bits
        writer.write_all(&[pt.classification.to_u8() & 0x1f])?;
        // Scan angle rank, user data, point source id (4 bytes padding)
        writer.write_all(&[0u8; 4])?;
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
    pub fn from_cloud(cloud: &crate::PointCloud) -> Option<Self> {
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
    fn test_las_header_invalid_signature() {
        let data = vec![0u8; 227];
        let mut cursor = std::io::Cursor::new(data);
        let result = LasHeader::read(&mut cursor);
        assert!(result.is_err());
    }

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
        let mut cursor = std::io::Cursor::new(buf);
        let read_cloud = read_las(&mut cursor).unwrap();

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
        use crate::PointCloud;
        let cloud = PointCloud::from_points(vec![]);
        let mut buf = Vec::new();
        let result = write_las(&cloud, &mut buf);
        assert!(result.is_err());
    }
}
