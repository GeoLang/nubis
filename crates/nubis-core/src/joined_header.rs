use las::point::Format;
use las::{Builder, GpsTimeType, Header, Transform, Vector, Vlr};

use crate::Error;
use crate::extra_bytes::{ExtraBytes, extra_bytes_record, join_extra_bytes};
use crate::io::is_extra_bytes_record;

fn refused(reason: String) -> Error {
    Error::InvalidParameter(reason)
}

pub(crate) fn with_file_name(file_name: &str, error: Error) -> Error {
    refused(match error {
        Error::InvalidParameter(reason) => format!("{file_name}: {reason}"),
        error => format!("{file_name} could not be read or written: {error}"),
    })
}

pub(crate) struct NamedHeader {
    pub(crate) file_name: String,
    pub(crate) header: Header,
}

fn joined_format(headers: &[&Header], extra_bytes: u16) -> Format {
    let has = |property: fn(&Format) -> bool| {
        headers.iter().any(|header| property(header.point_format()))
    };
    let mut format = Format {
        has_gps_time: has(|format| format.has_gps_time),
        // LAS has infrared only in formats that have colors too
        has_color: has(|format| format.has_color || format.has_nir),
        has_nir: has(|format| format.has_nir),
        extra_bytes,
        ..*headers[0].point_format()
    };
    if has(|format| format.is_extended) {
        format.extend();
    }
    format
}

fn joined_transform(
    scans: &[NamedHeader],
    of_axis: fn(&Vector<Transform>) -> Transform,
    [low, high]: [f64; 2],
) -> Result<Transform, Error> {
    let transforms: Vec<Transform> = scans
        .iter()
        .map(|scan| of_axis(scan.header.transforms()))
        .collect();
    if transforms.iter().all(|other| *other == transforms[0]) {
        return Ok(transforms[0]);
    }
    if let Some((scan, transform)) = scans
        .iter()
        .zip(&transforms)
        .find(|(_, transform)| !(transform.scale > 0.0 && transform.scale.is_finite()))
    {
        return Err(refused(format!(
            "{} has the scale {}, and a scale has to be above 0",
            scan.file_name, transform.scale
        )));
    }
    let mut scale = transforms
        .iter()
        .map(|transform| transform.scale)
        .fold(f64::INFINITY, f64::min);
    let half = (high - low) / 2.0 + 1.0;
    // LAS stores a coordinate as a 32 bit number of steps from the offset
    while half / scale >= f64::from(i32::MAX) {
        scale *= 10.0;
    }
    Ok(Transform {
        scale,
        offset: ((low + high) / 2.0).round(),
    })
}

fn joined_crs_records(headers: &[&Header], is_extended: bool) -> Vec<Vlr> {
    let records_of = |header: &Header| -> Vec<Vlr> {
        header
            .all_vlrs()
            .filter(|record| !is_extra_bytes_record(record))
            .cloned()
            .collect()
    };
    let mut candidates: Vec<Vec<Vlr>> = headers.iter().copied().map(records_of).collect();
    candidates.retain(|records| !records.is_empty());
    // LAS 1.4 takes only WKT for the formats from 6 on
    let with_wkt = candidates
        .iter()
        .position(|records| is_extended && records.iter().any(Vlr::is_wkt_crs));
    match candidates.is_empty() {
        true => Vec::new(),
        false => candidates.swap_remove(with_wkt.unwrap_or(0)),
    }
}

pub(crate) fn joined_header(
    scans: &[NamedHeader],
    [low, high]: [[f64; 3]; 2],
) -> Result<Header, Error> {
    let headers: Vec<&Header> = scans.iter().map(|scan| &scan.header).collect();
    let [first, others @ ..] = headers.as_slice() else {
        return Err(Error::EmptyCloud);
    };
    if others.is_empty() {
        return Ok(Header::clone(first));
    }
    let mut with_gps_time = scans
        .iter()
        .filter(|scan| scan.header.point_format().has_gps_time);
    if let Some(one) = with_gps_time.next()
        && let Some(other) =
            with_gps_time.find(|other| other.header.gps_time_type() != one.header.gps_time_type())
    {
        let (from_1980, by_week) = match one.header.gps_time_type() {
            GpsTimeType::Standard => (one, other),
            GpsTimeType::Week => (other, one),
        };
        return Err(refused(format!(
            "the GPS times of {} count from the start of a week and those of {} from 1980, so their points cannot be in one file",
            by_week.file_name, from_1980.file_name
        )));
    }
    let gps_time_type = headers
        .iter()
        .find(|header| header.point_format().has_gps_time)
        .map_or(first.gps_time_type(), |header| header.gps_time_type());
    let extra_bytes = scans
        .iter()
        .map(|scan| {
            let file_name = scan.file_name.as_str();
            ExtraBytes::of(&scan.header)
                .map(|extra_bytes| (file_name, extra_bytes))
                .map_err(|error| with_file_name(file_name, error))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let joined_extra_bytes = join_extra_bytes(&extra_bytes)?;

    let mut builder = Builder::from(Header::clone(first));
    builder.point_format = joined_format(&headers, joined_extra_bytes.length);
    builder.transforms = Vector {
        x: joined_transform(scans, |of| of.x, [low[0], high[0]])?,
        y: joined_transform(scans, |of| of.y, [low[1], high[1]])?,
        z: joined_transform(scans, |of| of.z, [low[2], high[2]])?,
    };
    builder.gps_time_type = gps_time_type;
    builder.has_synthetic_return_numbers = headers
        .iter()
        .any(|header| header.has_synthetic_return_numbers());
    if others
        .iter()
        .any(|other| other.file_source_id() != first.file_source_id())
    {
        builder.file_source_id = 0;
    }
    let crs_records = joined_crs_records(&headers, builder.point_format.is_extended);
    builder.has_wkt_crs = crs_records.iter().any(Vlr::is_wkt_crs);
    builder.evlrs = Vec::new();
    builder.vlrs = crs_records;
    builder.vlrs.extend(extra_bytes_record(&joined_extra_bytes));
    Ok(builder.into_header()?)
}
