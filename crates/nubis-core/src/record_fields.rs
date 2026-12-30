use las::point::Format;

const LEGACY_BASE_BYTES: usize = 20;
const EXTENDED_BASE_BYTES: usize = 22;
const GPS_TIME_BYTES: usize = 8;
pub(crate) const COLOR_BYTES: usize = 6;
const INFRARED_BYTES: usize = 2;

pub(crate) fn color_start(format: &Format) -> usize {
    match (format.is_extended, format.has_gps_time) {
        (true, _) => EXTENDED_BASE_BYTES + GPS_TIME_BYTES,
        (false, true) => LEGACY_BASE_BYTES + GPS_TIME_BYTES,
        (false, false) => LEGACY_BASE_BYTES,
    }
}

fn legacy_base_to_extended(source: &[u8], output: &mut [u8]) {
    // LAS scan angles have steps of a degree in the formats 0 to 5, and of 0.006 degrees from 6 on
    const STEPS_PER_DEGREE: f64 = 1.0 / 0.006;
    output[..14].copy_from_slice(&source[..14]);
    // LAS has overlap as class 12 in the formats 0 to 5, and as a flag from 6 on
    const LEGACY_OVERLAP: u8 = 12;
    const OVERLAP_FLAG: u8 = 0b1000;
    const UNCLASSIFIED: u8 = 1;
    let (returns, flags_and_class) = (source[14], source[15]);
    let (class, overlap_flag) = match flags_and_class & 0b1_1111 {
        LEGACY_OVERLAP => (UNCLASSIFIED, OVERLAP_FLAG),
        class => (class, 0),
    };
    let (return_number, number_of_returns) = (returns & 0b111, (returns >> 3) & 0b111);
    output[14] = return_number | (number_of_returns << 4);
    // LAS has the flags synthetic, key point and withheld above the class in the formats 0 to 5
    output[15] = (flags_and_class >> 5) | overlap_flag | (returns & 0b1100_0000);
    output[16] = class;
    output[17] = source[17];
    let angle = (f64::from(source[16] as i8) * STEPS_PER_DEGREE).round() as i16;
    output[18..20].copy_from_slice(&angle.to_le_bytes());
    output[20..22].copy_from_slice(&source[18..20]);
}

pub(crate) fn copy_all_but_extra_bytes(
    source: &[u8],
    source_format: &Format,
    output: &mut [u8],
    output_format: &Format,
) {
    let base_bytes = |format: &Format| match format.is_extended {
        true => EXTENDED_BASE_BYTES,
        false => LEGACY_BASE_BYTES,
    };
    let (mut from, mut to) = (base_bytes(source_format), base_bytes(output_format));
    match source_format.is_extended == output_format.is_extended {
        true => output[..to].copy_from_slice(&source[..from]),
        false => legacy_base_to_extended(source, output),
    }
    let optional_fields = [
        (
            source_format.has_gps_time,
            output_format.has_gps_time,
            GPS_TIME_BYTES,
        ),
        (
            source_format.has_color,
            output_format.has_color,
            COLOR_BYTES,
        ),
        (source_format.has_nir, output_format.has_nir, INFRARED_BYTES),
    ];
    for (in_source, in_output, length) in optional_fields {
        if in_output {
            match in_source {
                true => output[to..to + length].copy_from_slice(&source[from..from + length]),
                false => output[to..to + length].fill(0),
            }
            to += length;
        }
        if in_source {
            from += length;
        }
    }
}
