use std::path::Path;

use las::{Header, PointDataBuilder, Transform, Vector};
use rayon::prelude::*;

use crate::Error;
use crate::extra_bytes::{CopiedBytes, ExtraBytes};
use crate::io::for_each_batch;
use crate::joined_header::{NamedHeader, joined_header, with_file_name};
use crate::outline::Outline;
use crate::record_fields::copy_all_but_extra_bytes;
use crate::scan::{BYTES_OF_A_BATCH, POINTS_PER_BATCH, Scan, open};
use crate::scan_cleaning::{OutputFile, laz_header};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeptSide {
    Inside,
    Outside,
}

#[derive(Debug, Clone)]
pub struct ScanCut {
    pub outline_in_file_coordinates: Outline,
    pub kept: KeptSide,
}

impl ScanCut {
    fn keeps(&self, place: [f64; 2]) -> bool {
        self.outline_in_file_coordinates.contains_or_touches(place)
            == (self.kept == KeptSide::Inside)
    }
}

fn axes(transforms: &Vector<Transform>) -> [Transform; 3] {
    [transforms.x, transforms.y, transforms.z]
}

fn stored_number(record: &[u8], axis: usize) -> i32 {
    let bytes = &record[4 * axis..][..4];
    i32::from_le_bytes(bytes.try_into().expect("a coordinate has 4 bytes"))
}

struct RecordConversion<'a> {
    source: &'a Header,
    output: &'a Header,
    extra_bytes: Vec<CopiedBytes>,
    has_new_coordinates: bool,
}

impl<'a> RecordConversion<'a> {
    fn new(source: &'a Header, output: &'a Header) -> Result<Self, Error> {
        Ok(Self {
            source,
            output,
            extra_bytes: ExtraBytes::of(source)?.copies_into(&ExtraBytes::of(output)?),
            has_new_coordinates: source.transforms() != output.transforms(),
        })
    }

    fn write(&self, source: &[u8], output: &mut [u8]) -> Result<(), Error> {
        let (source_format, output_format) =
            (self.source.point_format(), self.output.point_format());
        let extra_bytes = output.len() - usize::from(output_format.extra_bytes);
        output[extra_bytes..].fill(0);
        copy_all_but_extra_bytes(source, source_format, output, output_format);
        let source_extra_bytes = source.len() - usize::from(source_format.extra_bytes);
        for &CopiedBytes { from, to, length } in &self.extra_bytes {
            output[extra_bytes + to..][..length]
                .copy_from_slice(&source[source_extra_bytes + from..][..length]);
        }
        if !self.has_new_coordinates {
            return Ok(());
        }
        let transforms = axes(self.source.transforms())
            .into_iter()
            .zip(axes(self.output.transforms()));
        for (axis, (from, to)) in transforms.enumerate() {
            let number = to
                .inverse(from.direct(stored_number(source, axis)))
                .map_err(|_| {
                    Error::InvalidParameter(
                        "the scan has points outside the extent in its header, write it again with a program that corrects the header, for example lasinfo -repair or pdal translate"
                            .to_string(),
                    )
                })?;
            output[4 * axis..][..4].copy_from_slice(&number.to_le_bytes());
        }
        Ok(())
    }
}

impl Scan {
    pub fn cutting_memory_bytes(cut: Option<&ScanCut>) -> u64 {
        2 * BYTES_OF_A_BATCH + cut.map_or(0, |cut| cut.outline_in_file_coordinates.bytes())
    }

    pub fn write_as_one_laz(
        &self,
        file: &Path,
        cut: Option<&ScanCut>,
        crs_wkt: Option<&str>,
    ) -> Result<u64, Error> {
        let sources = self
            .files()
            .iter()
            .map(|source| {
                let file_name = source
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                let header = laz_header(source, false, crs_wkt)
                    .map_err(|error| with_file_name(&file_name, error))?;
                Ok(NamedHeader { file_name, header })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let header = joined_header(&sources, self.extent_in_the_files())?;
        let conversions = sources
            .iter()
            .map(|source| {
                RecordConversion::new(&source.header, &header)
                    .map_err(|error| with_file_name(&source.file_name, error))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let longest_record = sources
            .iter()
            .map(|source| &source.header)
            .chain([&header])
            .map(|header| u64::from(header.point_format().len()))
            .max()
            .unwrap_or(1);
        // las has a batch as records and compressed, once for reading and once for writing
        let points_per_batch =
            (2 * BYTES_OF_A_BATCH / (4 * longest_record)).clamp(1, POINTS_PER_BATCH);
        let mut kept = PointDataBuilder::new().for_header(&header).build();
        let mut output = OutputFile::create(file.to_path_buf(), header.clone())?;
        let mut write_points_of = |source: &Path, conversion: &RecordConversion<'_>| {
            for_each_batch(&mut open(source)?, points_per_batch, |batch| {
                let [x, y, _] = axes(batch.transforms());
                let is_kept = |record: &&[u8]| {
                    cut.is_none_or(|cut| {
                        cut.keeps([
                            x.direct(stored_number(record, 0)),
                            y.direct(stored_number(record, 1)),
                        ])
                    })
                };
                let chosen: Vec<&[u8]> = batch
                    .raw_bytes()
                    .par_chunks_exact(batch.record_len())
                    .filter(is_kept)
                    .collect();
                let record_length = kept.record_len();
                kept.resize_for(chosen.len())
                    .par_chunks_exact_mut(record_length)
                    .zip(chosen)
                    .try_for_each(|(output, source)| conversion.write(source, output))?;
                output.write(&kept)
            })
        };
        let written = self
            .files()
            .iter()
            .zip(&sources)
            .zip(&conversions)
            .try_for_each(|((file, source), conversion)| {
                write_points_of(file, conversion)
                    .map_err(|error| with_file_name(&source.file_name, error))
            });
        if let Err(error) = written {
            // las::Writer panics when it is dropped after a failed write
            std::mem::forget(output);
            std::fs::remove_file(file)?;
            return Err(error);
        }
        let points = output.points;
        output.finish()?.map(|_| points).ok_or(Error::EmptyCloud)
    }
}
