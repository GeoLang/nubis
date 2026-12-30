use std::fs::File;
use std::io::{BufWriter, Seek, Write};
use std::path::{Path, PathBuf};

use las::point::Format;
use las::{Builder, Header, PointData, PointDataBuilder, Vlr, Writer};

use crate::Error;
use crate::filter::PmfParams;
use crate::io::{
    LAS_1_4, for_each_batch, is_extra_bytes_record, kept_header, read_kept_records, write_class,
};
use crate::record_fields::{COLOR_BYTES, color_start, copy_all_but_extra_bytes};
use crate::scan::{BYTES_OF_A_BATCH, GROUND, POINTS_PER_BATCH, Scan, ScanPoint, open, open_file};
use crate::scan_raster::{LowestHeights, ground_filter_bytes};
use crate::stray_points::{self, IndexedPoint, stray_points};
use crate::voxels::OccupiedVoxels;

const UNCLASSIFIED: u8 = 1;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StrayPoints {
    pub neighbours: usize,
    pub standard_deviations: f64,
}

// every length is in metres
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ScanCleaning {
    pub stray_points: Option<StrayPoints>,
    pub ground: Option<PmfParams>,
    // all classes when it is empty
    pub kept_classes: Vec<u8>,
    pub spacing: Option<f64>,
}

// colors at places in the coordinates of the scan's file, none where the photo has no color
pub type ColorsAt<'a> = &'a mut dyn FnMut(&[[f64; 2]]) -> Result<Vec<Option<[u8; 3]>>, Error>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CleanedScan {
    pub files: Vec<PathBuf>,
    pub points_read: u64,
    pub points_written: u64,
    pub stray_points: Option<u64>,
    pub ground_points: Option<u64>,
    pub colored_points: Option<u64>,
}

pub(crate) struct OutputFile {
    path: PathBuf,
    writer: Writer<BufWriter<File>>,
    pub(crate) points: u64,
}

impl OutputFile {
    pub(crate) fn create(path: PathBuf, header: Header) -> Result<Self, Error> {
        let file = BufWriter::new(File::create(&path)?);
        let writer = match Writer::new(file, header) {
            Ok(writer) => writer,
            Err(error) => {
                std::fs::remove_file(&path)?;
                return Err(error.into());
            }
        };
        Ok(Self {
            path,
            writer,
            points: 0,
        })
    }

    pub(crate) fn write(&mut self, points: &PointData) -> Result<(), Error> {
        self.points += points.len() as u64;
        Ok(self.writer.write_points(points)?)
    }

    pub(crate) fn finish(self) -> Result<Option<PathBuf>, Error> {
        self.writer.into_inner()?.flush()?;
        if self.points == 0 {
            std::fs::remove_file(&self.path)?;
            return Ok(None);
        }
        Ok(Some(self.path))
    }
}

struct ChosenRecord<'a> {
    record: &'a [u8],
    class: u8,
    place: [f64; 2],
}

fn write_color(record: &mut [u8], format: &Format, color: [u8; 3]) {
    // LAS colors have 16 bits, and 257 times 255 is the highest value
    let channels = color.map(|channel| u16::from(channel) * 257);
    let bytes = &mut record[color_start(format)..][..COLOR_BYTES];
    for (bytes, channel) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(channels) {
        *bytes = channel.to_le_bytes();
    }
}

pub(crate) fn laz_header(
    source: &Path,
    has_new_colors: bool,
    crs_wkt: Option<&str>,
) -> Result<Header, Error> {
    let mut reader = open_file(source)?;
    let mut kept_records = read_kept_records(&mut reader)?;
    if let Some(wkt) = crs_wkt {
        kept_records.retain(is_extra_bytes_record);
        kept_records.push(Vlr {
            user_id: "LASF_Projection".to_string(),
            record_id: 2112,
            description: "OGC WKT".to_string(),
            // LAS ends the text with a zero byte
            data: format!("{wkt}\0").into_bytes(),
        });
    }
    reader.rewind()?;
    let mut builder = Builder::from(kept_header(&Header::new(&mut reader)?, kept_records)?);
    // LAS 1.2 and 1.3 headers count by return for returns 1 to 5 only
    builder.version = LAS_1_4;
    builder.point_format.is_compressed = true;
    builder.point_format.has_color |= has_new_colors;
    Ok(builder.into_header()?)
}

impl ScanCleaning {
    pub fn memory_bytes(&self, scan: &Scan) -> u64 {
        let points = scan.point_count();
        let flags = if self.stray_points.is_some() {
            points
        } else {
            0
        };
        let finding_strays = match self.stray_points {
            Some(_) => points.saturating_mul(stray_points::BYTES_PER_POINT),
            None => 0,
        };
        let finding_ground = self
            .ground
            .map_or(0, |params| ground_filter_bytes(scan, &params));
        let thinning = self.spacing.map_or(0, |spacing| {
            OccupiedVoxels::memory_bytes(scan.extent(), spacing, points)
        });
        // the compressor has a batch of its own
        (2 * BYTES_OF_A_BATCH)
            .saturating_add(flags)
            .saturating_add(finding_strays.max(finding_ground.saturating_add(thinning)))
    }

    pub fn passes(&self) -> u64 {
        1 + u64::from(self.stray_points.is_some()) + u64::from(self.ground.is_some())
    }

    pub fn write(
        &self,
        scan: &Scan,
        directory: &Path,
        mut colors_at: Option<ColorsAt<'_>>,
        crs_wkt: Option<&str>,
    ) -> Result<CleanedScan, Error> {
        let is_stray = self
            .stray_points
            .map(|settings| find_stray_points(scan, settings))
            .transpose()?;
        let is_left_out = |index: usize| is_stray.as_ref().is_some_and(|stray| stray[index]);
        let is_ground = self
            .ground
            .map(|params| {
                let mut lowest = LowestHeights::new(scan, &params);
                let mut index = 0;
                scan.for_each_point(|point| {
                    if point.is_measured() && !is_left_out(index) {
                        lowest.add(&point);
                    }
                    index += 1;
                })?;
                Ok::<_, Error>(lowest.ground_test(&params))
            })
            .transpose()?;
        let mut voxels = self
            .spacing
            .map(|spacing| OccupiedVoxels::new(scan.extent(), spacing, scan.point_count()));

        let class_of = |point: &ScanPoint| match &is_ground {
            Some(is_ground) if is_ground(point) => GROUND,
            Some(_) if point.class == GROUND => UNCLASSIFIED,
            _ => point.class,
        };
        let mut index = 0;
        let mut files = Vec::new();
        let (mut points_written, mut ground_points, mut colored_points) = (0, 0, 0);
        for (source, number) in scan.files().iter().zip(1..) {
            let name = match scan.files().len() {
                1 => "scan.laz".to_string(),
                _ => format!("scan-{number}.laz"),
            };
            let header = laz_header(source, colors_at.is_some(), crs_wkt)?;
            let output_format = *header.point_format();
            let mut kept = PointDataBuilder::new().for_header(&header).build();
            let mut output = OutputFile::create(directory.join(name), header)?;
            let written = for_each_batch(&mut open(source)?, POINTS_PER_BATCH, |batch| {
                let records = batch.raw_bytes().chunks_exact(batch.record_len());
                let chosen: Vec<ChosenRecord<'_>> = scan
                    .points_of(batch)?
                    .iter()
                    .zip(records)
                    .filter_map(|(point, record)| {
                        index += 1;
                        let class = class_of(point);
                        let is_kept = !is_left_out(index - 1)
                            && (self.kept_classes.is_empty() || self.kept_classes.contains(&class))
                            && voxels
                                .as_mut()
                                .is_none_or(|voxels| voxels.insert(point.position));
                        let [x, y, _] = point.position;
                        is_kept.then_some(ChosenRecord {
                            record,
                            class,
                            place: [x, y].map(|metres| metres / scan.metres_per_unit.horizontal),
                        })
                    })
                    .collect();
                let bytes = kept.resize_for(chosen.len());
                let output_bytes = usize::from(output_format.len());
                for (output, chosen) in bytes.chunks_exact_mut(output_bytes).zip(&chosen) {
                    copy_all_but_extra_bytes(chosen.record, batch.format(), output, &output_format);
                    let extra_bytes = usize::from(output_format.extra_bytes);
                    output[output_bytes - extra_bytes..]
                        .copy_from_slice(&chosen.record[batch.record_len() - extra_bytes..]);
                    write_class(output, chosen.class, output_format.is_extended);
                    ground_points += u64::from(chosen.class == GROUND);
                }
                if let Some(colors_at) = &mut colors_at {
                    let places: Vec<[f64; 2]> = chosen.iter().map(|chosen| chosen.place).collect();
                    let colors = colors_at(&places)?;
                    for (output, color) in bytes.chunks_exact_mut(output_bytes).zip(colors) {
                        if let Some(color) = color {
                            write_color(output, &output_format, color);
                            colored_points += 1;
                        }
                    }
                }
                output.write(&kept)
            });
            if let Err(error) = written {
                // las::Writer panics when it is dropped after a failed write
                std::mem::forget(output);
                return Err(error);
            }
            points_written += output.points;
            files.extend(output.finish()?);
        }
        if files.is_empty() {
            return Err(Error::EmptyCloud);
        }
        Ok(CleanedScan {
            files,
            points_read: scan.point_count(),
            points_written,
            stray_points: is_stray
                .map(|stray| stray.into_iter().filter(|&is_stray| is_stray).count() as u64),
            ground_points: is_ground.map(|_| ground_points),
            colored_points: colors_at.map(|_| colored_points),
        })
    }
}

fn find_stray_points(scan: &Scan, settings: StrayPoints) -> Result<Vec<bool>, Error> {
    let mut points = Vec::with_capacity(scan.point_count() as usize);
    let mut marked_as_noise = Vec::new();
    let mut index = 0u32;
    scan.for_each_point(|point| {
        if point.is_measured() {
            let position =
                std::array::from_fn(|axis| (point.position[axis] - scan.low[axis]) as f32);
            points.push(IndexedPoint { position, index });
        } else {
            marked_as_noise.push(index);
        }
        index += 1;
    })?;
    let mut is_stray = stray_points(
        points,
        index as usize,
        settings.neighbours,
        settings.standard_deviations,
    );
    for index in marked_as_noise {
        is_stray[index as usize] = true;
    }
    Ok(is_stray)
}
