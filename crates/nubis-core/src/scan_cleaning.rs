use std::fs::File;
use std::io::{BufReader, BufWriter, Seek, Write};
use std::path::{Path, PathBuf};

use las::{Builder, Header, PointData, PointDataBuilder, Writer};

use crate::Error;
use crate::filter::PmfParams;
use crate::io::{LAS_1_4, for_each_batch, kept_header, read_kept_records, write_class};
use crate::scan::{BYTES_OF_A_BATCH, GROUND, POINTS_PER_BATCH, Scan, ScanPoint, open};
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CleanedScan {
    pub files: Vec<PathBuf>,
    pub points_read: u64,
    pub points_written: u64,
    pub stray_points: Option<u64>,
    pub ground_points: Option<u64>,
}

struct OutputFile {
    path: PathBuf,
    writer: Writer<BufWriter<File>>,
    points: u64,
}

impl OutputFile {
    fn create(path: PathBuf, header: Header) -> Result<Self, Error> {
        let file = BufWriter::new(File::create(&path)?);
        Ok(Self {
            path,
            writer: Writer::new(file, header)?,
            points: 0,
        })
    }

    fn write(&mut self, points: &PointData) -> Result<(), Error> {
        self.points += points.len() as u64;
        Ok(self.writer.write_points(points)?)
    }

    fn finish(self) -> Result<Option<PathBuf>, Error> {
        self.writer.into_inner()?.flush()?;
        if self.points == 0 {
            std::fs::remove_file(&self.path)?;
            return Ok(None);
        }
        Ok(Some(self.path))
    }
}

fn laz_header(source: &Path) -> Result<Header, Error> {
    let mut reader = BufReader::new(File::open(source)?);
    let kept_records = read_kept_records(&mut reader)?;
    reader.rewind()?;
    let mut builder = Builder::from(kept_header(&Header::new(&mut reader)?, kept_records)?);
    // LAS 1.2 and 1.3 headers count by return for returns 1 to 5 only
    builder.version = LAS_1_4;
    builder.point_format.is_compressed = true;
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

    pub fn write(&self, scan: &Scan, directory: &Path) -> Result<CleanedScan, Error> {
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
        let (mut points_written, mut ground_points) = (0, 0);
        for (source, number) in scan.files().iter().zip(1..) {
            let name = match scan.files().len() {
                1 => "scan.laz".to_string(),
                _ => format!("scan-{number}.laz"),
            };
            let header = laz_header(source)?;
            let is_extended = header.point_format().is_extended;
            let mut kept = PointDataBuilder::new().for_header(&header).build();
            let mut output = OutputFile::create(directory.join(name), header)?;
            let written = for_each_batch(&mut open(source)?, POINTS_PER_BATCH, |batch| {
                let records = batch.raw_bytes().chunks_exact(batch.record_len());
                let chosen: Vec<(&[u8], u8)> = scan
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
                        is_kept.then_some((record, class))
                    })
                    .collect();
                let bytes = kept.resize_for(chosen.len());
                for (output, (record, class)) in
                    bytes.chunks_exact_mut(batch.record_len()).zip(chosen)
                {
                    output.copy_from_slice(record);
                    write_class(output, class, is_extended);
                    ground_points += u64::from(class == GROUND);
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
