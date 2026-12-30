use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use las::{Header, PointData, Reader};

use crate::Error;
use crate::io::{for_each_batch, most_points_at_once, with_checked_records};

pub const GROUND: u8 = 2;
const LOW_NOISE: u8 = 7;
const HIGH_NOISE: u8 = 18;

// laz decompresses the chunks of a batch on all cores, and most chunks have 50 000 points
pub(crate) const POINTS_PER_BATCH: u64 = 1 << 20;
// a batch takes 60 MB as records and as much again compressed
pub(crate) const BYTES_OF_A_BATCH: u64 = 160 << 20;

const FLAGS_BYTE: usize = 15;
const LEGACY_WITHHELD: u8 = 0b1000_0000;
const EXTENDED_WITHHELD: u8 = 0b0000_0100;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetresPerUnit {
    pub horizontal: f64,
    pub vertical: f64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ScanPoint {
    // metres
    pub(crate) position: [f64; 3],
    pub(crate) class: u8,
    is_withheld: bool,
}

impl ScanPoint {
    pub(crate) fn is_measured(&self) -> bool {
        !self.is_withheld && self.class != LOW_NOISE && self.class != HIGH_NOISE
    }
}

#[derive(Debug, Clone)]
pub struct Scan {
    files: Vec<PathBuf>,
    pub(crate) metres_per_unit: MetresPerUnit,
    point_count: u64,
    // metres
    pub(crate) low: [f64; 3],
    pub(crate) high: [f64; 3],
}

pub(crate) fn open_file(file: &Path) -> Result<BufReader<File>, Error> {
    with_checked_records(BufReader::new(File::open(file)?))
}

pub(crate) fn open(file: &Path) -> Result<Reader, Error> {
    Ok(Reader::new(open_file(file)?)?)
}

impl Scan {
    pub fn open(files: &[PathBuf], metres_per_unit: MetresPerUnit) -> Result<Self, Error> {
        let mut scan = Self {
            files: files.to_vec(),
            metres_per_unit,
            point_count: 0,
            low: [f64::INFINITY; 3],
            high: [f64::NEG_INFINITY; 3],
        };
        for file in files {
            let header = Header::new(open_file(file)?)?;
            if header.number_of_points() == 0 {
                continue;
            }
            scan.point_count = scan.point_count.saturating_add(header.number_of_points());
            let bounds = header.bounds();
            let low = scan.in_metres([bounds.min.x, bounds.min.y, bounds.min.z]);
            let high = scan.in_metres([bounds.max.x, bounds.max.y, bounds.max.z]);
            for axis in 0..3 {
                scan.low[axis] = scan.low[axis].min(low[axis]);
                scan.high[axis] = scan.high[axis].max(high[axis]);
            }
        }
        if scan.point_count == 0 {
            return Err(Error::EmptyCloud);
        }
        if scan.point_count > u64::from(u32::MAX) {
            return Err(Error::InvalidParameter(format!(
                "the scan has {} points, and at most {} are read at once",
                scan.point_count,
                u32::MAX
            )));
        }
        let has_extent = (0..3).all(|axis| {
            scan.low[axis] <= scan.high[axis] && (scan.high[axis] - scan.low[axis]).is_finite()
        });
        if !has_extent {
            return Err(Error::InvalidParameter(
                "the header of the scan has no usable extent".to_string(),
            ));
        }
        Ok(scan)
    }

    pub fn point_count(&self) -> u64 {
        self.point_count
    }

    // west, south, east and north in metres
    pub fn horizontal_extent(&self) -> [f64; 4] {
        [self.low[0], self.low[1], self.high[0], self.high[1]]
    }

    pub fn metres_across(&self) -> [f64; 3] {
        std::array::from_fn(|axis| self.high[axis] - self.low[axis])
    }

    pub(crate) fn files(&self) -> &[PathBuf] {
        &self.files
    }

    pub(crate) fn extent(&self) -> [[f64; 3]; 2] {
        [self.low, self.high]
    }

    pub(crate) fn extent_in_the_files(&self) -> [[f64; 3]; 2] {
        let MetresPerUnit {
            horizontal,
            vertical,
        } = self.metres_per_unit;
        self.extent()
            .map(|[x, y, z]| [x / horizontal, y / horizontal, z / vertical])
    }

    fn in_metres(&self, [x, y, z]: [f64; 3]) -> [f64; 3] {
        let MetresPerUnit {
            horizontal,
            vertical,
        } = self.metres_per_unit;
        [x * horizontal, y * horizontal, z * vertical]
    }

    // false for a scan whose ground points come later
    pub fn starts_with_ground_points(&self) -> Result<bool, Error> {
        const POINTS_READ: u64 = 50_000;
        let mut reader = open(&self.files[0])?;
        let points_read = POINTS_READ.min(most_points_at_once(reader.header()));
        let batch = reader.read_points(points_read)?;
        Ok(batch.classification().any(|class| class == GROUND))
    }

    pub(crate) fn points_of(&self, batch: &PointData) -> Result<Vec<ScanPoint>, Error> {
        // headers have the extent rounded to the scale of the coordinates, or to fewer decimals
        const ROUNDED_AWAY: f64 = 0.01;
        let withheld = if batch.format().is_extended {
            EXTENDED_WITHHELD
        } else {
            LEGACY_WITHHELD
        };
        let records = batch.raw_bytes().chunks_exact(batch.record_len());
        let positions = batch.x().zip(batch.y()).zip(batch.z());
        let points: Vec<ScanPoint> = positions
            .zip(batch.classification().zip(records))
            .map(|(((x, y), z), (class, record))| ScanPoint {
                position: self.in_metres([x, y, z]),
                class,
                is_withheld: record[FLAGS_BYTE] & withheld != 0,
            })
            .collect();
        let is_outside = |point: &ScanPoint| {
            (0..3).any(|axis| {
                point.position[axis] < self.low[axis] - ROUNDED_AWAY
                    || point.position[axis] > self.high[axis] + ROUNDED_AWAY
            })
        };
        if points.iter().any(is_outside) {
            return Err(Error::InvalidParameter(
                "the scan has points outside the extent in its header, write it again with a program that corrects the header, for example lasinfo -repair or pdal translate"
                    .to_string(),
            ));
        }
        Ok(points)
    }

    pub(crate) fn for_each_point(&self, mut visit: impl FnMut(ScanPoint)) -> Result<(), Error> {
        for file in &self.files {
            for_each_batch(&mut open(file)?, POINTS_PER_BATCH, |batch| {
                self.points_of(batch)?.into_iter().for_each(&mut visit);
                Ok(())
            })?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellGrid {
    // metres
    pub west: f64,
    pub north: f64,
    pub cell_size: f64,
    pub columns: u64,
    pub rows: u64,
}

impl CellGrid {
    pub fn covering(scan: &Scan, cell_size: f64) -> Self {
        let first = |axis: usize| (scan.low[axis] / cell_size).floor();
        // las rounds the extent of a header outward, often onto the border of a cell
        let count = |axis: usize| ((scan.high[axis] / cell_size).ceil() - first(axis)).max(1.0);
        let (columns, rows) = (count(0), count(1));
        Self {
            west: first(0) * cell_size,
            north: (first(1) + rows) * cell_size,
            cell_size,
            columns: columns as u64,
            rows: rows as u64,
        }
    }

    pub fn cells(&self) -> u64 {
        self.columns.saturating_mul(self.rows)
    }

    pub(crate) fn index(&self, [x, y, _]: [f64; 3]) -> usize {
        // the outer cells also take the points on their border and past a rounded extent
        let within = |cell: f64, count: u64| (cell.floor().max(0.0) as u64).min(count - 1);
        let south = self.north - self.rows as f64 * self.cell_size;
        let column = within((x - self.west) / self.cell_size, self.columns);
        let row = self.rows - 1 - within((y - south) / self.cell_size, self.rows);
        (row * self.columns + column) as usize
    }
}
