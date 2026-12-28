use crate::Error;
use crate::filter::{PmfParams, highest_ground};
use crate::gaps;
use crate::scan::{BYTES_OF_A_BATCH, CellGrid, GROUND, Scan, ScanPoint};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CellStatistic {
    Points,
    Lowest,
    Highest,
    Mean,
    StandardDeviation,
    Percentile(f64),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScanRasterContent {
    TerrainModel,
    SurfaceModel,
    Heights {
        statistic: CellStatistic,
        above_ground: bool,
    },
}

// every length is in metres
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScanRaster {
    pub content: ScanRasterContent,
    pub cell_size: f64,
    pub ground_filter: PmfParams,
    pub largest_gap: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroundPoints {
    pub count: u64,
    pub found_by_the_filter: bool,
}

#[derive(Debug, Clone)]
pub struct ComputedScanRaster {
    pub grid: CellGrid,
    // cells without a value are nan
    pub cells: Vec<f32>,
    pub ground_points: Option<GroundPoints>,
}

// heights above the ground read a terrain model of cells no larger than this
const LARGEST_GROUND_CELL: f64 = 1.0;

struct Ground {
    grid: CellGrid,
    heights: Vec<f32>,
    points: GroundPoints,
}

#[derive(Clone, Copy, Default)]
struct Sum {
    height: f64,
    count: u32,
}

pub(crate) struct LowestHeights {
    grid: CellGrid,
    heights: Vec<f32>,
}

impl LowestHeights {
    pub(crate) fn new(scan: &Scan, params: &PmfParams) -> Self {
        let grid = CellGrid::covering(scan, params.cell_size);
        Self {
            grid,
            heights: vec![f32::NAN; grid.cells() as usize],
        }
    }

    pub(crate) fn add(&mut self, point: &ScanPoint) {
        let lowest = &mut self.heights[self.grid.index(point.position)];
        *lowest = lowest.min(point.position[2] as f32);
    }

    pub(crate) fn ground_test(self, params: &PmfParams) -> impl Fn(&ScanPoint) -> bool + use<> {
        let Self { grid, heights } = self;
        let highest = highest_ground(heights, grid.columns as usize, params);
        move |point| {
            point.is_measured()
                && point.position[2] <= f64::from(highest[grid.index(point.position)])
        }
    }
}

// the lowest and highest heights, and three grids for the windows
const FILTER_BYTES_PER_CELL: u64 = 5 * 4;

pub(crate) fn ground_filter_bytes(scan: &Scan, params: &PmfParams) -> u64 {
    CellGrid::covering(scan, params.cell_size)
        .cells()
        .saturating_mul(FILTER_BYTES_PER_CELL)
}

impl ScanRaster {
    fn ground_cell_size(&self) -> Option<f64> {
        match self.content {
            ScanRasterContent::TerrainModel => Some(self.cell_size),
            ScanRasterContent::Heights {
                above_ground: true, ..
            } => Some(self.cell_size.min(LARGEST_GROUND_CELL)),
            _ => None,
        }
    }

    pub fn memory_bytes(&self, scan: &Scan) -> u64 {
        let cells = CellGrid::covering(scan, self.cell_size).cells();
        let times = u64::saturating_mul;
        let gap_bytes = |grid: &CellGrid| {
            gaps::memory_bytes(grid.columns, grid.rows, self.largest_gap, grid.cell_size)
                .saturating_add(times(grid.cells(), 4))
        };
        let ground = self
            .ground_cell_size()
            .map(|cell_size| CellGrid::covering(scan, cell_size));
        let finding_the_ground = ground.map_or(0, |grid| {
            let sums = times(grid.cells(), size_of::<Sum>() as u64);
            ground_filter_bytes(scan, &self.ground_filter)
                .saturating_add(sums)
                .max(sums.saturating_add(times(grid.cells(), 4)))
                .max(gap_bytes(&grid))
        });
        let computing = match self.content {
            ScanRasterContent::TerrainModel => 0,
            ScanRasterContent::SurfaceModel => gap_bytes(&CellGrid::covering(scan, self.cell_size)),
            ScanRasterContent::Heights { statistic, .. } => {
                let per_cell = match statistic {
                    CellStatistic::Points | CellStatistic::Lowest | CellStatistic::Highest => 4,
                    CellStatistic::Mean => size_of::<Sum>() as u64,
                    CellStatistic::StandardDeviation => size_of::<Spread>() as u64,
                    CellStatistic::Percentile(_) => 4,
                };
                let heights = match statistic {
                    CellStatistic::Percentile(_) => times(scan.point_count(), 4),
                    _ => 0,
                };
                times(cells, per_cell + 4)
                    .saturating_add(heights)
                    .saturating_add(ground.map_or(0, |grid| times(grid.cells(), 4)))
            }
        };
        BYTES_OF_A_BATCH.saturating_add(finding_the_ground.max(computing))
    }

    // how often the points are read
    pub fn passes(&self, has_ground_class: bool) -> u64 {
        let for_the_ground = match (self.ground_cell_size(), has_ground_class) {
            (None, _) => 0,
            (Some(_), true) => 1,
            (Some(_), false) => 2,
        };
        let for_the_cells = match self.content {
            ScanRasterContent::TerrainModel => 0,
            ScanRasterContent::Heights {
                statistic: CellStatistic::Percentile(_),
                ..
            } => 2,
            _ => 1,
        };
        for_the_ground + for_the_cells
    }

    pub fn compute(&self, scan: &Scan) -> Result<ComputedScanRaster, Error> {
        let ground = self
            .ground_cell_size()
            .map(|cell_size| self.ground(scan, cell_size))
            .transpose()?;
        let ground_points = ground.as_ref().map(|ground| ground.points);
        let grid = CellGrid::covering(scan, self.cell_size);
        let cells = match (self.content, ground) {
            (ScanRasterContent::TerrainModel, Some(ground)) => ground.heights,
            (ScanRasterContent::Heights { statistic, .. }, ground) => {
                heights_statistic(scan, &grid, statistic, |point| match &ground {
                    None => Some(point.position[2] as f32),
                    Some(ground) => ground
                        .height_at(point.position)
                        .map(|height| (point.position[2] - height) as f32),
                })?
            }
            _ => {
                let mut cells = heights_statistic(scan, &grid, CellStatistic::Highest, |point| {
                    Some(point.position[2] as f32)
                })?;
                let columns = grid.columns as usize;
                gaps::fill_gaps(&mut cells, columns, self.largest_gap, grid.cell_size);
                cells
            }
        };
        Ok(ComputedScanRaster {
            grid,
            cells,
            ground_points,
        })
    }

    fn ground(&self, scan: &Scan, cell_size: f64) -> Result<Ground, Error> {
        let grid = CellGrid::covering(scan, cell_size);
        let mut sums = vec![Sum::default(); grid.cells() as usize];
        let mut count = 0;
        let mut add = |point: &ScanPoint| {
            let sum = &mut sums[grid.index(point.position)];
            sum.height += point.position[2];
            sum.count += 1;
            count += 1;
        };
        let mut lowest = LowestHeights::new(scan, &self.ground_filter);
        let mut has_ground_class = false;
        scan.for_each_point(|point| {
            if !point.is_measured() {
                return;
            }
            lowest.add(&point);
            if point.class == GROUND {
                has_ground_class = true;
                add(&point);
            }
        })?;
        if !has_ground_class {
            let is_ground = lowest.ground_test(&self.ground_filter);
            scan.for_each_point(|point| {
                if is_ground(&point) {
                    add(&point);
                }
            })?;
        }
        let mut heights: Vec<f32> = sums.iter().map(mean).collect();
        drop(sums);
        let columns = grid.columns as usize;
        gaps::fill_gaps(&mut heights, columns, self.largest_gap, grid.cell_size);
        Ok(Ground {
            grid,
            heights,
            points: GroundPoints {
                count,
                found_by_the_filter: !has_ground_class,
            },
        })
    }
}

fn mean(sum: &Sum) -> f32 {
    // nan for a cell without points
    (sum.height / f64::from(sum.count)) as f32
}

impl Ground {
    fn height_at(&self, [x, y, z]: [f64; 3]) -> Option<f64> {
        if self.heights[self.grid.index([x, y, z])].is_nan() {
            return None;
        }
        let (columns, rows) = (self.grid.columns as i64, self.grid.rows as i64);
        // cells are measured from their centres
        let across = (x - self.grid.west) / self.grid.cell_size - 0.5;
        let down = (self.grid.north - y) / self.grid.cell_size - 0.5;
        let (column, row) = (across.floor(), down.floor());
        let (right, below) = (across - column, down - row);
        let (mut sum, mut weights) = (0.0, 0.0);
        for (column, row, weight) in [
            (column, row, (1.0 - right) * (1.0 - below)),
            (column + 1.0, row, right * (1.0 - below)),
            (column, row + 1.0, (1.0 - right) * below),
            (column + 1.0, row + 1.0, right * below),
        ] {
            let (column, row) = (column as i64, row as i64);
            if column < 0 || row < 0 || column >= columns || row >= rows {
                continue;
            }
            let height = f64::from(self.heights[(row * columns + column) as usize]);
            if !height.is_nan() {
                sum += weight * height;
                weights += weight;
            }
        }
        (weights > 0.0).then_some(sum / weights)
    }
}

#[derive(Clone, Copy, Default)]
struct Spread {
    mean: f64,
    squares: f64,
    count: u32,
}

impl Spread {
    fn add(&mut self, height: f64) {
        self.count += 1;
        let from_the_old_mean = height - self.mean;
        self.mean += from_the_old_mean / f64::from(self.count);
        self.squares += from_the_old_mean * (height - self.mean);
    }
}

fn heights_statistic(
    scan: &Scan,
    grid: &CellGrid,
    statistic: CellStatistic,
    height_of: impl Fn(&ScanPoint) -> Option<f32>,
) -> Result<Vec<f32>, Error> {
    let cells = grid.cells() as usize;
    let for_each_height = |visit: &mut dyn FnMut(usize, f32)| {
        scan.for_each_point(|point| {
            if point.is_measured()
                && let Some(height) = height_of(&point)
            {
                visit(grid.index(point.position), height);
            }
        })
    };
    Ok(match statistic {
        CellStatistic::Points => {
            let mut counts = vec![0u32; cells];
            for_each_height(&mut |cell, _| counts[cell] += 1)?;
            counts.into_iter().map(|count| count as f32).collect()
        }
        CellStatistic::Lowest => {
            let mut lowest = vec![f32::NAN; cells];
            for_each_height(&mut |cell, height| lowest[cell] = lowest[cell].min(height))?;
            lowest
        }
        CellStatistic::Highest => {
            let mut highest = vec![f32::NAN; cells];
            for_each_height(&mut |cell, height| highest[cell] = highest[cell].max(height))?;
            highest
        }
        CellStatistic::Mean => {
            let mut sums = vec![Sum::default(); cells];
            for_each_height(&mut |cell, height| {
                sums[cell].height += f64::from(height);
                sums[cell].count += 1;
            })?;
            sums.iter().map(mean).collect()
        }
        CellStatistic::StandardDeviation => {
            let mut spreads = vec![Spread::default(); cells];
            for_each_height(&mut |cell, height| spreads[cell].add(f64::from(height)))?;
            spreads
                .iter()
                .map(|spread| (spread.squares / f64::from(spread.count)).sqrt() as f32)
                .collect()
        }
        CellStatistic::Percentile(percent) => {
            let mut ends = vec![0u32; cells];
            for_each_height(&mut |cell, _| ends[cell] += 1)?;
            let mut before = 0;
            for end in &mut ends {
                before += *end;
                *end = before;
            }
            let mut heights = vec![0f32; before as usize];
            for_each_height(&mut |cell, height| {
                ends[cell] -= 1;
                heights[ends[cell] as usize] = height;
            })?;
            let starts = ends;
            (0..cells)
                .map(|cell| {
                    let end = starts.get(cell + 1).copied().unwrap_or(before);
                    percentile(&mut heights[starts[cell] as usize..end as usize], percent)
                })
                .collect()
        }
    })
}

// interpolated between the two nearest ranks, as numpy does
fn percentile(heights: &mut [f32], percent: f64) -> f32 {
    if heights.is_empty() {
        return f32::NAN;
    }
    let rank = percent / 100.0 * (heights.len() - 1) as f64;
    let (_, below, above) = heights.select_nth_unstable_by(rank as usize, f32::total_cmp);
    let next = above.iter().copied().fold(f32::NAN, f32::min);
    match next.is_nan() {
        true => *below,
        false => *below + rank.fract() as f32 * (next - *below),
    }
}
