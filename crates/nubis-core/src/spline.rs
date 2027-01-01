use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::ops::Range;

use rayon::prelude::*;

use crate::{Error, GridWindow, InterpolatedGrid, Point3, PointCloud};

const SEGMENT_POINTS: usize = 40;
const FIT_POINTS: usize = 600;
const NEAR_POINTS: usize = 200;
const BLEND_POINTS: usize = SEGMENT_POINTS + 20;
const BLEND_SHARE: f64 = 0.1;
const DISTANCE_POWER: f64 = 1.5;
// v.surf.rst divides distances by the side of a square with this many points at the mean density
const TENSION_POINTS: f64 = 300.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplineSettings {
    tension: f64,
    smoothing: f64,
}

impl SplineSettings {
    pub const DEFAULT_TENSION: f64 = 40.0;
    pub const DEFAULT_SMOOTHING: f64 = 0.1;

    pub fn new(tension: f64, smoothing: f64) -> Result<SplineSettings, Error> {
        if !(tension.is_finite() && tension > 0.0) {
            return Err(Error::InvalidParameter(format!(
                "spline tension has to be positive, got {tension}"
            )));
        }
        if !(smoothing.is_finite() && smoothing >= 0.0) {
            return Err(Error::InvalidParameter(format!(
                "spline smoothing has to be zero or more, got {smoothing}"
            )));
        }
        Ok(SplineSettings { tension, smoothing })
    }
}

#[derive(Debug, Clone, Copy)]
struct Site {
    position: [f64; 2],
    value: f64,
}

#[derive(Debug, Clone, Copy)]
struct Rectangle {
    low: [f64; 2],
    high: [f64; 2],
}

impl Rectangle {
    fn around(positions: impl IntoIterator<Item = [f64; 2]>) -> Rectangle {
        let empty = Rectangle {
            low: [f64::INFINITY; 2],
            high: [f64::NEG_INFINITY; 2],
        };
        positions
            .into_iter()
            .fold(empty, |bounds, position| Rectangle {
                low: [0, 1].map(|axis| bounds.low[axis].min(position[axis])),
                high: [0, 1].map(|axis| bounds.high[axis].max(position[axis])),
            })
    }

    fn sides(&self) -> [f64; 2] {
        [0, 1].map(|axis| self.high[axis] - self.low[axis])
    }

    fn longest_side(&self) -> f64 {
        let [width, height] = self.sides();
        width.max(height)
    }

    fn relative_position(&self, position: [f64; 2]) -> [f64; 2] {
        [0, 1].map(|axis| (position[axis] - self.low[axis]) / self.longest_side())
    }

    fn expanded(&self, margins: [f64; 2]) -> Rectangle {
        Rectangle {
            low: [0, 1].map(|axis| self.low[axis] - margins[axis]),
            high: [0, 1].map(|axis| self.high[axis] + margins[axis]),
        }
    }

    fn overshoot(&self, axis: usize, coordinate: f64) -> f64 {
        (self.low[axis] - coordinate)
            .max(coordinate - self.high[axis])
            .max(0.0)
    }

    fn gap(&self, other: &Rectangle) -> f64 {
        let [x, y] = [0, 1].map(|axis| {
            (self.low[axis] - other.high[axis])
                .max(other.low[axis] - self.high[axis])
                .max(0.0)
        });
        x.hypot(y)
    }
}

fn mean_spacing(bounds: &Rectangle, count: usize) -> f64 {
    let [width, height] = bounds.sides();
    let longest = bounds.longest_side();
    let count = count as f64;
    // points on one line cover no area, their spacing is the line's length over their count
    ((width * height).max(longest * longest / count) / count).sqrt()
}

fn collect_group_spacings(sites: &mut [Site], spacings: &mut Vec<f64>) {
    const GROUP_POINTS: usize = 4;
    let bounds = Rectangle::around(sites.iter().map(|site| site.position));
    if sites.len() <= GROUP_POINTS {
        spacings.push(mean_spacing(&bounds, sites.len()));
        return;
    }
    let [width, height] = bounds.sides();
    let axis = usize::from(height > width);
    let half = sites.len() / 2;
    sites.select_nth_unstable_by(half, |a, b| a.position[axis].total_cmp(&b.position[axis]));
    let (below, above) = sites.split_at_mut(half);
    collect_group_spacings(below, spacings);
    collect_group_spacings(above, spacings);
}

fn merge_distance(mut sites: Vec<Site>) -> f64 {
    const MERGE_SPACINGS: f64 = 0.01;
    // f64 coordinates of 5000 km are 1e-9 m apart, 1e-12 of a survey of 1 km
    const SMALLEST_DISTANCE: f64 = 1e-12;
    let mut spacings = Vec::with_capacity(sites.len());
    collect_group_spacings(&mut sites, &mut spacings);
    spacings.sort_unstable_by(f64::total_cmp);
    let median = spacings[(spacings.len() - 1) / 2];
    (MERGE_SPACINGS * median).max(SMALLEST_DISTANCE)
}

fn merged_sites(mut sites: Vec<Site>) -> Vec<Site> {
    struct Group {
        position: [f64; 2],
        values: f64,
        count: f64,
    }
    sites.sort_unstable_by(|a, b| {
        a.position[0]
            .total_cmp(&b.position[0])
            .then(a.position[1].total_cmp(&b.position[1]))
            .then(a.value.total_cmp(&b.value))
    });
    let merge_distance = merge_distance(sites.clone());
    let mut groups: Vec<Group> = Vec::with_capacity(sites.len());
    let mut bins: HashMap<[i64; 2], Vec<usize>> = HashMap::with_capacity(sites.len());
    for Site { position, value } in sites {
        let [column, row] = position.map(|share| (share / merge_distance).floor() as i64);
        let near = (column - 1..=column)
            .flat_map(|column| (row - 1..=row + 1).map(move |row| [column, row]))
            .filter_map(|bin| bins.get(&bin))
            .flatten()
            .copied()
            .filter(|&index| {
                squared_distance(position, groups[index].position) <= merge_distance.powi(2)
            })
            .max();
        match near {
            Some(index) => {
                let group = &mut groups[index];
                group.values += value;
                group.count += 1.0;
            }
            None => {
                bins.entry([column, row]).or_default().push(groups.len());
                groups.push(Group {
                    position,
                    values: value,
                    count: 1.0,
                });
            }
        }
    }
    groups
        .into_iter()
        .map(|group| Site {
            position: group.position,
            value: group.values / group.count,
        })
        .collect()
}

struct RadialFunction {
    argument_scale: f64,
    nodes: Vec<[f64; 2]>,
}

impl RadialFunction {
    const STEPS_PER_UNIT: f64 = 64.0;
    // E1(x) is under 1e-18 from here on, so the function is ln(x) + EULER_GAMMA
    const LOGARITHM_FROM: f64 = 38.0;
    const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;

    // E1(x) + ln(x) + EULER_GAMMA is the integral of (1 - exp(-t)) / t from 0 to x
    fn new(tension: f64, mean_spacing: f64) -> RadialFunction {
        let half_tension = tension / (2.0 * TENSION_POINTS.sqrt() * mean_spacing);
        let slope = |x: f64| if x == 0.0 { 1.0 } else { -(-x).exp_m1() / x };
        let step = 1.0 / Self::STEPS_PER_UNIT;
        let count = (Self::LOGARITHM_FROM * Self::STEPS_PER_UNIT) as usize + 2;
        let mut value = 0.0;
        let nodes = (0..count)
            .map(|index| {
                let start = index as f64 * step;
                let node = [value, slope(start) * step];
                // three point Gauss-Legendre quadrature
                let middle = start + 0.5 * step;
                let offset = 0.5 * step * 0.6_f64.sqrt();
                value += step / 18.0
                    * (5.0 * slope(middle - offset)
                        + 8.0 * slope(middle)
                        + 5.0 * slope(middle + offset));
                node
            })
            .collect();
        RadialFunction {
            argument_scale: half_tension * half_tension,
            nodes,
        }
    }

    fn at(&self, squared_distance: f64) -> f64 {
        let x = self.argument_scale * squared_distance;
        if x >= Self::LOGARITHM_FROM {
            return x.ln() + Self::EULER_GAMMA;
        }
        let steps = x * Self::STEPS_PER_UNIT;
        let index = steps as usize;
        let t = steps - index as f64;
        let [start, start_slope] = self.nodes[index];
        let [end, end_slope] = self.nodes[index + 1];
        let rise = end - start;
        let square = 3.0 * rise - 2.0 * start_slope - end_slope;
        let cube = start_slope + end_slope - 2.0 * rise;
        start + t * (start_slope + t * (square + t * cube))
    }
}

struct Spline<'a> {
    function: &'a RadialFunction,
    trend: f64,
    weighted_positions: Vec<[f64; 3]>,
}

impl Spline<'_> {
    fn at(&self, position: [f64; 2]) -> f64 {
        self.weighted_positions
            .iter()
            .fold(self.trend, |sum, &[x, y, weight]| {
                sum - weight * self.function.at(squared_distance(position, [x, y]))
            })
    }
}

fn squared_distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    let (x, y) = (a[0] - b[0], a[1] - b[1]);
    x * x + y * y
}

fn dot_products<const ROWS: usize>(rows: [&[f64]; ROWS], other: &[f64]) -> [f64; ROWS] {
    const LANES: usize = 8;
    let (other_lanes, other_rest) = other.as_chunks::<LANES>();
    let row_lanes = rows.map(|row| &row.as_chunks::<LANES>().0[..other_lanes.len()]);
    let mut sums = [[0.0; LANES]; ROWS];
    for (index, other) in other_lanes.iter().enumerate() {
        for (sums, lanes) in sums.iter_mut().zip(&row_lanes) {
            for lane in 0..LANES {
                sums[lane] += lanes[index][lane] * other[lane];
            }
        }
    }
    let rest_start = other.len() - other_rest.len();
    let mut products = sums.map(|sums| sums.iter().sum::<f64>());
    for (product, row) in products.iter_mut().zip(rows) {
        *product += row[rest_start..]
            .iter()
            .zip(other_rest)
            .map(|(a, b)| a * b)
            .sum::<f64>();
    }
    products
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    dot_products([a], b)[0]
}

// the factor replaces the lower triangle, the upper one keeps the matrix
fn cholesky_solution(matrix: &mut [f64], mut solution: Vec<f64>) -> Option<Vec<f64>> {
    const BLOCK_ROWS: usize = 4;
    let size = solution.len();
    for row in 0..size {
        let (above, below) = matrix.split_at_mut(row * size);
        let mut solved_columns = row - row % BLOCK_ROWS;
        if row == solved_columns && size - row >= BLOCK_ROWS {
            let mut rows = below.chunks_exact_mut(size);
            let mut block: [&mut [f64]; BLOCK_ROWS] =
                std::array::from_fn(|_| rows.next().expect("the block has all its rows"));
            for column in 0..row {
                let pivot_row = &above[column * size..(column + 1) * size];
                let products = dot_products(
                    block.each_ref().map(|current| &current[..column]),
                    &pivot_row[..column],
                );
                for (current, product) in block.iter_mut().zip(products) {
                    current[column] = (current[column] - product) / pivot_row[column];
                }
            }
        } else if size - solved_columns < BLOCK_ROWS {
            solved_columns = 0;
        }
        let current = &mut below[..size];
        for column in solved_columns..row {
            let pivot_row = &above[column * size..(column + 1) * size];
            let product = dot(&current[..column], &pivot_row[..column]);
            current[column] = (current[column] - product) / pivot_row[column];
        }
        let pivot = current[row] - dot(&current[..row], &current[..row]);
        if pivot.is_nan() || pivot <= 0.0 {
            return None;
        }
        current[row] = pivot.sqrt();
        let reduced = solution[row] - dot(&current[..row], &solution[..row]);
        solution[row] = reduced / current[row];
    }
    for row in (0..size).rev() {
        let factors = &matrix[row * size..];
        solution[row] /= factors[row];
        let solved = solution[row];
        for (value, factor) in solution[..row].iter_mut().zip(factors) {
            *value -= solved * factor;
        }
    }
    Some(solution)
}

fn fitted_spline<'a>(
    sites: &[Site],
    smoothing: f64,
    function: &'a RadialFunction,
) -> Option<Spline<'a>> {
    let (reference, others) = sites.split_first()?;
    let size = others.len();
    let from_reference: Vec<f64> = others
        .iter()
        .map(|site| function.at(squared_distance(site.position, reference.position)))
        .collect();
    // weights that sum to zero make this difference of the kernel positive definite
    let mut matrix = vec![0.0; size * size];
    for row in 0..size {
        for column in 0..row {
            let element = smoothing + from_reference[row] + from_reference[column]
                - function.at(squared_distance(
                    others[row].position,
                    others[column].position,
                ));
            matrix[row * size + column] = element;
            matrix[column * size + row] = element;
        }
        matrix[row * size + row] = 2.0 * (smoothing + from_reference[row]);
    }
    let rises: Vec<f64> = others
        .iter()
        .map(|site| site.value - reference.value)
        .collect();
    let weights = cholesky_solution(&mut matrix, rises.clone())?;
    let mut residuals = rises;
    for row in 0..size {
        let after = &matrix[row * size + row + 1..(row + 1) * size];
        residuals[row] -= 2.0 * (smoothing + from_reference[row]) * weights[row]
            + dot(after, &weights[row + 1..]);
        for (residual, element) in residuals[row + 1..].iter_mut().zip(after) {
            *residual -= weights[row] * element;
        }
    }
    let (lowest, highest) = sites
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), site| {
            (low.min(site.value), high.max(site.value))
        });
    let tolerance = 1e-6 * (highest - lowest) + 1e-12 * lowest.abs().max(highest.abs());
    if !residuals.iter().all(|residual| residual.abs() <= tolerance) {
        return None;
    }

    let reference_weight = -weights.iter().sum::<f64>();
    let trend = reference.value - smoothing * reference_weight + dot(&weights, &from_reference);
    Some(Spline {
        function,
        trend,
        weighted_positions: sites
            .iter()
            .zip(std::iter::once(&reference_weight).chain(&weights))
            .map(|(site, &weight)| [site.position[0], site.position[1], weight])
            .collect(),
    })
}

struct Segment<'a> {
    rectangle: Rectangle,
    margins: [f64; 2],
    spline: Spline<'a>,
}

impl Segment<'_> {
    fn blend_weight(&self, axis: usize, coordinate: f64) -> f64 {
        let overshoot = self.rectangle.overshoot(axis, coordinate);
        if overshoot == 0.0 {
            return 1.0;
        }
        let remaining = (1.0 - overshoot / self.margins[axis]).max(0.0);
        remaining * remaining * (3.0 - 2.0 * remaining)
    }
}

struct TreeCell {
    bounds: Rectangle,
    middle_site: u32,
    halves: Option<[u32; 2]>,
}

struct SiteTree {
    sites: Vec<Site>,
    cells: Vec<TreeCell>,
    segments: Vec<Rectangle>,
}

impl SiteTree {
    fn new(sites: Vec<Site>) -> SiteTree {
        let bounds = Rectangle::around(sites.iter().map(|site| site.position));
        let everything = 0..sites.len();
        let mut tree = SiteTree {
            cells: Vec::with_capacity(2 * sites.len()),
            segments: Vec::new(),
            sites,
        };
        tree.add_cell(everything, Some(bounds));
        tree
    }

    fn add_cell(&mut self, range: Range<usize>, undivided: Option<Rectangle>) -> u32 {
        let sites = &mut self.sites[range.clone()];
        let bounds = Rectangle::around(sites.iter().map(|site| site.position));
        let index = self.cells.len();
        self.cells.push(TreeCell {
            bounds,
            middle_site: range.start as u32,
            halves: None,
        });
        let to_divide = undivided.filter(|_| sites.len() > SEGMENT_POINTS);
        if to_divide.is_none() {
            self.segments.extend(undivided);
        }
        if sites.len() == 1 {
            return index as u32;
        }
        let [width, height] = bounds.sides();
        let axis = usize::from(height > width);
        sites.sort_unstable_by(|a, b| {
            a.position[axis]
                .total_cmp(&b.position[axis])
                .then(a.position[1 - axis].total_cmp(&b.position[1 - axis]))
        });
        let coordinate = |index: usize| sites[index].position[axis];
        let cut_before = |index: usize| 0.5 * (coordinate(index - 1) + coordinate(index));
        let half = (1..sites.len())
            // f64 rounds the middle of two adjacent values to one of them
            .filter(|&index| {
                coordinate(index - 1) < cut_before(index) && cut_before(index) < coordinate(index)
            })
            .min_by_key(|index| index.abs_diff(sites.len() / 2))
            .expect("merged sites differ along their longer side");
        let cut = cut_before(half);
        let rectangle_below = to_divide.map(|mut rectangle| {
            rectangle.high[axis] = cut;
            rectangle
        });
        let rectangle_above = to_divide.map(|mut rectangle| {
            rectangle.low[axis] = cut;
            rectangle
        });
        let halves = [
            self.add_cell(range.start..range.start + half, rectangle_below),
            self.add_cell(range.start + half..range.end, rectangle_above),
        ];
        const TIE_SHARE: f64 = 1e-6;
        let center = [0, 1].map(|axis| 0.5 * (bounds.low[axis] + bounds.high[axis]));
        let from_center = |site: u32| squared_distance(self.sites[site as usize].position, center);
        let [below, above] = halves.map(|half| self.cells[half as usize].middle_site);
        // two sites are equally far from their middle, except for rounding, which differs between platforms
        let middle_site = if from_center(above) < (1.0 - TIE_SHARE) * from_center(below) {
            above
        } else {
            below
        };
        self.cells[index].middle_site = middle_site;
        self.cells[index].halves = Some(halves);
        index as u32
    }

    fn count_within(&self, cell: u32, window: &Rectangle) -> usize {
        let cell = &self.cells[cell as usize];
        if cell.bounds.gap(window) > 0.0 {
            return 0;
        }
        cell.halves.map_or(1, |halves| {
            halves
                .into_iter()
                .map(|half| self.count_within(half, window))
                .sum()
        })
    }

    fn sites_around(&self, window: &Rectangle) -> Vec<Site> {
        // f64 bits of positive numbers sort as the numbers do
        let distance = |cell: u32| self.cells[cell as usize].bounds.gap(window).to_bits();
        let mut chosen = Vec::with_capacity(FIT_POINTS);
        let mut by_distance = BinaryHeap::from([(Reverse(distance(0)), 0)]);
        while let Some(&(Reverse(distance_bits), cell)) = by_distance.peek() {
            if chosen.len() >= NEAR_POINTS && distance_bits > 0 {
                break;
            }
            by_distance.pop();
            match self.cells[cell as usize].halves {
                Some(halves) => {
                    by_distance.extend(halves.map(|half| (Reverse(distance(half)), half)));
                }
                None => chosen.push(cell),
            }
        }

        let mut by_size = BinaryHeap::new();
        let mut undivided: Vec<u32> = by_distance.into_iter().map(|(_, cell)| cell).collect();
        loop {
            for cell in undivided.drain(..) {
                let TreeCell { bounds, halves, .. } = &self.cells[cell as usize];
                if halves.is_none() {
                    chosen.push(cell);
                } else {
                    let size_for_distance =
                        bounds.longest_side() / bounds.gap(window).powf(DISTANCE_POWER);
                    by_size.push((size_for_distance.to_bits(), cell));
                }
            }
            if chosen.len() + by_size.len() >= FIT_POINTS {
                break;
            }
            let Some((_, cell)) = by_size.pop() else {
                break;
            };
            undivided.extend(self.cells[cell as usize].halves.into_iter().flatten());
        }
        chosen.extend(by_size.into_iter().map(|(_, cell)| cell));
        let mut sites: Vec<u32> = chosen
            .into_iter()
            .map(|cell| self.cells[cell as usize].middle_site)
            .collect();
        sites.sort_unstable();
        sites
            .into_iter()
            .map(|site| self.sites[site as usize])
            .collect()
    }

    fn fitted_segment<'a>(
        &self,
        rectangle: Rectangle,
        smoothing: f64,
        function: &'a RadialFunction,
    ) -> Option<Segment<'a>> {
        let mut margins = rectangle.sides().map(|side| BLEND_SHARE * side);
        while self.count_within(0, &rectangle.expanded(margins)) > BLEND_POINTS {
            margins = margins.map(|margin| 0.5 * margin);
        }
        let sites = self.sites_around(&rectangle.expanded(margins));
        Some(Segment {
            rectangle,
            margins,
            spline: fitted_spline(&sites, smoothing, function)?,
        })
    }

    fn fitted_segments<'a>(
        &self,
        smoothing: f64,
        function: &'a RadialFunction,
    ) -> Option<Vec<Segment<'a>>> {
        self.segments
            .par_iter()
            .map(|&rectangle| self.fitted_segment(rectangle, smoothing, function))
            .collect()
    }
}

pub fn spline_with_tension(
    cloud: &PointCloud,
    settings: &SplineSettings,
    window: &GridWindow,
) -> Result<InterpolatedGrid, Error> {
    let GridWindow {
        origin_x,
        origin_y,
        width,
        height,
        cell_size,
    } = *window;
    if !(cell_size.is_finite() && cell_size > 0.0) {
        return Err(Error::InvalidParameter(format!(
            "spline cell size has to be positive, got {cell_size}"
        )));
    }
    if cloud.is_empty() {
        return Err(Error::EmptyCloud);
    }
    let points = cloud.points();
    if !points
        .iter()
        .all(|point| point.x.is_finite() && point.y.is_finite() && point.z.is_finite())
    {
        return Err(Error::InvalidParameter(
            "a spline needs finite coordinates and heights".into(),
        ));
    }
    let gridded = |data: Vec<f64>| InterpolatedGrid {
        data,
        width,
        height,
        cell_size,
        origin_x,
        origin_y,
        nodata: f64::NAN,
    };

    let position = |point: &Point3| [point.x, point.y];
    let map_bounds = Rectangle::around(points.iter().map(position));
    if map_bounds.longest_side() == 0.0 {
        let mean = points.iter().map(|point| point.z).sum::<f64>() / points.len() as f64;
        return Ok(gridded(vec![mean; width * height]));
    }
    let sites = merged_sites(
        points
            .iter()
            .map(|point| Site {
                position: map_bounds.relative_position(position(point)),
                value: point.z,
            })
            .collect(),
    );
    let bounds = Rectangle::around(sites.iter().map(|site| site.position));
    let SplineSettings { tension, smoothing } = *settings;
    let function = RadialFunction::new(tension, mean_spacing(&bounds, sites.len()));
    let tree = SiteTree::new(sites);
    let segments = tree
        .fitted_segments(smoothing, &function)
        .ok_or_else(|| {
            Error::InvalidParameter(format!(
                "a spline with tension {tension} and smoothing {smoothing} is numerically unstable for these points, raise either"
            ))
        })?;

    let xs: Vec<f64> = (0..width)
        .map(|column| origin_x + column as f64 * cell_size)
        .map(|x| map_bounds.relative_position([x, origin_y])[0])
        .collect();
    let fill_row = |row: usize, cells: &mut [f64]| {
        let map_y = origin_y + row as f64 * cell_size;
        let [_, y] = map_bounds.relative_position([origin_x, map_y]);
        let nearest_y = y.clamp(bounds.low[1], bounds.high[1]);
        let mut weight_sums = vec![0.0; cells.len()];
        for segment in &segments {
            let row_weight = segment.blend_weight(1, nearest_y);
            if row_weight == 0.0 {
                continue;
            }
            for ((&x, cell), weight_sum) in xs.iter().zip(&mut *cells).zip(&mut weight_sums) {
                let nearest_x = x.clamp(bounds.low[0], bounds.high[0]);
                let weight = row_weight * segment.blend_weight(0, nearest_x);
                if weight > 0.0 {
                    *cell += weight * segment.spline.at([x, y]);
                    *weight_sum += weight;
                }
            }
        }
        for (cell, weight_sum) in cells.iter_mut().zip(weight_sums) {
            *cell /= weight_sum;
        }
    };
    let mut data = vec![0.0; width * height];
    data.par_chunks_mut(width.max(1))
        .enumerate()
        .for_each(|(row, cells)| fill_row(row, cells));
    Ok(gridded(data))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(smoothing: f64) -> SplineSettings {
        SplineSettings::new(SplineSettings::DEFAULT_TENSION, smoothing).unwrap()
    }

    fn hills(x: f64, y: f64) -> f64 {
        500.0 + 0.2 * x + 60.0 * (x / 90.0).sin() * (y / 70.0).cos() + 25.0 * (y / 31.0).sin()
    }

    fn random_numbers() -> impl FnMut(u64) -> u64 {
        let mut state = 7_u64;
        move |below| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % below
        }
    }

    fn on_hills(x: u64, y: u64) -> Point3 {
        let (x, y) = (x as f64, y as f64);
        Point3::new(x, y, hills(x, y))
    }

    fn scattered_points(count: usize) -> Vec<Point3> {
        let mut random = random_numbers();
        (0..count)
            .map(|_| on_hills(random(1000), random(1000)))
            .collect()
    }

    fn random_places(count: usize) -> Vec<Point3> {
        let mut random = random_numbers();
        (0..count)
            .map(|_| {
                [random(1 << 30), random(1 << 30)].map(|share| share as f64 / (1 << 20) as f64)
            })
            .map(|[x, y]| Point3::new(x, y, hills(x, y)))
            .collect()
    }

    fn unit_grid(width: usize, height: usize) -> GridWindow {
        GridWindow {
            origin_x: 0.0,
            origin_y: 0.0,
            width,
            height,
            cell_size: 1.0,
        }
    }

    fn surface(points: &[Point3], smoothing: f64, window: &GridWindow) -> Vec<f64> {
        let cloud = PointCloud::from_points(points.to_vec());
        spline_with_tension(&cloud, &settings(smoothing), window)
            .unwrap()
            .data
    }

    #[derive(Debug)]
    struct SegmentationError {
        largest: f64,
        largest_step: f64,
    }

    fn segmentation_error(points: &[Point3]) -> SegmentationError {
        let smoothing = SplineSettings::DEFAULT_SMOOTHING;
        let window = GridWindow {
            cell_size: 4.0,
            ..unit_grid(250, 250)
        };
        let segmented = surface(points, smoothing, &window);

        let map_bounds = Rectangle::around(points.iter().map(|point| [point.x, point.y]));
        let sites: Vec<Site> = points
            .iter()
            .map(|point| Site {
                position: map_bounds.relative_position([point.x, point.y]),
                value: point.z,
            })
            .collect();
        let sites = merged_sites(sites);
        let bounds = Rectangle::around(sites.iter().map(|site| site.position));
        let spacing = mean_spacing(&bounds, sites.len());
        let function = RadialFunction::new(SplineSettings::DEFAULT_TENSION, spacing);
        let whole = fitted_spline(&sites, smoothing, &function).unwrap();
        let error_at = |row: usize, column: usize| {
            let position = [column, row].map(|index| 4.0 * index as f64);
            segmented[row * 250 + column] - whole.at(map_bounds.relative_position(position))
        };
        let mut error = SegmentationError {
            largest: 0.0,
            largest_step: 0.0,
        };
        for row in 15..235 {
            for column in 15..234 {
                let (here, right) = (error_at(row, column), error_at(row, column + 1));
                error.largest = error.largest.max(here.abs());
                error.largest_step = error.largest_step.max((right - here).abs());
            }
        }
        error
    }

    #[test]
    fn points_moved_by_a_rounding_error_give_the_same_spline_far_from_them() {
        let points = random_places(2000);
        let moved = points
            .iter()
            .zip([-1e-10, 2e-10, 0.0, 1e-10, -2e-10].into_iter().cycle())
            .map(|(point, shift)| Point3::new(point.x + shift, point.y - shift, point.z))
            .collect();
        let window = GridWindow {
            origin_x: -1000.0,
            origin_y: -1000.0,
            cell_size: 300.0,
            ..unit_grid(10, 10)
        };
        let [one, other] = [points, moved].map(|points| {
            let cloud = PointCloud::from_points(points);
            spline_with_tension(&cloud, &settings(0.1), &window)
                .unwrap()
                .data
        });
        for (one, other) in one.iter().zip(&other) {
            assert!((one - other).abs() < 1e-4, "{one} {other}");
        }
    }

    #[test]
    fn two_points_follow_the_closed_form() {
        let points = [Point3::new(0.0, 0.0, 10.0), Point3::new(100.0, 0.0, 20.0)];
        // two points 100 apart have a spacing of 50, so (tension * 100 / (2 * sqrt(300) * 50))² is 16 / 3
        let radial = 2.251_969_926_751_034_5;
        for smoothing in [0.0, 0.1] {
            let row = surface(&points, smoothing, &unit_grid(101, 1));
            let rise = 5.0 * radial / (radial + smoothing);
            for (column, expected) in [(0, 15.0 - rise), (50, 15.0), (100, 15.0 + rise)] {
                let value = row[column];
                assert!((value - expected).abs() < 1e-9, "{value} not {expected}");
            }
        }
    }

    #[test]
    fn a_spline_without_smoothing_passes_through_the_points() {
        let points = scattered_points(2000);
        let cells = surface(&points, 0.0, &unit_grid(1000, 1000));
        for Point3 { x, y, z, .. } in points {
            let value = cells[y as usize * 1000 + x as usize];
            assert!((value - z).abs() < 1e-3, "{value} not {z}");
        }
    }

    #[test]
    fn segments_match_one_fit_of_evenly_spread_points() {
        let error = segmentation_error(&scattered_points(1200));
        assert!(error.largest < 0.03, "{error:?}");
        // the largest step is 0.0022 with blending and 0.0043 without
        assert!(error.largest_step < 0.003, "{error:?}");
    }

    #[test]
    fn segments_match_one_fit_of_clustered_points() {
        let mut random = random_numbers();
        let mut points = scattered_points(200);
        // more points per cluster than one fit has
        for [x, y] in [[250, 300], [700, 650]] {
            points.extend((0..700).map(|_| on_hills(x + random(60), y + random(60))));
        }
        let error = segmentation_error(&points);
        // the heights span 380
        assert!(error.largest < 4.0, "{error:?}");
    }

    #[test]
    fn a_segment_has_no_points_of_its_neighbours() {
        let column = |x: f64, lowest: f64, count: u32| {
            (0..count).map(move |index| [x, lowest + f64::from(index) / f64::from(count)])
        };
        let row =
            |start: f64, count: u32| (0..count).map(move |index| [start + f64::from(index), 0.5]);
        let sites: Vec<Site> = row(-10.0, 10)
            .chain(column(1.0, 0.0, 200))
            .chain(column(1.0_f64.next_up(), 0.0025, 40))
            .chain(row(2.0, 170))
            .map(|position| Site {
                position,
                value: 0.0,
            })
            .collect();
        let tree = SiteTree::new(sites);
        for rectangle in &tree.segments {
            let count = tree.count_within(0, rectangle);
            assert!(count <= SEGMENT_POINTS, "{count} points in {rectangle:?}");
        }
    }

    #[test]
    fn repeated_points_count_as_their_mean() {
        let single = [
            Point3::new(0.0, 0.0, 10.0),
            Point3::new(100.0, 0.0, 20.0),
            Point3::new(40.0, 60.0, 5.0),
        ];
        let repeated = [
            single[0],
            single[1],
            Point3::new(40.0, 60.0, 2.0),
            Point3::new(40.0, 60.0, 8.0),
        ];
        let window = unit_grid(100, 60);
        assert_eq!(
            surface(&repeated, 0.0, &window),
            surface(&single, 0.0, &window)
        );
    }

    #[test]
    fn a_far_point_does_not_merge_the_others() {
        let near = scattered_points(300);
        let far = Point3::new(1e8, 1e8, 0.0);
        let relative_sites = |points: &[Point3]| -> Vec<Site> {
            let bounds = Rectangle::around(points.iter().map(|point| [point.x, point.y]));
            points
                .iter()
                .map(|point| Site {
                    position: bounds.relative_position([point.x, point.y]),
                    value: point.z,
                })
                .collect()
        };
        let alone = merged_sites(relative_sites(&near)).len();
        let with_far_point = [near, vec![far]].concat();
        assert_eq!(
            merged_sites(relative_sites(&with_far_point)).len(),
            alone + 1
        );
    }

    #[test]
    fn the_unit_of_length_does_not_change_the_surface() {
        let points = [
            (0.0, 0.0, 10.0),
            (3.0, 1.0, 20.0),
            (1.0, 2.0, 0.0),
            (2.0, 3.0, 5.0),
        ];
        let surface_in = |unit: f64| {
            let points: Vec<Point3> = points
                .iter()
                .map(|&(x, y, z)| Point3::new(x * unit, y * unit, z))
                .collect();
            let window = GridWindow {
                cell_size: unit,
                ..unit_grid(4, 4)
            };
            surface(&points, 0.1, &window)
        };
        let expected = surface_in(1.0);
        for (value, expected) in surface_in(1e-300).iter().zip(expected) {
            assert!((value - expected).abs() < 1e-9, "{value} not {expected}");
        }
    }

    #[test]
    fn points_on_one_line_and_a_single_point_have_a_surface() {
        let line: Vec<Point3> = (0..100).map(|index| on_hills(10 * index, 0)).collect();
        let window = unit_grid(991, 1);
        let row = surface(&line, 0.0, &window);
        for point in &line {
            assert!((row[point.x as usize] - point.z).abs() < 1e-3);
        }

        let single = surface(&line[..1], 0.0, &window);
        assert!(single.iter().all(|value| *value == line[0].z));
        assert!(matches!(
            spline_with_tension(&PointCloud::new(), &settings(0.0), &window),
            Err(Error::EmptyCloud)
        ));
    }

    #[test]
    fn a_tension_too_low_for_the_points_is_refused() {
        let cloud = PointCloud::from_points(scattered_points(300));
        let settings = SplineSettings::new(0.5, 0.0).unwrap();
        let refused = spline_with_tension(&cloud, &settings, &unit_grid(10, 10));
        assert!(refused.unwrap_err().to_string().contains("tension 0.5"));
    }
}
