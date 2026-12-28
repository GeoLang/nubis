use rayon::prelude::*;

use crate::{Classification, Point3, PointCloud};

/// Simple ground filter: classify points whose Z is within `threshold`
/// of the lowest point in their local neighbourhood as ground.
///
/// Single-pass minimum-Z per cell, then a height threshold. Not PMF.
pub fn ground_filter_simple(cloud: &mut PointCloud, cell_size: f64, threshold: f64) {
    if cloud.is_empty() {
        return;
    }

    let (min, max) = cloud.bounds().unwrap();
    let cols = ((max.x - min.x) / cell_size).ceil() as usize + 1;
    let rows = ((max.y - min.y) / cell_size).ceil() as usize + 1;

    // Find minimum Z in each grid cell
    let mut grid_min = vec![f64::MAX; cols * rows];
    for p in cloud.points() {
        let col = ((p.x - min.x) / cell_size) as usize;
        let row = ((p.y - min.y) / cell_size) as usize;
        let idx = row * cols + col;
        if idx < grid_min.len() {
            grid_min[idx] = grid_min[idx].min(p.z);
        }
    }

    // Classify: if point Z is within threshold of cell minimum → ground
    for p in cloud.points_mut() {
        let col = ((p.x - min.x) / cell_size) as usize;
        let row = ((p.y - min.y) / cell_size) as usize;
        let idx = row * cols + col;
        if idx < grid_min.len() && (p.z - grid_min[idx]).abs() <= threshold {
            p.classification = Classification::Ground;
        }
    }
}

/// Window sizes grow as `2 * base^exponent + 1` cells.
const WINDOW_SIZE_BASE: usize = 2;
const FIRST_WINDOW_EXPONENT: u32 = 0;

/// Settings for [`ground_filter_pmf`].
///
/// `max_window_size` and the two distances are in the cloud's coordinate units,
/// `slope` is a rise over run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PmfParams {
    pub cell_size: f64,
    pub max_window_size: f64,
    pub slope: f64,
    pub initial_distance: f64,
    pub max_distance: f64,
}

impl Default for PmfParams {
    fn default() -> Self {
        Self {
            cell_size: 1.0,
            max_window_size: 33.0,
            slope: 0.15,
            initial_distance: 0.5,
            max_distance: 3.0,
        }
    }
}

/// Progressive morphological ground filter (Zhang et al. 2003).
///
/// Builds a minimum-Z surface over the cloud, then opens it with windows that grow
/// until `max_window_size`. Each window removes whatever rises above the opened
/// surface by more than the elevation threshold for that window, so small objects go
/// first and buildings go once a window is wider than they are. Points no window removes
/// become [`Classification::Ground`], everything else keeps the classification it came in
/// with.
pub fn ground_filter_pmf(cloud: &mut PointCloud, params: &PmfParams) {
    if cloud.is_empty() || params.cell_size <= 0.0 {
        return;
    }

    let (min, max) = cloud.bounds().unwrap();
    let columns = ((max.x - min.x) / params.cell_size).ceil() as usize + 1;
    let rows = ((max.y - min.y) / params.cell_size).ceil() as usize + 1;

    let mut lowest = vec![f32::NAN; columns * rows];
    for point in cloud.points() {
        if let Some(index) = cell_index(point, &min, params.cell_size, columns, rows) {
            lowest[index] = lowest[index].min(point.z as f32);
        }
    }
    let highest_ground = highest_ground(lowest, columns, params);

    for point in cloud.points_mut() {
        let Some(index) = cell_index(point, &min, params.cell_size, columns, rows) else {
            continue;
        };
        if point.z <= f64::from(highest_ground[index]) {
            point.classification = Classification::Ground;
        }
    }
}

// a cell without points is nan, in the lowest heights and in the result
pub(crate) fn highest_ground(lowest: Vec<f32>, columns: usize, params: &PmfParams) -> Vec<f32> {
    let mut surface = lowest;
    let mut highest_ground: Vec<f32> = surface
        .iter()
        .map(|height| height + params.initial_distance as f32)
        .collect();

    let mut threshold = params.initial_distance;
    let mut previous_window_size = 0;
    let mut exponent = FIRST_WINDOW_EXPONENT;
    loop {
        let window_size = window_size_in_cells(exponent);
        if window_size as f64 * params.cell_size > params.max_window_size {
            return highest_ground;
        }
        if previous_window_size > 0 {
            threshold =
                (params.slope * (window_size - previous_window_size) as f64 * params.cell_size
                    + params.initial_distance)
                    .min(params.max_distance);
        }

        let radius = window_size / 2;
        let eroded = window_extreme(&surface, columns, radius, f32::min);
        let opened = window_extreme(&eroded, columns, radius, f32::max);
        let threshold = threshold as f32;
        for ((height, highest), opened_height) in
            surface.iter_mut().zip(&mut highest_ground).zip(opened)
        {
            if height.is_nan() {
                continue;
            }
            *highest = highest.min(opened_height + threshold);
            if *height - opened_height > threshold {
                *height = opened_height;
            }
        }

        previous_window_size = window_size;
        exponent += 1;
    }
}

/// Odd so the window is centred on a cell.
fn window_size_in_cells(exponent: u32) -> usize {
    2 * WINDOW_SIZE_BASE.pow(exponent) + 1
}

fn cell_index(
    point: &Point3,
    min: &Point3,
    cell_size: f64,
    columns: usize,
    rows: usize,
) -> Option<usize> {
    let column = ((point.x - min.x) / cell_size) as usize;
    let row = ((point.y - min.y) / cell_size) as usize;
    (column < columns && row < rows).then_some(row * columns + column)
}

// a row sweep and then a column sweep give the same answer as the square window
pub(crate) fn window_extreme<T: Copy + Send + Sync>(
    grid: &[T],
    columns: usize,
    radius: usize,
    pick: impl Fn(T, T) -> T + Sync,
) -> Vec<T> {
    let rows = grid.len() / columns;
    let mut swept_rows = grid.to_vec();
    swept_rows
        .par_chunks_mut(columns)
        .zip(grid.par_chunks(columns))
        .for_each(|(swept, row)| {
            for shift in 1..=radius.min(columns - 1) {
                for (cell, right) in swept.iter_mut().zip(&row[shift..]) {
                    *cell = pick(*cell, *right);
                }
                for (cell, left) in swept[shift..].iter_mut().zip(row) {
                    *cell = pick(*cell, *left);
                }
            }
        });

    let mut swept_columns = swept_rows.clone();
    swept_columns
        .par_chunks_mut(columns)
        .enumerate()
        .for_each(|(row, swept)| {
            for near in row.saturating_sub(radius)..(row + radius + 1).min(rows) {
                let near_row = &swept_rows[near * columns..(near + 1) * columns];
                for (cell, near_cell) in swept.iter_mut().zip(near_row) {
                    *cell = pick(*cell, *near_cell);
                }
            }
        });
    swept_columns
}

/// Thinning: keep `fraction` of the points, spread evenly through the cloud.
///
/// Deterministic, so the same input always yields the same output.
pub fn thin_random(cloud: &PointCloud, fraction: f64) -> PointCloud {
    let n = cloud.len();
    let keep = (n as f64 * fraction.clamp(0.0, 1.0)).round() as usize;

    if keep == 0 {
        return PointCloud::new();
    }
    if keep >= n {
        return cloud.clone();
    }

    // an integer stride can only express 1/1, 1/2, 1/3..., which rounds every
    // fraction above a half up to "keep everything", so pick indices instead
    let kept: Vec<usize> = (0..keep).map(|i| i * n / keep).collect();
    cloud.select(&kept)
}

/// Voxel thinning: keep one point per voxel of the given size.
pub fn thin_voxel(cloud: &PointCloud, voxel_size: f64) -> PointCloud {
    use std::collections::HashMap;

    if cloud.is_empty() || voxel_size <= 0.0 {
        return cloud.clone();
    }

    let mut voxels: HashMap<(i64, i64, i64), usize> = HashMap::new();
    for (index, p) in cloud.points().iter().enumerate() {
        let vx = (p.x / voxel_size).floor() as i64;
        let vy = (p.y / voxel_size).floor() as i64;
        let vz = (p.z / voxel_size).floor() as i64;
        voxels.entry((vx, vy, vz)).or_insert(index);
    }

    // hash order varies between runs, so sort by voxel to keep the output stable
    let mut kept: Vec<((i64, i64, i64), usize)> = voxels.into_iter().collect();
    kept.sort_unstable_by_key(|(voxel, _)| *voxel);

    let kept: Vec<usize> = kept.into_iter().map(|(_, index)| index).collect();
    cloud.select(&kept)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_cloud() -> PointCloud {
        let points = vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.5, 0.5, 0.1),
            Point3::new(1.0, 1.0, 5.0), // high point
            Point3::new(1.5, 1.5, 0.2),
            Point3::new(2.0, 2.0, 0.3),
            Point3::new(2.5, 2.5, 8.0), // high point
        ];
        PointCloud::from_points(points)
    }

    #[test]
    fn test_ground_filter() {
        let mut cloud = sample_cloud();
        ground_filter_simple(&mut cloud, 2.0, 0.5);
        // Low points should be classified as ground
        assert_eq!(cloud.points()[0].classification, Classification::Ground);
        assert_eq!(cloud.points()[1].classification, Classification::Ground);
        // High points should remain unclassified
        assert_eq!(
            cloud.points()[2].classification,
            Classification::Unclassified
        );
    }

    #[test]
    fn test_thin_random() {
        let cloud = sample_cloud();
        let thinned = thin_random(&cloud, 0.5);
        assert!(thinned.len() <= cloud.len());
        assert!(!thinned.is_empty());
    }

    #[test]
    fn test_thin_voxel() {
        let cloud = PointCloud::from_points(vec![
            Point3::new(0.1, 0.1, 0.1),
            Point3::new(0.2, 0.2, 0.2),
            Point3::new(5.0, 5.0, 5.0),
        ]);
        let thinned = thin_voxel(&cloud, 1.0);
        // First two points are in same voxel, third is separate
        assert_eq!(thinned.len(), 2);
    }
}
