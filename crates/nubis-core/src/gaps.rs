use rayon::prelude::*;

use crate::filter::window_extreme;

const LARGEST_CHANGE_AT_THE_END: f32 = 0.001;
const MOST_SWEEPS: usize = 100;
const OVER_RELAXATION: f32 = 1.6;
const CELLS_WORTH_A_THREAD: usize = 4096;

fn cells_across(gap: f64, cell_size: f64) -> usize {
    (gap / cell_size).ceil() as usize
}

pub(crate) fn memory_bytes(columns: u64, rows: u64, largest_gap: f64, cell_size: f64) -> u64 {
    let margin = cells_across(largest_gap, cell_size).div_ceil(2) as u64;
    let with_margin =
        (columns.saturating_add(2 * margin)).saturating_mul(rows.saturating_add(2 * margin));
    // three masks at once, then a mask, the empty cells and half of the changes, on all sizes of cells
    with_margin
        .saturating_mul(3)
        .max(columns.saturating_mul(rows).saturating_mul((1 + 4 + 2) * 2))
}

fn cells_in_a_gap(heights: &[f32], columns: usize, radius: usize) -> Vec<bool> {
    let rows = heights.len() / columns;
    let wide = columns + 2 * radius;
    let mut covered = vec![0u8; wide * (rows + 2 * radius)];
    for (row, heights) in heights.chunks_exact(columns).enumerate() {
        let start = (row + radius) * wide + radius;
        for (cell, height) in covered[start..start + columns].iter_mut().zip(heights) {
            *cell = u8::from(!height.is_nan());
        }
    }
    let grown = window_extreme(&covered, wide, radius, u8::max);
    drop(covered);
    let closed = window_extreme(&grown, wide, radius, u8::min);
    drop(grown);
    heights
        .iter()
        .enumerate()
        .map(|(cell, height)| {
            let place = (cell / columns + radius) * wide + cell % columns + radius;
            height.is_nan() && closed[place] == 1
        })
        .collect()
}

fn neighbours(cell: usize, columns: usize, cells: usize) -> [Option<usize>; 4] {
    let column = cell % columns;
    [
        (column > 0).then(|| cell - 1),
        (column + 1 < columns).then_some(cell + 1),
        cell.checked_sub(columns),
        Some(cell + columns).filter(|&below| below < cells),
    ]
}

fn mean_of_neighbours(heights: &[f32], cell: usize, columns: usize) -> Option<f32> {
    let (mut sum, mut count) = (0.0, 0.0);
    for neighbour in neighbours(cell, columns, heights.len())
        .into_iter()
        .flatten()
    {
        if !heights[neighbour].is_nan() {
            sum += heights[neighbour];
            count += 1.0;
        }
    }
    (count > 0.0).then_some(sum / count)
}

// the filled cells are the average of their four neighbours, as in a stretched membrane
pub(crate) fn fill_gaps(heights: &mut [f32], columns: usize, largest_gap: f64, cell_size: f64) {
    let across = cells_across(largest_gap, cell_size);
    if across > 0 {
        let is_in_a_gap = cells_in_a_gap(heights, columns, across.div_ceil(2));
        fill_cells(heights, columns, &is_in_a_gap, across);
    }
}

// a sweep moves heights by a few cells, so wide gaps are first filled on cells twice as large
fn fill_cells(heights: &mut [f32], columns: usize, is_in_a_gap: &[bool], across: usize) {
    const CELLS_FILLED_WITHOUT_LARGER_ONES: usize = 8;
    if across > CELLS_FILLED_WITHOUT_LARGER_ONES {
        start_from_larger_cells(heights, columns, is_in_a_gap, across);
    } else {
        start_from_the_last_height(heights, is_in_a_gap);
    }

    // as on a chess board, no two cells of one colour are neighbours
    let cells_of = |colour: usize| -> Vec<u32> {
        (0..heights.len())
            .filter(|&cell| is_in_a_gap[cell] && (cell % columns + cell / columns) % 2 == colour)
            .map(|cell| cell as u32)
            .collect()
    };
    let colours = [cells_of(0), cells_of(1)];
    for _ in 0..MOST_SWEEPS {
        let mut largest_change = 0f32;
        for cells in &colours {
            let grid = &*heights;
            let changes: Vec<f32> = cells
                .par_iter()
                .with_min_len(CELLS_WORTH_A_THREAD)
                .map(|&cell| {
                    let cell = cell as usize;
                    let mean = mean_of_neighbours(grid, cell, columns).unwrap_or(grid[cell]);
                    OVER_RELAXATION * (mean - grid[cell])
                })
                .collect();
            for (&cell, change) in cells.iter().zip(changes) {
                heights[cell as usize] += change;
                largest_change = largest_change.max(change.abs());
            }
        }
        if largest_change < LARGEST_CHANGE_AT_THE_END {
            return;
        }
    }
}

fn start_from_the_last_height(heights: &mut [f32], is_in_a_gap: &[bool]) {
    let mut last_height = heights
        .iter()
        .zip(is_in_a_gap)
        .find(|(height, is_in_a_gap)| !height.is_nan() && !**is_in_a_gap)
        .map_or(f32::NAN, |(height, _)| *height);
    for (height, &is_in_a_gap) in heights.iter_mut().zip(is_in_a_gap) {
        if is_in_a_gap {
            *height = last_height;
        } else if !height.is_nan() {
            last_height = *height;
        }
    }
}

fn start_from_larger_cells(
    heights: &mut [f32],
    columns: usize,
    is_in_a_gap: &[bool],
    across: usize,
) {
    let rows = heights.len() / columns;
    let (large_columns, large_rows) = (columns.div_ceil(2), rows.div_ceil(2));
    let mut sums = vec![(0f32, 0u8); large_columns * large_rows];
    let mut large_is_in_a_gap = vec![false; sums.len()];
    for (cell, height) in heights.iter().enumerate() {
        let large = cell / columns / 2 * large_columns + cell % columns / 2;
        if is_in_a_gap[cell] {
            large_is_in_a_gap[large] = true;
        } else if !height.is_nan() {
            sums[large].0 += height;
            sums[large].1 += 1;
        }
    }
    for (is_in_a_gap, (_, count)) in large_is_in_a_gap.iter_mut().zip(&sums) {
        *is_in_a_gap &= *count == 0;
    }
    let mut large_heights: Vec<f32> = sums
        .into_iter()
        .map(|(sum, count)| sum / f32::from(count))
        .collect();
    fill_cells(
        &mut large_heights,
        large_columns,
        &large_is_in_a_gap,
        across.div_ceil(2),
    );
    for (cell, height) in heights.iter_mut().enumerate() {
        if is_in_a_gap[cell] {
            let (column, row) = (cell % columns, cell / columns);
            *height = between_large_cells(&large_heights, large_columns, column, row);
        }
    }
}

// the middle of a cell is a quarter of a large cell from the middle of the large cell it is in
fn between_large_cells(heights: &[f32], columns: usize, column: usize, row: usize) -> f32 {
    let beside = |place: usize| match place % 2 {
        0 => (place / 2).checked_sub(1),
        _ => Some(place / 2 + 1),
    };
    let (own_column, own_row) = (column / 2, row / 2);
    let (mut sum, mut weights) = (0.0, 0.0);
    for (column, row, weight) in [
        (Some(own_column), Some(own_row), 9.0),
        (beside(column), Some(own_row), 3.0),
        (Some(own_column), beside(row), 3.0),
        (beside(column), beside(row), 1.0),
    ] {
        let (Some(column), Some(row)) = (column, row) else {
            continue;
        };
        if column < columns
            && let Some(height) = heights.get(row * columns + column)
            && !height.is_nan()
        {
            sum += weight * height;
            weights += weight;
        }
    }
    sum / weights
}

#[cfg(test)]
mod tests {
    use super::*;

    const COLUMNS: usize = 40;

    fn sloping_plane(is_measured: impl Fn(usize, usize) -> bool) -> Vec<f32> {
        (0..COLUMNS * COLUMNS)
            .map(|cell| (cell % COLUMNS, cell / COLUMNS))
            .map(|(column, row)| match is_measured(column, row) {
                true => 100.0 + 0.5 * column as f32 - 0.25 * row as f32,
                false => f32::NAN,
            })
            .collect()
    }

    fn largest_error(filled: &[f32]) -> f32 {
        filled
            .iter()
            .zip(sloping_plane(|_, _| true))
            .map(|(filled, plane)| (filled - plane).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn a_hole_in_a_sloping_plane_is_filled_with_the_plane() {
        let mut heights =
            sloping_plane(|column, row| !(10..20).contains(&column) || !(15..25).contains(&row));
        fill_gaps(&mut heights, COLUMNS, 10.0, 1.0);
        assert!(
            largest_error(&heights) < 0.03,
            "{}",
            largest_error(&heights)
        );
    }

    #[test]
    fn a_gap_wider_than_the_limit_and_the_land_around_the_scan_stay_empty() {
        let is_hole =
            |column: usize, row: usize| (10..20).contains(&column) && (15..25).contains(&row);
        // a strip across the corner of the raster
        let is_strip = |column: usize, row: usize| column + row < 60;
        let mut heights =
            sloping_plane(|column, row| is_strip(column, row) && !is_hole(column, row));
        fill_gaps(&mut heights, COLUMNS, 4.0, 1.0);
        assert!(heights[20 * COLUMNS + 15].is_nan());
        assert!(heights[39 * COLUMNS + 39].is_nan());
        assert!(heights[35 * COLUMNS + 35].is_nan());
    }
}
