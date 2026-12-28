use rayon::prelude::*;

#[derive(Debug, Clone, Copy)]
pub(crate) struct IndexedPoint {
    pub(crate) position: [f32; 3],
    pub(crate) index: u32,
}

// a point in the tree, its split axis and its mean distance
pub(crate) const BYTES_PER_POINT: u64 = size_of::<IndexedPoint>() as u64 + 1 + 4;

const POINTS_IN_A_LEAF: usize = 12;
const POINTS_WORTH_A_THREAD: usize = 100_000;

// each range is split at its middle point, whose axis is in split_axes at the same place
struct PointTree {
    points: Vec<IndexedPoint>,
    split_axes: Vec<u8>,
}

fn widest_axis(points: &[IndexedPoint]) -> usize {
    let mut low = [f32::INFINITY; 3];
    let mut high = [f32::NEG_INFINITY; 3];
    for point in points {
        for axis in 0..3 {
            low[axis] = low[axis].min(point.position[axis]);
            high[axis] = high[axis].max(point.position[axis]);
        }
    }
    (0..3)
        .max_by(|&a, &b| (high[a] - low[a]).total_cmp(&(high[b] - low[b])))
        .expect("there are three axes")
}

fn split(points: &mut [IndexedPoint], split_axes: &mut [u8]) {
    if points.len() <= POINTS_IN_A_LEAF {
        return;
    }
    let axis = widest_axis(points);
    let middle = points.len() / 2;
    let (left, _, right) =
        points.select_nth_unstable_by(middle, |a, b| a.position[axis].total_cmp(&b.position[axis]));
    split_axes[middle] = axis as u8;
    let (left_axes, rest) = split_axes.split_at_mut(middle);
    let right_axes = &mut rest[1..];
    if left.len() > POINTS_WORTH_A_THREAD {
        rayon::join(|| split(left, left_axes), || split(right, right_axes));
    } else {
        split(left, left_axes);
        split(right, right_axes);
    }
}

struct Nearest {
    squared_distances: Vec<f32>,
}

impl Nearest {
    fn furthest(&self) -> f32 {
        self.squared_distances[self.squared_distances.len() - 1]
    }

    fn add(&mut self, squared_distance: f32) {
        if squared_distance < self.furthest() {
            let place = self
                .squared_distances
                .partition_point(|&near| near <= squared_distance);
            self.squared_distances.pop();
            self.squared_distances.insert(place, squared_distance);
        }
    }
}

impl PointTree {
    fn new(mut points: Vec<IndexedPoint>) -> Self {
        let mut split_axes = vec![0; points.len()];
        split(&mut points, &mut split_axes);
        Self { points, split_axes }
    }

    fn add_nearest(&self, first: usize, end: usize, of: usize, nearest: &mut Nearest) {
        let from = self.points[of].position;
        let mut add = |place: usize| {
            if place != of {
                let to = self.points[place].position;
                nearest.add((0..3).map(|axis| (from[axis] - to[axis]).powi(2)).sum());
            }
        };
        if end - first <= POINTS_IN_A_LEAF {
            (first..end).for_each(add);
            return;
        }
        let middle = first + (end - first) / 2;
        add(middle);
        let axis = usize::from(self.split_axes[middle]);
        let past_the_split = from[axis] - self.points[middle].position[axis];
        let (left, right) = ((first, middle), (middle + 1, end));
        let (near, far) = if past_the_split < 0.0 {
            (left, right)
        } else {
            (right, left)
        };
        self.add_nearest(near.0, near.1, of, nearest);
        if past_the_split * past_the_split < nearest.furthest() {
            self.add_nearest(far.0, far.1, of, nearest);
        }
    }

    fn mean_distances(&self, neighbours: usize) -> Vec<f32> {
        let count = self.points.len();
        (0..count)
            .into_par_iter()
            .map_init(
                || Nearest {
                    squared_distances: Vec::new(),
                },
                |nearest, place| {
                    nearest.squared_distances.clear();
                    nearest.squared_distances.resize(neighbours, f32::INFINITY);
                    self.add_nearest(0, count, place, nearest);
                    let sum: f32 = nearest.squared_distances.iter().map(|d| d.sqrt()).sum();
                    sum / neighbours as f32
                },
            )
            .collect()
    }
}

pub(crate) fn stray_points(
    points: Vec<IndexedPoint>,
    count_of_all_points: usize,
    neighbours: usize,
    standard_deviations: f64,
) -> Vec<bool> {
    let mut is_stray = vec![false; count_of_all_points];
    if neighbours == 0 || points.len() <= neighbours {
        return is_stray;
    }
    let tree = PointTree::new(points);
    let mean_distances = tree.mean_distances(neighbours);
    let count = mean_distances.len() as f64;
    let mean = mean_distances.iter().copied().map(f64::from).sum::<f64>() / count;
    let variance = mean_distances
        .iter()
        .map(|&distance| (f64::from(distance) - mean).powi(2))
        .sum::<f64>()
        / count;
    let furthest_kept = mean + standard_deviations * variance.sqrt();
    for (point, distance) in tree.points.iter().zip(mean_distances) {
        is_stray[point.index as usize] = f64::from(distance) > furthest_kept;
    }
    is_stray
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scattered(count: u32) -> Vec<IndexedPoint> {
        let part = |index: u32, factor: u64| (u64::from(index) * factor % 10_007) as f32 / 10_007.0;
        (0..count)
            .map(|index| IndexedPoint {
                // a wide flat cloud, and every tenth point at the place of another
                position: [
                    100.0 * part(index - index % 10 / 9, 7_919),
                    80.0 * part(index - index % 10 / 9, 104_729),
                    5.0 * part(index - index % 10 / 9, 1_299_709),
                ],
                index,
            })
            .collect()
    }

    #[test]
    fn the_tree_finds_the_neighbours_that_a_search_of_all_points_finds() {
        let points = scattered(3_000);
        let tree = PointTree::new(points.clone());
        let found = tree.mean_distances(8);
        for (point, found) in tree.points.iter().zip(found) {
            let mut distances: Vec<f32> = points
                .iter()
                .filter(|other| other.index != point.index)
                .map(|other| {
                    (0..3)
                        .map(|axis| (point.position[axis] - other.position[axis]).powi(2))
                        .sum::<f32>()
                        .sqrt()
                })
                .collect();
            distances.sort_by(f32::total_cmp);
            let expected = distances[..8].iter().sum::<f32>() / 8.0;
            assert!((found - expected).abs() < 1e-5, "{found} {expected}");
        }
    }
}
