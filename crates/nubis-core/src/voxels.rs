use std::collections::HashSet;

pub(crate) struct OccupiedVoxels {
    first: [f64; 3],
    counts: [u128; 3],
    side: f64,
    occupied: Occupied,
}

enum Occupied {
    Bits(Vec<u64>),
    Voxels(HashSet<[u32; 3]>),
}

// a full table of 12 byte keys and the one of twice its size it grows into
const MOST_BYTES_PER_VOXEL: u64 = 45;

fn first_and_counts([low, high]: [[f64; 3]; 2], side: f64) -> ([f64; 3], [u128; 3]) {
    let first = low.map(|value| (value / side).floor());
    let counts =
        std::array::from_fn(|axis| ((high[axis] / side).floor() - first[axis]) as u128 + 1);
    (first, counts)
}

fn bytes_of_bits(counts: [u128; 3]) -> u64 {
    let voxels = counts.into_iter().fold(1, u128::saturating_mul);
    u64::try_from(voxels.div_ceil(64).saturating_mul(8)).unwrap_or(u64::MAX)
}

fn bytes_of_voxels(points: u64) -> u64 {
    points.saturating_mul(MOST_BYTES_PER_VOXEL)
}

impl OccupiedVoxels {
    pub(crate) fn memory_bytes(extent: [[f64; 3]; 2], side: f64, points: u64) -> u64 {
        let (_, counts) = first_and_counts(extent, side);
        bytes_of_bits(counts).min(bytes_of_voxels(points))
    }

    pub(crate) fn new(extent: [[f64; 3]; 2], side: f64, points: u64) -> Self {
        let (first, counts) = first_and_counts(extent, side);
        let bits = bytes_of_bits(counts);
        let occupied = if bits <= bytes_of_voxels(points) {
            Occupied::Bits(vec![0; (bits / 8) as usize])
        } else {
            Occupied::Voxels(HashSet::new())
        };
        Self {
            first,
            counts,
            side,
            occupied,
        }
    }

    pub(crate) fn insert(&mut self, position: [f64; 3]) -> bool {
        // a LAS coordinate has 32 bits
        let voxel: [u32; 3] = std::array::from_fn(|axis| {
            ((position[axis] / self.side).floor() - self.first[axis]) as u32
        });
        match &mut self.occupied {
            Occupied::Bits(bits) => {
                let [x, y, z] = voxel.map(u128::from);
                let number = (z * self.counts[1] + y) * self.counts[0] + x;
                let word = &mut bits[(number / 64) as usize];
                let bit = 1 << (number % 64);
                let is_new = *word & bit == 0;
                *word |= bit;
                is_new
            }
            Occupied::Voxels(voxels) => voxels.insert(voxel),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_large_extent_with_few_points_lists_its_voxels_and_gives_the_same_answer() {
        let positions = [[-0.5, 0.5, 0.0], [-0.4, 0.6, 0.9], [0.5, 0.5, 0.0]];
        let near = [[-1.0, 0.0, 0.0], [1.0, 1.0, 1.0]];
        let far = [[-1.0, 0.0, 0.0], [1e9, 1e9, 1e9]];
        for (extent, has_bits) in [(near, true), (far, false)] {
            let mut voxels = OccupiedVoxels::new(extent, 1.0, 3);
            assert_eq!(matches!(voxels.occupied, Occupied::Bits(_)), has_bits);
            assert_eq!(
                positions.map(|position| voxels.insert(position)),
                [true, false, true]
            );
        }
        assert_eq!(OccupiedVoxels::memory_bytes(far, 1.0, 3), 135);
    }
}
