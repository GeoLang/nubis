use crate::Error;

#[derive(Debug, Clone, Copy)]
struct Edge {
    low: [f64; 2],
    high: [f64; 2],
    polygon: u32,
}

enum Meeting {
    OnTheEdge,
    WestOfTheEdge,
    Elsewhere,
}

impl Edge {
    fn new(from: [f64; 2], to: [f64; 2], polygon: u32) -> Self {
        let (low, high) = match (from[1], from[0]) <= (to[1], to[0]) {
            true => (from, to),
            false => (to, from),
        };
        Self { low, high, polygon }
    }

    fn meeting(&self, [x, y]: [f64; 2]) -> Meeting {
        let (low, high) = (self.low, self.high);
        if y < low[1] || y > high[1] {
            return Meeting::Elsewhere;
        }
        let side = (high[0] - low[0]) * (y - low[1]) - (x - low[0]) * (high[1] - low[1]);
        if side == 0.0 && x >= low[0].min(high[0]) && x <= low[0].max(high[0]) {
            return Meeting::OnTheEdge;
        }
        match side > 0.0 && y < high[1] {
            true => Meeting::WestOfTheEdge,
            false => Meeting::Elsewhere,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Bands {
    south: f64,
    north: f64,
    count: usize,
}

impl Bands {
    fn band_of(&self, y: f64) -> usize {
        let share = (y - self.south) / (self.north - self.south);
        ((share * self.count as f64) as usize).min(self.count - 1)
    }

    fn crossed_by(&self, edge: &Edge) -> std::ops::RangeInclusive<usize> {
        self.band_of(edge.low[1])..=self.band_of(edge.high[1])
    }
}

#[derive(Debug, Clone)]
pub struct Outline {
    edges: Vec<Edge>,
    bands: Bands,
    edges_of_bands_from_south: Vec<Vec<u32>>,
    low: [f64; 2],
    high: [f64; 2],
}

impl Outline {
    pub fn new(polygons: &[Vec<Vec<[f64; 2]>>]) -> Result<Self, Error> {
        let refused = |reason: &str| Error::InvalidParameter(format!("the outline {reason}"));
        let (mut low, mut high) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        let mut edges = Vec::new();
        for (rings, polygon) in polygons.iter().zip(0..) {
            for ring in rings {
                for corner in ring {
                    if !corner.iter().all(|value| value.is_finite()) {
                        return Err(refused("has a corner without a place"));
                    }
                    for axis in 0..2 {
                        low[axis] = low[axis].min(corner[axis]);
                        high[axis] = high[axis].max(corner[axis]);
                    }
                }
                let next_corners = ring.iter().cycle().skip(1);
                edges.extend(
                    ring.iter()
                        .zip(next_corners)
                        .filter(|(from, to)| from != to)
                        .map(|(&from, &to)| Edge::new(from, to, polygon)),
                );
            }
        }
        if edges.is_empty() {
            return Err(refused("has no area"));
        }
        const MOST_BANDS: usize = 1024;
        const MOST_BANDS_PER_EDGE: usize = 8;
        let mut bands = Bands {
            south: low[1],
            north: high[1],
            count: edges.len().min(MOST_BANDS),
        };
        while bands.count > 1
            && edges
                .iter()
                .map(|edge| bands.crossed_by(edge).count())
                .sum::<usize>()
                > MOST_BANDS_PER_EDGE * edges.len()
        {
            bands.count /= 2;
        }
        let mut edges_of_bands_from_south = vec![Vec::new(); bands.count];
        for (edge, index) in edges.iter().zip(0..) {
            for band in bands.crossed_by(edge) {
                edges_of_bands_from_south[band].push(index);
            }
        }
        Ok(Self {
            edges,
            bands,
            edges_of_bands_from_south,
            low,
            high,
        })
    }

    pub fn west_south_east_north(&self) -> [f64; 4] {
        [self.low[0], self.low[1], self.high[0], self.high[1]]
    }

    fn listed_edges(&self) -> usize {
        self.edges_of_bands_from_south.iter().map(Vec::len).sum()
    }

    pub(crate) fn bytes(&self) -> u64 {
        (self.edges.len() * size_of::<Edge>() + self.listed_edges() * size_of::<u32>()) as u64
    }

    pub fn sides_tested_per_point(&self) -> f64 {
        self.listed_edges() as f64 / self.edges_of_bands_from_south.len() as f64
    }

    pub fn contains_or_touches(&self, place: [f64; 2]) -> bool {
        if (0..2).any(|axis| !(self.low[axis]..=self.high[axis]).contains(&place[axis])) {
            return false;
        }
        let mut polygon = None;
        let mut is_inside = false;
        for &index in &self.edges_of_bands_from_south[self.bands.band_of(place[1])] {
            let edge = &self.edges[index as usize];
            if polygon != Some(edge.polygon) {
                if is_inside {
                    return true;
                }
                polygon = Some(edge.polygon);
            }
            match edge.meeting(place) {
                Meeting::OnTheEdge => return true,
                Meeting::WestOfTheEdge => is_inside = !is_inside,
                Meeting::Elsewhere => {}
            }
        }
        is_inside
    }
}
