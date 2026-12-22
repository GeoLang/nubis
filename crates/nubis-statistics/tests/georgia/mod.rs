use nubis_statistics::{Column, ColumnValues, DistanceKind, FeatureLocations};

pub struct Georgia {
    header: Vec<&'static str>,
    rows: Vec<Vec<f64>>,
}

impl Georgia {
    pub fn read() -> Self {
        let mut lines = include_str!("../data/georgia.csv").lines();
        let header = lines.next().unwrap().split(',').collect();
        let rows = lines
            .map(|line| {
                line.split(',')
                    .map(|value| value.parse().unwrap())
                    .collect()
            })
            .collect();
        Self { header, rows }
    }

    pub fn values(&self, name: &str) -> Vec<f64> {
        let index = self
            .header
            .iter()
            .position(|column| *column == name)
            .unwrap();
        self.rows.iter().map(|row| row[index]).collect()
    }

    pub fn column(&self, name: &str) -> Column {
        Column {
            name: name.to_string(),
            values: ColumnValues::Numbers(self.values(name).into_iter().map(Some).collect()),
        }
    }

    pub fn planar(&self) -> FeatureLocations {
        self.locations("X", "Y", DistanceKind::Planar)
    }

    fn locations(&self, x: &str, y: &str, distance: DistanceKind) -> FeatureLocations {
        FeatureLocations {
            coordinates: self
                .values(x)
                .into_iter()
                .zip(self.values(y))
                .map(|(x, y)| Some([x, y]))
                .collect(),
            distance,
        }
    }
}
